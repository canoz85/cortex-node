"""Deterministic normalization for structured Planner proposals."""
from pydantic import ValidationError

from core.planner.contract import PlannerProposal, PlannerProposalResultType
from core.protocol.enums import PlannerOutcome, PlanningFailureCategory, PlanningOperation, StepStatus
from core.protocol.models import ExecutionPlan, ExecutionStep, PlanningRequest, PlannerResult
from core.protocol.historical_inputs import HistoricalInputError
from core.planner.validation import (
    PlanValidationError, authorized_plan_tools,
    validate_direct_response_route, validate_execution_plan, validate_proposed_step_count,
)

def planner_failure(
    request_id: str, category: PlanningFailureCategory, message: str, *,
    route: str | None = None,
) -> PlannerResult:
    return PlannerResult(
        outcome=PlannerOutcome.FAILED, request_id=request_id,
        planner_route=route, message=message, failure_category=category,
    )


def normalize_planner_proposal(
    content: object, planner_input: PlanningRequest, *, route: str | None = None,
) -> PlannerResult:
    """Validate a proposal and convert it to the existing PlannerResult path."""
    route = planner_input.planner_route or route
    try:
        # A typed port can supply an unchecked model_copy(update=...).
        proposal = PlannerProposal.model_validate(
            content.model_dump() if isinstance(content, PlannerProposal) else content,
        )
    except (ValidationError, TypeError, ValueError, AttributeError) as exc:
        return planner_failure(planner_input.request_id, PlanningFailureCategory.INVALID_OUTPUT,
                               f"Planner output is invalid ({type(exc).__name__}).", route=route)

    # Clarification can resolve an ambiguous intent, never a read-only restriction.
    if route in (None, "clarify") or proposal.route == "info":
        route = proposal.route
    if proposal.result == PlannerProposalResultType.PLAN_PROPOSED:
        # A plan without explicit action intent never acquires mutation authority.
        route = "action" if route == "action" and proposal.route in (None, "action") else "info"
    elif route is None and proposal.result == PlannerProposalResultType.NO_PLAN_REQUIRED:
        route = "conversation"

    try:
        if proposal.result == PlannerProposalResultType.NO_PLAN_REQUIRED:
            validate_direct_response_route(planner_input, route=route)
            semantic_content = proposal.message.strip()
            return PlannerResult(outcome=PlannerOutcome.DIRECT_RESPONSE, request_id=planner_input.request_id,
                                 planner_route=route, message=semantic_content,
                                 direct_response_content=semantic_content)
        if proposal.result == PlannerProposalResultType.NEEDS_INPUT:
            return PlannerResult(outcome=PlannerOutcome.CLARIFICATION_REQUIRED, request_id=planner_input.request_id,
                                 planner_route=route, message=proposal.message.strip())
        if proposal.result == PlannerProposalResultType.PLANNING_FAILED:
            return planner_failure(planner_input.request_id, PlanningFailureCategory.UNPLANNABLE,
                                   proposal.message, route=route)

        revising = planner_input.operation == PlanningOperation.REVISE
        if revising:
            # Completed IDs are excluded from the unfinished step count below.
            validate_proposed_step_count(proposal.steps)
        available = authorized_plan_tools(planner_input, route=route)
        steps = []
        for index, step in enumerate(proposal.steps, 1):
            description = step.description.strip()
            step_id = (step.step_id or "").strip()
            if not revising and step.step_id is None:
                step_id = f"s{index}"
            # Legacy typed steps without labels bind their original title as a result.
            title = (step.title or "").strip()
            if step.title is None and step.deliverables is not None:
                title = step.deliverables[0] if step.deliverables else description
            steps.append(ExecutionStep(
                step_id=step_id, title=title, description=description,
                primary_tool=step.primary_tool.strip() if step.primary_tool is not None else None,
                deliverable_kind=step.deliverable_kind,
                deliverables=step.deliverables,
                collection_target=step.collection_target,
                input_refs=step.input_refs,
                status=StepStatus.PENDING,
                attempt=0,
                depends_on_step_ids=tuple(ref.strip() for ref in step.dependencies),
            ))
        plan = ExecutionPlan(
            plan_id=planner_input.base_plan_id if revising else f"{planner_input.identity.execution_id}:plan",
            revision=planner_input.base_revision + 1 if revising else 1,
            objective=planner_input.base_plan.objective if revising else planner_input.context.user_request,
            available_tools=tuple(sorted(available)),
            steps=tuple(steps),
        )
        plan = validate_execution_plan(plan, planner_input, route=route)
        return PlannerResult(outcome=PlannerOutcome.EXECUTION_PLAN,
                             request_id=planner_input.request_id, planner_route=route,
                             proposed_plan=plan,
                             message="Plan generated successfully.")
    except ValidationError as exc:
        return planner_failure(planner_input.request_id, PlanningFailureCategory.INVALID_OUTPUT,
                               f"Planner proposal conversion is invalid ({type(exc).__name__}).", route=route)
    except (PlanValidationError, HistoricalInputError) as exc:
        failure = planner_failure(planner_input.request_id, PlanningFailureCategory.INVALID_OUTPUT,
                                  f"Planner proposal is invalid: {exc}", route=route)
        if isinstance(exc, HistoricalInputError):
            return failure.model_copy(update={
                "input_step_ids": tuple(step.step_id for step in plan.steps if step.input_refs),
            })
        return failure
