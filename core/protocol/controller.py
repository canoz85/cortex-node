from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone
from uuid import NAMESPACE_URL, uuid4, uuid5

from .enums import (
    AsyncJobStatus,
    BrainOutcome,
    CancellationSource,
    ControllerDecisionType,
    ExecutionPhase,
    ExecutionStatus,
    PlannerOutcome,
    PlanningFailureCategory,
    PlanningOperation,
    ReplanTrigger,
    StepStatus,
    WorkerRole,
)
from .models import (
    AcceptedDirectResponse,
    BrainResult,
    ControllerDecision,
    ControllerInput,
    ExecutionCursor,
    ExecutionIdentity,
    ExecutionState,
    ProtocolVisibleState,
    AsyncJobPolicy,
    AcceptedRequirement,
    ResolvedCoverage,
    CoverageAssessment,
    FinalizationResult,
    ExactCollection,
    ExecutionPlan,
    ExecutionStep,
    PlannerResult,
    PlanningCapabilities,
    PlanningRequest,
    PlanningClarification,
    RetryMetadata,
    StepCompletionEvidence,
    ToolRequest,
    ToolRequestContinuation,
    ToolResult,
)
from .completion_identity import (requirement_scope, evidence_identity, plan_validation_identity,
    eligible_records, completion_provenance_records, accepted_step, binding_for)
from .historical_inputs import INPUT_ERRORS, HistoricalInputError, active_inputs, check_inputs
from core.completion import missing_required_methods, supported_summary
from core.planner.revision import RevisionRejection, reconcile_revision
from core.planner.validation import (
    CollectionIntentError, PlanValidationError, first_ready_step, validate_collection_intent,
    validate_direct_response_route, validate_execution_plan, permitted_call, requested_methods, authorized_plan_tools,
)
from core.planner.progress import build_planner_progress
from core.planner.feedback import planner_retry_feedback
from core.tool_batch_policy import validate_tool_batch, normalized_batch_arguments
from tools.registry import get_tool_definition
from core.tool_call_guard import (
    DUPLICATE_SUCCESSFUL_CALL, DuplicateSuccessfulCall, reject_duplicate_successful_calls,
)


class InvalidExactCollection(ValueError):
    """An internal exact collection reference cannot bind to tool evidence."""


class CortexController:
    """Protocol decision engine.

    The Controller owns execution decisions but never executes workers.
    It evaluates protocol inputs and returns the next legal continuation.
    """

    @staticmethod
    def start_execution(execution_id: str, async_policy: AsyncJobPolicy | None = None,
                        *, session_id: str | None = None) -> ExecutionState:
        """Create the initial protocol state without interpreting graph fields."""
        return ExecutionState(protocol_visible=ProtocolVisibleState(
            identity=ExecutionIdentity(execution_id=execution_id, protocol_version="1.0",
                                       session_id=session_id),
            cursor=ExecutionCursor(),
            async_policy=async_policy or AsyncJobPolicy(),
        ))

    def __init__(
        self,
        max_reasoning_steps: int,
        *,
        now_utc: Callable[[], datetime] | None = None,
        planning_capabilities: PlanningCapabilities | None = None,
        argument_schema_for: Callable[[str], type | None] | None = None,
        async_submission_tool_names: Iterable[str] = ("run_comfy_workflow",),
        ambiguous_submission_error_codes: Iterable[str] = (
            "COMFY_API_ERROR",
            "COMFY_CONNECTION_FAILED",
            "COMFY_PROMPT_FAILED",
        ),
    ):
        self._max_reasoning_steps = max_reasoning_steps
        self._now_utc = now_utc or (lambda: datetime.now(timezone.utc))
        self._planning_capabilities = planning_capabilities or PlanningCapabilities()
        self._argument_schema_for = argument_schema_for
        self._async_submission_tool_names = frozenset(async_submission_tool_names)
        self._ambiguous_submission_error_codes = frozenset(
            ambiguous_submission_error_codes
        )
        
    def decide(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:
        self._validate(controller_input)

        if controller_input.cancel_requested:
            return self._cancel(
                controller_input.cursor,
                "local_async_cancellation_requested",
                source=CancellationSource.LOCAL,
            )

        try:
            active_inputs(controller_input, controller_input.context)
            self._check_plan_inputs(controller_input, controller_input.active_plan,
                                    checked=controller_input.active_step)
        except HistoricalInputError as exc:
            return self._terminate(controller_input.cursor, exc.code, failure_reason=str(exc))

        active_async_job_ids = controller_input.get_active_async_job_ids()
        if len(active_async_job_ids) > 1:
            return self._pause(
                controller_input.cursor,
                reason=(
                    "multiple_active_async_jobs_for_step:"
                    f"{','.join(active_async_job_ids)}"
                ),
                reconciliation_required=True,
                clear_pending_tool_request=True,
            )

        if controller_input.async_wake_job_id is not None:
            return self._decide_from_async_wake(controller_input)

        iteration = controller_input.cursor.controller_iteration
        if iteration is not None and iteration >= self._max_reasoning_steps:
            # Consume only a conclusion from the last authorized Brain cycle.
            result = controller_input.brain_result
            if (iteration != self._max_reasoning_steps
                    or controller_input.cursor.current_worker != WorkerRole.BRAIN
                    or controller_input.tool_request_continuation is not None
                    or result is None
                    or result.outcome not in {BrainOutcome.STEP_COMPLETED, BrainOutcome.FINAL_ANSWER}):
                return self._terminate(controller_input.cursor, "max_steps")
            decision = self._decide_from_brain(controller_input)
            plan = decision.accepted_plan or controller_input.active_plan
            complete = plan is None or all(step.status == StepStatus.COMPLETED for step in plan.steps)
            if decision.terminal:
                if not complete and (decision.execution_status == ExecutionStatus.COMPLETED
                                     or decision.reason == "unfinished_deliverables"):
                    return self._terminate(controller_input.cursor, "max_steps")
                return decision
            # A no-step Brain dispatch normally just signals finalization.
            if decision.completed_step_id and complete:
                terminal = self._complete_execution(controller_input, "final_answer", accepted_plan=plan)
            else:
                terminal = self._terminate(controller_input.cursor, "max_steps", accepted_plan=plan)
            return terminal.model_copy(update={
                "completed_step_id": decision.completed_step_id,
                "completion_evidence": decision.completion_evidence,
            })

        if controller_input.planner_result is not None:
            request = controller_input.planning_request
            if request is None:
                raise ValueError("PlannerResult requires a pending PlanningRequest")
            self._validate_planning_request(controller_input, request)
            if controller_input.planner_result.request_id != request.request_id:
                raise ValueError("PlannerResult request identity mismatch")
            decision = self._decide_from_planner(controller_input)
            return decision.model_copy(update={
                "clear_planning_request": decision.planning_request is None,
            })
        
        if controller_input.brain_result is not None:
            if controller_input.tool_request_continuation is not None:
                return self._terminate(controller_input.cursor, "brain_during_tool_batch")
            return self._decide_from_brain(controller_input)

        if controller_input.tool_result is not None:
            decision = self._decide_from_tool(controller_input)
            continuation = controller_input.tool_request_continuation
            if continuation is not None:
                if (decision.decision_type == ControllerDecisionType.DISPATCH_BRAIN
                        and not controller_input.tool_result.is_async_job):
                    return self._continue_tool_batch(controller_input, decision)
                return decision.model_copy(update={"consume_tool_result": True})
            return decision

        if controller_input.tool_request_continuation is not None:
            # Resume an authorization checkpoint before its result was captured.
            return self._resume_tool_batch(controller_input)

        return self._decide_initial(controller_input)

    @staticmethod
    def _check_plan_inputs(context: ControllerInput, plan: ExecutionPlan | None,
                           *, checked: ExecutionStep | None = None) -> None:
        # Check pending work too: completing one step can dispatch its successor
        # in the very same transition. Completed bindings remain historical.
        if plan is None:
            return
        for step in plan.steps:
            if step == checked or step.status == StepStatus.COMPLETED:
                continue
            if step.input_refs or step.input_binding_id is not None:
                check_inputs(context.identity, context.context, plan, step)

    def _decide_from_async_wake(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:
        """Authorize one due status observation from current async evidence."""
        wake_job_id = controller_input.async_wake_job_id
        latest = controller_input.get_latest_async_result()
        if (
            controller_input.cursor.phase != ExecutionPhase.WAITING
            or latest is None
            or latest.async_job_id != wake_job_id
        ):
            return self._pause(
                controller_input.cursor,
                reason="async_wake_not_actionable",
                reconciliation_required=False,
            )

        policy_input = controller_input.model_copy(
            update={
                "async_wake_job_id": None,
                "async_poll_tool_name": None,
                "async_poll_argument_key": None,
                "tool_result": latest,
            }
        )
        policy_decision = self._decide_from_tool(policy_input)
        if (
            policy_decision.decision_type
            != ControllerDecisionType.AWAIT_ASYNC_JOB
            or policy_decision.async_job_id != wake_job_id
        ):
            return policy_decision

        tool_name = controller_input.async_poll_tool_name
        argument_key = controller_input.async_poll_argument_key
        if not tool_name or not argument_key:
            return self._pause(
                controller_input.cursor,
                reason="async_poll_capability_missing",
                reconciliation_required=True,
                async_job_id=wake_job_id,
            )

        request = ToolRequest(
            request_id=(
                f"{controller_input.identity.execution_id}:poll:{uuid4().hex}"
            ),
            tool_name=tool_name,
            arguments={argument_key: wake_job_id},
            requested_by=WorkerRole.CONTROLLER,
        )
        cursor = controller_input.cursor.model_copy(
            update={
                "phase": ExecutionPhase.EXECUTING,
                "current_worker": WorkerRole.TOOL_RUNTIME,
            }
        )
        return ControllerDecision(
            decision_type=ControllerDecisionType.DISPATCH_TOOL_RUNTIME,
            reason=f"Observe async job {wake_job_id}.",
            next_worker=WorkerRole.TOOL_RUNTIME,
            cursor=cursor,
            next_step_id=controller_input.cursor.step_id,
            pending_tool_request=request,
            requires_checkpoint=True,
        )

    def _validate(self, controller_input: ControllerInput) -> None:
        """Validate protocol invariants."""
        results = (
            controller_input.planner_result is not None,
            controller_input.brain_result is not None,
            controller_input.tool_result is not None,
        )

        if sum(results) > 1:
            raise ValueError(
                "ControllerInput may contain only one worker result."
            )

    def _decide_initial(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:
        clarification = controller_input.planning_clarification
        if clarification is not None:
            if not controller_input.user_input or not controller_input.user_input.strip():
                return self._pause(
                    controller_input.cursor, reason="needs_input",
                    reconciliation_required=False,
                )
            previous = clarification.request
            self._validate_planning_request(controller_input, previous)
            clarification_context = previous.context.model_copy(update={
                "clarification_question": clarification.prompt,
                "clarification": controller_input.user_input,
            })
            resumed = controller_input.model_copy(update={"context": clarification_context})
            request = self._build_planning_request(
                resumed, operation=previous.operation,
                planner_route=previous.planner_route,
                trigger=previous.trigger,
                reason=previous.reason,
                suggested_constraints=previous.suggested_constraints,
            )
            return self._planning_dispatch(resumed, request, "Planner clarification received.").model_copy(
                update={"clear_planning_clarification": True})
        if controller_input.planning_request is not None:
            request = controller_input.planning_request
            self._validate_planning_request(controller_input, request)
            return self._planning_dispatch(controller_input, request, "Resume authorized planning.")
        if controller_input.active_plan is None:
            return self._dispatch_planner(
                controller_input,
                "No active plan.",
            )

        next_step = self._find_next_executable_step(controller_input.active_plan)
        if next_step is None:
            return self._complete_execution(controller_input, "Plan completed.")

        return self._dispatch_brain(
            cursor=controller_input.cursor,
            reason="Executing next step.",
            next_step_id=next_step.step_id,
        )

    def _decide_from_planner(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:
        planner_result = controller_input.planner_result

        match planner_result.outcome:

            case PlannerOutcome.DIRECT_RESPONSE:
                if controller_input.planning_request.operation == PlanningOperation.REVISE:
                    return self._terminate(controller_input.cursor, "invalid_no_plan_required_for_revise")
                try:
                    validate_direct_response_route(
                        controller_input.planning_request, route=planner_result.planner_route,
                    )
                except PlanValidationError as exc:
                    return self._terminate(controller_input.cursor, f"invalid_planner_direct_response:{exc}")
                content = planner_result.direct_response_content
                accepted = (
                    AcceptedDirectResponse(
                        execution_id=controller_input.identity.execution_id,
                        request_id=controller_input.planning_request.request_id,
                        content=content.strip(),
                    )
                    if content and content.strip() else None
                )
                return self._complete_execution(
                    controller_input, "no_plan_required",
                    accepted_direct_response=accepted,
                )

            case PlannerOutcome.EXECUTION_PLAN:
                plan = planner_result.proposed_plan

                if plan is None:
                    return self._terminate(
                        controller_input.cursor,
                        "Planner returned PLAN_CREATED without a plan.",
                    )

                request = controller_input.planning_request
                if (request is not None and plan.available_tools is not None
                        and not set(plan.available_tools).issubset(request.capabilities.available_tools)):
                    return self._terminate(controller_input.cursor, "plan_capability_exceeds_controller_ceiling")
                if request is not None and request.operation == PlanningOperation.REVISE:
                    try:
                        plan = reconcile_revision(request, controller_input.active_plan, plan)
                    except RevisionRejection as exc:
                        return self._pause(
                            controller_input.cursor,
                            reconciliation_required=True,
                            reason=f"revision_rejected:{exc.reason}",
                        )

                try:
                    plan = validate_execution_plan(
                        plan, request, route=planner_result.planner_route, reconciled=True,
                    )
                except (CollectionIntentError, HistoricalInputError) as exc:
                    # Typed Planner ports can bypass proposal normalization.
                    failure = PlannerResult(
                        outcome=PlannerOutcome.FAILED, request_id=request.request_id,
                        planner_route=planner_result.planner_route,
                        failure_category=PlanningFailureCategory.INVALID_OUTPUT,
                        message=f"Planner proposal is invalid: {exc}",
                        input_step_ids=tuple(step.step_id for step in plan.steps
                                             if step.input_refs and step.status != StepStatus.COMPLETED),
                    )
                    return self._decide_from_planner(controller_input.model_copy(
                        update={"planner_result": failure},
                    ))
                except PlanValidationError as exc:
                    return self._terminate(controller_input.cursor, f"invalid_planner_plan:{exc}")

                try:
                    self._check_plan_inputs(controller_input, plan)
                except HistoricalInputError as exc:
                    return self._terminate(controller_input.cursor, exc.code, failure_reason=str(exc))

                if (controller_input.completion_validation_error is not None
                        or any(step.completion_requirement is not None for step in plan.steps)):
                    bindings_valid = all(
                        (binding_for(controller_input.identity, plan, step, controller_input.accepted_requirements) is not None
                         and binding_for(controller_input.identity, plan, step, controller_input.accepted_requirements).scope_id
                         == requirement_scope(controller_input.identity, plan, step))
                        for step in plan.steps if step.completion_requirement is not None)

                    if (not bindings_valid or controller_input.completion_validation_error is not None
                            or controller_input.completion_validation_id != plan_validation_identity(plan)):
                        return self._pause(controller_input.cursor,
                            reconciliation_required=True,
                            reason=controller_input.completion_validation_error or "completion_requirement_not_validated")

                next_step = self._find_next_executable_step(plan)

                if next_step is None:
                    return self._terminate(controller_input.cursor, "invalid_planner_plan:plan_has_no_ready_unfinished_step")

                cursor = self._brain_dispatch_cursor(
                    controller_input.cursor,
                    update={
                        "phase": ExecutionPhase.EXECUTING,
                        "step_id": next_step.step_id,
                        "step_attempt": next_step.attempt,
                        "current_worker": WorkerRole.BRAIN,
                        "plan_revision": plan.revision,
                    }
                )

                return ControllerDecision(
                    decision_type=ControllerDecisionType.DISPATCH_BRAIN,
                    next_worker=WorkerRole.BRAIN,
                    reason="Plan accepted.",
                    accepted_plan=plan,
                    next_step_id=next_step.step_id,
                    cursor=cursor,
                    retry=RetryMetadata(max_retries=controller_input.retry.max_retries),
                )
            
            case PlannerOutcome.CLARIFICATION_REQUIRED:
                request = controller_input.planning_request
                prompt = planner_result.message.strip()[:2000]
                marker = PlanningClarification(
                    prompt=prompt,
                    request=request.model_copy(update={
                        "planner_route": request.planner_route or planner_result.planner_route,
                    }),
                )
                return self._pause(
                    controller_input.cursor, reason="needs_input",
                    reconciliation_required=False,
                ).model_copy(update={"planning_clarification": marker})

            case PlannerOutcome.FAILED:
                request = controller_input.planning_request
                feedback = planner_retry_feedback(planner_result)
                if (planner_result.failure_category in {
                        PlanningFailureCategory.INVALID_OUTPUT,
                        PlanningFailureCategory.PROVIDER_FAILURE,
                    } and request.attempt < request.max_attempts):
                    retry_request = self._build_planning_request(
                        controller_input, operation=request.operation,
                        planner_route=request.planner_route or planner_result.planner_route,
                        trigger=request.trigger, reason=request.reason,
                        suggested_constraints=request.suggested_constraints,
                        episode_id=request.episode_id, attempt=request.attempt + 1,
                        context_override=request.context,
                    )
                    retry_request = retry_request.model_copy(update={
                        "feedback": feedback, "input_step_ids": planner_result.input_step_ids,
                    })
                    return self._planning_dispatch(
                        controller_input, retry_request, "Retry Planner.",
                    )
                if feedback and feedback.code == "historical_input":
                    prompt = (
                        "I couldn't match the earlier input to this request. "
                        "Could you paste the original data and any previous results I should use?"
                    )
                    if feedback.message.startswith("historical_input_too_large:"):
                        prompt = (
                            "The earlier messages are too large to use together. "
                            "Could you send just the complete data needed for this request?"
                        )
                    return self._pause(
                        controller_input.cursor, reason="needs_input", reconciliation_required=False,
                    ).model_copy(update={"planning_clarification": PlanningClarification(
                        request=request, prompt=prompt,
                    )})
                failure_reason = (
                    planner_result.message.strip() or "planner_failed"
                )
                return self._terminate(
                    controller_input.cursor,
                    ("unplannable" if planner_result.failure_category == PlanningFailureCategory.UNPLANNABLE
                     else "planning_retry_exhausted"),
                    failure_reason=failure_reason,
                )

        raise ValueError(f"Unsupported planner outcome: {planner_result.outcome}")

    def _completion_permitted(self, context):
        plan, step = self._validate_active_step(context, transition="step completion")
        binding = binding_for(context.identity, plan, step, context.accepted_requirements)
        if step.completion_requirement is None:
            return binding is None
        assessment = context.coverage_assessment
        return (binding is not None and binding.scope_id == requirement_scope(context.identity, plan, step)
                and assessment is not None and assessment.status == "satisfied"
                and assessment.scope_id == binding.scope_id
                and assessment.evidence_id == evidence_identity(eligible_records(context.identity, plan, context.tool_execution_history)))

    def _update_active_step_status(
        self,
        controller_input: ControllerInput,
        status: StepStatus,
    ) -> ExecutionPlan | None:

        if status == StepStatus.COMPLETED and not self._completion_permitted(controller_input):
            raise ValueError("completion coverage required")

        plan = controller_input.active_plan
        active_step = controller_input.active_step

        if plan is None or active_step is None:
            return None

        return plan.model_copy(
            update={
                "steps": tuple(
                    step.model_copy(update={"status": status})
                    if step.step_id == active_step.step_id
                    else step
                    for step in plan.steps
                )
            }
        )

    def _validate_active_step(
        self,
        controller_input: ControllerInput,
        *,
        transition: str,
    ) -> tuple[ExecutionPlan, ExecutionStep]:
        plan = controller_input.active_plan
        active_step = controller_input.active_step

        if plan is None:
            raise ValueError(f"{transition} requires an active plan")
        if active_step is None:
            raise ValueError(f"{transition} requires an active step")
        if controller_input.cursor.step_id != active_step.step_id:
            raise ValueError(
                f"{transition} cursor step does not match active step"
            )

        matching_steps = tuple(
            step for step in plan.steps if step.step_id == active_step.step_id
        )
        if len(matching_steps) != 1:
            raise ValueError(
                f"{transition} active step is missing or duplicated in active plan"
            )

        retry_step_id = controller_input.retry.step_id
        if retry_step_id is not None and retry_step_id != active_step.step_id:
            raise ValueError(
                f"{transition} retry metadata does not match active step"
            )

        accepted_step(plan, active_step, controller_input.cursor)
        return plan, matching_steps[0]

    @staticmethod
    def _replace_plan_step(
        plan: ExecutionPlan,
        replacement: ExecutionStep,
    ) -> ExecutionPlan:
        return plan.model_copy(
            update={
                "steps": tuple(
                    replacement if step.step_id == replacement.step_id else step
                    for step in plan.steps
                )
            }
        )

    def _decide_step_failure(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:
        plan, active_step = self._validate_active_step(
            controller_input,
            transition="step failure",
        )
        brain_result = controller_input.brain_result
        failure_reason = (
            brain_result.message.strip()
            if brain_result is not None and brain_result.message.strip()
            else "step_failed"
        )
        retry = controller_input.retry.model_copy(
            update={
                "step_id": active_step.step_id,
                "last_error_message": failure_reason,
                "last_error_code": (
                    brain_result.error_code
                    if brain_result is not None and brain_result.error_code is not None
                    else controller_input.retry.last_error_code
                ),
            }
        )

        if retry.retry_count < retry.max_retries:
            next_attempt = max(
                active_step.attempt,
                controller_input.cursor.step_attempt or 0,
            ) + 1
            retry = retry.model_copy(
                update={"retry_count": retry.retry_count + 1}
            )
            retry_step = active_step.model_copy(
                update={
                    "status": StepStatus.ACTIVE,
                    "attempt": next_attempt,
                }
            )
            retry_plan = self._replace_plan_step(plan, retry_step)
            cursor = self._brain_dispatch_cursor(
                controller_input.cursor,
                update={
                    "phase": ExecutionPhase.EXECUTING,
                    "step_id": active_step.step_id,
                    "step_attempt": next_attempt,
                    "current_worker": WorkerRole.BRAIN,
                }
            )
            return ControllerDecision(
                accepted_plan=retry_plan,
                decision_type=ControllerDecisionType.DISPATCH_BRAIN,
                reason="retry_step",
                next_worker=WorkerRole.BRAIN,
                cursor=cursor,
                failed_step_id=active_step.step_id,
                failure_reason=failure_reason,
                next_step_id=active_step.step_id,
                retry=retry,
                requires_checkpoint=True,
            )

        failed_step = active_step.model_copy(update={"status": StepStatus.FAILED})
        failed_plan = self._replace_plan_step(plan, failed_step)
        return self._terminate(
            controller_input.cursor,
            "step_failed_retries_exhausted",
            accepted_plan=failed_plan,
            failed_step_id=active_step.step_id,
            failure_reason=failure_reason,
            retry=retry,
        )

    def _decide_from_brain(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:
        
        brain_result = controller_input.brain_result
        if brain_result is None:
            raise RuntimeError(
                "Controller dispatched to Brain without BrainResult."
            )

        # A fresh Brain dispatch would reset local budgets against identical evidence.
        if brain_result.outcome == BrainOutcome.INVALID_OUTPUT and brain_result.error_code in {
            "evidence_inspection_round_limit", "evidence_search_round_limit",
            "evidence_search_output_budget", "evidence_detail_budget", "brain_context_exhausted",
            "repeated_evidence_inspection", "repeated_evidence_search", "captured_page_already_displayed",
        }:
            return self._terminate(controller_input.cursor, brain_result.error_code,
                                   failure_reason=brain_result.message)

        if (controller_input.active_step and controller_input.active_step.input_refs
                and brain_result.error_code in INPUT_ERRORS):
            return self._terminate(controller_input.cursor, brain_result.error_code,
                                   failure_reason=INPUT_ERRORS.get(brain_result.error_code, brain_result.message))

        if brain_result.outcome == BrainOutcome.FINAL_ANSWER:
            plan = controller_input.active_plan
            if plan and any(s.deliverables is not None and s.status != StepStatus.COMPLETED for s in plan.steps):
                return self._terminate(controller_input.cursor, "unfinished_deliverables")
        if brain_result.outcome == BrainOutcome.STEP_COMPLETED:
            plan, active_step = self._validate_active_step(
                controller_input, transition="completion provenance binding",
            )
            semantic = brain_result.completion_evidence
            if semantic is not None and semantic.step_id != active_step.step_id:
                raise ValueError("brain outcome step does not match active step")
            records = completion_provenance_records(
                controller_input.identity, plan, active_step,
                controller_input.tool_execution_history,
            )
            if semantic is not None and semantic.exact_collection is not None:
                # Keep even internally constructed worker outcomes message-only.
                rejected = BrainResult(
                    outcome=BrainOutcome.INVALID_OUTPUT,
                    step_id=brain_result.step_id,
                    message="Brain completion cannot supply exact collection provenance",
                    error_code="invalid_exact_collection",
                )
                return self._decide_from_brain(controller_input.model_copy(
                    update={"brain_result": rejected},
                ))
            try:
                if (active_step.deliverable_kind == "exact_enumeration"
                        and active_step.primary_tool not in (plan.available_tools or ())):
                    raise InvalidExactCollection("Exact collection producer outside plan capabilities")
                exact_collection = self._resolve_exact_collection(active_step, records)
            except InvalidExactCollection as exc:
                # Binding failure cannot authorize another execution of successful
                # tools (including mutations). Fail closed with the evidence intact.
                return self._terminate(
                    controller_input.cursor, "exact_collection_unresolved",
                    accepted_plan=self._update_active_step_status(controller_input, StepStatus.FAILED),
                    failed_step_id=active_step.step_id, failure_reason=str(exc),
                )
            if not self._completion_permitted(controller_input):
                return self._dispatch_brain(controller_input.cursor,
                    reason="completion_coverage_rejected", next_step_id=active_step.step_id)
            try:
                summary = supported_summary(controller_input, records)
            except ValueError as exc:
                rejected = BrainResult(outcome=BrainOutcome.INVALID_OUTPUT, step_id=active_step.step_id,
                                       error_code="completion_evidence_missing", message=str(exc))
                return self._decide_step_failure(controller_input.model_copy(update={"brain_result": rejected}))
            bound = StepCompletionEvidence(
                execution_id=controller_input.identity.execution_id,
                plan_id=plan.plan_id,
                plan_revision=plan.revision,
                step_id=active_step.step_id,
                summary=summary or (semantic.summary if semantic is not None else brain_result.message)
                or "Step completed.",
                tool_request_ids=tuple(record.result.request_id for record in records),
                evidence_id=evidence_identity(records),
                exact_collection=exact_collection,
            )
            brain_result = brain_result.model_copy(update={"completion_evidence": bound})
            controller_input = controller_input.model_copy(update={"brain_result": brain_result})

        # Typed scope identifiers are authoritative; message text and suggested
        # status have no role in deciding what happened.
        evidence = brain_result.completion_evidence
        result_step_ids = (
            brain_result.step_id,
            evidence.step_id if evidence is not None else None,
        )
        if any(step_id is not None for step_id in result_step_ids):
            _, active_step = self._validate_active_step(controller_input, transition="brain outcome")
            if any(step_id is not None and step_id != active_step.step_id for step_id in result_step_ids):
                raise ValueError("brain outcome step does not match active step")

        if brain_result.outcome == BrainOutcome.FINAL_ANSWER and controller_input.active_step is not None:
            if not self._completion_permitted(controller_input):
                return self._dispatch_brain(controller_input.cursor,
                    reason="completion_coverage_rejected", next_step_id=controller_input.active_step.step_id)

        match brain_result.outcome:
            case BrainOutcome.TOOL_REQUEST:
                if brain_result.tool_requests is not None:
                    return self._accept_tool_batch(controller_input, brain_result.tool_requests)
                tool_request = brain_result.tool_request
                if tool_request is None:
                    return self._terminate(
                        controller_input.cursor,
                        "brain_tool_request_missing_payload",
                    )

                plan = controller_input.active_plan
                if (plan is not None and plan.available_tools is not None
                        and tool_request.tool_name not in plan.available_tools):
                    return self._terminate(controller_input.cursor, "tool_outside_plan_capabilities")

                rejection = self._tool_call_rejection(controller_input, (tool_request,))
                if rejection is not None:
                    return rejection

                if tool_request.tool_name in self._async_submission_tool_names:
                    tool_request = self._prepare_async_submission_request(
                        controller_input,
                        tool_request,
                    )
                    active_job_ids = controller_input.get_active_async_job_ids()
                    if active_job_ids:
                        return self._pause(
                            controller_input.cursor,
                            reason=(
                                "active_async_job_prevents_submission:"
                                f"{active_job_ids[-1]}"
                            ),
                            reconciliation_required=True,
                        )

                    submission_attempts = (
                        controller_input.get_async_submission_attempt_count(
                            submission_tool_names=self._async_submission_tool_names,
                            ambiguous_error_codes=(
                                self._ambiguous_submission_error_codes
                            ),
                        )
                    )
                    if (
                        submission_attempts
                        >= controller_input.async_policy.max_submission_attempts
                    ):
                        return self._pause(
                            controller_input.cursor,
                            reason=(
                                "async_submission_attempt_limit_reached:"
                                f"{submission_attempts}"
                            ),
                            reconciliation_required=True,
                        )

                cursor = controller_input.cursor.model_copy(
                    update={
                        "phase": ExecutionPhase.EXECUTING,
                        "step_id": controller_input.active_step.step_id,
                        "step_attempt": controller_input.active_step.attempt,
                        "current_worker": WorkerRole.TOOL_RUNTIME,
                    }
                )
                return ControllerDecision(
                        accepted_plan=self._update_active_step_status(
                            controller_input,
                            StepStatus.ACTIVE,
                        ),
                        decision_type=ControllerDecisionType.DISPATCH_TOOL_RUNTIME,
                        reason="tool_request",
                        next_worker=WorkerRole.TOOL_RUNTIME,
                        cursor=cursor,
                        pending_tool_request=tool_request,
                        next_step_id=controller_input.active_step.step_id,
                    )

            case BrainOutcome.REPLAN_REQUEST:
                plan, active_step = self._validate_active_step(
                    controller_input,
                    transition="replan request",
                )
                replan_request = brain_result.replan_request
                if (
                    replan_request is not None
                    and replan_request.failed_step_id is not None
                    and replan_request.failed_step_id != active_step.step_id
                ):
                    raise ValueError(
                        "replan request failed step does not match active step"
                    )

                failure_reason = (
                    replan_request.reason
                    if replan_request is not None
                    else brain_result.message.strip() or "replan_requested"
                )
                return self._request_replan(
                    controller_input,
                    trigger=ReplanTrigger.BRAIN_REQUESTED,
                    reason="replan_request",
                    failure_reason=failure_reason,
                    suggested_constraints=replan_request.constraints if replan_request else (),
                )

            case BrainOutcome.FINAL_ANSWER:
                accepted_plan = None
                completed_step_id = None
                if (
                    controller_input.active_step is not None
                    or controller_input.cursor.step_id is not None
                ):
                    _, active_step = self._validate_active_step(
                        controller_input,
                        transition="final answer",
                    )
                    if active_step.deliverable_kind == "exact_enumeration":
                        return self._terminate(
                            controller_input.cursor, "exact_collection_unresolved",
                            accepted_plan=self._update_active_step_status(controller_input, StepStatus.FAILED),
                            failed_step_id=active_step.step_id,
                            failure_reason="Exact enumeration requires a bound step completion",
                        )
                    accepted_plan = self._update_active_step_status(
                        controller_input,
                        StepStatus.COMPLETED,
                    )
                    completed_step_id = active_step.step_id

                return self._complete_execution(
                    controller_input,
                    "final_answer",
                    accepted_plan=accepted_plan,
                    completed_step_id=completed_step_id,
                )

            case BrainOutcome.STEP_COMPLETED:
                return self._advance_to_next_step(controller_input)

            case BrainOutcome.STEP_FAILED:
                return self._decide_step_failure(controller_input)

            case BrainOutcome.INVALID_OUTPUT | BrainOutcome.PROVIDER_FAILURE:
                if controller_input.active_step is not None or controller_input.cursor.step_id is not None:
                    return self._decide_step_failure(controller_input)
                return self._terminate(
                    controller_input.cursor,
                    brain_result.outcome.value,
                    failure_reason=brain_result.message,
                )

            case BrainOutcome.CONTINUE:
                return self._dispatch_brain(cursor=controller_input.cursor, reason="continue")

        raise ValueError(f"Unsupported brain outcome: {brain_result.outcome}")

    def _tool_call_rejection(self, context, requests):
        if any(not permitted_call(context.active_plan, context.active_step, call) for call in requests):
            return self._terminate(context.cursor, "unauthorized_effect",
                                   failure_reason="This operation or target was not authorized by the user.")
        if context.active_plan is None or context.active_step is None:
            return None  # Legacy polling inputs cannot establish a step-local duplicate.
        self._validate_active_step(context, transition="tool authorization")
        try:
            reject_duplicate_successful_calls(
                [(request.tool_name, request.arguments) for request in requests], context,
                argument_schema_for=self._argument_schema_for,
            )
        except DuplicateSuccessfulCall as exc:
            rejected = BrainResult(
                outcome=BrainOutcome.INVALID_OUTPUT, step_id=context.active_step.step_id,
                error_code=DUPLICATE_SUCCESSFUL_CALL, message=str(exc),
            )
            decision = self._decide_step_failure(context.model_copy(update={"brain_result": rejected}))
            return decision.model_copy(update={
                "clear_pending_tool_request": True,
                "consume_tool_result": context.tool_result is not None,
            })
        return None

    def _accept_tool_batch(self, context, requests):
        plan, step = self._validate_active_step(context, transition="tool batch acceptance")
        if context.brain_result.step_id != step.step_id:
            return self._terminate(context.cursor, "tool_batch_requires_active_step_scope")
        if context.pending_tool_request is not None:
            return self._terminate(context.cursor, "tool_batch_has_pending_request")
        authorized = plan.available_tools or ()
        try:
            validate_tool_batch(
                [(request.tool_name, request.arguments) for request in requests], authorized,
                argument_schema_for=self._argument_schema_for,
            )
            # The accepted plan's execution ceiling remains Controller authority,
            # independently of the shared static batch eligibility policy.
            if any(request.tool_name not in authorized for request in requests):
                raise ValueError("batch_tool_not_authorized")
            ids = [request.request_id for request in requests]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate_batch_request_id")
            # Configured submission tools require singleton lifecycle preparation
            # (attempt limits, job identity and active-job checks). Batch dispatch
            # bypasses that path, so reject this execution-mode mismatch even if
            # the shared static batch policy permits the tool's name.
            if any(request.tool_name in self._async_submission_tool_names for request in requests):
                raise ValueError("async_tool_not_batch_eligible")
            recorded = {record.result.request_id for record in context.tool_execution_history}
            if recorded.intersection(ids):
                raise ValueError("batch_request_id_already_executed")
        except (ValueError, TypeError) as exc:
            return self._terminate(context.cursor, f"invalid_tool_batch:{exc}")
        rejection = self._tool_call_rejection(context, requests)
        if rejection is not None:
            return rejection
        continuation = ToolRequestContinuation(
            execution_id=context.identity.execution_id, plan_id=plan.plan_id,
            plan_revision=plan.revision, step_id=step.step_id, step_attempt=step.attempt,
            remaining=tuple(requests[1:]),
        )
        return self._batch_dispatch(context, requests[0], continuation, "tool_batch_accepted")

    def _batch_scope_valid(self, context):
        continuation = context.tool_request_continuation
        plan, step = self._validate_active_step(context, transition="tool batch continuation")
        return (
            continuation.execution_id, continuation.plan_id, continuation.plan_revision,
            continuation.step_id, continuation.step_attempt,
        ) == (
            context.identity.execution_id, plan.plan_id, plan.revision, step.step_id, step.attempt,
        )

    def _batch_dispatch(self, context, request, continuation, reason, *, consume=False):
        rejection = self._tool_call_rejection(context, (request,))
        if rejection is not None:
            return rejection
        return ControllerDecision(
            accepted_plan=self._update_active_step_status(context, StepStatus.ACTIVE),
            decision_type=ControllerDecisionType.DISPATCH_TOOL_RUNTIME,
            reason=reason, next_worker=WorkerRole.TOOL_RUNTIME,
            cursor=context.cursor.model_copy(update={
                "phase": ExecutionPhase.EXECUTING, "current_worker": WorkerRole.TOOL_RUNTIME,
                "step_id": context.active_step.step_id, "step_attempt": context.active_step.attempt,
            }),
            next_step_id=context.active_step.step_id, pending_tool_request=request,
            tool_request_continuation=continuation, requires_checkpoint=True,
            consume_tool_result=consume,
        )

    def _resume_tool_batch(self, context):
        request = context.pending_tool_request
        if not self._batch_scope_valid(context) or request is None:
            return self._terminate(context.cursor, "tool_batch_scope_or_pending_mismatch")
        try:
            normalized_batch_arguments(
                request.tool_name, request.arguments, argument_schema_for=self._argument_schema_for,
            )
            if request.tool_name not in (context.active_plan.available_tools or ()):
                raise ValueError("tool_outside_plan_capabilities")
            if any(record.result.request_id == request.request_id
                   for record in context.tool_execution_history):
                raise ValueError("tool_batch_result_missing_for_recorded_request")
        except ValueError as exc:
            return self._terminate(context.cursor, f"invalid_tool_batch_resume:{exc}")
        return self._batch_dispatch(context, request, context.tool_request_continuation,
                                    "resume_authorized_tool_batch_member")

    def _continue_tool_batch(self, context, normal_decision):
        if not self._batch_scope_valid(context) or context.pending_tool_request is None:
            return self._terminate(context.cursor, "tool_batch_scope_or_pending_mismatch")
        continuation = context.tool_request_continuation
        if not continuation.remaining:
            return normal_decision.model_copy(update={"consume_tool_result": True})
        request = continuation.remaining[0]
        # Recheck the current capability ceiling before every authorization.
        try:
            normalized_batch_arguments(
                request.tool_name, request.arguments, argument_schema_for=self._argument_schema_for,
            )
            if request.tool_name not in (context.active_plan.available_tools or ()):
                raise ValueError("tool_outside_plan_capabilities")
            if any(record.result.request_id == request.request_id
                   for record in context.tool_execution_history):
                raise ValueError("tool_batch_request_already_executed")
        except ValueError as exc:
            return self._terminate(context.cursor, f"invalid_tool_batch_continuation:{exc}")
        return self._batch_dispatch(
            context, request, continuation.model_copy(update={"remaining": continuation.remaining[1:]}),
            "tool_batch_continuation", consume=True,
        )

    def _resolve_exact_collection(self, step, records) -> ExactCollection | None:
        if step.deliverable_kind == "semantic":
            return None

        try:
            step = validate_collection_intent(step)
        except CollectionIntentError as exc:
            raise InvalidExactCollection(str(exc)) from exc
        definition = get_tool_definition(step.primary_tool)
        # Choose the request scope before testing success or completeness. A
        # partial/failed intended call must never promote another invocation.
        requests = [(i, r) for i, r in enumerate(records) if r.tool_name == step.primary_tool]
        if step.collection_target is None and len(requests) > 1:
            raise InvalidExactCollection("Ambiguous exact collection producer requests")
        candidates = []
        for index, record in requests:
            result = record.result
            if not result.success:
                continue
            if step.collection_target is not None:
                try:
                    target = definition.collection_target(record.arguments, from_request=True)
                except ValueError:
                    continue
                if target != step.collection_target:
                    continue
            # This slice binds one complete collection, never a partial page or
            # an automatic composition of pages. Missing pagination is allowed
            # for non-paginated tools such as immediate directory enumeration.
            if (result.integrity.is_truncated or result.integrity.stdout_truncated
                    or result.integrity.stderr_truncated):
                continue
            page = result.pagination
            if page is not None and (page.has_more or page.offset != 0
                                     or page.returned_items != page.total_items):
                continue
            if definition.planning and definition.planning.pagination and record.arguments.get("offset", 0) != 0:
                continue
            for output in definition.exact_collection_outputs:
                try:
                    candidates.append(self._bind_exact_collection(
                        ExactCollection(source_record_index=index, data_path=output.data_path), records,
                    ))
                except InvalidExactCollection:
                    # Missing fields and scalar values are not valid collections.
                    continue
        if len(candidates) != 1:
            raise InvalidExactCollection(
                f"exact enumeration requires one valid trusted collection; found {len(candidates)}"
            )
        selected = candidates[0]
        if sum(r.result.request_id == selected.source_request_id for r in records) != 1:
            raise InvalidExactCollection("Ambiguous exact collection request identity")
        return selected

    @staticmethod
    def _bind_exact_collection(proposal, records) -> ExactCollection | None:
        if proposal is None:
            return None
        if proposal.source_record_index >= len(records):
            raise InvalidExactCollection("exact collection source record is unavailable")
        record = records[proposal.source_record_index]
        if not record.result.success:
            raise InvalidExactCollection("exact collection source is not accepted tool evidence")

        value = record.result.data
        for part in proposal.data_path:
            if isinstance(part, int) and not isinstance(part, bool):
                if not isinstance(value, (list, tuple)) or not (-len(value) <= part < len(value)):
                    raise InvalidExactCollection("exact collection data path is invalid")
                value = value[part]
            else:
                if not isinstance(value, dict) or part not in value:
                    raise InvalidExactCollection("exact collection data path is invalid")
                value = value[part]

        if not isinstance(value, (list, tuple)):
            raise InvalidExactCollection("exact collection source must resolve to a collection")
        if record.result.pagination and len(value) != record.result.pagination.returned_items:
            raise InvalidExactCollection("exact collection size disagrees with pagination")
        return proposal.model_copy(update={
            "source_request_id": record.result.request_id,
            "items": tuple(value),
        })

    def _decide_from_tool(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:
        tool_result: ToolResult = controller_input.tool_result
        pending_tool_request = controller_input.pending_tool_request

        if (
            pending_tool_request is not None
            and tool_result.request_id != pending_tool_request.request_id
        ):
            return self._terminate(
                controller_input.cursor,
                "tool_result_request_id_mismatch",
            )

        if (
            pending_tool_request is not None
            and pending_tool_request.tool_name in self._async_submission_tool_names
            and not tool_result.success
            and not tool_result.is_async_job
            and (
                tool_result.error_code is None
                or tool_result.error_code in self._ambiguous_submission_error_codes
            )
        ):
            return self._pause(
                controller_input.cursor,
                reason=(
                    "ambiguous_async_submission_requires_reconciliation:"
                    f"{pending_tool_request.tool_name}"
                ),
                reconciliation_required=True,
                clear_pending_tool_request=True,
            )

        if tool_result.is_async_job:
            async_result = self._select_async_result(
                controller_input,
                current_result=tool_result,
            )

            if async_result.async_job_status in {
                AsyncJobStatus.SUBMITTED,
                AsyncJobStatus.RUNNING,
                AsyncJobStatus.UNKNOWN,
            }:
                async_job_id = async_result.async_job_id
                if async_job_id is None:
                    raise ValueError("Async observation requires async_job_id.")

                started_at = (
                    controller_input.get_async_job_started_at_utc(async_job_id)
                    or async_result.async_observed_at_utc
                    or self._now_utc()
                )
                started_at = self._as_utc(started_at)
                observed_at = self._as_utc(
                    async_result.async_observed_at_utc or self._now_utc()
                )
                now_utc = self._as_utc(self._now_utc())
                deadline_utc = started_at + timedelta(
                    seconds=controller_input.async_policy.execution_timeout_seconds,
                )

                poll_failures = (
                    controller_input.get_consecutive_async_poll_failures(
                        async_job_id,
                        excluded_tool_names=self._async_submission_tool_names,
                    )
                )
                is_submission_observation = bool(
                    pending_tool_request is not None
                    and pending_tool_request.tool_name
                    in self._async_submission_tool_names
                )
                if (
                    not async_result.success
                    and poll_failures == 0
                    and not is_submission_observation
                ):
                    poll_failures = 1
                if poll_failures >= controller_input.async_policy.max_poll_failures:
                    return self._pause(
                        controller_input.cursor,
                        reason=(
                            "async_poll_failure_budget_exhausted:"
                            f"{poll_failures}"
                        ),
                        async_job_id=async_job_id,
                        execution_deadline_utc=deadline_utc,
                        reconciliation_required=True,
                        clear_pending_tool_request=(pending_tool_request is not None),
                    )

                if now_utc >= deadline_utc:
                    if observed_at < deadline_utc or not async_result.success:
                        return self._await_async_job(
                            controller_input,
                            controller_input.cursor,
                            async_result=async_result,
                            clear_pending_tool_request=(pending_tool_request is not None),
                            reason=(
                                f"Final reconciliation for timed-out async job "
                                f"{async_job_id}."
                            ),
                            execution_deadline_utc=deadline_utc,
                            force_immediate=True,
                        )
                    return self._pause(
                        controller_input.cursor,
                        reason="async_execution_timeout_after_reconciliation",
                        async_job_id=async_job_id,
                        execution_deadline_utc=deadline_utc,
                        reconciliation_required=False,
                        clear_pending_tool_request=(pending_tool_request is not None),
                    )

                reason = f"Awaiting async job {async_job_id}."
                if (
                    async_result.async_job_status == AsyncJobStatus.UNKNOWN
                    and async_result.success
                    and (
                        now_utc - started_at
                    ).total_seconds()
                    >= controller_input.async_policy.visibility_grace_seconds
                ):
                    if controller_input.is_async_job_confirmed_absent(async_job_id):
                        submission_attempts = (
                            controller_input.get_async_submission_attempt_count(
                                submission_tool_names=self._async_submission_tool_names,
                                ambiguous_error_codes=(
                                    self._ambiguous_submission_error_codes
                                ),
                            )
                        )
                        if (
                            submission_attempts
                            >= controller_input.async_policy.max_submission_attempts
                        ):
                            return self._pause(
                                controller_input.cursor,
                                reason=(
                                    "async_submission_absent_after_reconciliation:"
                                    f"attempts={submission_attempts}"
                                ),
                                async_job_id=async_job_id,
                                execution_deadline_utc=deadline_utc,
                                reconciliation_required=False,
                                clear_pending_tool_request=(
                                    pending_tool_request is not None
                                ),
                            )
                        return self._dispatch_brain(
                            cursor=controller_input.cursor,
                            reason=(
                                "Async submission was not found after provider "
                                "reconciliation; retry policy permits a new attempt."
                            ),
                            clear_pending_tool_request=(
                                pending_tool_request is not None
                            ),
                        )
                    reason = (
                        f"Async job {async_job_id} remains unobserved after "
                        "the visibility grace window."
                    )
                return self._await_async_job(
                    controller_input,
                    controller_input.cursor,
                    async_result=async_result,
                    clear_pending_tool_request=(pending_tool_request is not None),
                    reason=reason,
                    execution_deadline_utc=deadline_utc,
                )

            if async_result.async_job_status == AsyncJobStatus.COMPLETED:
                return self._dispatch_brain(
                    cursor=controller_input.cursor,
                    reason="Async job completed.",
                    clear_pending_tool_request=(pending_tool_request is not None),
                )

            if async_result.async_job_status == AsyncJobStatus.CANCELLED:
                return self._cancel(
                    controller_input.cursor,
                    "remote_async_job_cancelled",
                    source=CancellationSource.PROVIDER,
                    clear_pending_tool_request=(pending_tool_request is not None),
                )

            if async_result.async_job_status == AsyncJobStatus.FAILED:
                return self._decide_tool_failure(
                    controller_input,
                    tool_result=async_result,
                    clear_pending_tool_request=(pending_tool_request is not None),
                )

        if not tool_result.success:
            return self._decide_tool_failure(
                controller_input,
                tool_result=tool_result,
                clear_pending_tool_request=(pending_tool_request is not None),
            )

        return self._dispatch_brain(
            cursor=controller_input.cursor,
            reason="Tool completed.",
            clear_pending_tool_request=(pending_tool_request is not None),
        )

    def _select_async_result(
        self,
        controller_input: ControllerInput,
        *,
        current_result: ToolResult,
    ) -> ToolResult:
        """Use history's monotonic view once the current observation is recorded."""
        current_is_recorded = any(
            record.result.request_id == current_result.request_id
            for record in controller_input.tool_execution_history
        )
        if not current_is_recorded:
            return current_result

        return controller_input.get_latest_async_result() or current_result

    def _decide_tool_failure(
        self,
        controller_input: ControllerInput,
        *,
        tool_result: ToolResult,
        clear_pending_tool_request: bool,
    ) -> ControllerDecision:
        """Apply the existing Controller-owned retry/replan policy to a failure."""
        # Evidence-driven check: consecutive failures for the same signature
        if not tool_result.success and tool_result.signature:
            consecutive_fails = controller_input.get_consecutive_failures(tool_result.signature)
            max_allowed_fails = (
                controller_input.retry.max_retries
                if controller_input.retry.max_retries > 0
                else 3
            )
            if consecutive_fails >= max_allowed_fails:
                return self._request_replan(
                    controller_input,
                    trigger=ReplanTrigger.REPEATED_TOOL_FAILURE,
                    reason=f"Repeated tool failure threshold ({consecutive_fails}) reached for {tool_result.signature}",
                    failure_reason=tool_result.message or "repeated_tool_failure",
                    failure=tool_result,
                )

        return self._dispatch_brain(
            cursor=controller_input.cursor,
            reason="Tool failed.",
            clear_pending_tool_request=clear_pending_tool_request,
        )

    def _await_async_job(
        self,
        controller_input: ControllerInput,
        cursor: ExecutionCursor,
        *,
        async_result: ToolResult,
        clear_pending_tool_request: bool,
        reason: str,
        execution_deadline_utc: datetime,
        force_immediate: bool = False,
    ) -> ControllerDecision:
        async_job_id = async_result.async_job_id
        if async_job_id is None:
            raise ValueError("Async wait requires an async_job_id.")

        poll_observations = controller_input.get_async_observation_count(
            async_job_id,
            excluded_tool_names=self._async_submission_tool_names,
        )
        delay_seconds = controller_input.async_policy.poll_interval_seconds
        for _ in range(poll_observations):
            delay_seconds = min(
                delay_seconds * 2,
                controller_input.async_policy.max_poll_interval_seconds,
            )
            if delay_seconds == controller_input.async_policy.max_poll_interval_seconds:
                break
        observed_at = self._as_utc(
            async_result.async_observed_at_utc or self._now_utc()
        )
        if force_immediate:
            resume_after_utc = self._as_utc(self._now_utc())
        else:
            resume_after_utc = min(
                observed_at + timedelta(seconds=delay_seconds),
                execution_deadline_utc,
            )

        waiting_cursor = cursor.model_copy(
            update={
                "phase": ExecutionPhase.WAITING,
                "current_worker": WorkerRole.CONTROLLER,
            }
        )
        return ControllerDecision(
            decision_type=ControllerDecisionType.AWAIT_ASYNC_JOB,
            reason=reason,
            next_worker=WorkerRole.CONTROLLER,
            cursor=waiting_cursor,
            async_job_id=async_job_id,
            resume_after_utc=resume_after_utc,
            execution_deadline_utc=execution_deadline_utc,
            requires_checkpoint=True,
            clear_pending_tool_request=clear_pending_tool_request,
        )

    def _dispatch_planner(
        self,
        context: ControllerInput,
        reason: str,
    ) -> ControllerDecision:
        if context.active_plan is not None:
            raise ValueError("CREATE requires no accepted plan")
        request = self._build_planning_request(context, operation=PlanningOperation.CREATE)
        return self._planning_dispatch(context, request, reason)

    @staticmethod
    def _validate_planning_request(context: ControllerInput, request: PlanningRequest):
        if request.identity != context.identity or request.sequence != context.planning_sequence:
            raise ValueError("planning request identity/sequence mismatch")
        if request.operation == PlanningOperation.CREATE:
            if context.active_plan is not None:
                raise ValueError("CREATE requires no accepted plan")
        elif (context.active_plan is None or request.base_plan_id != context.active_plan.plan_id
              or request.base_revision != context.active_plan.revision):
            raise ValueError("planning request base revision mismatch")

    def _build_planning_request(
        self, context: ControllerInput, *, operation: PlanningOperation,
        planner_route: str | None = None,
        trigger: ReplanTrigger | None = None, reason: str = "",
        suggested_constraints: tuple[str, ...] = (), failure: ToolResult | None = None,
        episode_id: str | None = None, attempt: int = 1,
        context_override=None,
    ) -> PlanningRequest:
        sequence = context.planning_sequence + 1
        episode_id = episode_id or str(uuid5(
            NAMESPACE_URL, f"{context.identity.execution_id}:planning-episode:{sequence}"
        ))
        revision = operation == PlanningOperation.REVISE
        previous = context.planning_request or (
            context.planning_clarification.request
            if context.planning_clarification is not None else None
        )
        plan = context.active_plan if revision else None
        completed_ids = tuple(dict.fromkeys((
            *context.completed_step_ids,
            *(step.step_id for step in plan.steps if step.status == StepStatus.COMPLETED),
        ))) if plan else ()
        # Preserve provenance. Legacy records without scope remain visibly unscoped.
        evidence = tuple(record.model_dump_json() for record in context.tool_execution_history
                         if record.execution_id in (None, context.identity.execution_id)) if revision else ()
        return PlanningRequest(
            request_id=str(uuid5(NAMESPACE_URL, f"{context.identity.execution_id}:planning:{sequence}")),
            episode_id=episode_id, attempt=attempt, max_attempts=2,
            identity=context.identity, operation=operation,
            planner_route=planner_route,
            context=(context_override or context.context).model_copy(update={
                "role": WorkerRole.PLANNER,
                "planner_memory_context": (
                    (context_override or context.context).planner_memory_context
                    or context.planner_memory_context
                ),
            }),
            capabilities=previous.capabilities if previous is not None else self._planning_capabilities,
            sequence=sequence, created_at_utc=self._as_utc(self._now_utc()),
            base_plan=plan.model_copy(deep=True) if plan else None,
            base_plan_id=plan.plan_id if plan else None,
            base_revision=plan.revision if plan else None,
            completed_step_ids=completed_ids,
            completed_steps=tuple(step.model_copy(deep=True) for step in plan.steps
                                  if step.step_id in completed_ids) if plan else (),
            interrupted_step=context.active_step.model_copy(deep=True) if revision and context.active_step else None,
            trigger=trigger, reason=reason, suggested_constraints=suggested_constraints,
            evidence_json=evidence,
            failure_json=(failure.model_dump_json() if failure is not None
                          else previous.failure_json if previous is not None and revision else None),
            progress=build_planner_progress(
                context.identity.execution_id,
                context.tool_execution_history if revision else (),
            ),
            retry=context.retry if revision else RetryMetadata(max_retries=context.retry.max_retries),
        )

    def _request_replan(
        self, context: ControllerInput, *, trigger: ReplanTrigger, reason: str,
        failure_reason: str, suggested_constraints: tuple[str, ...] = (),
        failure: ToolResult | None = None,
    ) -> ControllerDecision:
        plan, step = self._validate_active_step(context, transition="replan request")
        request = self._build_planning_request(
            context, operation=PlanningOperation.REVISE, trigger=trigger,
            reason=failure_reason, suggested_constraints=suggested_constraints, failure=failure,
        )
        failed_plan = self._replace_plan_step(plan, step.model_copy(update={"status": StepStatus.FAILED}))
        return self._planning_dispatch(context, request, reason).model_copy(update={
            "accepted_plan": failed_plan, "failed_step_id": step.step_id,
            "failure_reason": failure_reason,
            "retry": RetryMetadata(max_retries=context.retry.max_retries),
            "consume_tool_result": context.tool_result is not None,
        })

    def _planning_dispatch(
        self, context: ControllerInput, request: PlanningRequest, reason: str,
    ) -> ControllerDecision:
        unavailable = requested_methods(request.context) - authorized_plan_tools(request)
        if unavailable:
            return self._terminate(context.cursor, "required_method_unavailable",
                                   failure_reason="Required method unavailable: " + ", ".join(sorted(unavailable)))
        planning_cursor = context.cursor.model_copy(
            update={
                "phase": ExecutionPhase.REPLANNING if request.operation == PlanningOperation.REVISE else ExecutionPhase.PLANNING,
                "current_worker": WorkerRole.PLANNER,
                "step_id": None,
                "step_attempt": None,
            }
        )
        return ControllerDecision(
            decision_type=ControllerDecisionType.DISPATCH_PLANNER,
            next_worker=WorkerRole.PLANNER,
            reason=reason,
            cursor=planning_cursor,
            requires_checkpoint=True,
            requires_replan=request.operation == PlanningOperation.REVISE,
            planning_request=request,
            clear_active_step=True,
            clear_pending_tool_request=True,
        )

    def _prepare_async_submission_request(
        self,
        controller_input: ControllerInput,
        tool_request: ToolRequest,
    ) -> ToolRequest:
        """Attach a stable provider ID before POST so ambiguous results are queryable."""
        arguments = dict(tool_request.arguments)
        correlation_key = (
            f"cortex:{controller_input.identity.execution_id}:"
            f"{controller_input.cursor.step_id or 'no-step'}:{tool_request.request_id}"
        )
        arguments.setdefault(
            "prompt_id",
            str(uuid5(NAMESPACE_URL, correlation_key)),
        )
        arguments.setdefault("client_id", controller_input.identity.execution_id)
        return tool_request.model_copy(update={"arguments": arguments})

    def _dispatch_brain(
        self,
        cursor: ExecutionCursor,
        reason: str,
        completed_step_id: str | None = None,
        next_step_id: str | None = None,
        clear_pending_tool_request: bool = False,
        clear_active_step: bool = False,
        direct_response: bool = False,
    ) -> ControllerDecision:

        resolved_step_id = next_step_id
        if resolved_step_id is None and not clear_active_step:
            resolved_step_id = cursor.step_id

        next_cursor = self._brain_dispatch_cursor(
            cursor,
            update={
                "current_worker": WorkerRole.BRAIN,
                "step_id": resolved_step_id,
                "phase": ExecutionPhase.EXECUTING,
            }
        )

        return ControllerDecision(
            decision_type=ControllerDecisionType.DISPATCH_BRAIN,
            next_worker=WorkerRole.BRAIN,
            clear_pending_tool_request=clear_pending_tool_request,
            cursor=next_cursor,
            completed_step_id=completed_step_id,
            next_step_id=next_step_id,
            reason=reason,
            clear_active_step=clear_active_step,
            direct_response=direct_response,
        )


    def _complete_execution(
        self,
        context: ControllerInput,
        reason: str,
        *,
        accepted_plan: ExecutionPlan | None = None,
        accepted_direct_response: AcceptedDirectResponse | None = None,
        completed_step_id: str | None = None,
    ) -> ControllerDecision:
        cursor = context.cursor
        plan = accepted_plan or context.active_plan
        if plan and plan.required_methods:
            missing = missing_required_methods(context, plan)
            if missing:
                reason = "Missing successful requested method: " + ", ".join(sorted(missing))
                if cursor.controller_iteration == self._max_reasoning_steps:
                    return self._terminate(cursor, "max_steps", accepted_plan=plan, failure_reason=reason)
                request = self._build_planning_request(
                    context, operation=PlanningOperation.REVISE,
                    trigger=ReplanTrigger.MISSING_REQUIRED_METHOD, reason=reason,
                )
                return self._planning_dispatch(context, request, reason)
        completed_cursor = cursor.model_copy(
            update={
                "phase": ExecutionPhase.COMPLETED,
                "current_worker": WorkerRole.CONTROLLER,
                "step_id": None,
                "step_attempt": None,
            }
        )
        return ControllerDecision(
            accepted_plan=accepted_plan,
            accepted_direct_response=accepted_direct_response,
            decision_type=ControllerDecisionType.TERMINATE,
            next_worker=WorkerRole.CONTROLLER,
            reason=reason,
            execution_status=ExecutionStatus.COMPLETED,
            cursor=completed_cursor,
            completed_step_id=completed_step_id,
            clear_active_step=True,
            clear_pending_tool_request=True,
            terminal=True,
        )

    def _terminate(
        self,
        cursor: ExecutionCursor,
        reason: str,
        *,
        accepted_plan: ExecutionPlan | None = None,
        failed_step_id: str | None = None,
        failure_reason: str | None = None,
        retry: RetryMetadata | None = None,
    ) -> ControllerDecision:
        failed_cursor = cursor.model_copy(
            update={
                "phase": ExecutionPhase.FAILED,
                "current_worker": WorkerRole.CONTROLLER,
                "step_id": None,
                "step_attempt": None,
            }
        )
        return ControllerDecision(
            accepted_plan=accepted_plan,
            decision_type=ControllerDecisionType.TERMINATE,
            reason=reason,
            execution_status=ExecutionStatus.FAILED,
            cursor=failed_cursor,
            failed_step_id=failed_step_id,
            failure_reason=failure_reason or reason,
            retry=retry,
            clear_active_step=True,
            clear_pending_tool_request=True,
            terminal=True,
        )

    def _pause(
        self,
        cursor: ExecutionCursor,
        *,
        reason: str,
        reconciliation_required: bool,
        async_job_id: str | None = None,
        execution_deadline_utc: datetime | None = None,
        clear_pending_tool_request: bool = False,
    ) -> ControllerDecision:
        waiting_cursor = cursor.model_copy(
            update={
                "phase": ExecutionPhase.WAITING,
                "current_worker": WorkerRole.CONTROLLER,
            }
        )
        return ControllerDecision(
            decision_type=ControllerDecisionType.PAUSE,
            reason=reason,
            next_worker=WorkerRole.CONTROLLER,
            cursor=waiting_cursor,
            async_job_id=async_job_id,
            execution_deadline_utc=execution_deadline_utc,
            reconciliation_required=reconciliation_required,
            requires_checkpoint=True,
            clear_pending_tool_request=clear_pending_tool_request,
        )

    def _cancel(
        self,
        cursor: ExecutionCursor,
        reason: str,
        *,
        source: CancellationSource,
        clear_pending_tool_request: bool = True,
    ) -> ControllerDecision:
        cancelled_cursor = cursor.model_copy(
            update={
                "phase": ExecutionPhase.CANCELLED,
                "current_worker": WorkerRole.CONTROLLER,
                "step_id": None,
                "step_attempt": None,
            }
        )
        return ControllerDecision(
            decision_type=ControllerDecisionType.CANCEL,
            reason=reason,
            next_worker=WorkerRole.CONTROLLER,
            execution_status=ExecutionStatus.CANCELLED,
            cursor=cancelled_cursor,
            requires_checkpoint=True,
            clear_active_step=True,
            clear_pending_tool_request=clear_pending_tool_request,
            cancellation_source=source,
            terminal=True,
        )

    @staticmethod
    def _as_utc(value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _find_next_executable_step(
        self,
        plan: ExecutionPlan,
    ) -> ExecutionStep | None:
        """Return the first pending step whose dependencies are completed."""

        return first_ready_step(plan)
    
    def _advance_to_next_step(
        self,
        controller_input: ControllerInput,
    ) -> ControllerDecision:

        _, current = self._validate_active_step(
            controller_input,
            transition="step completion",
        )

        updated_plan = self._update_active_step_status(
            controller_input,
            StepStatus.COMPLETED,
        )

        if updated_plan is None:
            return self._terminate(
                controller_input.cursor,
                "Cannot complete active step.",
            )

        next_step = self._find_next_executable_step(updated_plan)
        # Retry history belongs to the completed step; only the policy carries on.
        retry = RetryMetadata(max_retries=controller_input.retry.max_retries)

        if next_step is None:
            cursor = self._brain_dispatch_cursor(
                controller_input.cursor,
                update={
                    "phase": ExecutionPhase.EXECUTING,
                    "step_id": None,
                    "step_attempt": None,
                    "current_worker": WorkerRole.BRAIN,
                }
            )
            return ControllerDecision(
                accepted_plan=updated_plan,
                decision_type=ControllerDecisionType.DISPATCH_BRAIN,
                next_worker=WorkerRole.BRAIN,
                reason="Generate final answer.",
                cursor=cursor,
                completed_step_id=current.step_id if current else None,
                completion_evidence=controller_input.brain_result.completion_evidence,
                next_step_id=None,
                clear_active_step=True,
                retry=retry,
            )

        cursor = self._brain_dispatch_cursor(
            controller_input.cursor,
            update={
                "phase": ExecutionPhase.EXECUTING,
                "step_id": next_step.step_id,
                "step_attempt": next_step.attempt,
                "current_worker": WorkerRole.BRAIN,
            }
        )
        return ControllerDecision(
            accepted_plan=updated_plan,
            decision_type=ControllerDecisionType.DISPATCH_BRAIN,
            next_worker=WorkerRole.BRAIN,
            reason="Advance to next executable step.",
            cursor=cursor,
            completed_step_id=current.step_id if current else None,
            completion_evidence=controller_input.brain_result.completion_evidence,
            next_step_id=next_step.step_id,
            retry=retry,
        )

    @staticmethod
    def _brain_dispatch_cursor(
        cursor: ExecutionCursor,
        *,
        update: dict,
    ) -> ExecutionCursor:
        """Advance the protocol reasoning count for one authorized Brain cycle."""
        return cursor.model_copy(update={
            **update,
            "controller_iteration": (cursor.controller_iteration or 0) + 1,
        })


def apply_controller_decision_to_state(
    execution_state: ExecutionState,
    decision: ControllerDecision,
) -> ExecutionState:
    """Apply one immutable Controller decision to immutable execution state."""

    protocol_visible = execution_state.protocol_visible
    cursor = decision.cursor if decision.cursor is not None else protocol_visible.cursor
    active_plan = (
        decision.accepted_plan
        if decision.accepted_plan is not None
        else protocol_visible.active_plan
    )
    accepted_direct_response = decision.accepted_direct_response
    if accepted_direct_response is not None:
        pending = protocol_visible.planning_request
        if (
            pending is None
            or accepted_direct_response.execution_id != protocol_visible.identity.execution_id
            or accepted_direct_response.request_id != pending.request_id
            or active_plan is not None
            or not decision.terminal
        ):
            raise ValueError("accepted direct response is not bound to this terminal planning request")

    authorized_context = (
        decision.planning_request.context
        if decision.planning_request is not None
        else protocol_visible.planning_request.context
        if protocol_visible.planning_request is not None else None
    )

    completed_step_ids = protocol_visible.completed_step_ids
    completion_provenance = protocol_visible.completion_provenance
    if (
        decision.completed_step_id is not None
        and decision.completed_step_id not in completed_step_ids
    ):
        completed_step_ids = (*completed_step_ids, decision.completed_step_id)

    if decision.completion_evidence is not None:
        provenance = decision.completion_evidence
        if decision.completed_step_id != provenance.step_id:
            raise ValueError("completion provenance does not match completed step")
        scope = (
            provenance.execution_id,
            provenance.plan_id,
            provenance.plan_revision,
            provenance.step_id,
        )
        existing = next(
            (
                item
                for item in completion_provenance
                if (
                    item.execution_id,
                    item.plan_id,
                    item.plan_revision,
                    item.step_id,
                )
                == scope
            ),
            None,
        )
        if existing is not None and existing != provenance:
            raise ValueError("accepted completion provenance cannot change")
        if existing is None:
            completion_provenance = (*completion_provenance, provenance)

    if decision.clear_pending_tool_request:
        pending_tool_request = None
    else:
        pending_tool_request = (
            decision.pending_tool_request
            if decision.pending_tool_request is not None
            else protocol_visible.pending_tool_request
        )

    # A continuation survives only an explicit Controller tool authorization.
    # Pause, replan, cancellation, termination and Brain dispatch discard it.
    continuation = decision.tool_request_continuation
    if protocol_visible.tool_request_continuation is not None and continuation is None:
        pending_tool_request = decision.pending_tool_request

    should_clear_active_step = decision.clear_active_step
    active_step = None
    if not should_clear_active_step:
        step_id = decision.next_step_id or (
            protocol_visible.active_step.step_id
            if protocol_visible.active_step is not None
            else None
        )
        if active_plan is not None and step_id is not None:
            active_step = next(
                (step for step in active_plan.steps if step.step_id == step_id),
                None,
            )

    synchronized_step_id = None
    if active_step is not None:
        synchronized_step_id = active_step.step_id
    elif not should_clear_active_step and decision.next_step_id is not None:
        synchronized_step_id = decision.next_step_id

    synchronized_cursor = cursor.model_copy(
        update={
            "phase": cursor.phase,
            "current_worker": decision.next_worker or cursor.current_worker,
            "step_id": synchronized_step_id,
            "plan_revision": (
                active_plan.revision
                if active_plan is not None
                else cursor.plan_revision
            ),
            "step_attempt": active_step.attempt if active_step is not None else None,
        }
    )

    return execution_state.model_copy(
        update={
            "protocol_visible": protocol_visible.model_copy(
                update={
                    "status": decision.execution_status,
                    "original_user_request": (
                        authorized_context.user_request
                        if authorized_context is not None
                        else protocol_visible.original_user_request
                    ),
                    "clarification": (
                        authorized_context.clarification
                        if authorized_context is not None
                        else protocol_visible.clarification
                    ),
                    "cancellation_source": (
                        decision.cancellation_source
                        if decision.cancellation_source is not None
                        else protocol_visible.cancellation_source
                    ),
                    "cursor": synchronized_cursor,
                    "active_plan": active_plan,
                    "accepted_direct_response": accepted_direct_response,
                    "planning_request": (
                        None
                        if decision.clear_planning_request or decision.terminal
                        else decision.planning_request
                        or protocol_visible.planning_request
                    ),
                    "planning_sequence": (
                        decision.planning_request.sequence
                        if decision.planning_request
                        else protocol_visible.planning_sequence
                    ),
                    "planning_clarification": (
                        None
                        if decision.clear_planning_clarification or decision.terminal
                        else decision.planning_clarification
                        or protocol_visible.planning_clarification
                    ),
                    "active_step": active_step,
                    "pending_tool_request": pending_tool_request,
                    "tool_request_continuation": continuation,
                    "completed_step_ids": completed_step_ids,
                    "completion_provenance": completion_provenance,
                    "retry": (
                        decision.retry
                        if decision.retry is not None
                        else protocol_visible.retry
                    ),
                }
            ),
            "working": (
                execution_state.working.model_copy(update={"last_tool_result": None})
                if decision.consume_tool_result
                else execution_state.working
            ),
        }
    )


def record_completion_state(
    state: ExecutionState, decision: ControllerDecision, *,
    bindings: tuple[AcceptedRequirement, ...],
    resolutions: tuple[ResolvedCoverage, ...],
    assessment: CoverageAssessment | None,
) -> ExecutionState:
    """Commit completion observations only against the applied authorization."""
    protocol = state.protocol_visible
    if protocol.status != decision.execution_status:
        raise ValueError("completion observations require the applied Controller decision")
    if decision.accepted_plan is not None and protocol.active_plan != decision.accepted_plan:
        raise ValueError("completion bindings require the Controller-accepted plan")
    return state.model_copy(update={
        "protocol_visible": protocol.model_copy(update={
            "resolved_coverages": resolutions,
            "accepted_requirements": (
                bindings if decision.accepted_plan is not None
                else protocol.accepted_requirements
            ),
        }),
        "working": state.working.model_copy(update={"coverage_assessment": assessment}),
    })


def record_finalization(state: ExecutionState, result: FinalizationResult) -> ExecutionState:
    """Attach reporting to its already-terminal Controller execution."""
    protocol = state.protocol_visible
    summary = result.execution_summary
    if (protocol.status == ExecutionStatus.NON_TERMINAL
            or summary.execution_id != protocol.identity.execution_id
            or summary.status != protocol.status):
        raise ValueError("finalization does not match the terminal execution")
    return state.model_copy(update={
        "protocol_visible": protocol.model_copy(update={"summary": summary}),
    })
