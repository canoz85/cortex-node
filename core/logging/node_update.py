"""
Logging protocol event extraction.

This module converts LangGraph node updates into a single
typed logging event.

It is intentionally the ONLY place that knows how to read
LangGraph update dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage

from core.planner_feedback import planner_retry_feedback
from core.protocol.enums import BrainOutcome, ControllerDecisionType, PlannerOutcome
from core.protocol.models import (
    ControllerDecision,
    ExecutionPlan,
    PlannerResult,
    BrainResult,
    FinalizationResult,
    ToolResult,
)



@dataclass(slots=True)
class NodeUpdate:
    """Normalized protocol event for logging/rendering."""

    from_node: str | None
    to_node: str

    controller_events: tuple[str, ...] = ()

    @property
    def transition_reason(self) -> str | None:
        if self.planner_result is not None:
            return "Plan ready"

        if self.tool_result is not None:
            return "Tool completed"

        if self.brain_result is not None:
            match self.brain_result.outcome:
                case BrainOutcome.TOOL_REQUEST:
                    return "Tool requested"

                case BrainOutcome.STEP_COMPLETED:
                    return "Step completed"

                case BrainOutcome.FINAL_ANSWER:
                    return "Final answer"

                case BrainOutcome.REPLAN_REQUEST:
                    return "Replan requested"

        return None

    @property
    def transition(self) -> str | None:
        base = (
            self.to_node
            if self.from_node is None
            else f"{self.from_node} -> {self.to_node}"
        )

        reason = self.transition_reason
        if reason:
            return f"{base} ({reason})"

        return base
    
    planner_result: PlannerResult | None = None
    planner_failure_retryable: bool = False
    planner_retry_detail: str = ""
    clarification_prompt: str = ""
    accepted_plan: ExecutionPlan | None = None
    brain_result: BrainResult | None = None
    accepted_completion_message: str = ""
    tool_result: ToolResult | None = None
    tool_name: str | None = None
    finalization_result: FinalizationResult | None = None
    active_step_id: str = ""

    ai_message: BaseMessage | None = None

    rolling_summary: str = ""
    has_summary_update: bool = False


def accepted_plan_for_display(decision: ControllerDecision) -> ExecutionPlan | None:
    # Retry and step transitions can also carry updated copies of the plan.
    if (decision.decision_type == ControllerDecisionType.DISPATCH_BRAIN
            and decision.reason == "Plan accepted."):
        return decision.accepted_plan
    return None


def extract_node_update(
    *,
    from_node: str | None,
    to_node: str,
    value: dict[str, Any],
) -> NodeUpdate:
    """
    Convert a LangGraph node update into a protocol logging event.

    This function intentionally isolates all legacy update parsing.
    """

    # Do not render raw ToolMessage events.
    # capture_tool_output will emit the normalized ToolResult.
    if to_node == "tools":
        return None

    
    execution_state = value.get("execution_state")
    controller_decision = value.get("controller_decision")

    planner_result = value.get("planner_result")
    brain_result = value.get("brain_result")
    finalization_result = value.get("finalization_result")

    ai_message = None

    messages = value.get("messages")
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, BaseMessage):
            ai_message = last

    tool_result = None
    tool_name = None
    is_tool_result_update = (
        to_node == "capture_tool_output"
        or isinstance(ai_message, ToolMessage)
    )
    if is_tool_result_update and execution_state is not None:
        tool_result = execution_state.working.last_tool_result
        history = execution_state.working.tool_execution_history
        if history and history[-1].result == tool_result:
            tool_name = history[-1].tool_name

    if (
        isinstance(controller_decision, ControllerDecision)
        and controller_decision.decision_type
        == ControllerDecisionType.DISPATCH_TOOL_RUNTIME
        and controller_decision.pending_tool_request is not None
        and execution_state is not None
    ):
        history = execution_state.working.tool_execution_history
        if (
            history
            and history[-1].result.request_id
            == controller_decision.pending_tool_request.request_id
        ):
            tool_result = history[-1].result
            tool_name = history[-1].tool_name

    accepted_plan = None
    accepted_completion_message = ""
    controller_events: list[str] = []
    planner_failure_retryable = False
    planner_retry_detail = ""
    clarification_prompt = ""
    if isinstance(controller_decision, ControllerDecision):
        if controller_decision.planning_clarification is not None:
            clarification_prompt = controller_decision.planning_clarification.prompt
        planning_request = controller_decision.planning_request
        if (
            isinstance(planner_result, PlannerResult)
            and planner_result.outcome == PlannerOutcome.FAILED
            and planning_request is not None
            and planning_request.attempt < planning_request.max_attempts
        ):
            planner_failure_retryable = True
            planner_retry_detail = f"retry {planning_request.attempt + 1}/{planning_request.max_attempts}"
        accepted_plan = accepted_plan_for_display(controller_decision)
        if accepted_plan is not None:
            controller_events.append("Plan ready")
        if controller_decision.completion_evidence is not None:
            accepted_completion_message = (
                controller_decision.completion_evidence.summary
            )

        if (
            brain_result is not None
            and brain_result.outcome == BrainOutcome.TOOL_REQUEST
            and brain_result.tool_request is not None
        ):
            controller_events.append(
                f"Tool requested: {brain_result.tool_request.tool_name}"
            )

        if tool_result is not None:
            suffix = f": {tool_name}" if tool_name else ""
            controller_events.append(f"Tool completed{suffix}")

        if controller_decision.completed_step_id is not None:
            controller_events.append(
                f"Step completed: {controller_decision.completed_step_id}"
            )

        if controller_decision.terminal:
            controller_events.append("Execution completed")

    has_summary_update = "rolling_summary" in value
    if isinstance(planner_result, PlannerResult):
        # Wait for the Controller's pause marker. The Planner result may arrive
        # one graph update earlier, even when Controller supplies the question.
        if planner_result.outcome == PlannerOutcome.CLARIFICATION_REQUIRED:
            planner_result = None
        elif planner_result.outcome == PlannerOutcome.FAILED and not planner_failure_retryable:
            feedback = planner_retry_feedback(planner_result)
            if feedback and feedback.code == "historical_input":
                planner_result = None
    active_step = getattr(
        getattr(execution_state, "protocol_visible", None), "active_step", None
    )

    return NodeUpdate(
        from_node=from_node,
        to_node=to_node,
        controller_events=tuple(controller_events),
        planner_result=planner_result,
        planner_failure_retryable=planner_failure_retryable,
        planner_retry_detail=planner_retry_detail,
        clarification_prompt=clarification_prompt,
        accepted_plan=accepted_plan,
        brain_result=brain_result,
        accepted_completion_message=accepted_completion_message,
        tool_result=tool_result,
        tool_name=tool_name,
        finalization_result=(
            finalization_result
            if isinstance(finalization_result, FinalizationResult)
            else None
        ),
        active_step_id=str(getattr(active_step, "step_id", "") or ""),
        ai_message=ai_message,
        rolling_summary=str(value.get("rolling_summary") or ""),
        has_summary_update=has_summary_update,
    )
