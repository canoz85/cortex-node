from __future__ import annotations

import shutil
import sys

from core.protocol.enums import BrainOutcome, PlannerOutcome
from core.logging.node_update import NodeUpdate, accepted_plan_for_display
from core.protocol.models import ControllerDecision, ExecutionPlan

from .console import paint, strip_ansi
from .formatter import (
    format_accepted_plan,
    format_ai_message,
    format_tool_result,
)
from .live_status import LiveStatus, current_live_status


def render_plan_before_brain(decision: ControllerDecision) -> None:
    """Inline workers finish before the graph can stream the Controller update."""
    status = current_live_status()
    plan = accepted_plan_for_display(decision)
    if status is None or plan is None or not status.claim_plan_display(plan):
        return
    with status.permanent_output():
        _render_plan(plan, verbose=status.verbose)
    # The UI reads status during redraw, so never wait under its lock.
    if status.wait_for_output is not None:
        status.wait_for_output()


def _render_plan(plan: ExecutionPlan, *, verbose: bool) -> None:
    if verbose:
        _print_controller_event("Plan ready")
    print("\n" + paint("\u2500\u2500 Plan", "heading"))
    width = getattr(sys.stdout, "transcript_width", None) or shutil.get_terminal_size().columns
    print(format_accepted_plan(plan, width=width))
    print(flush=True)


def render_node_update(node_update: NodeUpdate, *, verbose: bool = False) -> None:
    """Render a normalized node update."""
    status = current_live_status()
    if status is not None:
        with status.permanent_output(redraw=False):
            _render_node_update(node_update, verbose=verbose)
        changed = _update_live_status(node_update, verbose=verbose)
        if not changed:
            status.redraw()
        return
    _render_node_update(node_update, verbose=verbose)


def _render_node_update(node_update: NodeUpdate, *, verbose: bool = False) -> None:

    if node_update.accepted_plan is not None:
        status = current_live_status()
        if status is None or status.claim_plan_display(node_update.accepted_plan):
            _render_plan(
                node_update.accepted_plan,
                verbose=verbose and "Plan ready" in node_update.controller_events,
            )
    elif node_update.clarification_prompt:
        print("\n" + paint("Question", "heading"))
        print(strip_ansi(node_update.clarification_prompt))
    elif node_update.planner_result is not None and not node_update.planner_failure_retryable:
        planner = node_update.planner_result
        # Wait for acceptance before showing steps. Direct replies have their own answer event.
        if planner.outcome == PlannerOutcome.CLARIFICATION_REQUIRED:
            print("\n" + paint("Question", "heading"))
            print(strip_ansi(planner.message))
        elif planner.outcome == PlannerOutcome.FAILED:
            print("\n" + paint("Planning failed", "error"))
            print(strip_ansi(planner.message))

    if node_update.tool_result is not None:
        _render_tool_result(node_update)
        _render_controller_events(node_update, prefix="Tool completed", verbose=verbose)

    # Accepted completion content remains protocol evidence for the Finalizer;
    # it is not a second user-facing answer.
    _render_controller_events(node_update, prefix="Step completed", verbose=verbose)

    if (
        node_update.brain_result is not None
        and node_update.brain_result.outcome == BrainOutcome.TOOL_REQUEST
    ):
        _render_controller_events(node_update, prefix="Tool requested", verbose=verbose)

    if node_update.finalization_result is not None:
        _render_finalization(node_update)
        return

    if (
        node_update.brain_result is not None
        and node_update.brain_result.outcome in {
            BrainOutcome.FINAL_ANSWER,
            BrainOutcome.STEP_COMPLETED,
        }
    ):
        return

    if (
        node_update.ai_message is not None
        and node_update.tool_result is None
        and (
            node_update.brain_result is None
            or node_update.brain_result.outcome
            not in {
                BrainOutcome.TOOL_REQUEST,
                BrainOutcome.FINAL_ANSWER,
                BrainOutcome.STEP_COMPLETED,
            }
        )
    ):
        _render_ai_text(node_update)


def _update_live_status(node_update: NodeUpdate, *, verbose: bool) -> bool:
    """Map normalized semantic events to concise temporary progress text."""

    status = current_live_status()
    if status is None:
        return False

    if node_update.planner_failure_retryable:
        status.update("planner", node_update.planner_retry_detail)
    elif node_update.finalization_result is not None:
        status.update("finalizer")
    elif node_update.tool_result is not None and status.snapshot().active_tool:
        status.update("controller")
    elif node_update.brain_result is not None:
        request = node_update.brain_result.tool_request
        if request is None:
            return False
        status.update_tool_request(request)
        return True
    elif node_update.planner_result is not None:
        status.update("planner", "planning")
    else:
        semantic_changed = False
        if not verbose or not node_update.controller_events:
            return semantic_changed
        event = node_update.controller_events[-1]
        detail = _controller_status_detail(event)
        if detail is None:
            return semantic_changed
        status.update("controller", detail)
        return True

    if not verbose or not node_update.controller_events:
        return True

    event = node_update.controller_events[-1]
    detail = _controller_status_detail(event)
    if detail is None:
        return True
    status.update("controller", detail)
    return True


def _controller_status_detail(event: str) -> str | None:
    if event == "Plan ready":
        return "plan ready"
    elif event.startswith("Tool requested"):
        return "dispatching tool"
    elif event.startswith("Tool completed"):
        return "evaluating evidence"
    elif event.startswith("Step completed"):
        return "step completed"
    elif event == "Execution completed":
        return "execution completed"
    return None


def render_startup(settings: dict) -> None:
    print(f"{paint('CortexNode', 'heading')}  |  {settings['model']}")
    print(f"Workspace  {settings['workspace']}")


def render_system_message(message: str) -> None:
    status = current_live_status()
    if status is not None:
        with status.permanent_output():
            print(message)
    else:
        print(message)


def render_usage_summary(status: LiveStatus) -> None:
    """Print once, after the owner has stopped the turn clock."""
    snapshot = status.snapshot()
    outcome = snapshot.outcome or "Runtime ended"
    tokens = f"{snapshot.total_tokens:,} tokens" if snapshot.total_tokens else "tokens unavailable"
    role = "error" if "failed" in outcome or "unavailable" in outcome else "muted"
    print(f"\n{paint(outcome, role)}  |  {snapshot.elapsed_seconds:.2f}s  |  {tokens}")


def _render_controller_events(
    node_update: NodeUpdate, *, prefix: str, verbose: bool
) -> None:
    if not verbose:
        return
    for event in node_update.controller_events:
        if event.startswith(prefix):
            _print_controller_event(event)


def _print_controller_event(event: str) -> None:
    print("\n[controller]")
    print(event)


def _render_tool_result(node_update: NodeUpdate) -> None:
    result = node_update.tool_result
    name = node_update.tool_name or "Tool"
    context = f" [{node_update.active_step_id}]" if node_update.active_step_id else ""
    label = strip_ansi(f"{name}{context}")
    print(f"  {label}  {format_tool_result(result)}")


def _answer_text(markdown: str) -> str:
    """Accent Markdown headings while keeping code fences and body text intact."""
    lines = strip_ansi(markdown).split("\n")
    fence = ""
    for index, line in enumerate(lines):
        content = line.lstrip(" ")
        if len(line) - len(content) > 3:
            continue
        if fence:
            if content.startswith(fence) and not content.rstrip().strip(fence[0]):
                fence = ""
        elif content.startswith(("~~~", "```")):
            fence = content[:len(content) - len(content.lstrip(content[0]))]
        else:
            hashes, _, title = content.partition(" ")
            if title and hashes in ("#", "##", "###", "####", "#####", "######"):
                lines[index] = paint(title, "heading")
    return "\n".join(lines)


def _render_finalization(node_update: NodeUpdate) -> None:
    result = node_update.finalization_result
    status = current_live_status()
    outcome = f"Runtime {result.execution_summary.status.value}"
    if result.final_answer_error:
        outcome += ", answer unavailable"
    if status is not None:
        status.set_outcome(outcome)
        if not result.final_answer_error:
            status.record_final_answer(result.final_answer)

    heading = (paint("Answer unavailable", "error") if result.final_answer_error
               else paint("\u2500\u2500 Answer", "heading"))
    print(f"\n{heading}")
    print(_answer_text(result.final_answer))
    if status is None:
        print(f"\n{outcome}")


def _render_ai_text(node_update: NodeUpdate) -> None:
    text = format_ai_message(node_update.ai_message)
    if text:
        print("\n" + paint("Update", "heading"))
        print(strip_ansi(text))
