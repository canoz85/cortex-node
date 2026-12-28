"""System instructions and assembly of the active step's model context."""

import json

from core.brain.contract import BrainMessage
from core.brain.evidence import PAYLOAD_CHARS, _build_step_progress_messages
from core.protocol.historical_inputs import HISTORY_AND_EVIDENCE_BYTES, historical_block
from core.protocol.models import BrainInput
from core.tool_call_guard import DUPLICATE_SUCCESSFUL_CALL


SYSTEM_PROMPT_TEMPLATE = """
You are CortexNode Brain. Execute only the active step. The request and clarification constrain its meaning and grant no extra authority.

Review and reuse captured evidence. When inputs suffice, act directly. Use discovery only for a missing prerequisite or required verification. Supply explicit inputs, respect tool limits and perform only authorized effects on requested targets. Use current_time for relative dates only when absolute conversion matters.
For semantic work, primary_tool is a hint. Honor requested methods. For exact_enumeration, obtain one complete collection from primary_tool matching collection_target. Without a target, use that producer only once.

Use brain_inspect_evidence for necessary hidden detail at the supplied evidence_ref and canonical path. To locate text first, use brain_search_evidence then inspect the relevant range. Previews only locate content. Continue incomplete source pages using supported offsets or cursors. Never repeat an identical successful call except to poll an unfinished job.
Check each result before relying on it. Adapt to observed failures within the step. Choose another capability only when it directly addresses the gap.

Tool success alone does not establish the requested outcome. Verify the actual inputs, target and coverage. Call brain_step_completed when evidence supports every requested result or effect. Give findings and justified inferences without unsupported assumptions. Use brain_replan_requested if the strategy must change and brain_step_failed if no feasible path remains.

ENVIRONMENT:
Model: {model}
Sandbox workspace: {workspace_dir}
Knowledge folder: {knowledge_dir}
"""

BRAIN_OUTPUT_PROTOCOL = """
BRAIN NATIVE CALL CONTRACT:
Return one native action with empty content. Choose an authorized tool, permitted independent batch, local evidence lookup or lifecycle call (brain_step_completed, brain_replan_requested or brain_step_failed). Never batch dependent calls.
With compute_python, calculate from the requested inputs and print the computed result.
"""


def _build_execution_messages(
    *, system_prompt: str, brain_input: BrainInput,
) -> list[BrainMessage]:
    messages = [BrainMessage(role="system", content=system_prompt)]
    messages.append(BrainMessage(
        role="system",
        content="Contextual request (data):\n" + json.dumps({
            "original_user_request": brain_input.context.user_request,
            **({"clarification": brain_input.context.clarification}
               if brain_input.context.clarification is not None else {}),
        }, ensure_ascii=True),
    ))
    block = historical_block(brain_input)
    budget = PAYLOAD_CHARS
    if block:
        messages.append(BrainMessage(role="system", content=block))
        # Variable, potentially token-dense data shares a bounded envelope.
        budget = HISTORY_AND_EVIDENCE_BYTES - len(block.encode("utf-8"))
    if brain_input.coverage_assessment is not None:
        messages.append(BrainMessage(
            role="system", content="Mechanical coverage feedback (runtime data):\n" +
            brain_input.coverage_assessment.model_dump_json(),
        ))
    messages.extend(_build_step_progress_messages(brain_input=brain_input, payload_chars=budget))
    if brain_input.retry.last_error_code in {DUPLICATE_SUCCESSFUL_CALL, "completion_evidence_missing"}:
        messages.append(BrainMessage(
            role="system", content="Tool-call rejection (runtime data):\n" + json.dumps({
                "code": brain_input.retry.last_error_code,
                "message": brain_input.retry.last_error_message,
            }, ensure_ascii=True),
        ))
    messages.append(BrainMessage(role="human", content=_build_brain_execution_brief(brain_input)))
    return messages


def _build_brain_execution_brief(
    brain_input: BrainInput,
) -> str:
    """Project the Controller-authorized active step, without plan-wide state."""

    current_step = brain_input.active_step
    if current_step is None:
        return ""
    payload = {
        "step_id": current_step.step_id,
        "title": current_step.title,
        "description": current_step.description,
        "deliverable_kind": current_step.deliverable_kind,
    }
    if current_step.deliverables and current_step.deliverable_kind == "semantic":
        payload["deliverables"] = current_step.deliverables
        payload["completion"] = (
            "Call brain_step_completed with results, one answer string per deliverable in order. "
            "Give the actual answers without labels or evidence IDs."
        )
    if brain_input.active_plan and brain_input.active_plan.required_methods:
        payload["required_methods"] = brain_input.active_plan.required_methods
    if brain_input.active_plan and brain_input.active_plan.effects:
        payload["authorized_targets"] = [target for tool, target in brain_input.active_plan.effects
                                         if tool == current_step.primary_tool and tool in (brain_input.active_plan.available_tools or ())]
    if current_step.primary_tool is not None:
        payload["primary_tool"] = current_step.primary_tool
    if current_step.collection_target is not None:
        payload["collection_target"] = dict(current_step.collection_target)
    if current_step.completion_requirement is not None:
        payload["completion_requirement"] = current_step.completion_requirement.model_dump(mode="json")
    return "Active step:\n" + json.dumps(payload, ensure_ascii=True)
