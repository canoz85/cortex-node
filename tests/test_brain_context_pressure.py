"""Offline replay of 353764047fae without the original request or executable source."""

import json

import pytest
from langchain_core.messages import AIMessage

from core.brain import BrainService
from core.brain.prompt import _build_execution_messages
from core.brain.inspection import EvidenceInspection, INSPECT_ACTION
from core.brain.provider import LangChainBrainProvider, _to_provider_messages
from core.protocol.completion_identity import evidence_identity, fingerprint
from core.protocol.enums import BrainOutcomeKind as Kind
from core.protocol.models import ToolExecutionRecord, ToolRequest
from core.tool_output import normalize_tool_output
from test_brain_compact_evidence import record
from test_brain_outcomes import SequenceModel, brain_input, evidence_prompt, native_action
from tools.compute_ops import compute_python


ERROR = "Provide nonempty Python code up to 16384 UTF-8 bytes without NUL."
DONE = native_action("brain_step_completed", {"message": "Done"})


def failed_context():
    # The original source was a dense numeric table, below the 96k character budget.
    code = ("12, 34, 56, 78,\n" * 3000)[:45088]
    request = ToolRequest(request_id="rejected", tool_name="compute_python", arguments={"code": code})
    result = normalize_tool_output(raw_content=compute_python.invoke(request.arguments), request=request)
    ctx = brain_input()
    failure = ToolExecutionRecord(
        execution_id=ctx.identity.execution_id, plan_id=ctx.active_plan.plan_id,
        plan_revision=ctx.active_plan.revision, step_id=ctx.active_step.step_id,
        tool_name=request.tool_name, arguments=request.arguments, result=result,
    )
    return ctx.model_copy(update={
        "active_plan": ctx.active_plan.model_copy(update={"available_tools": (request.tool_name,)}),
        "tool_execution_history": (failure,), "last_tool_result": result,
    })


def test_rejected_source_is_bounded_and_exactly_inspectable():
    ctx = failed_context()
    original = evidence_identity(ctx.tool_execution_history)
    args = ctx.tool_execution_history[0].arguments
    messages = _to_provider_messages(_build_execution_messages(system_prompt="Execute", brain_input=ctx))
    inspection = EvidenceInspection(ctx)
    inspection.bind_messages(messages)
    prompt = next(m.content for m in messages if m.content.startswith("Execution evidence v1:"))
    assert len(prompt) < 2500
    item, = json.loads(prompt.split("\n", 1)[1])["current_attempts"]
    assert item["error"] == {"code": "EXEC_INVALID_CODE", "message": ERROR, "details": ERROR}
    assert item["arguments_sha256"] == fingerprint(args)
    marker = item["args"]["code"]
    assert marker["display_compacted"] and marker["captured_bytes"] == 45088
    path = item["inspectable"][0]["path"]
    assert path == ["arguments", "code"]
    detail = inspection.inspect({"evidence_ref": item["evidence_ref"], "path": path,
                                 "start": 45000, "end": 45088})
    assert detail["value"] == args["code"][45000:45088]
    assert evidence_identity(ctx.tool_execution_history) == original


def test_failed_arguments_keep_small_siblings_and_distinguish_bytes_from_characters():
    args = {"path": "file", "body": "\u2603" * 3000}
    records = (record(None, arguments=args, success=False), record(None, arguments={"limit": 5}, success=False),
               record("ok", arguments=args))
    failed, small, success = evidence_prompt(brain_input().model_copy(
        update={"tool_execution_history": records}))["current_attempts"]
    assert failed["args"]["path"] == "file"
    assert failed["args"]["body"]["captured_chars"] == 3000
    assert failed["args"]["body"]["captured_bytes"] == 9000
    assert small["args"] == {"limit": 5} and "arguments_sha256" not in small
    assert success["args"] == args


@pytest.mark.parametrize("prompt,generated", [(32707, 61), (32687, 81), (32762, 6)])
def test_length_exhaustion_stops_native_recovery(prompt, generated):
    empty = AIMessage(content="", response_metadata={
        "done_reason": "length", "prompt_eval_count": prompt, "eval_count": generated,
    })
    model = SequenceModel(empty, DONE)
    provider = LangChainBrainProvider(brain_llm=model, executable_tools=[])
    outcome = BrainService(provider=provider, agent_system_prompt="Execute").run(failed_context())
    assert len(model.calls) == 1
    assert outcome.kind == Kind.INVALID_OUTPUT and outcome.error_code == "brain_context_exhausted"
    assert outcome.usage.prompt_tokens == prompt and outcome.usage.completion_tokens == generated
    assert outcome.tool_request is None and outcome.completion_evidence is None


@pytest.mark.parametrize("prompt,expected_calls", [(3000, 1), (1500, 2)])
def test_followup_reserves_generation_room_after_appending_repair(prompt, expected_calls):
    # Even with 1,096 tokens left, replaying this reply would consume the reserve.
    reply = AIMessage(content="bad " * 50, usage_metadata={
        "input_tokens": prompt, "output_tokens": 50, "total_tokens": prompt + 50,
    })
    model = SequenceModel(reply, DONE)
    model.num_ctx = 4096
    provider = LangChainBrainProvider(brain_llm=model, executable_tools=[])
    outcome = provider.generate(brain_input(), ())
    assert len(model.calls) == expected_calls
    if expected_calls == 1:
        assert outcome.error_code == "brain_context_exhausted"
    else:
        assert outcome.kind == Kind.STEP_COMPLETED


def test_inspection_followup_includes_slice_in_headroom_check():
    model = SequenceModel()
    model.num_ctx = 8192

    def invoke(messages):
        model.calls.append(messages)
        if len(model.calls) > 1:
            return DONE
        prompt = next(m.content for m in messages if m.content.startswith("Execution evidence v1:"))
        item, = json.loads(prompt.split("\n", 1)[1])["current_attempts"]
        request = native_action(INSPECT_ACTION, {
            "evidence_ref": item["evidence_ref"], "path": ["arguments", "code"],
            "start": 5000, "end": 8000,
        })
        return request.model_copy(update={"response_metadata": {"prompt_eval_count": 5500}})

    model.invoke = invoke
    provider = LangChainBrainProvider(brain_llm=model, executable_tools=[])
    outcome = BrainService(provider=provider, agent_system_prompt="Execute").run(failed_context())
    assert len(model.calls) == 1
    assert outcome.error_code == "brain_context_exhausted"


def test_length_stop_with_valid_native_call_preserves_original_diagnostics(tmp_path, monkeypatch):
    log = tmp_path / "raw.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(log))
    ctx = failed_context()
    args = ctx.tool_execution_history[0].arguments
    response = native_action("compute_python", args).model_copy(update={"response_metadata": {
        "done_reason": "length", "prompt_eval_count": 7598, "eval_count": 25170,
    }})
    model = SequenceModel(response)
    provider = LangChainBrainProvider(brain_llm=model, executable_tools=[compute_python])
    original = ctx.model_copy(update={"tool_execution_history": (), "last_tool_result": None})
    result = provider.generate(original, ())
    assert result.kind == Kind.TOOL_REQUESTED
    assert result.tool_request.arguments == args
    assert json.loads(log.read_text(encoding="utf8"))["response"]["tool_calls"][0]["args"] == args
    assert len(model.calls) == 1
