"""First duplicate feedback is independent of generic native-format corrections."""
import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

import core.brain_normalization as normalization
from core.brain import BrainService
from core.brain_inspection import INSPECT_ACTION, MAX_INSPECTION_ROUNDS
from core.logging.live_status import LiveStatus
from core.protocol.controller import CortexController
from core.protocol.enums import BrainOutcomeKind as Kind, ControllerDecisionType as Decision
from core.protocol.models import RetryMetadata
from test_brain_argument_correction import setup_probe, context_for
from test_brain_compact_evidence import record
from test_brain_outcomes import controller_input, native_action


DONE = native_action("brain_step_completed", {"message": "Used the captured finding."})
DUPLICATE = native_action("schema_probe", {"path": "original"})
EMPTY = AIMessage(content="", response_metadata={"done_reason": "length"})


def captured_context():
    ctx = context_for("schema_probe")
    captured = record({"body": "finding"}).model_copy(update={
        "tool_name": "schema_probe", "arguments": {"path": "original"},
    })
    return ctx.model_copy(update={"tool_execution_history": (captured,)})


@pytest.mark.parametrize("prefix", [[], [EMPTY, EMPTY]])
def test_first_duplicate_receives_one_feedback_opportunity_after_generic_corrections(prefix, monkeypatch):
    provider, model, tool = setup_probe(*prefix, DUPLICATE, DONE)
    ctx = captured_context()
    before = ctx.model_dump_json()
    create = Mock(wraps=normalization._tool_request)
    monkeypatch.setattr(normalization, "_tool_request", create)
    outcome = provider.generate(ctx, ())
    assert outcome.kind == Kind.STEP_COMPLETED and len(model.calls) == len(prefix) + 2
    assert "duplicate_successful_call" in model.calls[-1][-1].content
    assert "Reuse the prior evidence" in model.calls[-1][-1].content
    assert ctx.model_dump_json() == before and ctx.cursor.controller_iteration == 1
    create.assert_not_called()
    tool.invoke.assert_not_called()


@pytest.mark.parametrize("prefix", [[], [EMPTY, EMPTY]])
def test_duplicate_repeated_after_feedback_fails_without_another_chance(prefix):
    provider, model, tool = setup_probe(*prefix, DUPLICATE, DUPLICATE, DONE)
    ctx = captured_context()
    outcome = provider.generate(ctx, ())
    assert outcome.kind == Kind.INVALID_OUTPUT and outcome.error_code == "duplicate_successful_call"
    assert len(model.calls) == len(prefix) + 2
    assert outcome.tool_request is None
    decision = CortexController(24).decide(controller_input(ctx.model_copy(update={"retry": RetryMetadata()}), outcome))
    assert decision.decision_type == Decision.TERMINATE
    assert decision.reason == "step_failed_retries_exhausted"
    retry = CortexController(24).decide(controller_input(ctx, outcome))
    assert retry.decision_type == Decision.DISPATCH_BRAIN
    assert retry.retry.retry_count == 1 and retry.cursor.controller_iteration == 2
    tool.invoke.assert_not_called()


def test_duplicate_feedback_does_not_reset_generic_budget():
    provider, model, _ = setup_probe(EMPTY, EMPTY, DUPLICATE, EMPTY, DONE)
    outcome = provider.generate(captured_context(), ())
    assert outcome.kind == Kind.INVALID_OUTPUT and len(model.calls) == 4
    assert outcome.error_code == "native_tool_call_required"


def test_different_arguments_remain_executable_after_feedback():
    provider, model, tool = setup_probe(EMPTY, EMPTY, DUPLICATE, native_action("schema_probe", {"path": "different"}))
    outcome = provider.generate(captured_context(), ())
    assert outcome.kind == Kind.TOOL_REQUESTED and outcome.tool_request.arguments == {"path": "different"}
    assert len(model.calls) == 4
    tool.invoke.assert_not_called()


def test_previously_explained_duplicate_does_not_receive_another_provider_allowance():
    provider, model, _ = setup_probe(DUPLICATE, DONE)
    ctx = captured_context().model_copy(update={"retry": RetryMetadata(last_error_code="duplicate_successful_call")})
    result = provider.generate(ctx, ())
    assert result.kind == Kind.INVALID_OUTPUT and len(model.calls) == 1


def test_additional_invocation_is_raw_logged_and_counted(tmp_path, monkeypatch):
    path = tmp_path / "duplicate-feedback.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    replies = [r.model_copy(update={"usage_metadata": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}})
               for r in (EMPTY, EMPTY, DUPLICATE, DONE)]
    provider, model, _ = setup_probe(*replies)
    status = LiveStatus(enabled=False)
    status.start("brain")
    try:
        result = provider.generate(captured_context(), ())
        assert result.kind == Kind.STEP_COMPLETED
        assert status.provider_invocations_by_worker["brain"] == 4
        assert status.usage_by_worker["brain"] == {"input_tokens": 40, "output_tokens": 8, "total_tokens": 48, "calls": 4}
        assert result.usage.prompt_tokens == 10 and result.usage.completion_tokens == 2
    finally:
        status.stop()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(model.calls) == 4
    assert "duplicate_successful_call" in rows[-1]["messages"][-1]["content"]


@pytest.mark.parametrize("inspection_first", [False, True])
def test_inspection_and_duplicate_feedback_share_no_budget_or_provenance(inspection_first):
    provider, model, tool = setup_probe()
    ctx = captured_context()
    captured = ctx.tool_execution_history[0]
    captured = captured.model_copy(update={"result": captured.result.model_copy(update={
        "data": {"body": "x" * 7000 + "meaningful" + "x" * 1000},
    })})
    ctx = ctx.model_copy(update={"tool_execution_history": (captured,), "last_tool_result": captured.result})
    before = ctx.model_dump_json()
    calls = []

    def invoke(messages):
        calls.append(messages)
        index = len(calls) - 1
        inspections = MAX_INSPECTION_ROUNDS if inspection_first else 0
        if index < inspections or (not inspection_first and index == 3):
            payload = next(m.content for m in messages if m.content.startswith("Execution evidence v1:"))
            ref = json.loads(payload.split("\n", 1)[1])["current_attempts"][0]["evidence_ref"]
            start = 7000 if not inspection_first else index
            return native_action(INSPECT_ACTION, {"evidence_ref": ref, "path": ["result", "data", "body"],
                                                  "start": start, "end": start + 10})
        if index in (inspections, inspections + 1):
            return EMPTY
        if index == inspections + 2:
            return DUPLICATE
        if not inspection_first:
            detail = json.loads(messages[-1].content.split("\n", 1)[1])
            assert detail["value"] == "meaningful"
        return DONE

    model.invoke = invoke
    result = BrainService(provider=provider, agent_system_prompt="Execute").run(ctx)
    assert result.kind == Kind.STEP_COMPLETED
    assert len(calls) == (8 if inspection_first else 5)
    assert ctx.model_dump_json() == before
    decision = CortexController(24).decide(controller_input(ctx, result).model_copy(update={
        "tool_execution_history": ctx.tool_execution_history,
    }))
    assert decision.completion_evidence.tool_request_ids == (captured.result.request_id,)
    assert decision.cursor.controller_iteration == ctx.cursor.controller_iteration + 1
    tool.invoke.assert_not_called()
