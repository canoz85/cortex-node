"""Captured detail stays local to one authorized Brain dispatch."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

import core.brain_inspection as inspection_module
import core.brain_normalization as normalization
from core.brain import BrainService
from core.brain_inspection import EvidenceInspection, InspectionLimit, INSPECT_ACTION, record_reference
from core.brain_provider import LangChainBrainProvider
from core.protocol.enums import BrainOutcomeKind as Kind
from core.protocol.models import ContentIntegrity, PaginationMetadata
from test_brain_compact_evidence import record
from test_brain_outcomes import brain_input, evidence_prompt, native_action



@pytest.fixture(autouse=True)
def pressure_evidence_budget(monkeypatch):
    # Exercise the inspection protocol with evidence that exceeds the allowance.
    monkeypatch.setattr("core.brain.PAYLOAD_CHARS", 1800)

def context(data=None, **changes):
    captured = record(data if data is not None else {"body": "prefix " * 1000 + "HIDDEN FINDING" + " tail" * 1000})
    captured = captured.model_copy(update=changes)
    return brain_input().model_copy(update={"tool_execution_history": (captured,), "last_tool_result": captured.result})


def request(session, captured, *, path=None, start=7000, end=7014):
    ref = next((ref for ref, value in session._records.items()
                if record_reference(captured) == inspection_module.fingerprint(value)), "absent")
    return {"evidence_ref": ref,
            "path": ["result", "data", "body"] if path is None else path, "start": start, "end": end}


def test_hidden_middle_detail_reaches_next_model_without_execution_or_new_provenance(monkeypatch):
    from itertools import count
    monkeypatch.setattr(inspection_module, "_REFERENCE_IDS", count(1))
    ctx = context()
    before = ctx.model_dump_json()
    assert evidence_prompt(ctx)["current_attempts"][0]["evidence"]["body"]["display_compacted"]
    calls = []
    tool = SimpleNamespace(name="inspect", invoke=Mock())

    class Model:
        def bind_tools(self, tools):
            self.schemas = tools
            return self

        def invoke(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                view = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
                display = json.loads(view.content.split("\n", 1)[1])["current_attempts"][0]
                assert display["evidence_ref"] == "ev1"
                assert len(display["inspectable"]) == 1
                return native_action(INSPECT_ACTION, {"evidence_ref": display["evidence_ref"], "path": display["inspectable"][0]["path"],
                                                      "start": 7000, "end": 7014})
            detail = json.loads(messages[-1].content.split("\n", 1)[1])
            assert detail["value"] == "HIDDEN FINDING"
            assert detail["returned_range"] == {"start": 7000, "end": 7014}
            assert detail["has_more_before"] and detail["has_more_after"]
            assert detail["record_identity"]["request_id"] == ctx.tool_execution_history[0].result.request_id
            return native_action("brain_step_completed", {"message": detail["value"]})

    create = Mock(wraps=normalization._tool_request)
    monkeypatch.setattr(normalization, "_tool_request", create)
    result = BrainService(provider=LangChainBrainProvider(brain_llm=Model(), executable_tools=[tool]),
                          agent_system_prompt="Execute").run(ctx)
    assert result.kind == Kind.STEP_COMPLETED and len(calls) == 2
    assert result.tool_request is result.tool_requests is None
    assert result.completion_evidence.tool_request_ids == ()
    assert ctx.model_dump_json() == before
    create.assert_not_called()
    tool.invoke.assert_not_called()


def test_generic_collection_slice_and_source_completeness_are_distinct():
    ctx = context({"body": list(range(90))})
    captured = ctx.tool_execution_history[0]
    captured = captured.model_copy(update={"result": captured.result.model_copy(update={
        "integrity": ContentIntegrity(is_truncated=True),
        "pagination": PaginationMetadata(has_more=True, total_items=100, returned_items=90),
    })})
    ctx = ctx.model_copy(update={"tool_execution_history": (captured,)})
    session = EvidenceInspection(ctx)
    detail = session.inspect(request(session, captured, start=20, end=30))
    assert detail["value"] == list(range(20, 30)) and detail["returned_count"] == 10
    assert detail["source_integrity"]["is_truncated"] and detail["source_pagination"]["has_more"]
    assert not detail["display_compacted"] and detail["has_more_before"] and detail["has_more_after"]


@pytest.mark.parametrize("changes,error", [
    ({"evidence_ref": "old:ref"}, "unknown_or_stale_evidence_ref"),
    ({"path": ["result", "data", "absent"]}, "invalid_evidence_path"),
    ({"path": ["result", "data", -1]}, "invalid_evidence_path"),
    ({"start": -1}, "invalid_evidence_range"),
    ({"end": 999999}, "invalid_evidence_range"),
    ({"start": True}, "invalid_evidence_range"),
    ({"start": 0, "end": 7000}, "evidence_slice_limit"),
])
def test_invalid_requests_fail_explicitly(changes, error):
    ctx = context()
    session = EvidenceInspection(ctx)
    args = request(session, ctx.tool_execution_history[0]) | changes
    assert session.inspect(args)["error"] == error


def test_references_expire_between_dispatches_and_cannot_address_hidden_or_foreign_records():
    ctx = context()
    captured = ctx.tool_execution_history[0]
    first = EvidenceInspection(ctx)
    second = EvidenceInspection(ctx)
    assert not second.inspect(request(first, captured))["ok"]
    hidden = captured.model_copy(update={"result": captured.result.model_copy(update={"request_id": "hidden"})})
    foreign = hidden.model_copy(update={"execution_id": "other"})
    ctx = ctx.model_copy(update={"tool_execution_history": (hidden,) + (captured,) * 32 + (foreign,)})
    session = EvidenceInspection(ctx)
    for absent in (hidden, foreign):
        assert session.inspect(request(session, absent))["error"] == "unknown_or_stale_evidence_ref"


def test_repeats_rounds_and_cumulative_budgets(monkeypatch):
    ctx = context()
    session = EvidenceInspection(ctx)
    args = request(session, ctx.tool_execution_history[0])
    assert session.inspect(args)["ok"]
    assert session.inspect(args)["error"] == "repeated_evidence_inspection"
    session.inspect(args)
    session.inspect(args)
    with pytest.raises(InspectionLimit):
        session.inspect(args)
    session = EvidenceInspection(ctx)
    monkeypatch.setattr(inspection_module, "MAX_DETAIL_CHARS", 25)
    assert session.inspect(request(session, ctx.tool_execution_history[0]))["ok"]
    assert session.inspect(request(session, ctx.tool_execution_history[0], start=7014, end=7028))["error"] == "evidence_detail_budget"


def test_collection_item_and_individual_limits(monkeypatch):
    ctx = context({"body": list(range(100))})
    session = EvidenceInspection(ctx)
    captured = ctx.tool_execution_history[0]
    assert session.inspect(request(session, captured, start=0, end=33))["error"] == "evidence_slice_limit"
    monkeypatch.setattr(inspection_module, "MAX_DETAIL_ITEMS", 15)
    assert session.inspect(request(session, captured, start=0, end=10))["ok"]
    assert session.inspect(request(session, captured, start=10, end=20))["error"] == "evidence_detail_budget"


def test_small_values_and_scope_metadata_remain_exact():
    ctx = context({"body": " small "})
    captured = ctx.tool_execution_history[0]
    assert evidence_prompt(ctx)["current_attempts"][0]["evidence"] == {"body": " small "}
    session = EvidenceInspection(ctx)
    detail = session.inspect(request(session, captured, start=None, end=None))
    assert detail["value"] == " small " and not detail["has_more_before"] and not detail["has_more_after"]
    assert detail["record_identity"]["step_id"] == captured.step_id


def test_provider_round_limit_is_typed_and_never_dispatches_inspection():
    ctx = context()
    calls = []

    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            calls.append(messages)
            return native_action(INSPECT_ACTION, {"evidence_ref": "stale", "path": [], "start": None, "end": None})

    result = BrainService(provider=LangChainBrainProvider(brain_llm=Model(), executable_tools=[]),
                          agent_system_prompt="Execute").run(ctx)
    assert result.kind == Kind.INVALID_OUTPUT and result.error_code == "evidence_inspection_round_limit"
    assert len(calls) == inspection_module.MAX_INSPECTION_ROUNDS + 1
    assert result.tool_request is None
    from core.protocol.controller import CortexController
    from test_brain_outcomes import controller_input
    decision = CortexController(24).decide(controller_input(ctx, result))
    assert decision.terminal and decision.reason == result.error_code
    assert decision.completion_evidence is None


def test_source_observations_are_unchanged_by_binding():
    from core.brain import _build_execution_messages
    from core.brain_provider import _to_provider_messages
    from test_source_evidence import status
    captured = status()
    ctx = context().model_copy(update={"tool_execution_history": (captured,)})
    expected = evidence_prompt(ctx)["source_observations"]
    messages = _to_provider_messages(tuple(_build_execution_messages(system_prompt="Execute", brain_input=ctx)))
    EvidenceInspection(ctx).bind_messages(messages)
    view = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
    assert json.loads(view.content.split("\n", 1)[1])["source_observations"] == expected


def test_context_inspection_cannot_promote_prior_step_into_completion_support():
    from core.protocol.completion_identity import completion_provenance_records
    from core.protocol.enums import StepStatus
    ctx = context()
    prior = ctx.tool_execution_history[0].model_copy(update={"step_id": "prior", "plan_revision": 1})
    completed = ctx.active_step.model_copy(update={"step_id": "prior", "status": StepStatus.COMPLETED})
    ctx = ctx.model_copy(update={"active_plan": ctx.active_plan.model_copy(update={
        "revision": 2, "steps": (completed, ctx.active_step)}), "tool_execution_history": (prior,)})
    session = EvidenceInspection(ctx)
    result = session.inspect(request(session, prior))
    assert result["ok"] and result["record_identity"]["plan_revision"] == 1
    assert completion_provenance_records(ctx.identity, ctx.active_plan, ctx.active_step, ctx.tool_execution_history) == ()


def test_small_evidence_completes_without_inspection():
    from test_brain_outcomes import SequenceModel
    model = SequenceModel(native_action("brain_step_completed", {"message": "Small finding"}))
    result = BrainService(provider=LangChainBrainProvider(brain_llm=model, executable_tools=[]),
                          agent_system_prompt="Execute").run(context({"body": "Small finding"}))
    assert result.kind == Kind.STEP_COMPLETED and len(model.calls) == 1


def test_inspection_does_not_branch_on_producer_name():
    for name in ("alpha_capture", "beta_capture", "arbitrary_plugin"):
        ctx = context(tool_name=name)
        session = EvidenceInspection(ctx)
        assert session.inspect(request(session, ctx.tool_execution_history[0]))["value"] == "HIDDEN FINDING"


def test_mixed_inspection_and_executable_actions_fail_before_request_creation(monkeypatch):
    from test_brain_outcomes import SequenceModel
    raw = AIMessage(content="", tool_calls=[
        {"name": INSPECT_ACTION, "args": {}, "id": "local"},
        {"name": "read_file", "args": {"path": "x"}, "id": "external"},
    ])
    create = Mock(wraps=normalization._tool_request)
    monkeypatch.setattr(normalization, "_tool_request", create)
    model = SequenceModel(raw)
    result = BrainService(provider=LangChainBrainProvider(brain_llm=model, executable_tools=[]),
                          agent_system_prompt="Execute").run(context())
    assert result.kind == Kind.INVALID_OUTPUT and result.error_code == "invalid_evidence_inspection"
    create.assert_not_called()


def test_inspection_survives_real_native_binding_and_counts_usage(tmp_path, monkeypatch):
    from copy import deepcopy
    from ollama._types import ChatRequest
    from core.logging.live_status import LiveStatus
    from test_brain_ollama_boundary import boundary
    provider, _ = boundary([])
    requests = []
    path = tmp_path / "inspection.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))

    def chat(**kwargs):
        request_data = ChatRequest(**deepcopy(kwargs)).model_dump(exclude_none=True)
        requests.append(request_data)
        if len(requests) == 1:
            payload = next(m["content"] for m in request_data["messages"] if m["content"].startswith("Execution evidence v1:"))
            ref = json.loads(payload.split("\n", 1)[1])["current_attempts"][0]["evidence_ref"]
            action = INSPECT_ACTION
            args = {"evidence_ref": ref, "path": ["result", "data", "body"], "start": 7000, "end": 7014}
        else:
            detail = json.loads(request_data["messages"][-1]["content"].split("\n", 1)[1])
            assert detail["value"] == "HIDDEN FINDING"
            action, args = "brain_step_completed", {"message": detail["value"]}
        return iter([{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": action, "arguments": args}}]}, "done": True,
            "prompt_eval_count": 10, "eval_count": 2}])

    provider.brain_llm._client.chat = chat
    status = LiveStatus(enabled=False)
    status.start("brain")
    try:
        result = BrainService(provider=provider, agent_system_prompt="Execute").run(context())
        assert result.kind == Kind.STEP_COMPLETED
        assert status.provider_invocations_by_worker["brain"] == 2
        assert status.usage_by_worker["brain"] == {"input_tokens": 20, "output_tokens": 4, "total_tokens": 24, "calls": 2}
    finally:
        status.stop()
    assert requests[0]["tools"] == requests[1]["tools"]
    schemas = {s["function"]["name"]: s["function"] for s in requests[0]["tools"]}
    assert set(schemas[INSPECT_ACTION]["parameters"]["properties"]) == {"evidence_ref", "path", "start", "end"}
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def bound_view(ctx):
    from core.brain import _build_execution_messages
    from core.brain_provider import _to_provider_messages
    messages = _to_provider_messages(tuple(_build_execution_messages(system_prompt="Execute", brain_input=ctx)))
    session = EvidenceInspection(ctx)
    session.bind_messages(messages)
    view = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
    return session, json.loads(view.content.split("\n", 1)[1])


def test_short_references_and_canonical_identity_are_separate(monkeypatch):
    from itertools import count
    monkeypatch.setattr(inspection_module, "_REFERENCE_IDS", count(1))
    ctx = context()
    before = ctx.model_dump_json()
    session, view = bound_view(ctx)
    display, = view["current_attempts"]
    assert display["evidence_ref"] == "ev1"
    assert display["inspectable"] == [{"path": ["result", "data", "body"], "type": "string",
        "captured_chars": 12014, "additional_detail": True}]
    args = {"evidence_ref": display["evidence_ref"], "path": display["inspectable"][0]["path"],
            "start": 7000, "end": 7014}
    detail = session.inspect(args)
    assert detail["ok"] and detail["value"] == "HIDDEN FINDING"
    record, = ctx.tool_execution_history
    assert detail["record_identity"]["record_sha256"] == record_reference(record)
    assert detail["record_identity"]["request_id"] == record.result.request_id
    assert ctx.model_dump_json() == before
    second, second_view = bound_view(ctx)
    assert second_view["current_attempts"][0]["evidence_ref"] == "ev2"
    assert second.inspect(args)["error"] == "unknown_or_stale_evidence_ref"


def test_inspectable_collection_paths_and_visible_values(monkeypatch):
    monkeypatch.setattr("core.brain.PAYLOAD_CHARS", 1400)
    ctx = context({"rows": list(range(900)), "small": "visible", "nested": {"flag": True}}).model_copy(update={"last_tool_result": None})
    session, view = bound_view(ctx)
    display, = view["current_attempts"]
    assert display["inspectable"] == [{"path": ["result", "data", "rows"], "type": "array",
                                         "captured_count": 900, "additional_detail": True}]
    entry, = display["inspectable"]
    assert session.inspect({"evidence_ref": display["evidence_ref"], "path": entry["path"],
                            "start": 40, "end": 45})["value"] == list(range(40, 45))
    _, small_view = bound_view(context({"body": "visible", "rows": [1, 2]}))
    assert "inspectable" not in small_view["current_attempts"][0]


def test_address_errors_advertise_only_authorized_refs_and_same_record_paths():
    first = record({"text": "a" * 8000})
    second = record({"rows": list(range(80))}, step="prior")
    hidden = record({"secret": "z" * 8000}).model_copy(update={"execution_id": "foreign"})
    ctx = context().model_copy(update={"tool_execution_history": (first, second, hidden)})
    session, view = bound_view(ctx)
    displayed = view["current_attempts"] + view["prior_facts"]
    refs = [item["evidence_ref"] for item in displayed]
    error = session.inspect({"evidence_ref": "corrupted", "path": [], "start": None, "end": None})
    assert error["valid_evidence_refs"] == refs
    assert "use one of the currently displayed evidence_ref values exactly" in error["message"]
    error = session.inspect({"evidence_ref": refs[0], "path": ["evidence", "text", "preview"],
                             "start": None, "end": None})
    assert error["valid_inspectable_paths"] == [["result", "data", "text"]]
    assert "secret" not in json.dumps(error) and "rows" not in json.dumps(error)



def test_address_feedback_allows_explicit_correction_within_existing_rounds():
    calls = []

    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            calls.append(messages)
            view = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
            display = json.loads(view.content.split("\n", 1)[1])["current_attempts"][0]
            args = {"evidence_ref": display["evidence_ref"], "path": display["inspectable"][0]["path"],
                    "start": 7000, "end": 7014}
            if len(calls) == 1:
                return native_action(INSPECT_ACTION, args | {"evidence_ref": "mistyped"})
            feedback = json.loads(messages[-1].content.split("\n", 1)[1])
            if len(calls) == 2:
                assert feedback["valid_evidence_refs"] == [args["evidence_ref"]]
                return native_action(INSPECT_ACTION, args | {"path": ["evidence", "body", "preview"]})
            if len(calls) == 3:
                assert feedback["valid_inspectable_paths"] == [args["path"]]
                return native_action(INSPECT_ACTION, args)
            assert feedback["ok"] and feedback["value"] == "HIDDEN FINDING"
            return native_action("brain_step_completed", {"message": feedback["value"]})

    result = BrainService(provider=LangChainBrainProvider(brain_llm=Model(), executable_tools=[]),
                          agent_system_prompt="Execute").run(context())
    assert result.kind == Kind.STEP_COMPLETED and len(calls) == 4
    assert result.tool_request is None


def test_each_short_ref_resolves_its_exact_snapshot_record():
    first = record({"text": "a" * 8000})
    second = record({"text": "b" * 8000}, step="prior")
    ctx = context().model_copy(update={"tool_execution_history": (first, second)})
    session, view = bound_view(ctx)
    for display, canonical, expected in zip(view["current_attempts"] + view["prior_facts"],
                                             (first, second), ("aaaa", "bbbb")):
        detail = session.inspect({"evidence_ref": display["evidence_ref"],
                                  "path": display["inspectable"][0]["path"], "start": 400, "end": 404})
        assert detail["ok"] and detail["value"] == expected
        assert detail["record_identity"]["record_sha256"] == record_reference(canonical)
        assert detail["record_identity"]["request_id"] == canonical.result.request_id


def test_whole_slice_cannot_repeat_using_explicit_bounds():
    ctx = context({"body": "four"})
    inspection = EvidenceInspection(ctx)
    captured, = ctx.tool_execution_history
    assert inspection.inspect(request(inspection, captured, start=None, end=None))["ok"]
    assert inspection.inspect(request(inspection, captured, start=0, end=4))["error"] == "repeated_evidence_inspection"


@pytest.mark.parametrize("repeat", [False, True])
def test_visible_search_page_requires_external_continuation_or_failure(tmp_path, monkeypatch, repeat):
    from core.brain_evidence_policy import PAYLOAD_CHARS
    from core.protocol.controller import CortexController
    from core.protocol.models import ToolRequest
    from core.tool_output import normalize_tool_output
    from tools.discovery_ops import get_discovery_tools
    from test_brain_outcomes import controller_input

    monkeypatch.setattr("core.brain.PAYLOAD_CHARS", PAYLOAD_CHARS)
    (tmp_path / "sample.txt").write_text("match\n" * 114, encoding="utf-8")
    _, tool = get_discovery_tools(str(tmp_path))
    call = ToolRequest(request_id="first", tool_name=tool.name, arguments={"query": "match"})
    result = normalize_tool_output(raw_content=tool.invoke(call.arguments), request=call)
    assert result.pagination.returned_items == 100 and result.pagination.total_items == 114
    captured = record(result.data, arguments=call.arguments).model_copy(update={
        "tool_name": tool.name, "result": result,
    })
    ctx = brain_input(primary_tool=tool.name).model_copy(update={
        "tool_execution_history": (captured,), "last_tool_result": result,
    })
    calls = []

    class Model:
        def bind_tools(self, tools):
            self.names = [schema["function"]["name"] for schema in tools if isinstance(schema, dict)]
            return self

        def invoke(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                view = next(m.content for m in messages if m.content.startswith("Execution evidence v1:"))
                item, = json.loads(view.split("\n", 1)[1])["current_attempts"]
                self.inspect = native_action(INSPECT_ACTION, {"evidence_ref": item["evidence_ref"],
                    "path": ["result", "data", "matches"], "start": 0, "end": 10})
                return self.inspect
            assert INSPECT_ACTION not in self.names
            detail = json.loads(messages[-1].content.split("\n", 1)[1])
            assert detail["remaining_rounds"] == 0 and "value" not in detail
            assert detail["source_pagination"]["has_more"]
            return self.inspect if repeat else native_action(tool.name, {"query": "match", "offset": 100})

    provider = LangChainBrainProvider(brain_llm=Model(), executable_tools=[tool])
    outcome = BrainService(provider=provider, agent_system_prompt="Execute").run(ctx)
    decision = CortexController(24).decide(controller_input(ctx, outcome).model_copy(update={
        "tool_execution_history": (captured,),
    }))
    assert len(calls) == 2 and decision.completion_evidence is None
    if repeat:
        assert decision.terminal and decision.reason == "captured_page_already_displayed"
        assert decision.pending_tool_request is None
    else:
        assert decision.pending_tool_request.arguments["offset"] == 100
        assert not decision.terminal
