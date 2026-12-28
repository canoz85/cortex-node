"""Literal location hints stay inside the authorized captured-evidence cycle."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

import core.brain.normalization as normalization
import core.brain.search as search_module
from core.brain import BrainService
from core.brain.inspection import INSPECT_ACTION, MAX_INSPECTION_ROUNDS
from core.brain.provider import LangChainBrainProvider
from core.brain.search import (
    EvidenceSearch, SearchLimit, SEARCH_ACTION, MAX_SEARCH_ROUNDS,
    MAX_QUERY_CHARS, MAX_SEARCH_MATCHES, MAX_PREVIEW_CHARS,
)
from core.protocol.enums import BrainOutcomeKind as Kind
from test_brain_inspection import bound_view, context
from test_brain_outcomes import native_action



@pytest.fixture(autouse=True)
def pressure_evidence_budget(monkeypatch):
    # Exercise the inspection protocol with evidence that exceeds the allowance.
    monkeypatch.setattr("core.brain.prompt.PAYLOAD_CHARS", 1800)

def setup_search(data=None):
    ctx = context(data).model_copy(update={"last_tool_result": None})
    inspection, view = bound_view(ctx)
    display, = view["current_attempts"]
    return ctx, inspection, EvidenceSearch(inspection), display


def args(display, query="HIDDEN", **changes):
    return {"evidence_ref": display["evidence_ref"], "path": display["inspectable"][0]["path"],
            "query": query, "max_matches": MAX_SEARCH_MATCHES} | changes


def test_literal_case_insensitive_offsets_order_and_bounded_previews():
    # Unicode before a match must not shift offsets through case expansion.
    text = "\u0130\u00df" * 1000 + "[TeRm.+]" + "x" * 500 + "[term.+]" + "x" * 500 + "[TERM.+]"
    ctx, inspection, search, display = setup_search({"body": text})
    before = ctx.model_dump_json()
    result = search.search(args(display, "term.+", max_matches=2))
    assert result["ok"] and result["match_count"] == 3 and result["omitted_match_count"] == 1
    assert [(m["start"], m["end"]) for m in result["matches"]] == [(2001, 2007), (2509, 2515)]
    for match in result["matches"]:
        assert match["preview"] == text[match["preview_start"]:match["preview_end"]]
        assert len(match["preview"]) <= MAX_PREVIEW_CHARS
        assert text[match["start"]:match["end"]].lower() == "term.+"
    assert inspection.rounds == inspection.characters == inspection.items == 0
    assert ctx.model_dump_json() == before
    assert result == EvidenceSearch(inspection).search(args(display, "term.+", max_matches=2))


def test_search_then_inspect_uses_same_immutable_canonical_snapshot():
    text = "prefix " * 3000 + "TARGET: exact required finding" + " tail" * 4000
    ctx, inspection, search, display = setup_search({"body": text})
    result = search.search(args(display, "target"))
    match, = result["matches"]
    detail = inspection.inspect({"evidence_ref": result["evidence_ref"], "path": result["path"],
                                 "start": match["start"], "end": match["start"] + 30})
    assert detail["ok"] and detail["value"] == text[21000:21030]
    assert detail["value"].startswith("TARGET: exact required finding")
    assert inspection.rounds == 1 and search.rounds == 1
    # Altering caller-owned data after snapshot creation cannot change either action.
    ctx.tool_execution_history[0].result.data["body"] = "replacement"
    assert search.search(args(display, "finding"))["matches"][0]["start"] == text.index("finding")
    assert inspection.inspect({"evidence_ref": result["evidence_ref"], "path": result["path"],
                                "start": 21000, "end": 21006})["value"] == "TARGET"


@pytest.mark.parametrize("query", ["", "   ", "x" * (MAX_QUERY_CHARS + 1), None, 42])
def test_empty_oversized_and_non_string_queries_fail_closed(query):
    _, _, search, display = setup_search()
    assert search.search(args(display, query))["error"] == "invalid_search_query"


@pytest.mark.parametrize("limit", [0, -1, MAX_SEARCH_MATCHES + 1, True, "2", None])
def test_match_limit_validated(limit):
    _, _, search, display = setup_search()
    assert search.search(args(display, max_matches=limit))["error"] == "invalid_search_max_matches"


@pytest.mark.parametrize("arguments", [None, [], {}, {"query": "term"}])
def test_malformed_search_arguments_fail_closed(arguments):
    _, _, search, _ = setup_search()
    assert search.search(arguments)["error"] == "invalid_search_arguments"


def test_omitted_limit_is_bounded_and_preserves_identity_and_repeat_guard():
    ctx, inspection, search, display = setup_search({"body": "word " * 2000})
    before = ctx.model_dump_json()
    arguments = args(display, "word")
    del arguments["max_matches"]
    result = search.search(arguments)
    assert result == EvidenceSearch(inspection).search(dict(arguments, max_matches=3))
    assert len(result["matches"]) == 3 and result["omitted_match_count"] == 1997
    assert result["evidence_ref"] == display["evidence_ref"]
    assert search.search(args(display, "word"))["error"] == "repeated_evidence_search"
    assert "max_matches" not in arguments and ctx.model_dump_json() == before


def test_missing_fields_and_unexpected_arguments_are_actionable_and_budgeted():
    _, _, search, display = setup_search()
    missing = search.search({"evidence_ref": display["evidence_ref"]})
    assert missing["missing"] == ["path", "query"]
    assert all(name in missing["message"] for name in missing["missing"])
    extra = search.search(args(display, unexpected=True))
    assert extra["error"] == "invalid_search_arguments" and "only" in extra["message"]
    assert search.rounds == 2
    assert search.characters == sum(len(json.dumps(item)) for item in (missing, extra))


def test_search_distinguishes_display_path_from_object_and_canonical_string():
    _, _, search, display = setup_search({"results": [{"content": "example " * 2000}]})
    base = {"evidence_ref": display["evidence_ref"], "query": "example"}
    canonical = ["result", "data", "results", 0]
    invalid = search.search(dict(base, path=["results", 0]))
    container = search.search(dict(base, path=canonical))
    assert invalid["error"] == "invalid_evidence_path"
    assert container["error"] == "non_searchable_evidence_value"
    assert invalid["message"] != container["message"]
    for error in (invalid, container):
        assert error["valid_searchable_paths"] == [canonical + ["content"]]
    assert search.search(dict(base, path=canonical + ["content"]))["ok"]


def test_unknown_and_expired_refs_fail_closed_without_extending_lifetime():
    ctx, _, search, display = setup_search()
    assert search.search(args(display))["ok"]
    second_inspection, second_view = bound_view(ctx)
    second = EvidenceSearch(second_inspection)
    result = second.search(args(display))
    assert result["error"] == "unknown_or_stale_evidence_ref"
    assert result["valid_evidence_refs"] == [second_view["current_attempts"][0]["evidence_ref"]]
    assert display["evidence_ref"] not in result["valid_evidence_refs"]
    result = second.search(args(display, evidence_ref="unrelated"))
    assert result["error"] == "unknown_or_stale_evidence_ref"


@pytest.mark.parametrize("path", [["evidence", "body", "preview"], ["result", "data"],
                                  ["result", "data", "rows"], ["result", "data", "absent"], None])
def test_invalid_and_non_text_paths_explain_valid_string_paths(path):
    _, _, search, display = setup_search({"body": "text " * 2000, "rows": list(range(80))})
    result = search.search(args(display, path=path))
    assert not result["ok"]
    assert result["error"] in {"invalid_evidence_path", "non_searchable_evidence_value"}
    assert result["valid_searchable_paths"] == [["result", "data", "body"]]


def test_no_match_is_explicit():
    _, _, search, display = setup_search()
    result = search.search(args(display, "absent term"))
    assert result["ok"] and result["matches"] == []
    assert result["match_count"] == result["omitted_match_count"] == 0


def test_repeated_search_does_not_bypass_round_limit_by_changing_max_matches():
    _, inspection, search, display = setup_search()
    assert search.search(args(display))["ok"]
    for _ in range(MAX_SEARCH_ROUNDS - 1):
        assert search.search(args(display, "hidden", max_matches=1))["error"] == "repeated_evidence_search"
    with pytest.raises(SearchLimit, match="evidence_search_round_limit"):
        search.search(args(display, "different"))
    assert inspection.rounds == 0


def test_cumulative_response_budget_counts_success_and_error_responses(monkeypatch):
    _, _, search, display = setup_search()
    first = search.search(args(display))
    size = len(json.dumps(first, ensure_ascii=True))
    assert search.characters == size
    monkeypatch.setattr(search_module, "MAX_SEARCH_RESULT_CHARS", size + 1)
    with pytest.raises(SearchLimit, match="evidence_search_output_budget"):
        search.search(args(display, "another"))
    assert search.characters == size
    _, _, search, display = setup_search()
    monkeypatch.setattr(search_module, "MAX_SEARCH_RESULT_CHARS", 1)
    with pytest.raises(SearchLimit, match="evidence_search_output_budget"):
        search.search(args(display, ""))


def test_search_does_not_use_or_expand_inspection_allowance():
    _, inspection, search, display = setup_search()
    inspection.rounds = MAX_INSPECTION_ROUNDS
    assert search.search(args(display))["ok"]
    assert inspection.rounds == MAX_INSPECTION_ROUNDS


def test_provider_search_inspect_complete_without_any_external_execution(monkeypatch):
    ctx = context({"body": "visible prefix " * 2000 + "TARGET: exact required finding." + " tail" * 2000})
    before = ctx.model_dump_json()
    create = Mock(wraps=normalization._tool_request)
    monkeypatch.setattr(normalization, "_tool_request", create)
    external = SimpleNamespace(name="inspect", invoke=Mock())
    calls = []

    class Model:
        def bind_tools(self, tools):
            self.schemas = tools
            return self

        def invoke(self, messages):
            calls.append(messages)
            view = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
            display, = json.loads(view.content.split("\n", 1)[1])["current_attempts"]
            if len(calls) == 1:
                assert display["evidence"]["body"]["display_compacted"]
                assert "TARGET" not in display["evidence"]["body"]["preview"]
                return native_action(SEARCH_ACTION, args(display, "target"))
            detail = json.loads(messages[-1].content.split("\n", 1)[1])
            if len(calls) == 2:
                assert detail["ok"] and detail["match_count"] == 1
                match, = detail["matches"]
                assert match["start"] == 30000
                return native_action(INSPECT_ACTION, {"evidence_ref": detail["evidence_ref"],
                    "path": detail["path"], "start": match["start"], "end": match["start"] + 31})
            assert detail["ok"] and detail["value"] == "TARGET: exact required finding."
            return native_action("brain_step_completed", {"message": detail["value"]})

    result = BrainService(provider=LangChainBrainProvider(brain_llm=Model(), executable_tools=[external]),
                          agent_system_prompt="Execute").run(ctx)
    assert result.kind == Kind.STEP_COMPLETED and len(calls) == 3
    assert result.tool_request is result.tool_requests is None
    assert result.completion_evidence.tool_request_ids == ()
    assert ctx.model_dump_json() == before  # No execution record or Controller state was written.
    create.assert_not_called()
    external.invoke.assert_not_called()


def test_provider_stops_at_search_limit_without_external_dispatch():
    calls = []

    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            calls.append(messages)
            return native_action(SEARCH_ACTION, {"evidence_ref": "stale", "path": [],
                                                 "query": "term", "max_matches": 1})

    result = BrainService(provider=LangChainBrainProvider(brain_llm=Model(), executable_tools=[]),
                          agent_system_prompt="Execute").run(context())
    assert result.kind == Kind.INVALID_OUTPUT and result.error_code == "evidence_search_round_limit"
    assert len(calls) == MAX_SEARCH_ROUNDS + 1
    assert result.tool_request is None


@pytest.mark.parametrize("other", [INSPECT_ACTION, "read_file"])
def test_search_cannot_be_mixed_with_other_actions(monkeypatch, other):
    from test_brain_outcomes import SequenceModel
    create = Mock(wraps=normalization._tool_request)
    monkeypatch.setattr(normalization, "_tool_request", create)
    raw = AIMessage(content="", tool_calls=[{"name": SEARCH_ACTION, "args": {}, "id": "search"},
                                          {"name": other, "args": {}, "id": "other"}])
    result = BrainService(provider=LangChainBrainProvider(brain_llm=SequenceModel(raw), executable_tools=[]),
                          agent_system_prompt="Execute").run(context())
    assert result.error_code == "invalid_evidence_search" and result.tool_request is None
    create.assert_not_called()


def test_provider_stops_on_cumulative_search_output_limit(monkeypatch):
    from test_brain_outcomes import SequenceModel
    monkeypatch.setattr(search_module, "MAX_SEARCH_RESULT_CHARS", 1)
    model = SequenceModel(native_action(SEARCH_ACTION, {
        "evidence_ref": "stale", "path": [], "query": "term", "max_matches": 1}))
    result = BrainService(provider=LangChainBrainProvider(brain_llm=model, executable_tools=[]),
                          agent_system_prompt="Execute").run(context())
    assert result.error_code == "evidence_search_output_budget" and len(model.calls) == 1
    assert result.tool_request is None


def test_search_does_not_reset_duplicate_feedback_allowance():
    from test_brain_argument_correction import setup_probe
    from test_brain_duplicate_feedback import captured_context, DUPLICATE
    provider, model, external = setup_probe()
    ctx = captured_context()
    captured, = ctx.tool_execution_history
    captured = captured.model_copy(update={"result": captured.result.model_copy(update={
        "data": {"body": "prefix " * 3000 + "required finding"}})})
    ctx = ctx.model_copy(update={"tool_execution_history": (captured,)})
    before = ctx.model_dump_json()
    calls = []

    def invoke(messages):
        calls.append(messages)
        if len(calls) == 2:
            assert "duplicate_successful_call" in messages[-1].content
            view = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
            display, = json.loads(view.content.split("\n", 1)[1])["current_attempts"]
            return native_action(SEARCH_ACTION, args(display, "finding"))
        if len(calls) == 3:
            assert json.loads(messages[-1].content.split("\n", 1)[1])["match_count"] == 1
        return DUPLICATE

    model.invoke = invoke
    result = BrainService(provider=provider, agent_system_prompt="Execute").run(ctx)
    assert result.error_code == "duplicate_successful_call" and len(calls) == 3
    assert result.tool_request is None and ctx.model_dump_json() == before
    external.invoke.assert_not_called()


def test_search_schema_and_results_cross_native_provider_boundary():
    from copy import deepcopy
    from ollama._types import ChatRequest
    from test_brain_ollama_boundary import boundary
    from core.brain.search import SEARCH_SCHEMA
    provider, _ = boundary([])
    requests = []

    def chat(**kwargs):
        request = ChatRequest(**deepcopy(kwargs)).model_dump(exclude_none=True)
        requests.append(request)
        if len(requests) == 1:
            view = next(m["content"] for m in request["messages"]
                        if m["content"].startswith("Execution evidence v1:"))
            display, = json.loads(view.split("\n", 1)[1])["current_attempts"]
            action, arguments = SEARCH_ACTION, args(display, "hidden")
            del arguments["max_matches"]
        else:
            detail = json.loads(request["messages"][-1]["content"].split("\n", 1)[1])
            assert detail["ok"] and detail["matches"][0]["start"] == 7000
            action, arguments = "brain_replan_requested", {"reason": "Need another justified source.", "constraints": []}
        return iter([{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": action, "arguments": arguments}}]}, "done": True}])

    provider.brain_llm._client.chat = chat
    result = BrainService(provider=provider, agent_system_prompt="Execute").run(context())
    assert result.kind == Kind.REPLAN_REQUESTED and len(requests) == 2
    assert requests[0]["tools"] == requests[1]["tools"]
    schema = next(t["function"] for t in requests[0]["tools"] if t["function"]["name"] == SEARCH_ACTION)
    assert set(schema["parameters"]["properties"]) == {"evidence_ref", "path", "query", "max_matches"}
    assert schema["parameters"]["required"] == SEARCH_SCHEMA["function"]["parameters"]["required"]
    assert "max_matches" not in schema["parameters"]["required"]
    assert SEARCH_SCHEMA["function"]["parameters"]["properties"]["max_matches"]["default"] == 3
    assert "Defaults to 3" in schema["parameters"]["properties"]["max_matches"]["description"]
    assert result.tool_request is None
