"""Brain evidence allocation through the model-visible projection."""
import json

import pytest

from core.brain.evidence import PAYLOAD_CHARS
from core.brain.inspection import EvidenceInspection
from core.brain.prompt import _build_execution_messages
from core.brain.provider import _to_provider_messages
from core.protocol.models import ContentIntegrity, PaginationMetadata, ToolExecutionRecord, ToolResult
from core.protocol.completion_identity import completion_provenance_records, evidence_identity
from test_brain_outcomes import brain_input, evidence_prompt


def record(data, *, step="s1", truncated=False, arguments=None, success=True):
    return ToolExecutionRecord(
        step_id=step, tool_name="inspect", arguments=arguments or {},
        execution_id="brain-outcome-test", plan_id="p1", plan_revision=1,
        result=ToolResult(request_id=step, success=success, data=data,
                          message="observed", error_code=None if success else "failed",
                          integrity=ContentIntegrity(is_truncated=truncated)),
    )


def serialized(view):
    return json.dumps(view, ensure_ascii=True, separators=(",", ":"))


@pytest.mark.parametrize("tool_name", ["rag_search", "arbitrary_plugin"])
def test_four_ordinary_contents_are_complete_for_any_tool(tool_name):
    chunks = ["a" * 1172, "b" * 1118, "c" * 1191, "d" * 1034]
    captured = record({"items": [{"content": text} for text in chunks]}).model_copy(update={"tool_name": tool_name})
    ctx = brain_input().model_copy(update={"tool_execution_history": (captured,), "last_tool_result": captured.result})
    before = ctx.model_dump_json()
    bound = completion_provenance_records(ctx.identity, ctx.active_plan, ctx.active_step, ctx.tool_execution_history)
    provenance = evidence_identity(bound)
    item, = evidence_prompt(ctx)["current_attempts"]
    assert [c["content"] for c in item["evidence"]["items"]] == chunks
    assert "inspectable" not in item
    assert ctx.model_dump_json() == before
    assert evidence_identity(completion_provenance_records(
        ctx.identity, ctx.active_plan, ctx.active_step, ctx.tool_execution_history)) == provenance


def test_accumulated_active_records_survive_successive_invocations():
    first = record({"text": "one" * 1000}, truncated=True)
    first = first.model_copy(update={"result": first.result.model_copy(update={
        "pagination": PaginationMetadata(has_more=True, offset=0, returned_items=3000)})})
    second = record({"text": "two" * 1000}).model_copy(update={"result": first.result.model_copy(update={
        "request_id": "second", "data": {"text": "two" * 1000}})})
    ctx = brain_input().model_copy(update={"tool_execution_history": (first,), "last_tool_result": first.result})
    assert evidence_prompt(ctx)["current_attempts"][0]["evidence"] == first.result.data
    ctx = ctx.model_copy(update={"tool_execution_history": (first, second), "last_tool_result": second.result})
    for delivery in (second.result, None, first.result):
        view = evidence_prompt(ctx.model_copy(update={"last_tool_result": delivery}))
        assert [x["evidence"] for x in view["current_attempts"]] == [first.result.data, second.result.data]
        assert view["current_attempts"][0]["integrity"]["is_truncated"]
        assert view["current_attempts"][0]["pagination"]["has_more"]


def test_large_record_compacts_and_inspection_resolves_canonical_path():
    text = "prefix" + "x" * PAYLOAD_CHARS + "FINDING" + "tail"
    captured = record({"body": text})
    ctx = brain_input().model_copy(update={"tool_execution_history": (captured,)})
    before = ctx.model_dump_json()
    messages = _to_provider_messages(tuple(_build_execution_messages(system_prompt="Execute", brain_input=ctx)))
    session = EvidenceInspection(ctx)
    session.bind_messages(messages)
    message = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
    encoded = message.content.split("\n", 1)[1]
    item, = json.loads(encoded)["current_attempts"]
    assert len(encoded) <= PAYLOAD_CHARS
    assert item["evidence"]["body"]["display_compacted"]
    path = item["inspectable"][0]["path"]
    assert path == ["result", "data", "body"]
    detail = session.inspect({"evidence_ref": item["evidence_ref"], "path": path,
                              "start": len("prefix") + PAYLOAD_CHARS,
                              "end": len("prefix") + PAYLOAD_CHARS + len("FINDING")})
    assert detail["value"] == "FINDING"
    assert session.resolve(detail["evidence_ref"], [])[0] == captured.model_dump(mode="json")
    assert ctx.model_dump_json() == before


def test_history_cannot_crowd_out_active_and_complete_payload_is_bounded():
    active = record({"content": "active" * 700})
    history = tuple(record({"body": "\\\"\u2603" * 30000}, step=f"old{i}") for i in range(36)) + (active,)
    ctx = brain_input().model_copy(update={"tool_execution_history": history})
    view = evidence_prompt(ctx)
    assert view["current_attempts"][0]["evidence"] == active.result.data
    assert len(serialized(view)) <= PAYLOAD_CHARS
    assert not view["prior_facts"] and not view.get("omitted_record_count")
    assert len(EvidenceInspection(ctx)._records) == 1
    messages = _to_provider_messages(tuple(_build_execution_messages(system_prompt="Execute", brain_input=ctx)))
    EvidenceInspection(ctx).bind_messages(messages)
    encoded = next(m.content.split("\n", 1)[1] for m in messages if m.content.startswith("Execution evidence v1:"))
    assert len(encoded) <= PAYLOAD_CHARS


def test_oversized_metadata_and_many_records_remain_bounded():
    records = tuple(record("value", arguments={"query": "\\\"\u2603" * 30000}) for _ in range(32))
    ctx = brain_input().model_copy(update={"tool_execution_history": records})
    view = evidence_prompt(ctx)
    assert len(serialized(view)) <= PAYLOAD_CHARS
    assert len(view["current_attempts"]) + view.get("omitted_record_count", 0) == 32
    assert all(item.get("inspectable") for item in view["current_attempts"])


def test_omitted_records_do_not_expose_inspection_references():
    huge_metadata = record("first").model_copy(update={"tool_name": "x" * PAYLOAD_CHARS})
    visible = record("second")
    ctx = brain_input().model_copy(update={"tool_execution_history": (huge_metadata, visible)})
    messages = _to_provider_messages(tuple(_build_execution_messages(system_prompt="Execute", brain_input=ctx)))
    session = EvidenceInspection(ctx)
    session.bind_messages(messages)
    encoded = next(m.content.split("\n", 1)[1] for m in messages if m.content.startswith("Execution evidence v1:"))
    view = json.loads(encoded)
    assert len(encoded) <= PAYLOAD_CHARS and view["omitted_record_count"] == 1
    assert len(view["current_attempts"]) == 1
    ref = view["current_attempts"][0]["evidence_ref"]
    error = session.inspect({"evidence_ref": "unknown", "path": [], "start": None, "end": None})
    assert error["valid_evidence_refs"] == [ref]


def test_empty_failed_and_source_truncated_evidence_remain_distinct():
    values = (None, [], {}, "", ["row"] * 500, "partial")
    records = tuple(record(value, truncated=value == "partial") for value in values)
    failure = record({"reason": "failed detail"}, success=False)
    ctx = brain_input().model_copy(update={"tool_execution_history": (*records, failure)})
    attempts = evidence_prompt(ctx)["current_attempts"]
    assert "evidence" not in attempts[0]
    assert [item["evidence"] for item in attempts[1:6]] == list(values[1:])
    assert attempts[5]["integrity"]["is_truncated"]
    assert attempts[6]["error"] == {"code": "failed", "message": "observed",
                                   "details": {"reason": "failed detail"}}


def test_only_completed_dependencies_in_scope_reach_display_and_inspection():
    ctx = brain_input()
    active = ctx.active_step.model_copy(update={"depends_on_step_ids": ("dep",)})
    dep = ctx.active_step.model_copy(update={"step_id": "dep", "status": "completed"})
    other = dep.model_copy(update={"step_id": "other"})
    plan = ctx.active_plan.model_copy(update={"steps": (other, dep, active)})
    prior = record({"text": "needed"}, step="dep")
    hidden = [prior.model_copy(update=scope) for scope in (
        {"execution_id": "foreign"}, {"plan_id": "foreign"}, {"plan_revision": 2},
        {"execution_id": None}, {"step_id": "other"},
    )]
    ctx = ctx.model_copy(update={"active_plan": plan, "active_step": active,
                                 "tool_execution_history": (*hidden, prior)})
    visible, = evidence_prompt(ctx)["prior_facts"]
    assert visible["evidence"] == prior.result.data
    assert list(EvidenceInspection(ctx)._records.values()) == [prior.model_dump(mode="json")]
