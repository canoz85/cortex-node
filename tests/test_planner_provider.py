"""Structured Planner provider exchanges and isolated diagnostics."""

import json
import pytest
from core.planner_contract import PlannerProposal
from core.planner_provider import LangChainPlannerProvider
from langchain_core.messages import AIMessage
from types import SimpleNamespace


PROPOSAL = {
    "result": "PLAN_PROPOSED",
    "objective": "Inspect",
    "steps": [{
        "step_id": "inspect",
        "title": "Inspect",
        "description": "Inspect workspace",
        "deliverable_kind": "semantic", "primary_tool": "list_files",
        "dependencies": [],
    }],
}


class Structured:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.value


class LLM:
    def __init__(self, value):
        self.structured = Structured(value)

    def with_structured_output(self, _schema, **_kwargs):
        return self.structured


def _records(monkeypatch, tmp_path, name):
    path = tmp_path / name
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    return path


def test_planner_retry_remains_visible_during_provider_call(monkeypatch, tmp_path):
    from core.logging.live_status import LiveStatus
    from core.planner import PlannerMessage

    _records(monkeypatch, tmp_path, "retry.jsonl")
    status = LiveStatus(enabled=False)
    llm = LLM(None)

    def invoke(messages):
        assert (status.stage, status.detail) == ("planner", "retry 2/2")
        return {"raw": AIMessage(content=""), "parsed": PlannerProposal.model_validate(PROPOSAL),
                "parsing_error": None}

    llm.structured.invoke = invoke
    status.start("planner", "retry 2/2")
    try:
        provider = LangChainPlannerProvider(planner_llm=llm, show_raw_llm=False)
        provider.generate((PlannerMessage("system", "Plan", "exec", ("list_files",), attempt=2),))
    finally:
        status.stop()


def test_planner_provider_writes_one_plan_exchange(monkeypatch, tmp_path, capsys):
    raw = AIMessage(content=json.dumps(PROPOSAL), response_metadata={"model": "planner"})
    llm = LLM({
        "raw": raw,
        "parsed": PlannerProposal.model_validate(PROPOSAL),
        "parsing_error": None,
    })
    path = _records(monkeypatch, tmp_path, "planner-plan.jsonl")
    provider = LangChainPlannerProvider(planner_llm=llm, show_raw_llm=False)
    from core.planner import PlannerMessage

    result = provider.generate((
        PlannerMessage("system", "Plan safely", "exec-1", ("list_files",)),
        PlannerMessage("human", "inspect", "exec-1"),
    ))

    assert result.objective == "Inspect"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["execution_id"] == "exec-1"
    assert (record["worker"], record["operation"]) == ("planner", "plan")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("failure,expected", [
    ("parser", "INVALID_OUTPUT"),
    ("missing_parsed", "INVALID_OUTPUT"),
    ("provider", "PROVIDER_FAILURE"),
])
def test_infrastructure_failures_are_normalized_at_provider_boundary(failure, expected):
    from core.planner import PlannerService
    from core.protocol.enums import PlannerOutcome
    from tests.test_planner_service import planner_input

    class Model:
        def with_structured_output(self, schema, *, method, include_raw):
            assert issubclass(schema, PlannerProposal)
            assert method == "json_schema" and include_raw

            def invoke(messages):
                assert [m.type for m in messages] == ["system", "system", "human"]
                if failure == "provider":
                    raise RuntimeError("provider unavailable")
                return {"raw": AIMessage(content='{"result":"NO_PLAN_REQUIRED","message":"Valid raw JSON"}'),
                        "parsed": None,
                        "parsing_error": ValueError("schema failed") if failure == "parser" else None}

            return SimpleNamespace(invoke=invoke)

    service = PlannerService(
        provider=LangChainPlannerProvider(planner_llm=Model()),
    )
    result = service.run(planner_input())
    assert result.outcome == PlannerOutcome.FAILED
    assert result.failure_category.value == expected
    assert result.proposed_plan is None
