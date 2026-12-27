"""Offline reconstruction of the 8a7bb2358015 correction and pause paths."""

import json
import sys
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

import main
from core.application_session import ApplicationSession
from core.debug import log_llm_exchange, raw_history_diagnostics
from core.graph_runner import run_prompt
from core.graph_messages import ACCEPTED_FINALIZER_PROVENANCE, CONVERSATION_PROVENANCE_KEY
from core.protocol.historical_inputs import HISTORY_HEADER
from test_planner_runtime_flow import StructuredModel, production_app


CSV = "id,temperature\r\nA01,20\r\nA02,30\r\nA03,40\r\n"
QUESTION = "Correct A03 temperature to 55, recompute the mean and compare previous results."


def answer(text):
    return AIMessage(content=text, additional_kwargs={
        CONVERSATION_PROVENANCE_KEY: ACCEPTED_FINALIZER_PROVENANCE,
    })


@tool
def compute_python(code: str) -> str:
    """Return a synthetic derived result without executing any code."""
    from core.models import ToolOutputEnvelope
    return ToolOutputEnvelope(success=True, message="OK", data={"stdout": "private-reply"}).to_tool_output()


class Replay(StructuredModel):
    def __init__(self, correction):
        super().__init__([])
        self.correction = correction
        self.snapshots = []
        self.brain_calls = []

    def with_structured_output(self, schema, **kwargs):
        def invoke(messages):
            context = next(m.content for m in messages if m.content.startswith("PLANNING CONTEXT"))
            rows = json.loads(context.split("\n", 1)[1])["context"]["recent_history"]
            self.snapshots.append(rows)
            step = {"step_id": "private-label", "title": "private-title", "description": "Use A03",
                    "deliverable_kind": "semantic", "input_refs": [rows[0]["ref"], "private-invalid-ref"]}
            proposal = {"result": "PLAN_PROPOSED", "route": "info", "steps": [step]}
            if self.correction == "question":
                proposal = {"result": "NEEDS_INPUT", "route": "info", "message": "Which observations?"}
            elif len(self.snapshots) == 2:
                if self.correction == "omit":
                    del step["input_refs"]
                else:
                    step["input_refs"] = [rows[i]["ref"] for i in (0, 1, 3)]
                    if self.correction == "rename":
                        step["step_id"] = "renamed"
            return {"raw": AIMessage(content=json.dumps(proposal)), "parsed": schema.model_validate(proposal)}
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        if not any(m.content.startswith("Active step:") for m in messages):
            return AIMessage(content="Done")
        self.brain_calls.append(messages)
        if len(self.brain_calls) == 1:
            return AIMessage(content="", tool_calls=[{
                "id": "compute", "name": "compute_python", "args": {"code": "private-code"},
            }])
        view = next(m.content for m in messages if m.content.startswith("Execution evidence v1:"))
        row = json.loads(view.split("\n", 1)[1])["current_attempts"][-1]
        return AIMessage(content="", tool_calls=[{
            "id": "done", "name": "brain_step_completed", "args": {"message": "private-reply", "results": [{
                "deliverable": "private-title", "answer": "private-reply", "source": row["request_id"]}]},
        }])


def replay(monkeypatch, tmp_path, correction, *, full=False):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    session = ApplicationSession(recent_conversation=(
        HumanMessage(content="Calculate means.\n" + CSV), answer("The mean was 30."),
        HumanMessage(content="Filter the same dataset for values above 25."), answer("A02 and A03."),
    ))
    model = Replay(correction)
    app = production_app(model, [compute_python])
    pending = []
    with raw_history_diagnostics(full):
        run_prompt(app, QUESTION, history=list(session.recent_conversation), session_id=session.session_id,
                   run_id="offline-8a7bb2358015", clarification_sink=pending)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return model, records, pending


@pytest.mark.parametrize("correction", ["omit", "rename"])
def test_retry_preserves_catalog_and_shows_controller_question_once(monkeypatch, tmp_path, capsys, correction):
    model, records, pending = replay(monkeypatch, tmp_path, correction)
    assert not model.brain_calls
    assert model.snapshots[0] == model.snapshots[1]
    first, rejected, retry, paused = records
    assert [first["invocation"]["attempt"], retry["invocation"]["attempt"]] == [1, 2]
    sources = first["history"]["available"]
    assert sources == retry["history"]["available"] == paused["history"]["live"]
    assert [s["role"] for s in sources] == ["user", "assistant", "user", "assistant"]
    assert sources[0]["bytes"] == len(model.snapshots[0][0]["content"].encode())
    assert first["history"]["steps"][0]["unknown"] == 1
    assert first["history"]["steps"][0]["malformed"] == 1
    assert first["history"]["steps"][0]["selected"] == [sources[0]["ref"]]
    assert rejected["history"]["decision"] == "dispatch_planner"
    assert rejected["history"]["failure_category"] == "INVALID_OUTPUT"
    assert rejected["history"]["error"] == paused["history"]["error"] == "historical_input_missing"
    assert paused["history"]["decision"] == "pause" and paused["history"]["clarification"]
    assert paused["history"]["missing_required_steps"] == 1
    assert paused["history"]["selected_steps"] == int(correction == "rename")
    assert retry["history"]["steps"][0]["declared"] == (correction == "rename")
    assert retry["history"]["steps"][0]["unknown"] == 0
    serialized = json.dumps(records)
    for private in ("private-", "A03", "renamed", "The mean", "msg_", "sha256", "session_id"):
        assert private not in serialized
    output = capsys.readouterr().out
    assert len(pending) == 1 and pending[0].prompt.endswith("?")
    assert output.count(pending[0].prompt) == 1
    assert "Planning failed" not in output and "historical_input_missing" not in output


def test_normal_planner_clarification_is_not_duplicated(monkeypatch, tmp_path, capsys):
    _, _, pending = replay(monkeypatch, tmp_path, "question")
    assert pending[0].prompt == "Which observations?"
    assert capsys.readouterr().out.count("Which observations?") == 1


@pytest.mark.parametrize("full", [False, True])
def test_valid_correction_projects_only_selected_sources_in_both_modes(monkeypatch, tmp_path, full):
    model, records, pending = replay(monkeypatch, tmp_path, "correct", full=full)
    assert not pending and len(model.brain_calls) == 2
    first, rejected, retry, accepted, brain = records[:5]
    assert accepted["history"]["decision"] == "dispatch_brain" and accepted["history"]["error"] is None
    assert accepted["history"]["missing_required_steps"] == 0
    assert accepted["history"]["plan_accepted"] is True
    assert brain["history"]["selected"] == [first["history"]["available"][i] for i in (0, 1, 3)]
    assert [s["ref"] for s in brain["history"]["selected"]] == retry["history"]["steps"][0]["selected"]
    assert any(m.content.startswith(HISTORY_HEADER) for m in model.brain_calls[0])
    for record in (first, retry, brain):
        assert ("A03,40" in json.dumps(record["messages"])) == full
        assert ("private-" in json.dumps(record["response"])) == full
        assert (record["messages"][0]["content"] != "[historical context withheld]") == full
    assert "Filter the same dataset" not in json.dumps(brain)


def test_full_mode_is_file_only_scoped_and_still_scrubs_secrets(tmp_path, monkeypatch, capsys):
    path = tmp_path / "private.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))

    def exchange(worker):
        log_llm_exchange(worker=worker, operation="step", enabled=True,
                         messages=[HumanMessage(content=HISTORY_HEADER + "sensitive-data")],
                         response=AIMessage(content="echo Bearer secret-value"))

    with raw_history_diagnostics(True):
        exchange("brain")
        exchange("finalizer")
    exchange("planner")
    contents = path.read_text(encoding="utf-8")
    assert contents.count("sensitive-data") == 1 and "secret-value" not in contents
    assert "sensitive-data" not in capsys.readouterr().out


def test_unissued_opaque_id_and_duplicates_are_counted_without_echoing_unknown_text(tmp_path, monkeypatch):
    path = tmp_path / "unknown.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    known, stale = "ctx_" + "0" * 24, "ctx_" + "f" * 24
    log_llm_exchange(
        worker="planner", operation="plan", messages=[], response=AIMessage(content=stale),
        history_sources=(SimpleNamespace(ref=known, role="user", byte_length=30),),
        proposal={"steps": [{"input_refs": [known, known, stale, "sensitive-data"]}]},
    )
    line = path.read_text(encoding="utf-8")
    assert stale not in line and "sensitive-data" not in line
    assert json.loads(line)["history"]["steps"] == [{
        "index": 0, "declared": True, "selected": [known], "count": 4,
        "unknown": 2, "malformed": 1, "duplicates": 1,
    }]


def test_unwritable_raw_log_cannot_change_the_controller_pause(monkeypatch, tmp_path):
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(tmp_path))
    model = Replay("omit")
    app = production_app(model, [compute_python])
    pending = []
    run_prompt(app, QUESTION, history=[HumanMessage(content=CSV)], clarification_sink=pending)
    assert len(model.snapshots) == 2 and len(pending) == 1
    assert not model.brain_calls


def test_cli_requires_explicit_history_opt_in_and_warns(monkeypatch, capsys):
    monkeypatch.delenv("CORTEX_RAW_LLM_HISTORY", raising=False)
    monkeypatch.setattr(sys, "argv", ["main.py", "--raw-llm"])
    assert main._build_settings(main.parse_args())["raw_llm_history"] is False
    monkeypatch.setenv("CORTEX_RAW_LLM_HISTORY", "1")
    assert main._build_settings(main.parse_args())["raw_llm_history"] is True
    monkeypatch.setattr(sys, "argv", ["main.py", "--no-raw-llm-history"])
    assert main._build_settings(main.parse_args())["raw_llm_history"] is False
    monkeypatch.setattr(sys, "argv", ["main.py", "--raw-llm-history"])
    monkeypatch.setattr(main, "configure_logging", lambda **kwargs: None)
    monkeypatch.setattr(main, "build_app", lambda **kwargs: sys.exit(0))
    with pytest.raises(SystemExit):
        main.main()
    assert "Privacy warning" in capsys.readouterr().err


@pytest.mark.parametrize("full", [False, True])
def test_finalizer_withholds_derived_history_even_with_raw_file_opt_in(tmp_path, monkeypatch, full):
    _, records, _ = replay(monkeypatch, tmp_path, "correct", full=full)
    final, = [row for row in records if row["worker"] == "finalizer"]
    assert "private-" not in json.dumps(final)
    assert final["response"]["content"] == "[historical context withheld]"


def test_memory_exchange_never_logs_derived_facts(tmp_path, monkeypatch, capsys):
    path = tmp_path / "memory.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    with raw_history_diagnostics(True):
        log_llm_exchange(worker="memory", operation="update", enabled=True,
                         messages=[HumanMessage(content="private-fact")],
                         response=AIMessage(content="private-fact", response_metadata={"eval_count": 7}))
    raw = path.read_text(encoding="utf-8")
    assert "private-fact" not in raw + capsys.readouterr().out
    assert json.loads(raw)["usage"]["output_tokens"] == 7


def test_followup_brain_without_selected_refs_still_withholds_derived_evidence(tmp_path, monkeypatch):
    from core.brain import BrainService
    from core.brain_provider import LangChainBrainProvider
    from core.protocol.bridge import build_brain_input
    from test_shadow_verifier import active_state, record

    path = tmp_path / "derived.jsonl"
    monkeypatch.setenv("CORTEX_RAW_LLM_FILE", str(path))
    value = build_brain_input({
        "execution_state": active_state((record("event"),)),
        "messages": [HumanMessage(content="prior"), HumanMessage(content="current")],
    })
    assert not value.context.history_sources and not value.context.recent_history

    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            assert "Event A: blue" in str(messages)
            return AIMessage(content="", tool_calls=[{
                "id": "done", "name": "brain_step_completed", "args": {"message": "private-derived"},
            }])

    provider = LangChainBrainProvider(brain_llm=Model(), executable_tools=[])
    BrainService(provider=provider, agent_system_prompt="Execute").run(value)
    raw = path.read_text(encoding="utf-8")
    assert "Event A: blue" not in raw and "private-derived" not in raw
    assert json.loads(raw)["history"]["selected"] == []
