"""Evidence-bound compute through the native provider, authorization and real WASI."""
import hashlib
import json

import httpx
import pytest
from langchain_ollama import ChatOllama

from core.brain import BrainService
from core.brain.inspection import EvidenceInspection
from core.brain.provider import LangChainBrainProvider
from core.compute_inputs import bind_compute_inputs, compute_stdin
from core.graph_worker_runtime import GraphWorkerRuntimePorts
from core.models import ComputePythonRequest, ReadFileResult
from core.protocol.controller import CortexController
from core.protocol.models import (
    ExecutionState, PaginationMetadata, ProtocolVisibleState, ToolRequest, WorkingState,
)
from core.runtime.controller_transition import ControllerCoordinator
from core.runtime.execution_driver import ExecutionDriver, WorkerDispatchError
from core.runtime.tool_result_integration import SerializedToolRuntimePort
from core.tool_output import normalize_tool_output
from test_brain_compact_evidence import record
from test_brain_outcomes import SequenceModel, brain_input, controller_input, native_action
from test_compute_python import runtime
from tools.compute_ops import compute_python
from tools.compute_wasi import STDIN_BYTES


def context(*records):
    return brain_input(primary_tool="compute_python").model_copy(update={"tool_execution_history": records})


def selection(ref, *path):
    return {"evidence_ref": ref, "path": ["result", "data", *path]}


def arguments(source):
    return {"code": "print(42)", "inputs": {"x": source}}


def bind(ctx, *path):
    inspection = EvidenceInspection(ctx)
    return bind_compute_inputs(arguments(selection(next(iter(inspection._records)), *path)), inspection)


class ComputeModel:
    """Always select current aliases, including after a provider redispatch."""

    def __init__(self, code):
        self.code = code
        self.refs = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        message = next(m for m in messages if m.content.startswith("Execution evidence v1:"))
        items = json.loads(message.content.split("\n", 1)[1])["current_attempts"]
        first, second = (item["evidence_ref"] for item in items[:2])
        self.refs.append(first)
        return native_action("compute_python", {"code": self.code, "inputs": [
            {"name": "file", **selection(first, "content")},
            {"name": "rows", **selection(second, "rows", 0)},
        ]})


def propose(ctx, model):
    provider = LangChainBrainProvider(brain_llm=model, executable_tools=[compute_python])
    return BrainService(provider=provider, agent_system_prompt="Execute").run(ctx)


def test_compute_schema_in_serialized_ollama_http_request():
    requests = []

    def capture(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "offline", "done": True, "message": {
            "role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "compute_python", "arguments": {"code": "print(42)"}}},
            ],
        }})

    model = ChatOllama(model="offline", sync_client_kwargs={"transport": httpx.MockTransport(capture)})
    outcome = propose(context(), model)
    assert outcome.tool_request and outcome.tool_request.arguments == {"code": "print(42)"}, outcome
    request, = requests
    function = next(t["function"] for t in request["tools"] if t["function"]["name"] == "compute_python")
    params = function["parameters"]
    assert params["required"] == ["code"]
    inputs = params["properties"]["inputs"]
    assert inputs["type"] == "array" and "anyOf" not in inputs
    item = inputs["items"]
    assert item["type"] == "object" and item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"]) == {"name", "evidence_ref", "path"}
    for key in ("name", "evidence_ref"):
        field = item["properties"][key]
        assert field["type"] == "string" and field["minLength"] == 1
    path = item["properties"]["path"]
    assert path["type"] == "array" and (path["minItems"], path["maxItems"]) == (2, 32)
    assert {t["type"] for t in path["items"]["anyOf"]} == {"string", "integer"}
    assert compute_python.args_schema is ComputePythonRequest


@pytest.mark.parametrize("empty", [[], {}, None])
def test_empty_inputs_have_code_only_identity_and_duplicate_detection(empty):
    code = {"code": "print(42)"}
    action = native_action("compute_python", {**code, "inputs": empty})
    plain = propose(context(), SequenceModel(native_action("compute_python", code))).tool_request
    assert plain and propose(context(), SequenceModel(action)).tool_request == plain
    success = record({"stdout": "42"}).model_copy(update={"tool_name": "compute_python", "arguments": code})
    assert propose(context(success), SequenceModel(action, action)).error_code == "duplicate_successful_call"


@pytest.mark.parametrize("bad", [{"data": {"content": "preview"}}, [{"name": "x", "path": "a.txt"}]])
def test_malformed_inputs_show_array_shape_and_allow_correction(bad):
    model = SequenceModel(native_action("compute_python", {"code": "pass", "inputs": bad}),
                          native_action("compute_python", {"code": "print(42)"}))
    assert propose(context(), model).tool_request.arguments == {"code": "print(42)"}
    feedback = json.loads(model.calls[1][-1].content.split("\n")[1])
    assert '[{"name":"source","evidence_ref":"ev1","path":["result","data","content"]}]' in feedback["inputs_hint"]


def test_duplicate_names_rejected_before_binding():
    items = [{"name": "file", **selection(ref)} for ref in ("ev1", "ev2")]
    action = native_action("compute_python", {"code": "pass", "inputs": items})
    model = SequenceModel(action, action, action)
    result = propose(context(), model)
    assert result.tool_request is None and result.error_code == "invalid_native_tool_arguments"
    assert "Duplicate input name" in model.calls[1][-1].content


def captures(text):
    read = ToolRequest(request_id="read:one", tool_name="read_file", arguments={"path": "a.txt"})
    output = ReadFileResult(success=True, message="Read", path="a.txt", content=text,
                            total_chars=len(text), read_chars=len(text)).to_tool_output()
    first = record(None).model_copy(update={
        "tool_name": read.tool_name, "arguments": read.arguments,
        "result": normalize_tool_output(raw_content=output, request=read),
    })
    return context(first, record({"rows": [[1, True, None, "two"]]}))


def authorize(ctx, outcome, port):
    driver = ExecutionDriver(coordinator=ControllerCoordinator(CortexController(24)),
                             planner=None, brain=None, tool_runtime=port, finalizer=None)
    state = ExecutionState(protocol_visible=ProtocolVisibleState(
        identity=ctx.identity, cursor=ctx.cursor, active_plan=ctx.active_plan, active_step=ctx.active_step,
    ), working=WorkingState(tool_execution_history=ctx.tool_execution_history))
    value = controller_input(ctx, outcome).model_copy(update={"tool_execution_history": ctx.tool_execution_history})
    turn = driver.turn(state, value, dispatch_worker=False)
    restored = ExecutionState.model_validate_json(turn.execution_state.model_dump_json())
    return driver, restored, turn.decision, value


@runtime
def test_compacted_capture_reaches_guest_after_restore_without_argument_expansion():
    text = "unique_private_marker💧'\"\\\r\n\x00" * 5000
    ctx = captures(text)
    model = ComputeModel("""import hashlib, json, sys
data = json.load(sys.stdin)
assert data['rows'] == [1, True, None, 'two']
assert sys.stdin.read() == ''
print(hashlib.sha256(data['file'].encode()).hexdigest())""")
    outcome = propose(ctx, model)
    assert outcome.tool_request, outcome
    assert "unique_private_marker" not in outcome.tool_request.model_dump_json()
    port = GraphWorkerRuntimePorts(tool_runtime=SerializedToolRuntimePort([compute_python]))
    driver, restored, decision, value = authorize(ctx, outcome, port)
    result = driver.dispatch_authorized(restored, decision, value)
    assert result.success, result
    assert result.data["stdout"].strip() == hashlib.sha256(text.encode()).hexdigest()
    latest = port.consume_update()["execution_state"].working.tool_execution_history[-1]
    assert latest.arguments == outcome.tool_request.arguments
    assert "unique_private_marker" not in latest.model_dump_json()


def test_alias_rotation_preserves_request_identity_and_duplicate_detection():
    ctx = captures("original")
    model = ComputeModel("print(42)")
    first = propose(ctx, model).tool_request
    assert first and propose(ctx, model).tool_request == first
    assert model.refs[0] != model.refs[1]
    success = record({"stdout": "42"}).model_copy(update={
        "tool_name": "compute_python", "arguments": first.arguments,
    })
    duplicate = propose(context(*ctx.tool_execution_history, success), model)
    assert duplicate.error_code == "duplicate_successful_call"
    assert duplicate.tool_request is None


def test_stale_alias_and_non_data_paths_are_rejected():
    ctx = context(record({"body": "original"}))
    old, current = EvidenceInspection(ctx), EvidenceInspection(ctx)
    with pytest.raises(ValueError, match="stale"):
        bind_compute_inputs(arguments(selection(next(iter(old._records)))), current)
    for path in (["arguments", "code"], ["result", "message"], ["result", "data", "missing"]):
        with pytest.raises(ValueError):
            bind_compute_inputs(arguments({"evidence_ref": next(iter(current._records)), "path": path}), current)
    with pytest.raises(ValueError):
        bind_compute_inputs(bind(ctx), current)


@pytest.mark.parametrize("change", [
    {"execution_id": "other"}, {"plan_id": "other"}, {"plan_revision": 2}, {"step_id": "unrelated"},
])
def test_scoped_history_rechecked(change):
    original = record("value")
    bound = bind(context(original))
    with pytest.raises(ValueError, match="scope"):
        compute_stdin(bound, context(original.model_copy(update=change)))


@pytest.mark.parametrize("source", [
    record("data", success=False), record("partial", truncated=True),
    record({"truncated": True}), record({"exit_code": 1}), record(None),
])
def test_reject_failed_and_incomplete_captures(source):
    with pytest.raises(ValueError, match="complete"):
        bind(context(source))


def test_final_page_is_not_a_whole_file():
    item = captures("end").tool_execution_history[0]
    page = PaginationMetadata(offset=2, total_items=5, returned_items=3, has_more=False)
    result = item.result.model_copy(update={"pagination": page, "data": {
        **item.result.data, "offset": 2, "total_chars": 5,
    }})
    with pytest.raises(ValueError, match="complete"):
        bind(context(item.model_copy(update={"result": result, "arguments": {"offset": 2}})), "content")


def test_dependency_grant_and_path_integrity():
    ctx = context(record({"a": 1, "b": 2}, step="prior"))
    step = ctx.active_step.model_copy(update={"depends_on_step_ids": ("prior",)})
    prior = ctx.active_step.model_copy(update={"step_id": "prior", "status": "completed"})
    plan = ctx.active_plan.model_copy(update={"steps": (prior, step)})
    ctx = ctx.model_copy(update={"active_plan": plan, "active_step": step})
    bound = bind(ctx, "a")
    assert json.loads(compute_stdin(bound, ctx)) == {"x": 1}
    bound["inputs"]["x"]["path"][-1] = "b"
    with pytest.raises(ValueError, match="changed"):
        compute_stdin(bound, ctx)


def test_utf8_aggregate_limit_includes_keys_and_json_escaping():
    # {"x":"..."} takes eight bytes before the value.
    text = "é" * ((STDIN_BYTES - 8) // 2)
    ctx = context(record(text))
    assert len(compute_stdin(bind(ctx), ctx)) == STDIN_BYTES
    with pytest.raises(ValueError, match="1 MiB"):
        bind(context(record(text + "\n")))
    inspection = EvidenceInspection(ctx)
    source = selection(next(iter(inspection._records)))
    with pytest.raises(ValueError, match="1 MiB"):
        bind_compute_inputs({"code": "pass", "inputs": {"x": source, "y": source}}, inspection)


def test_dispatch_refuses_changed_data_and_unsupported_transports():
    ctx = captures("original")
    outcome = propose(ctx, ComputeModel("print(42)"))
    port = SerializedToolRuntimePort([compute_python])
    driver, restored, decision, value = authorize(ctx, outcome, port)
    changed = restored.model_copy(update={"working": WorkingState(
        tool_execution_history=captures("tampered").tool_execution_history)})
    with pytest.raises(WorkerDispatchError, match="stale"):
        driver.dispatch_authorized(changed, decision, value)
    for unsupported in (object(), GraphWorkerRuntimePorts()):
        with pytest.raises(WorkerDispatchError, match="does not support"):
            driver.dispatch_authorized(restored, decision, value, tool_runtime=unsupported)
    with pytest.raises(RuntimeError, match="authorized"):
        port.execute(outcome.tool_request)
    with pytest.raises(ValueError, match="authorized"):
        compute_python.invoke(outcome.tool_request.arguments)


@runtime
def test_legacy_code_only_has_empty_stdin():
    args = {"code": "import sys; print(len(sys.stdin.read()))"}
    assert ComputePythonRequest.model_validate(args).inputs is None
    result = SerializedToolRuntimePort([compute_python]).execute(
        ToolRequest(request_id="legacy", tool_name="compute_python", arguments=args))
    assert result.success and result.data["stdout"] == "0\n"
