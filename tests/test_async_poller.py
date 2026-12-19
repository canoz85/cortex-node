from datetime import datetime, timezone
from dataclasses import fields
from pathlib import Path
from contextlib import contextmanager

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph

from core.graph_capture import create_capture_tool_output_node
from core.graph_controller import create_controller_node
from core.protocol.controller import CortexController
from core.graph import build_app
from core.graph_async_resume import LangGraphAsyncResumeAdapter
from core.graph_routing import route_after_controller
from core.graph_runner import run_prompt
from core.models import ToolOutputEnvelope as TransportToolResult
from core.protocol.enums import (
    AsyncJobStatus,
    BrainOutcome,
    CancellationSource,
    ControllerDecisionType,
    ExecutionPhase,
    ExecutionStatus,
    PlannerOutcome,
    StepStatus,
    WorkerRole,
)
from core.protocol.models import (
    AsyncJobPolicy,
    BrainResult,
    ControllerDecision,
    ExecutionCursor,
    ExecutionIdentity,
    ExecutionPlan,
    ExecutionState,
    ExecutionStep,
    PlannerResult,
    ProtocolVisibleState,
    ToolExecutionRecord,
    ToolRequest,
    ToolResult,
    WorkingState,
)
from core.runtime.async_poller import LocalAsyncPollingRuntime
from core.runtime.async_wake import AsyncExecutionWake, AsyncWakeIntent
from core.runtime.portable_orchestration import PortableExecutionRuntime
from core.runtime.execution_driver import ExecutionDriver, WorkerDispatchError
from core.graph_worker_runtime import GraphWorkerRuntimePorts
from core.state import AgentState


OBSERVED_AT = datetime(2026, 8, 29, 18, 0, tzinfo=timezone.utc)


class FakeStatusTool:
    name = "get_comfy_history"

    def __init__(self, output: str):
        self.output = output
        self.invocations: list[dict] = []

    def invoke(self, arguments: dict):
        self.invocations.append(arguments)
        return self.output


def _execution_state() -> ExecutionState:
    active_step = ExecutionStep(
        step_id="step-1",
        title="Generate image",
        primary_tool="run_comfy_workflow",
        status=StepStatus.ACTIVE,
        attempt=1,
    )
    plan = ExecutionPlan(
        plan_id="plan-1",
        revision=1,
        objective="Generate an image",
        steps=(active_step,),
    )
    submitted = ToolExecutionRecord(
        step_id="step-1",
        tool_name="run_comfy_workflow",
        arguments={"workflow_json": {"1": {}}},
        result=ToolResult(
            request_id="submit-1",
            signature="run_comfy_workflow:{}",
            success=True,
            message="Submitted.",
            is_async_job=True,
            async_job_id="prompt-1",
            async_job_status=AsyncJobStatus.SUBMITTED,
            async_terminal=False,
            async_observed_at_utc=OBSERVED_AT,
        ),
    )
    return ExecutionState(
        protocol_visible=ProtocolVisibleState(
            identity=ExecutionIdentity(
                execution_id="run-1",
                protocol_version="1.0",
            ),
            cursor=ExecutionCursor(
                phase=ExecutionPhase.WAITING,
                step_id="step-1",
                current_worker=WorkerRole.CONTROLLER,
            ),
            active_plan=plan,
            active_step=active_step,
        ),
        working=WorkingState(tool_execution_history=(submitted,)),
    )


def _await_decision() -> ControllerDecision:
    return ControllerDecision(
        decision_type=ControllerDecisionType.AWAIT_ASYNC_JOB,
        reason="Awaiting async job prompt-1.",
        next_worker=WorkerRole.CONTROLLER,
        cursor=ExecutionCursor(
            phase=ExecutionPhase.WAITING,
            step_id="step-1",
            current_worker=WorkerRole.CONTROLLER,
        ),
        async_job_id="prompt-1",
        resume_after_utc=OBSERVED_AT,
        requires_checkpoint=True,
    )


def _wake() -> AsyncExecutionWake:
    return AsyncExecutionWake(
        execution_id="run-1",
        async_job_id="prompt-1",
    )


def test_semantic_async_wake_contains_only_correlation_and_intent():
    wake = _wake()

    assert wake.intent == AsyncWakeIntent.POLL_DUE
    assert {field.name for field in fields(wake)} == {
        "execution_id",
        "async_job_id",
        "intent",
    }


def test_portable_runtime_async_wake_entrypoint_validates_execution_identity():
    wake = PortableExecutionRuntime.begin_async_wake(_execution_state(), _wake())

    assert wake == _wake()
    with pytest.raises(ValueError, match="execution identity mismatch"):
        PortableExecutionRuntime.begin_async_wake(
            _execution_state(),
            AsyncExecutionWake(
                execution_id="different-run",
                async_job_id="prompt-1",
            ),
        )


def _status_output(status: AsyncJobStatus) -> str:
    return TransportToolResult(
        success=status not in {AsyncJobStatus.FAILED, AsyncJobStatus.CANCELLED},
        message=f"Observed {status.value}.",
        is_async_job=True,
        async_job_id="prompt-1",
        async_job_status=status,
        async_terminal=status in {
            AsyncJobStatus.COMPLETED,
            AsyncJobStatus.FAILED,
            AsyncJobStatus.CANCELLED,
        },
        async_observed_at_utc=OBSERVED_AT,
    ).to_tool_output()


def _compiled_resume_graph(brain_invocations: list[ExecutionState]):
    workflow = StateGraph(AgentState)
    worker_ports = GraphWorkerRuntimePorts()
    controller_node = create_controller_node(
        CortexController(
            max_reasoning_steps=10,
            now_utc=lambda: OBSERVED_AT,
        ),
        worker_ports=worker_ports,
    )
    workflow.add_node("controller", controller_node)

    def brain_node(state: AgentState):
        execution_state = state["execution_state"]
        brain_invocations.append(execution_state)
        consumed_execution_state = execution_state.model_copy(
            update={
                "working": execution_state.working.model_copy(
                    update={"last_tool_result": None}
                )
            }
        )
        return {
            "brain_result": BrainResult(
                outcome=BrainOutcome.FINAL_ANSWER,
                message="Finished.",
            ),
            "execution_state": consumed_execution_state,
        }

    worker_ports.bind_nodes(
        planner=lambda _state: {},
        brain=brain_node,
        tool=lambda _state: {},
        capture=lambda _state: {},
    )
    workflow.set_entry_point("controller")
    workflow.add_conditional_edges("controller", route_after_controller)
    compiled = workflow.compile(checkpointer=InMemorySaver())
    compiled._cortex_portable_runtime = controller_node._portable_runtime
    compiled._cortex_async_resume_adapter = LangGraphAsyncResumeAdapter(
        compiled,
        controller_node,
    )
    return compiled


@pytest.mark.parametrize(
    ("status", "expected_brain_invocations"),
    [
        (AsyncJobStatus.RUNNING, 0),
        (AsyncJobStatus.COMPLETED, 1),
    ],
)
def test_local_polling_resumes_from_capture_without_brain_hot_loop(
    status,
    expected_brain_invocations,
):
    brain_invocations: list[ExecutionState] = []
    compiled_graph = _compiled_resume_graph(brain_invocations)
    config = {"configurable": {"thread_id": f"thread-{status.value}"}}
    initial_state = {
        "messages": [],
        "execution_state": _execution_state(),
        "controller_decision": _await_decision(),
    }
    compiled_graph.update_state(config, initial_state, as_node="controller")

    status_tool = FakeStatusTool(_status_output(status))
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[status_tool],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
    )

    events = list(
        runtime.wake_and_resume(
            config=config,
            wake=_wake(),
        )
    )

    assert status_tool.invocations == [{"prompt_id": "prompt-1"}]
    assert len(brain_invocations) == expected_brain_invocations
    assert events[0].keys() == {"async_runtime"}

    snapshot = compiled_graph.get_state(config)
    final_state = snapshot.values["execution_state"]
    history = final_state.working.tool_execution_history
    assert [record.result.async_job_status for record in history] == [
        AsyncJobStatus.SUBMITTED,
        status,
    ]
    poll_record = history[-1]
    assert poll_record.execution_id == "run-1"
    assert poll_record.plan_id == "plan-1"
    assert poll_record.plan_revision == 1
    assert poll_record.step_id == "step-1"
    assert poll_record.tool_name == "get_comfy_history"
    assert poll_record.arguments == {"prompt_id": "prompt-1"}
    if status == AsyncJobStatus.COMPLETED:
        assert brain_invocations[0].working.last_tool_result == poll_record.result

    final_decision = snapshot.values["controller_decision"]
    if status == AsyncJobStatus.RUNNING:
        assert final_decision.decision_type == ControllerDecisionType.AWAIT_ASYNC_JOB
    else:
        assert final_decision.decision_type == ControllerDecisionType.TERMINATE

    followup_events = list(
        runtime.wake_and_resume(
            config=config,
            wake=_wake(),
        )
    )
    if status == AsyncJobStatus.RUNNING:
        assert followup_events
        assert status_tool.invocations == [
            {"prompt_id": "prompt-1"},
            {"prompt_id": "prompt-1"},
        ]
    else:
        assert followup_events == []
        assert status_tool.invocations == [{"prompt_id": "prompt-1"}]


def test_run_prompt_reenters_runtime_only_for_await_decision():
    await_decision = _await_decision()
    summary_decision = ControllerDecision(
        decision_type=ControllerDecisionType.TERMINATE,
        reason="Finished.",
        next_worker=WorkerRole.CONTROLLER,
        execution_status=ExecutionStatus.COMPLETED,
        cursor=ExecutionCursor(
            phase=ExecutionPhase.COMPLETED,
            current_worker=WorkerRole.CONTROLLER,
        ),
        terminal=True,
    )

    class FakeRuntime:
        def __init__(self):
            self.calls: list[tuple[dict, AsyncExecutionWake]] = []

        def wake_and_resume(self, *, config, wake):
            from core.logging.live_status import current_live_status
            snap = current_live_status().snapshot()
            assert (snap.stage, snap.detail) == ("async_wait", wake.async_job_id)
            self.calls.append((config, wake))
            return iter([
                {"brain": {"messages": [AIMessage(content="Finished.")]}},
                {"controller": {"controller_decision": summary_decision}},
            ])

    class FakeCheckpointedApp:
        def __init__(self):
            self.async_runtime = FakeRuntime()
            self.config = None
            self.initial_state = None

        def stream(self, initial_state, config=None):
            self.config = config
            self.initial_state = initial_state
            return iter([
                {"controller": {"controller_decision": await_decision}},
            ])

    app = FakeCheckpointedApp()

    policy = AsyncJobPolicy(poll_interval_seconds=3)
    history, _summary = run_prompt(
        app,
        "Generate an image",
        run_id="known-run-id",
        async_job_policy=policy,
    )

    assert len(app.async_runtime.calls) == 1
    poll_config, wake = app.async_runtime.calls[0]
    assert poll_config == app.config
    assert wake == AsyncExecutionWake(
        execution_id="known-run-id",
        async_job_id="prompt-1",
        intent=AsyncWakeIntent.POLL_DUE,
    )
    assert app.config["configurable"]["thread_id"] == "known-run-id"
    assert (
        app.initial_state["execution_state"].protocol_visible.async_policy
        == policy
    )
    # A Brain lifecycle message is execution transport, not cross-turn conversation.
    assert [message.content for message in history] == ["Generate an image"]


def test_local_polling_resumes_existing_terminal_evidence_without_repolling():
    brain_invocations: list[ExecutionState] = []
    compiled_graph = _compiled_resume_graph(brain_invocations)
    config = {"configurable": {"thread_id": "thread-terminal-recovery"}}
    execution_state = _execution_state()
    completed_record = ToolExecutionRecord(
        step_id="step-1",
        tool_name="get_comfy_history",
        arguments={"prompt_id": "prompt-1"},
        result=ToolResult(
            request_id="poll-completed",
            success=True,
            message="Completed.",
            is_async_job=True,
            async_job_id="prompt-1",
            async_job_status=AsyncJobStatus.COMPLETED,
            async_terminal=True,
            async_observed_at_utc=OBSERVED_AT,
        ),
    )
    execution_state = execution_state.model_copy(
        update={
            "working": execution_state.working.model_copy(
                update={
                    "last_tool_result": None,
                    "tool_execution_history": (
                        *execution_state.working.tool_execution_history,
                        completed_record,
                    ),
                }
            )
        }
    )
    compiled_graph.update_state(
        config,
        {
            "messages": [],
            "execution_state": execution_state,
            "controller_decision": _await_decision(),
        },
        as_node="controller",
    )
    status_tool = FakeStatusTool(_status_output(AsyncJobStatus.COMPLETED))

    class ResourceCoordinator:
        def __init__(self):
            self.prepare_for_llm_calls = 0

        def prepare_for_llm(self):
            self.prepare_for_llm_calls += 1

    resource_coordinator = ResourceCoordinator()
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[status_tool],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
        resource_coordinator=resource_coordinator,
    )

    list(runtime.wake_and_resume(config=config, wake=_wake()))

    assert status_tool.invocations == []
    assert resource_coordinator.prepare_for_llm_calls == 1
    assert len(brain_invocations) == 1
    snapshot = compiled_graph.get_state(config)
    assert len(
        snapshot.values["execution_state"].working.tool_execution_history
    ) == 2


def test_local_polling_observes_only_the_provider_status_call():
    class RecordingResourceObserver:
        def __init__(self):
            self.calls: list[tuple[str, str, dict[str, object]]] = []

        @contextmanager
        def observe_operation(self, *, component, operation, fields=None):
            self.calls.append((component, operation, dict(fields or {})))
            yield

    brain_invocations: list[ExecutionState] = []
    compiled_graph = _compiled_resume_graph(brain_invocations)
    config = {"configurable": {"thread_id": "thread-observed-poll"}}
    compiled_graph.update_state(
        config,
        {
            "messages": [],
            "execution_state": _execution_state(),
            "controller_decision": _await_decision(),
        },
        as_node="controller",
    )
    status_tool = FakeStatusTool(_status_output(AsyncJobStatus.RUNNING))
    observer = RecordingResourceObserver()
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[status_tool],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
        resource_observer=observer,
    )

    list(runtime.wake_and_resume(config=config, wake=_wake()))

    assert observer.calls == [
        (
            "async_provider",
            "get_comfy_history",
            {
                "provider": "comfyui",
                "async_job_id": "prompt-1",
                "thread_id": "thread-observed-poll",
            },
        )
    ]


def test_turn_stop_wakes_the_current_poll_and_preserves_controller_cancellation():
    from datetime import timedelta
    from core.logging.live_status import LiveStatus, TurnStopped

    status = LiveStatus(enabled=False)
    graph = _compiled_resume_graph([])
    tool = FakeStatusTool(_status_output(AsyncJobStatus.RUNNING))
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=graph, tools=[tool], sleep=lambda _: status.request_stop(),
        now_utc=lambda: OBSERVED_AT - timedelta(seconds=1),
    )

    class App:
        async_runtime = runtime

        def stream(self, initial_state, config):
            state = {"execution_state": _execution_state(), "controller_decision": _await_decision()}
            graph.update_state(config, state, as_node="controller")
            yield {"controller": state}

    try:
        with pytest.raises(TurnStopped):
            run_prompt(App(), "work", run_id="run-1", live_status=status)
    finally:
        status.stop()
    assert status.on_stop is None
    assert not tool.invocations
    snapshot = graph.get_state({"configurable": {"thread_id": "run-1"}})
    assert snapshot.values["controller_decision"].decision_type == ControllerDecisionType.CANCEL


def test_local_cancellation_interrupts_wait_without_polling_provider():
    brain_invocations: list[ExecutionState] = []
    compiled_graph = _compiled_resume_graph(brain_invocations)
    config = {"configurable": {"thread_id": "thread-local-cancel"}}
    compiled_graph.update_state(
        config,
        {
            "messages": [],
            "execution_state": _execution_state(),
            "controller_decision": _await_decision(),
        },
        as_node="controller",
    )
    status_tool = FakeStatusTool(_status_output(AsyncJobStatus.RUNNING))
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[status_tool],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
    )
    runtime.request_cancel("thread-local-cancel")

    list(runtime.wake_and_resume(config=config, wake=_wake()))

    assert status_tool.invocations == []
    assert brain_invocations == []
    snapshot = compiled_graph.get_state(config)
    final_state = snapshot.values["execution_state"]
    assert final_state.working.cancel_requested is True
    assert final_state.protocol_visible.status == ExecutionStatus.CANCELLED
    assert final_state.protocol_visible.cursor.phase == ExecutionPhase.CANCELLED
    assert final_state.protocol_visible.cancellation_source == CancellationSource.LOCAL
    assert len(final_state.working.tool_execution_history) == 1
    assert (
        snapshot.values["controller_decision"].decision_type
        == ControllerDecisionType.CANCEL
    )


@pytest.mark.parametrize(
    "wake",
    [
        AsyncExecutionWake(execution_id="wrong-run", async_job_id="prompt-1"),
        AsyncExecutionWake(execution_id="run-1", async_job_id="wrong-job"),
    ],
)
def test_mismatched_async_wake_never_polls_provider(wake):
    compiled_graph = _compiled_resume_graph([])
    config = {"configurable": {"thread_id": f"mismatch-{wake.execution_id}"}}
    compiled_graph.update_state(
        config,
        {
            "messages": [],
            "execution_state": _execution_state(),
            "controller_decision": _await_decision(),
        },
        as_node="controller",
    )
    status_tool = FakeStatusTool(_status_output(AsyncJobStatus.RUNNING))
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[status_tool],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
    )

    if wake.execution_id == "wrong-run":
        with pytest.raises(ValueError, match="execution identity mismatch"):
            list(runtime.wake_and_resume(config=config, wake=wake))
    else:
        assert list(runtime.wake_and_resume(config=config, wake=wake)) == []

    assert status_tool.invocations == []


@pytest.mark.parametrize(
    ("output", "error"),
    [
        (
            ToolResult(
                request_id="wrong-request",
                success=True,
                message="Wrong identity.",
            ),
            "Tool result request identity mismatch",
        ),
        ("not a typed tool result", "no typed ToolResult"),
    ],
)
def test_async_poll_driver_fails_closed_for_invalid_tool_result(output, error):
    compiled_graph = _compiled_resume_graph([])
    config = {"configurable": {"thread_id": f"invalid-{error}"}}
    compiled_graph.update_state(
        config,
        {
            "messages": [],
            "execution_state": _execution_state(),
            "controller_decision": _await_decision(),
        },
        as_node="controller",
    )
    status_tool = FakeStatusTool(output)
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[status_tool],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
    )

    with pytest.raises((WorkerDispatchError, ValueError, TypeError), match=error):
        list(runtime.wake_and_resume(config=config, wake=_wake()))


def test_async_poll_executes_through_execution_driver(monkeypatch):
    calls = []
    original = ExecutionDriver.dispatch_authorized

    def observe(self, execution_state, decision, controller_input, **kwargs):
        calls.append((decision, kwargs.get("tool_runtime")))
        return original(
            self,
            execution_state,
            decision,
            controller_input,
            **kwargs,
        )

    monkeypatch.setattr(ExecutionDriver, "dispatch_authorized", observe)
    compiled_graph = _compiled_resume_graph([])
    config = {"configurable": {"thread_id": "driver-dispatch"}}
    compiled_graph.update_state(
        config,
        {
            "messages": [],
            "execution_state": _execution_state(),
            "controller_decision": _await_decision(),
        },
        as_node="controller",
    )
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[FakeStatusTool(_status_output(AsyncJobStatus.RUNNING))],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
    )

    list(runtime.wake_and_resume(config=config, wake=_wake()))

    assert len(calls) == 1
    decision, tool_runtime = calls[0]
    assert decision.decision_type == ControllerDecisionType.DISPATCH_TOOL_RUNTIME
    assert tool_runtime is not None


def test_integrated_poll_transport_failure_retains_controller_wait_policy():
    compiled_graph = _compiled_resume_graph([])
    config = {"configurable": {"thread_id": "poll-transport-failure"}}
    compiled_graph.update_state(
        config,
        {
            "messages": [],
            "execution_state": _execution_state(),
            "controller_decision": _await_decision(),
        },
        as_node="controller",
    )
    failed_observation = TransportToolResult(
        success=False,
        message="Polling connection failed.",
        error_code="COMFY_CONNECTION_FAILED",
        is_async_job=True,
        async_job_id="prompt-1",
        async_job_status=AsyncJobStatus.UNKNOWN,
        async_terminal=False,
        async_observed_at_utc=OBSERVED_AT,
    ).to_tool_output()
    runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=[FakeStatusTool(failed_observation)],
        sleep=lambda _seconds: None,
        now_utc=lambda: OBSERVED_AT,
    )

    list(runtime.wake_and_resume(config=config, wake=_wake()))

    snapshot = compiled_graph.get_state(config)
    assert (
        snapshot.values["controller_decision"].decision_type
        == ControllerDecisionType.AWAIT_ASYNC_JOB
    )
    result = snapshot.values["execution_state"].working.tool_execution_history[-1].result
    assert result.success is False
    assert result.error_code == "COMFY_CONNECTION_FAILED"


def test_build_app_runs_submission_await_poll_capture_and_resume_end_to_end():
    status_tool = FakeStatusTool(_status_output(AsyncJobStatus.COMPLETED))
    brain_calls: list[str] = []
    submission_calls: list[str] = []

    class FakeSubmissionTool:
        name = "run_comfy_workflow"

    class FakeChatModel:
        def bind_tools(self, _tools):
            return self

    def graph_nodes_factory(**_kwargs):
        controller_node = create_controller_node(
            CortexController(
                max_reasoning_steps=10,
                now_utc=lambda: OBSERVED_AT,
            ),
            worker_ports=_kwargs["worker_ports"],
        )
        capture_node = create_capture_tool_output_node()

        def planner_node(_state):
            request_id = _state["execution_state"].protocol_visible.planning_request.request_id
            step = ExecutionStep(
                step_id="step-1",
                title="Generate image",
                primary_tool="run_comfy_workflow",
            )
            return {
                "planner_result": PlannerResult(
                    outcome=PlannerOutcome.EXECUTION_PLAN,
                    request_id=request_id,
                    proposed_plan=ExecutionPlan(
                        plan_id="plan-1",
                        revision=1,
                        objective="Generate image",
                        steps=(step,),
                    ),
                )
            }

        def brain_node(state: AgentState):
            execution_state = state["execution_state"]
            history = execution_state.working.tool_execution_history
            brain_calls.append("after-evidence" if history else "submit")

            if not history:
                request = ToolRequest(
                    request_id="submit-request",
                    tool_name="run_comfy_workflow",
                    arguments={"workflow_json": {"1": {}}},
                )
                return {
                    "brain_result": BrainResult(
                        outcome=BrainOutcome.TOOL_REQUEST,
                        tool_request=request,
                    ),
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[{
                                "name": request.tool_name,
                                "args": request.arguments,
                                    "id": request.request_id,
                                "type": "tool_call",
                            }],
                        )
                    ],
                }

            consumed_state = execution_state.model_copy(
                update={
                    "working": execution_state.working.model_copy(
                        update={"last_tool_result": None}
                    )
                }
            )
            return {
                "brain_result": BrainResult(
                    outcome=BrainOutcome.FINAL_ANSWER,
                    message="Finished.",
                ),
                "execution_state": consumed_state,
                "messages": [AIMessage(content="Finished.")],
            }

        def summary_node(_state):
            return {}

        return (
            controller_node,
            planner_node,
            brain_node,
            capture_node,
            summary_node,
        )

    def tool_node_factory(_tools):
        def submission_node(state: AgentState):
            submission_calls.append("submitted")
            tool_call = state["messages"][-1].tool_calls[0]
            return {
                "messages": [
                    ToolMessage(
                        content=_status_output(AsyncJobStatus.SUBMITTED),
                        tool_call_id=tool_call["id"],
                    )
                ]
            }

        return submission_node

    app = build_app(
        workspace_dir="workspace",
        knowledge_dir="knowledge",
        rag_factory=lambda *_args: object(),
        tool_list_factory=lambda *_args: [FakeSubmissionTool(), status_tool],
        chat_model_factory=lambda *_args: FakeChatModel(),
        graph_nodes_factory=graph_nodes_factory,
        tool_node_factory=tool_node_factory,
        project_root=Path("."),
    )
    app.async_runtime._sleep = lambda _seconds: None

    history, _summary = run_prompt(app, "Generate an image")

    assert status_tool.invocations == [{"prompt_id": "prompt-1"}]
    assert submission_calls == ["submitted"]
    assert brain_calls == ["submit", "after-evidence"]
    assert isinstance(history[-1], AIMessage)
    assert history[-1].content != "Finished."
    assert "Completed steps: step-1." in history[-1].content
    assert "Terminal reason: final_answer" in history[-1].content
