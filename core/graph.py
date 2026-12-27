from pathlib import Path

from typing import Any, Callable


from langchain_ollama import ChatOllama
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph
from langgraph.graph.state import END
from langgraph.prebuilt import ToolNode

from core.graph_constants import MAX_REASONING_STEPS, SYSTEM_PROMPT_TEMPLATE
from core.graph_authorization import require_tool_authorization
from core.graph_nodes import create_graph_nodes
from core.graph_routing import route_after_controller
from core.graph_worker_runtime import GraphWorkerRuntimePorts
from core.graph_runner import run_prompt
from core.logging.live_status import current_live_status
from core.graph_async_resume import LangGraphAsyncResumeAdapter
from core.rag import WorkspaceRAG
from core.runtime.async_poller import CheckpointedGraphApp, LocalAsyncPollingRuntime
from core.runtime.gpu_resources import (
    GpuResourceCoordinator,
    GpuResourcePolicy,
    RuntimeGpuObserver,
)
from core.runtime.state_propagation import propagate_execution_state
from core.runtime.execution_driver import WorkerDispatchError
from core.runtime.tool_result_integration import SerializedToolRuntimePort
from core.state import AgentState
from tools.registry import ToolRegistry, build_tool_registry, default_enabled_tools


RAG_INIT_MODES = ("eager", "lazy", "disabled")
ToolListFactory = Callable[[str, str, WorkspaceRAG | None, str], list[Any]]
ChatModelFactory = Callable[[str, float], Any]
RAGFactory = Callable[[Path, str, int], WorkspaceRAG]
StateNodeCallable = Callable[[AgentState], Any]
StatePropagator = Callable[
    [AgentState, Any],
    Any,
]

_STATE_PROPAGATORS: tuple[StatePropagator, ...] = (
    propagate_execution_state,
)


def _default_rag_factory(
    knowledge_root: Path, embedding_model: str, rag_top_k: int, *, lazy: bool = True,
) -> WorkspaceRAG:
    return WorkspaceRAG(
        knowledge_root,
        embed_model=embedding_model,
        top_k=rag_top_k,
        lazy=lazy,
    )


def _default_tool_list_factory(
    workspace_root: str,
    knowledge_root: str,
    rag_service: WorkspaceRAG | None,
    model: str,
    *,
    resource_coordinator: GpuResourceCoordinator | None = None,
    sql_datasource=None,
    enable_compute_python: bool = False,
) -> list[Any]:
    registry = build_tool_registry(
        workspace_root, knowledge_root, rag_service, model,
        resource_coordinator=resource_coordinator,
        sql_datasource=sql_datasource,
    )
    return default_enabled_tools(registry, enable_compute_python=enable_compute_python)


def _build_tools(
    tool_list_factory: ToolListFactory,
    workspace_root: str,
    knowledge_root: str,
    rag_service: WorkspaceRAG | None,
    model: str,
    *,
    resource_coordinator: GpuResourceCoordinator | None = None,
    sql_datasource=None,
    enable_compute_python: bool = False,
) -> list[Any]:
    if tool_list_factory is _default_tool_list_factory:
        options = {}
        if sql_datasource is not None:
            options["sql_datasource"] = sql_datasource
        if enable_compute_python is True:
            options["enable_compute_python"] = True
        return _default_tool_list_factory(
            workspace_root,
            knowledge_root,
            rag_service,
            model,
            resource_coordinator=resource_coordinator,
            **options,
        )

    return tool_list_factory(workspace_root, knowledge_root, rag_service, model)


def _tool_names(tools: list[Any]) -> frozenset[str]:
    return frozenset(
        tool.name
        for tool in tools
        if isinstance(getattr(tool, "name", None), str) and tool.name
    )


class TurnStopCallback(BaseCallbackHandler):
    """Interrupt synchronous Ollama generation at the next streamed chunk."""

    def on_chat_model_start(self, *args, **kwargs):
        _check_turn_stop()

    def on_llm_new_token(self, token, **kwargs):
        _check_turn_stop()


def _check_turn_stop() -> None:
    status = current_live_status()
    if status is not None:
        status.check_stop()


def _default_chat_model_factory(model: str, temperature: float) -> Any:
    return ChatOllama(model=model, temperature=temperature, callbacks=[TurnStopCallback()])


def _load_sap_system_prompt(project_root: Path) -> str | None:
    """Load SAP-specific system prompt from prompts folder if present."""
    sap_prompt_path = project_root / "prompts" / "systemprompts_sap.md"
    if not sap_prompt_path.exists():
        return None
    content = sap_prompt_path.read_text(encoding="utf-8").strip()
    return content or None


def _apply_state_propagators(state, node_update):

    propagated_update = node_update

    for propagator in _STATE_PROPAGATORS:
        propagated_update = propagator(state, propagated_update)

    return propagated_update


def _invoke_state_node(node: Any, state: AgentState) -> Any:
    if callable(node):
        return node(state)

    invoke = getattr(node, "invoke", None)
    if callable(invoke):
        return invoke(state)

    raise TypeError(f"State node '{getattr(node, 'name', type(node).__name__)}' is not executable")


def _runtime_observation_fields(state: AgentState) -> dict[str, object]:
    fields: dict[str, object] = {}

    run_id = state.get("run_id")
    if isinstance(run_id, str) and run_id:
        fields["run_id"] = run_id

    execution_state = state.get("execution_state")
    protocol_visible = getattr(execution_state, "protocol_visible", None)
    identity = getattr(protocol_visible, "identity", None)
    cursor = getattr(protocol_visible, "cursor", None)
    pending_tool_request = getattr(protocol_visible, "pending_tool_request", None)

    execution_id = getattr(identity, "execution_id", None)
    if isinstance(execution_id, str) and execution_id:
        fields["execution_id"] = execution_id

    step_id = getattr(cursor, "step_id", None)
    if isinstance(step_id, str) and step_id:
        fields["step_id"] = step_id

    tool_name = getattr(pending_tool_request, "tool_name", None)
    if isinstance(tool_name, str) and tool_name:
        fields["tool_name"] = tool_name

    controller_decision = state.get("controller_decision")
    async_job_id = getattr(controller_decision, "async_job_id", None)
    if isinstance(async_job_id, str) and async_job_id:
        fields["async_job_id"] = async_job_id

    return fields


def _register_state_node(
    workflow: StateGraph,
    name: str,
    node: StateNodeCallable | Any,
    *,
    resource_observer: RuntimeGpuObserver | None = None,
) -> None:
    def _state_node(state: AgentState) -> Any:
        _check_turn_stop()
        if (
            resource_observer is not None
            and resource_observer.should_observe_graph_node(name)
        ):
            with resource_observer.observe_operation(
                component="graph_node",
                operation=name,
                fields=_runtime_observation_fields(state),
            ):
                result = _invoke_state_node(node, state)
        else:
            result = _invoke_state_node(node, state)
        return _apply_state_propagators(state, result)

    workflow.add_node(name, _state_node)


def _build_tool_transport_state(state: AgentState) -> AgentState:
    pending_tool_request = require_tool_authorization(state)

    messages = state.get("messages", [])
    if not isinstance(messages, list) or not messages:
        raise WorkerDispatchError("Tool authorization requires typed AIMessage transport")

    last_message = messages[-1]
    if not isinstance(last_message, AIMessage):
        raise WorkerDispatchError("Tool authorization requires typed AIMessage transport")

    tool_calls = getattr(last_message, "tool_calls", None)
    if not isinstance(tool_calls, list) or len(tool_calls) != 1:
        raise WorkerDispatchError("Tool authorization requires exactly one tool call")

    first_call = tool_calls[0]
    if not isinstance(first_call, dict):
        raise WorkerDispatchError("Tool authorization requires structured tool-call transport")
    call_arguments = first_call.get("args")
    authorized_arguments = pending_tool_request.arguments
    async_correlation = {
        key: authorized_arguments[key]
        for key in ("prompt_id", "client_id")
        if key in authorized_arguments
    }
    authorized_source_arguments = {
        key: value
        for key, value in authorized_arguments.items()
        if key not in async_correlation
    }
    arguments_match = call_arguments == authorized_arguments or (
        len(async_correlation) == 2 and call_arguments == authorized_source_arguments
    )
    if (
        first_call.get("id") != pending_tool_request.request_id
        or first_call.get("name") != pending_tool_request.tool_name
        or not arguments_match
    ):
        raise WorkerDispatchError(
            "Tool transport does not match authorized ToolRequest: "
            f"call_id={first_call.get('id')!r} request_id={pending_tool_request.request_id!r} "
            f"call_name={first_call.get('name')!r} request_name={pending_tool_request.tool_name!r} "
            f"call_args={call_arguments!r} request_args={authorized_arguments!r}"
        )
    if call_arguments == authorized_arguments:
        return state

    effective_call = dict(first_call)
    effective_call["args"] = dict(authorized_arguments)
    effective_message = last_message.model_copy(update={"tool_calls": [effective_call]})
    return {**state, "messages": [*messages[:-1], effective_message]}


def _wrap_tool_node_for_protocol_request_id(tool_node: Any) -> StateNodeCallable:
    def _tool_node_adapter(state: AgentState) -> Any:
        transport_state = _build_tool_transport_state(state)
        status = current_live_status()
        if status is not None:
            request = state.get("execution_state")
            request = getattr(getattr(request, "protocol_visible", None), "pending_tool_request", None)
            if request is not None:
                status.update_tool_request(request)
            else:
                status.update_tool("tool")
        return _invoke_state_node(tool_node, transport_state)

    return _tool_node_adapter


def build_app(
    workspace_dir: str = "workspace",
    model: str = "gpt-oss:20b",
    model_planner: str = "gpt-oss:20b",
    model_verifier: str = "gpt-oss:20b",
    knowledge_dir: str = "knowledge",
    embedding_model: str = "nomic-embed-text",
    rag_top_k: int = 4,
    rag_factory: RAGFactory = _default_rag_factory,
    tool_list_factory: ToolListFactory = _default_tool_list_factory,
    chat_model_factory: ChatModelFactory = _default_chat_model_factory,
    graph_nodes_factory: Callable[..., tuple[Any, Any, Any, Any]] = create_graph_nodes,
    tool_node_factory: Callable[[list[Any]], Any] = ToolNode,
    project_root: Path | None = None,
    show_raw_llm: bool = False,
    checkpointer_factory: Callable[[], Any] = InMemorySaver,
    gpu_resource_policy: GpuResourcePolicy | None = None,
    gpu_resource_coordinator: GpuResourceCoordinator | None = None,
    sql_datasource=None,
    rag_init: str = "lazy",
    enable_compute_python: bool = False,
    planner_catalog_format: str = "v0",
) -> CheckpointedGraphApp:
    app_root = project_root or Path(__file__).resolve().parents[1]
    workspace_root = Path(workspace_dir).resolve()
    workspace_root_str = str(workspace_root)
    knowledge_root = Path(knowledge_dir).resolve()

    if rag_init not in RAG_INIT_MODES:
        raise ValueError(f"Invalid rag_init: {rag_init!r}. Expected one of {RAG_INIT_MODES}")
    if rag_init == "disabled":
        rag_service = None
    elif rag_factory is _default_rag_factory:
        rag_service = _default_rag_factory(knowledge_root, embedding_model, rag_top_k, lazy=rag_init == "lazy")
    else:
        # Injected services retain their existing three-argument factory contract.
        rag_service = rag_factory(knowledge_root, embedding_model, rag_top_k)
    sap_system_prompt = _load_sap_system_prompt(app_root)

    resolved_gpu_policy = gpu_resource_policy or GpuResourcePolicy()
    resource_coordinator = gpu_resource_coordinator
    if resource_coordinator is None and resolved_gpu_policy.handoff_enabled:
        resource_coordinator = GpuResourceCoordinator(policy=resolved_gpu_policy)

    tools = _build_tools(
        tool_list_factory,
        workspace_root_str,
        str(knowledge_root),
        rag_service,
        model,
        resource_coordinator=resource_coordinator,
        sql_datasource=sql_datasource,
        enable_compute_python=enable_compute_python,
    )
    if rag_init == "disabled":
        tools = [tool for tool in tools if tool.name not in {"rag_search", "rag_refresh_index"}]
    # This registry contains the deployment's enabled selection, including any
    # injected factory filter. The full production inventory is not authority.
    tool_names = set(ToolRegistry.from_tools(tools).names)
    agent_system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        model=model,
        workspace_dir=workspace_root_str,
        knowledge_dir=str(knowledge_root),
    )

    planner_llm = chat_model_factory(model_planner, 0)
    planner_llm.reasoning = False
    brain_llm = chat_model_factory(model, 0)
    brain_llm.reasoning = False
    verifier_llm = chat_model_factory(model_verifier, 0)

    direct_tool_runtime = (
        SerializedToolRuntimePort(tools, require_structured=False)
        if tool_node_factory is ToolNode
        else None
    )
    worker_ports = GraphWorkerRuntimePorts(tool_runtime=direct_tool_runtime)
    controller_node, planner_node, brain_node, capture_tool_output_node = graph_nodes_factory(
        brain_llm=brain_llm,
        executable_tools=tools,
        planner_llm=planner_llm,
        verifier_llm=verifier_llm,
        rag_service=rag_service,
        rag_top_k=rag_top_k,
        agent_system_prompt=agent_system_prompt,
        sap_system_prompt=sap_system_prompt,
        tools_set=tool_names,
        show_raw_llm=show_raw_llm,
        worker_ports=worker_ports,
        **({"planner_catalog_format": planner_catalog_format} if planner_catalog_format != "v0" else {}),
    )

    resource_observer = (
        RuntimeGpuObserver(policy=resolved_gpu_policy)
        if resolved_gpu_policy.telemetry_enabled
        else None
    )

    workflow = StateGraph(AgentState)
    wrapped_tool_node = _wrap_tool_node_for_protocol_request_id(tool_node_factory(tools))
    worker_ports.bind_nodes(
        planner=planner_node,
        brain=brain_node,
        tool=wrapped_tool_node,
        capture=capture_tool_output_node,
    )
    if getattr(controller_node, "_portable_dispatch", False):
        _register_state_node(
            workflow,
            "controller",
            controller_node,
            resource_observer=resource_observer,
        )
        workflow.set_entry_point("controller")

        def route_portable_turn(state):
            destination = route_after_controller(state)
            return END if destination == END else "controller"

        workflow.add_conditional_edges("controller", route_portable_turn)
    else:
        # Injected topology factories remain a test/integration compatibility
        # surface. Production normal execution uses the thinned branch above.
        _register_state_node(
            workflow,
            "planner",
            planner_node,
            resource_observer=resource_observer,
        )
        _register_state_node(
            workflow,
            "controller",
            controller_node,
            resource_observer=resource_observer,
        )
        _register_state_node(
            workflow,
            "brain",
            brain_node,
            resource_observer=resource_observer,
        )
        _register_state_node(
            workflow,
            "tools",
            wrapped_tool_node,
            resource_observer=resource_observer,
        )
        _register_state_node(
            workflow,
            "capture_tool_output",
            capture_tool_output_node,
            resource_observer=resource_observer,
        )
        

        workflow.set_entry_point("controller")
        workflow.add_edge("planner", "controller")
        workflow.add_conditional_edges("controller", route_after_controller)
        workflow.add_edge("tools", "capture_tool_output")
        workflow.add_edge("capture_tool_output", "controller")
        workflow.add_edge("brain", "controller")

    compiled_graph = workflow.compile(
        checkpointer=checkpointer_factory(),
    )
    resume_adapter = LangGraphAsyncResumeAdapter(compiled_graph, controller_node)
    async_runtime = LocalAsyncPollingRuntime(
        compiled_graph=compiled_graph,
        tools=tools,
        resource_observer=resource_observer,
        resource_coordinator=resource_coordinator,
        portable_runtime=getattr(controller_node, "_portable_runtime", None),
        resume_adapter=resume_adapter,
    )
    return CheckpointedGraphApp(
        compiled_graph=compiled_graph,
        async_runtime=async_runtime,
    )
