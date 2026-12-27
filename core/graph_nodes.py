from functools import partial

from langchain_ollama import ChatOllama

from core.graph_brain import create_brain_node
from core.graph_capture import create_capture_tool_output_node
from core.graph_controller import create_controller_node
from core.finalizer import Finalizer
from core.finalizer_provider import LangChainFinalAnswerRenderer
from core.completion import CompletionService
from core.completion_providers.filesystem import FileReadCollectionProvider, PROVIDER_ID
from core.graph_planner import create_planner_node
from core.protocol.models import PlanningCapabilities

from core.rag import WorkspaceRAG
from core.shadow_verifier import ShadowEvidenceVerifier
from tools.registry import ToolRegistry, get_tool_argument_schema

def create_graph_nodes(
    *,
    brain_llm: ChatOllama,
    executable_tools,
    planner_llm: ChatOllama,
    verifier_llm: ChatOllama,
    rag_service: WorkspaceRAG | None,
    rag_top_k: int,
    agent_system_prompt: str,
    sap_system_prompt: str | None,
    tools_set: set[str],
    show_raw_llm: bool,
    worker_ports=None,
    planner_catalog_format: str = "v0",
):
    # Validate the supplied Controller ceiling without expanding it to inventory.
    registry = ToolRegistry.from_tools(executable_tools)
    registry.resolve(tools_set)
    controller_node = create_controller_node(
        planning_capabilities=PlanningCapabilities(available_tools=tuple(sorted(tools_set))),
        argument_schema_for=partial(get_tool_argument_schema, registry=registry),
        completion_service=CompletionService({
            PROVIDER_ID: FileReadCollectionProvider(),
        }),
        finalizer=Finalizer(answer_renderer=LangChainFinalAnswerRenderer(
            llm=brain_llm, show_raw_llm=show_raw_llm,
        ), show_raw_llm=show_raw_llm), worker_ports=worker_ports,
        shadow_verifier=ShadowEvidenceVerifier.for_ollama(verifier_llm),
    )
    
    planner_node = create_planner_node(
        planner_llm=planner_llm,
        planner_catalog_format=planner_catalog_format,
        show_raw_llm=show_raw_llm,
        rag_service=rag_service,
        rag_top_k=rag_top_k,
    )
    capture_tool_output_node = create_capture_tool_output_node()

    brain_node = create_brain_node(
        brain_llm=brain_llm,
        executable_tools=executable_tools,
        agent_system_prompt=agent_system_prompt,
        show_raw_llm=show_raw_llm,
    )

    return controller_node, planner_node, brain_node, capture_tool_output_node
