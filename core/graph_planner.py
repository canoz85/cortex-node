"""Thin LangGraph adapter for the Planner service."""

from core.graph_authorization import require_planner_authorization
from core.graph_context import retrieval_message
from core.planner import PlannerService
from core.planner_provider import LangChainPlannerProvider
from core.state import AgentState


def create_planner_node(
    *,
    planner_llm=None,
    rag_service,
    rag_top_k: int,
    show_raw_llm: bool = False,
    planner_service: PlannerService | None = None,
    planner_catalog_format: str = "v0",
):
    service = planner_service or PlannerService(
        catalog_format=planner_catalog_format,
        provider=LangChainPlannerProvider(
            planner_llm=planner_llm,
            show_raw_llm=show_raw_llm,
        ),
        show_raw_llm=show_raw_llm,
    )

    def planner_node(state: AgentState):
        authorized_request = require_planner_authorization(state)
        retrieval_messages = []

        def retrieve(user_request: str) -> tuple[str, ...]:
            messages = retrieval_message(
                rag_service,
                user_request,
                rag_top_k,
            )
            retrieval_messages.extend(messages)

            return tuple(
                message.content
                for message in messages
            )

        result = service.run(
            authorized_request,
            retrieve=retrieve,
        )

        return {
            "planner_result": result,
            "retrieval_messages": retrieval_messages,
        }

    return planner_node
