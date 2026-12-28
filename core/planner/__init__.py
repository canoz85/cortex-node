"""Framework-neutral Planner service for structured proposals."""

from collections.abc import Callable
from typing import Protocol

from core.planner.contract import PlannerInvalidOutputError, PlannerProposal
from core.planner.normalization import normalize_planner_proposal, planner_failure
from core.planner.validation import authorized_plan_tools, requested_methods
from core.protocol.models import PlanningRequest, PlannerResult
from core.protocol.enums import PlanningFailureCategory
from tools.registry import CapabilityMetadataError, planning_capability_projection
from core.planner.prompt import (
    PLANNER_CATALOG_FORMATS, PLANNER_SYSTEM_PROMPT, PlannerMessage, build_messages, planning_request_context,
)


class PlannerProvider(Protocol):
    def generate(self, messages: tuple[PlannerMessage, ...]) -> PlannerProposal:
        """Invoke once and return a structured proposal. Never retry."""
        ...


class PlannerService:
    def __init__(
        self,
        *,
        provider: PlannerProvider,
        show_raw_llm: bool = False,
        catalog_format: str = "v0",
    ):
        if catalog_format not in PLANNER_CATALOG_FORMATS:
            raise ValueError(f"Invalid planner_catalog_format: {catalog_format!r}. Expected one of {PLANNER_CATALOG_FORMATS}")
        self.catalog_format = catalog_format
        self.provider = provider
        if hasattr(provider, "show_raw_llm"):
            provider.show_raw_llm = show_raw_llm

    def run(
        self,
        planner_input: PlanningRequest,
        *,
        retrieve: Callable[[str], tuple[str, ...]] | None = None,
    ) -> PlannerResult:
        """Use only Controller-supplied context. Legacy retrieve callbacks are never invoked."""
        if not isinstance(planner_input, PlanningRequest):
            raise TypeError("PlannerService requires PlanningRequest")

        route = planner_input.planner_route
        authorized_tools = authorized_plan_tools(planner_input)
        methods = requested_methods(planner_input.context)
        unavailable = methods - authorized_tools
        if unavailable:
            return planner_failure(planner_input.request_id, PlanningFailureCategory.UNPLANNABLE,
                                   "Required method unavailable: " + ", ".join(sorted(unavailable)), route=route)

        try:
            capabilities = planning_capability_projection(authorized_tools)
        except CapabilityMetadataError as exc:
            return planner_failure(planner_input.request_id, PlanningFailureCategory.UNPLANNABLE,
                                   str(exc), route=route)

        messages = build_messages(planner_input, capabilities, self.catalog_format, methods)
        try:
            content = self.provider.generate(messages)
        except PlannerInvalidOutputError as exc:
            return planner_failure(
                planner_input.request_id,
                PlanningFailureCategory.INVALID_OUTPUT,
                f"Planner output is invalid ({type(exc).__name__}): {exc}",
                route=route or ("info" if exc.preserve_info_route else None),
            )
        except Exception as exc:
            return planner_failure(
                planner_input.request_id,
                PlanningFailureCategory.PROVIDER_FAILURE,
                f"Planner provider failed ({type(exc).__name__}): {exc}",
                route=route,
            )

        return normalize_planner_proposal(content, planner_input)
