"""LangChain transport for Planner proposal generation."""

from collections.abc import Mapping
from copy import copy

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from core.planner.prompt import PlannerMessage
from core.planner.contract import (
    MAX_PLANNER_GENERATION_TOKENS, PLANNER_LENGTH_DIAGNOSTIC,
    PlannerInvalidOutputError, PlannerProposal, authorized_planner_schema,
)
from core.planner.feedback import INVALID_STEP_KIND
from core.planner.validation import MAX_PROPOSED_STEPS, EXACT_PRODUCER_REQUIRED, INVALID_COLLECTION_TARGET
from core.debug import log_llm_exchange
from core.logging.live_status import add_response_usage
from core.logging.live_status import current_live_status


def _step_schema_diagnostic(issues: list[dict]) -> str | None:
    """Select defects from the matching step variant, ignoring other union branches."""
    branches = {}
    for issue in issues:
        location = issue["loc"]
        if len(location) < 3 or location[0] != "steps" or not isinstance(location[1], int):
            continue
        branch = location[2] if location[2] in {"SemanticStep", "ExactTargetStep", "ExactUnscopedStep"} else "SemanticStep"
        field_index = 3 if location[2] == branch else 2
        if len(location) > field_index:
            branches.setdefault(location[1], {}).setdefault(branch, []).append((location[field_index], issue["type"]))
    if not branches:
        return None
    index = min(branches)
    matching = {name: defects for name, defects in branches[index].items()
                if all(field != "deliverable_kind" for field, _ in defects)}
    if not matching:
        reason = INVALID_STEP_KIND
    else:
        # The correct exact branch is the one whose producer belongs to its enum.
        branch = min(matching, key=lambda name: (
            any(field == "primary_tool" for field, _ in matching[name]), len(matching[name]),
        ))
        fields = {field for field, _ in matching[branch]}
        types = {kind for _, kind in matching[branch]}
        if "primary_tool" in fields:
            reason = (EXACT_PRODUCER_REQUIRED if branch != "SemanticStep" else
                      "primary_tool must be one of the currently authorized tools")
        elif "collection_target" in fields:
            reason = INVALID_COLLECTION_TARGET
        elif "missing" in types:
            reason = "Planner proposal is missing required fields"
        elif types & {"string_too_short", "string_type"}:
            reason = "Required Planner semantic fields must be non-empty strings"
        elif "extra_forbidden" in types:
            reason = "Planner proposal contains unsupported fields"
        else:
            reason = "Planner output did not match the required proposal schema."
    return f"Step {index + 1}: {reason}"


def _schema_diagnostic(issues: list[dict]) -> str:
    if issues:
        step_diagnostic = _step_schema_diagnostic(issues)
        if step_diagnostic is not None:
            return step_diagnostic
        for issue in issues:
            location = issue["loc"]
            if location == ("steps",) and issue["type"] == "too_long":
                if issue.get("ctx", {}).get("max_length") == 0:
                    return "No executable steps are allowed without authorized tools"
                return f"PLAN_PROPOSED exceeds the {MAX_PROPOSED_STEPS}-step limit"
            if location and location[-1] == "primary_tool" and issue["type"] == "literal_error":
                return "primary_tool must be one of the currently authorized tools"
            if issue["type"] == "missing":
                return "Planner proposal is missing required fields"
            if issue["type"] in {"string_too_short", "string_type"}:
                return "Required Planner semantic fields must be non-empty strings"
            if issue["type"] == "extra_forbidden":
                return "Planner proposal contains unsupported fields"
    return "Planner output did not match the required proposal schema."


def _invalid_schema_output(error: Exception) -> PlannerInvalidOutputError:
    validation = error.__cause__ if isinstance(error, OutputParserException) else error
    issues = validation.errors(include_input=False, include_url=False) if isinstance(validation, ValidationError) else []
    preserve_info = any(issue["type"] == "planner_info_route" for issue in issues)
    return PlannerInvalidOutputError(_schema_diagnostic(issues), preserve_info_route=preserve_info)


def _extract_planner_proposal(exchange, proposal_schema=PlannerProposal) -> PlannerProposal:
    value = exchange
    if isinstance(exchange, dict) and "raw" in exchange and "parsed" in exchange:
        raw = exchange["raw"]
        metadata = (raw.get("response_metadata") if isinstance(raw, Mapping)
                    else getattr(raw, "response_metadata", None)) or {}
        # A parser can repair incomplete JSON even after a length stop.
        if metadata.get("done_reason") == "length" or metadata.get("finish_reason") == "length":
            raise PlannerInvalidOutputError(PLANNER_LENGTH_DIAGNOSTIC)
        value = exchange["parsed"]
        if value is None:
            error = exchange.get("parsing_error")
            if error is not None:
                raise _invalid_schema_output(error) from error
            raise PlannerInvalidOutputError("Planner structured output contained no valid proposal")

    if isinstance(value, proposal_schema):
        return value
    # Scripted transports may return a generic proposal or a mapping.
    return proposal_schema.model_validate(value.model_dump() if isinstance(value, PlannerProposal) else value)


class LangChainPlannerProvider:
    def __init__(self, *, planner_llm, show_raw_llm: bool = False):
        # Apply the Planner generation budget without changing the shared model.
        self.planner_llm = copy(planner_llm)
        self.planner_llm.num_predict = MAX_PLANNER_GENERATION_TOKENS
        self.show_raw_llm = show_raw_llm

    def generate(
        self,
        messages: tuple[PlannerMessage, ...],
    ) -> PlannerProposal:
        header = messages[0]
        status = current_live_status()
        if status is not None:
            attempt = header.attempt
            if attempt and attempt > 1:
                previous = status.snapshot()
                if previous.stage != "planner" or not previous.detail.startswith(f"retry {attempt}/"):
                    status.update("planner", f"retry {attempt}")
            else:
                status.update("planner", "planning")
        provider_messages = [
            (
                HumanMessage(content=message.content)
                if message.role == "human"
                else SystemMessage(content=message.content)
            )
            for message in messages
        ]

        try:
            proposal_schema = authorized_planner_schema(
                header.available_tools,
                max_steps=MAX_PROPOSED_STEPS,
                historical_refs=tuple(source.ref for source in header.history_sources),
                revising=header.revising,
            )
            structured = self.planner_llm.with_structured_output(
                proposal_schema, method="json_schema", include_raw=True,
            )
            exchange = structured.invoke(provider_messages)
            add_response_usage(exchange, worker="planner")

            raw = exchange.get("raw") if isinstance(exchange, dict) else exchange
            log_llm_exchange(
                worker="planner",
                operation="plan",
                messages=provider_messages,
                response=raw,
                execution_id=header.execution_id,
                enabled=self.show_raw_llm,
                history_sources=header.history_sources,
                proposal=exchange.get("parsed", exchange) if isinstance(exchange, dict) else exchange,
                invocation={
                    "num_predict": MAX_PLANNER_GENERATION_TOKENS,
                    "attempt": header.attempt,
                },
            )

            return _extract_planner_proposal(exchange, proposal_schema)

        except (ValidationError, OutputParserException) as exc:
            raise _invalid_schema_output(exc) from exc
