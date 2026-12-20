# core/logging/formatter.py

from __future__ import annotations

import textwrap

from langchain_core.messages import BaseMessage

from core.graph_messages import normalize_message_content
from core.logging.console import paint, strip_ansi
from core.protocol.models import ToolResult
from core.tool_output import parse_tool_output


MAX_DEFAULT_TOOL_RESULT_CHARS = 500


def _compact_tool_message(message: str) -> str:
    text = " ".join(message.split())
    if len(text) <= MAX_DEFAULT_TOOL_RESULT_CHARS:
        return text
    return text[:MAX_DEFAULT_TOOL_RESULT_CHARS].rstrip() + "..."


def format_ai_message(message: BaseMessage | None) -> str:
    """Return normalized AI message text."""
    if message is None:
        return ""

    return normalize_message_content(message)


def format_planner_plan(planner_result) -> str:
    """Return planner text for console rendering."""
    if planner_result is None:
        return ""

    if planner_result.proposed_plan is not None:
        return planner_result.proposed_plan.objective

    return planner_result.message


def format_accepted_plan(plan, *, width: int = 80) -> str:
    """Render accepted steps with descriptions aligned under their titles."""
    if plan is None:
        return ""

    lines: list[str] = []
    for index, step in enumerate(plan.steps, start=1):
        prefix = f"  {index}. "
        tool = f"  ({step.primary_tool})" if step.primary_tool else ""
        lines.append(strip_ansi(f"{prefix}{step.title}{tool}"))
        description = strip_ansi(step.description).strip()
        if description:
            wrapped = "\n".join(
                textwrap.fill(line, width=max(1, width - len(prefix)))
                for line in description.splitlines()
            )
            lines.append(paint(textwrap.indent(wrapped, " " * len(prefix)), "muted"))
    return "\n".join(lines)


def format_tool_call_preview(message: BaseMessage | None) -> str:
    """Return a readable tool-call preview."""
    if message is None:
        return ""

    tool_calls = list(getattr(message, "tool_calls", None) or [])

    if not tool_calls:
        return normalize_message_content(message)

    lines: list[str] = []

    for tool_call in tool_calls:
        name = tool_call.get("name", "<unknown>")
        args = tool_call.get("args", {})

        #lines.append(f"Calling {name} with {args}")
        lines.append(f"Calling {name}")


    return "\n".join(lines)


def format_tool_result(tool_result: ToolResult | str | None) -> str:
    """Return one bounded console line with an explicit result status."""

    if tool_result is None:
        return ""

    parsed = tool_result if isinstance(tool_result, ToolResult) else parse_tool_output(tool_result)
    if parsed is None:
        return "UNKNOWN — Result status unavailable."
    status = paint("OK", "success") if parsed.success else paint("FAIL", "error")
    message = _compact_tool_message(strip_ansi(parsed.message))
    return f"{status} — {message or ('Completed.' if parsed.success else 'Failed.')}"
