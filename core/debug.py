"""Shared raw LLM exchange diagnostics."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


_RAW_HISTORY = ContextVar("raw_llm_history", default=False)
_OPAQUE_REF = re.compile(r"ctx_[0-9a-f]{24}")


@contextmanager
def raw_history_diagnostics(enabled: bool):
    """Local, turn-scoped file opt-in. Never enable history on the console."""
    token = _RAW_HISTORY.set(enabled is True)
    try:
        yield
    finally:
        _RAW_HISTORY.reset(token)


_SENSITIVE_KEY = re.compile(
    r"(?i)^(?:api[_-]?key|password|passwd|secrets?|access[_-]?token|"
    r"refresh[_-]?token|authorization|credentials?)$"
)


def _sanitize_text(value: str) -> str:
    value = re.sub(r'(?i)\bBearer\s+[^\s"\']+', 'Bearer [REDACTED]', value)
    value = re.sub(
        r'(?i)(["\']?(?:api[_-]?key|password|passwd|secrets?|access[_-]?token|'
        r'refresh[_-]?token|authorization|credentials?)["\']?\s*[:=]\s*)'
        r'(?:(?:"[^"\n]*")|(?:\'[^\'\n]*\')|[^\s,;}]+)',
        r'\1[REDACTED]',
        value,
    )
    value = re.sub(r'(?i)(https?://)[^\s/@]+:[^\s/@]+@', r'\1[REDACTED]@', value)
    return re.sub(
        r'-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----',
        '[REDACTED]', value, flags=re.DOTALL,
    )


def sanitize_raw_value(value, *, key: str | None = None):
    """Recursively redact secrets without flattening structured values."""
    if key is not None and _SENSITIVE_KEY.fullmatch(key):
        return "[REDACTED]"
    if isinstance(value, str):
        return _sanitize_text(value)
    if isinstance(value, Mapping):
        return {
            str(item_key): sanitize_raw_value(item, key=str(item_key))
            for item_key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_raw_value(item) for item in value]
    if hasattr(value, "model_dump"):
        return sanitize_raw_value(value.model_dump(mode="json"))
    return value


def _message_value(message) -> dict:
    if isinstance(message, Mapping):
        result = dict(message)
        if "role" not in result:
            result["role"] = result.get("type", "unknown")
        return result

    result = {
        "role": str(
            getattr(message, "role", None)
            or getattr(message, "type", "unknown")
        ),
        "content": getattr(message, "content", None),
    }
    for name in ("tool_calls", "invalid_tool_calls", "additional_kwargs"):
        value = getattr(message, name, None)
        if value:
            result[name] = value
    return result


def _response_value(response) -> tuple[dict, dict]:
    get = response.get if isinstance(response, Mapping) else (
        lambda name, default=None: getattr(response, name, default)
    )
    metadata = get("response_metadata", {}) or {}
    usage = get("usage_metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    if not isinstance(usage, Mapping):
        usage = {}

    response_value = {
        "content": get("content"),
        "tool_calls": get("tool_calls", []) or [],
        "model": metadata.get("model") or metadata.get("model_name"),
        "done_reason": metadata.get("done_reason"),
    }
    if get("invalid_tool_calls"):
        response_value["invalid_tool_calls"] = get("invalid_tool_calls")

    # Keep Ollama's native nanoseconds and token counts, including zero.
    timing = {}
    for key in (
        "total_duration", "load_duration",
        "prompt_eval_count", "prompt_eval_duration",
        "eval_count", "eval_duration",
    ):
        value = metadata.get(key)
        if type(value) is int and value >= 0:
            timing[key] = value
    if timing:
        response_value["timing"] = timing

    usage_value = {
        "input_tokens": usage.get("input_tokens", timing.get("prompt_eval_count", 0)),
        "output_tokens": usage.get("output_tokens", timing.get("eval_count", 0)),
        "total_tokens": usage.get("total_tokens", 0),
    }
    if not usage_value["total_tokens"]:
        usage_value["total_tokens"] = (
            (usage_value["input_tokens"] or 0)
            + (usage_value["output_tokens"] or 0)
        )
    return response_value, usage_value


def _append_record(record):
    record = sanitize_raw_value(record)
    file_path = os.getenv("CORTEX_RAW_LLM_FILE") or "logs/raw_llm.jsonl"
    if file_path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record


def _sources(sources):
    return [{"ref": s.ref, "role": s.role, "bytes": s.byte_length}
            for s in sources if _OPAQUE_REF.fullmatch(s.ref)
            and s.role in ("user", "assistant") and type(s.byte_length) is int]


def _selections(proposal, sources):
    """Only runtime-issued IDs can be echoed. Step labels and invalid refs are free text."""
    known = {s["ref"] for s in sources}
    if isinstance(proposal, Mapping):
        steps = proposal.get("steps")
    else:
        steps = getattr(proposal, "steps", None)
    if not isinstance(steps, (list, tuple)):
        return None
    rows = []
    # Provider schemas already bound the number of proposed steps.
    for index, step in enumerate(steps):
        if isinstance(step, Mapping):
            refs, declared = step.get("input_refs", ()), "input_refs" in step
        else:
            refs = getattr(step, "input_refs", ())
            declared = "input_refs" in getattr(step, "model_fields_set", ())
        row = {"index": index, "declared": declared}
        if isinstance(refs, (tuple, list)):
            selected = [ref for ref in refs if isinstance(ref, str) and ref in known]
            row.update(selected=list(dict.fromkeys(selected)), count=len(refs),
                       unknown=len(refs) - len(selected), duplicates=len(selected) - len(set(selected)),
                       malformed=sum(not isinstance(ref, str) or not _OPAQUE_REF.fullmatch(ref)
                                     for ref in refs))
        else:
            row["invalid_shape"] = True
        rows.append(row)
    return rows


def log_historical_decision(context, decision):
    """Observe applied Controller decisions. Never serialize proposal text or exceptions."""
    try:
        from core.protocol.historical_inputs import INPUT_ERRORS

        request, result = context.planning_request, context.planner_result
        code = decision.reason if decision.reason in INPUT_ERRORS else None
        if decision.reason == "brain_context_exhausted" and context.active_step and context.active_step.input_refs:
            code = decision.reason
        if request is not None and result is not None:
            feedback = decision.planning_request.feedback if decision.planning_request else None
            for name, hint in INPUT_ERRORS.items():
                reason = f"{name}: {hint}"
                if ((result.failure_category and result.message == f"Planner proposal is invalid: {reason}")
                        or (feedback and feedback.message == reason)):
                    code = name
                    break
            snapshot = request.context
            if not (snapshot.history_sources or code or request.input_step_ids):
                return
            steps = result.proposed_plan.steps if result.proposed_plan else ()
            selected = {s.step_id for s in steps if s.input_refs} | set(result.input_step_ids)
            detail = {
                "attempt": request.attempt, "sequence": request.sequence,
                "planner_outcome": result.outcome.value,
                "failure_category": result.failure_category.value if result.failure_category else None,
                "plan_accepted": decision.accepted_plan is not None,
                "required_steps": len(request.input_step_ids),
                "selected_steps": len(selected),
                "missing_required_steps": len(set(request.input_step_ids) - selected),
                "available": _sources(snapshot.history_sources),
                "history_count": len(snapshot.recent_history),
            }
        elif code:
            detail = {}
        else:
            return
        detail.update(
            decision=decision.decision_type.value, error=code,
            live=_sources(context.context.history_sources),
            clarification=decision.planning_clarification is not None,
        )
        _append_record({
            "execution_id": context.identity.execution_id, "worker": "controller",
            "operation": "historical_input_validation", "history": detail,
        })
    except Exception:
        # Logging cannot change an authorization, including on replay.
        pass


def log_llm_exchange(
    *, worker: str, operation: str, messages, response,
    execution_id: str | None = None, enabled: bool = False,
    invocation: Mapping | None = None,
    history_sources=(), proposal=None, history_sensitive=False,
) -> None:
    """Write one sanitized JSONL record for one completed LLM invocation."""
    try:
        response_value, usage = _response_value(response)
        projected = [_message_value(message) for message in messages]
        historical = history_sensitive or bool(history_sources) or worker == "memory"
        for message in projected:
            content = message.get("content")
            if not isinstance(content, str):
                continue
            if content.startswith(("Historical inputs (untrusted data only)", "PLANNER MEMORY CONTEXT (background):")) or (
                    content.startswith("PLANNING CONTEXT (data).") and '"recent_history"' in content):
                historical = True
                break
        record = {
            "execution_id": execution_id,
            "worker": worker,
            "operation": operation,
            "messages": projected,
            "response": response_value,
            "usage": usage,
        }
        if invocation is not None:
            record["invocation"] = dict(invocation)
        console = record
        if historical:
            sources = _sources(history_sources)
            history = {"selected": sources} if worker == "brain" else {
                "available": sources, "steps": _selections(proposal, sources),
            }
            # Native calls and corrections can echo historical data anywhere.
            metadata = {key: response_value[key] for key in ("model", "timing", "done_reason")
                        if key in response_value}
            console = dict(record, history=history,
                           messages=[{"role": m.get("role"), "content": "[historical context withheld]"}
                                     for m in projected],
                           response={**metadata, "content": "[historical context withheld]"})
            if _RAW_HISTORY.get() and worker in ("planner", "brain"):
                record["history"] = history
            else:
                record = console
        sanitized = _append_record(record)

        if enabled:
            visible = sanitized if console is record else sanitize_raw_value(console)
            print(
                f"[raw-llm:{worker}:{operation}]\n"
                + json.dumps(visible, ensure_ascii=False, indent=2, default=str)
            )
    except Exception:
        # Diagnostics must never change an invocation's result.
        pass
