"""Recognize and decode textual calls for the native validation path."""

import json
import logging
import re
from copy import copy

from core.brain.contract import _LIFECYCLE_PARAMETERS


logger = logging.getLogger("core.brain_provider")
_MAX_TEXTUAL_LIFECYCLE_CHARS = 16_384


def _reject_constant(value):
    raise ValueError("Non-JSON constant")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


_STRICT_JSON = json.JSONDecoder(parse_constant=_reject_constant, object_pairs_hook=_unique_object)


def _recover_textual_call(raw, authorized_tools: dict[str, object], lifecycle=None):
    """Adapt one exact textual bound action; leave validation to the native path."""
    content = getattr(raw, "content", None)
    if (getattr(raw, "tool_calls", None) or getattr(raw, "invalid_tool_calls", None)
            or not isinstance(content, str) or not content):
        return raw
    parsed = (_parse_colon_lifecycle_call(content)
              or _parse_textual_lifecycle_call(content, lifecycle)
              or _parse_unquoted_key_lifecycle_call(content))
    if parsed is not None:
        return _make_textual_call(raw, *parsed)
    match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*\})", content, re.DOTALL)
    if match is None:
        return raw
    name, encoded = match.groups()
    bound_names = set(authorized_tools) | _LIFECYCLE_PARAMETERS.keys()
    if name not in bound_names:
        return raw

    try:
        arguments = _STRICT_JSON.decode(encoded)
        # Reject overflow to non-finite floats as well as NaN/Infinity tokens.
        json.dumps(arguments, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return raw
    return _make_textual_call(raw, name, arguments)


def _parse_colon_lifecycle_call(content: str) -> tuple[str, dict] | None:
    """Recover exactly one plain colon-style lifecycle outcome."""
    if len(content) > _MAX_TEXTUAL_LIFECYCLE_CHARS:
        return None
    match = re.fullmatch(
        r"\s*(brain_step_completed|brain_step_failed|brain_replan_requested)\s*:\s*(.*?)\s*",
        content, re.DOTALL,
    )
    if match is None:
        return None
    name, message = match.groups()
    message = message.strip()
    if not message:
        return None
    if re.search(
        r"(?:^|\n)\s*brain_(?:step_completed|step_failed|replan_requested)\s*:",
        message,
    ):
        return None
    if name == "brain_replan_requested":
        arguments = {"reason": message, "constraints": []}
    else:
        arguments = {"message": message}
    return name, arguments


def _recognizable_intended_action(raw, authorized_tools: dict[str, object]) -> str | None:
    """Identify a leading action label without interpreting prose as an action."""
    if getattr(raw, "invalid_tool_calls", None):
        return None
    content = getattr(raw, "content", None)
    if not isinstance(content, str):
        return None
    names = set(authorized_tools) | _LIFECYCLE_PARAMETERS.keys()
    match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?=[:({{\s])", content)
    if match is None or match.group(1) not in names:
        return None
    return match.group(1)


def _make_textual_call(raw, name: str, arguments: dict):
    canonical = copy(raw)
    canonical.content = ""
    canonical.tool_calls = [{"name": name, "args": arguments,
                             "id": "textual-recovery", "type": "tool_call"}]
    logger.debug("Brain textual-call recovery: recovered_from_text=True tool_call_name=%s", name)
    return canonical


def _parse_unquoted_key_lifecycle_call(content: str) -> tuple[str, dict] | None:
    """Parse one lifecycle action with bare keys and JSON values.

    Single bare identifiers are also accepted as string values. Schema and
    lifecycle argument validation remain the native normalization path's job.
    """
    text = content.strip()
    if len(text) > _MAX_TEXTUAL_LIFECYCLE_CHARS:
        return None
    head = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\{", text)
    if head is None or head.group(1) not in _LIFECYCLE_PARAMETERS:
        return None
    index = head.end()
    arguments = {}

    def skip_space(position):
        while position < len(text) and text[position].isspace():
            position += 1
        return position

    try:
        index = skip_space(index)
        if index < len(text) and text[index] == "}":
            index += 1
        else:
            while True:
                key = re.match(r"[A-Za-z_][A-Za-z0-9_]*", text[index:])
                if key is None or key.group() in arguments:
                    return None
                name = key.group()
                index = skip_space(index + key.end())
                if index >= len(text) or text[index] != ":":
                    return None
                index = skip_space(index + 1)
                try:
                    value, index = _STRICT_JSON.raw_decode(text, index)
                except json.JSONDecodeError:
                    bare = re.match(r"[A-Za-z_][A-Za-z0-9_]*", text[index:])
                    if bare is None or bare.group() in {"NaN", "Infinity"}:
                        return None
                    value = bare.group()
                    index += bare.end()
                arguments[name] = value
                index = skip_space(index)
                if index < len(text) and text[index] == "}":
                    index += 1
                    break
                if index >= len(text) or text[index] != ",":
                    return None
                index = skip_space(index + 1)
        if skip_space(index) != len(text):
            return None
        json.dumps(arguments, allow_nan=False)
        return head.group(1), arguments
    except (ValueError, TypeError, RecursionError):
        return None


def _parse_textual_lifecycle_call(content: str, lifecycle=None) -> tuple[str, dict] | None:
    """Parse one strict Python-style or Gemma-style lifecycle serialization."""
    text = content.strip()
    if len(text) > _MAX_TEXTUAL_LIFECYCLE_CHARS:
        return None
    head = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*([({])", text)
    if head is None:
        return None
    name = head.group(1)
    opening = head.group(2)
    schema = (lifecycle or _LIFECYCLE_PARAMETERS).get(name)
    if schema is None:
        return None

    closing, separator = ("}", ":") if opening == "{" else (")", "=")
    index = head.end()
    arguments = {}

    def skip_space(position):
        while position < len(text) and text[position].isspace():
            position += 1
        return position

    def parse_string(position):
        if opening == "{":
            delimiter = '<|"|>'
            if not text.startswith(delimiter, position):
                raise ValueError("Expected Gemma string delimiter")
            start = position + len(delimiter)
            end = text.find(delimiter, start)
            if end < 0:
                raise ValueError("Unclosed Gemma string delimiter")
            return text[start:end], end + len(delimiter)
        if position >= len(text) or text[position] not in "\"'":
            raise ValueError("Expected a quoted string literal")
        quote = text[position]
        index = position + 1
        value = []
        escapes = {"\\": "\\", "n": "\n", "r": "\r", "t": "\t", "'": "'", '"': '"'}
        while index < len(text):
            char = text[index]
            if char == quote:
                return "".join(value), index + 1
            if char == "\\":
                index += 1
                if index >= len(text) or text[index] not in escapes:
                    raise ValueError("Invalid string escape")
                value.append(escapes[text[index]])
            else:
                value.append(char)
            index += 1
        raise ValueError("Unclosed string literal")

    try:
        index = skip_space(index)
        if index < len(text) and text[index] == closing:
            index += 1
        else:
            while True:
                match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", text[index:])
                if match is None:
                    return None
                argument_name = match.group(1)
                index += match.end()
                if argument_name not in schema["properties"] or argument_name in arguments:
                    return None
                index = skip_space(index)
                if index >= len(text) or text[index] != separator:
                    return None
                index = skip_space(index + 1)

                if schema["properties"][argument_name]["type"] == "array":
                    if index >= len(text) or text[index] != "[":
                        return None
                    index = skip_space(index + 1)
                    values = []
                    if index < len(text) and text[index] == "]":
                        index += 1
                    else:
                        while True:
                            value, index = parse_string(index)
                            values.append(value)
                            if len(values) > 64:
                                return None
                            index = skip_space(index)
                            if index < len(text) and text[index] == "]":
                                index += 1
                                break
                            if index >= len(text) or text[index] != ",":
                                return None
                            index = skip_space(index + 1)
                    arguments[argument_name] = values
                else:
                    value, index = parse_string(index)
                    arguments[argument_name] = value

                index = skip_space(index)
                if index < len(text) and text[index] == closing:
                    index += 1
                    break
                if index >= len(text) or text[index] != ",":
                    return None
                index = skip_space(index + 1)

        index = skip_space(index)
        if index != len(text):
            return None
        if set(arguments) != set(schema["required"]):
            return None
        return name, arguments
    except (ValueError, TypeError, RecursionError):
        return None
