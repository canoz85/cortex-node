"""Shared transcript styling without requiring prompt_toolkit in plain mode."""

import os
import re
import sys

COLORS = {"heading": "94", "success": "92", "warning": "93",
          "error": "91", "muted": "90"}

_ESCAPES = re.compile(
    r'(?:\x1b\][^\x07\x1b]*(?:\x07|\x1b\\))'
    r'|(?:\x1b[P^_X].*?\x1b\\)'
    r'|(?:(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~])'
    r'|(?:\x1b[ -/]*[@-~])', re.DOTALL,
)


def strip_ansi(text: str) -> str:
    return _ESCAPES.sub('', text)


def paint(text: str, role: str, *, enabled: bool | None = None) -> str:
    text = strip_ansi(str(text))
    if enabled is None:
        enabled = getattr(sys.stdout, "transcript_color", None)
        if enabled is None:
            enabled = sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb"
    return f"\x1b[{COLORS[role]}m{text}\x1b[0m" if enabled else text
