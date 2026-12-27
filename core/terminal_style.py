"""Small, optional ANSI presentation helpers for local terminal commands."""

import os

from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.color_depth import ColorDepth

from core.logging.console import paint, strip_ansi


class TerminalStyle:
    def __init__(self, output):
        self.enabled = (
            'NO_COLOR' not in os.environ and os.getenv('TERM') != 'dumb'
            and not isinstance(output, DummyOutput)
            and output.get_default_color_depth() != ColorDepth.DEPTH_1_BIT
        )

    def paint(self, text: str, role: str) -> str:
        return paint(text, role, enabled=self.enabled)

    def summary(self, heading: str, rows: list[tuple[str, object]]) -> str:
        width = max((len(label) for label, _ in rows), default=0)
        lines = [self.paint(heading, 'heading')]
        for label, value in rows:
            # Metadata is single-line, never terminal control input.
            value = ' '.join(strip_ansi(str(value)).split())
            lines.append(f"  {self.paint(label.ljust(width), 'muted')}  {value}")
        return '\n'.join(lines) + '\n'
