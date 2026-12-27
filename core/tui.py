"""Optional terminal shell around the existing, synchronous turn callback."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import logging
from queue import Empty, SimpleQueue
import sys
import threading
import time
import math
from typing import Callable

from prompt_toolkit import Application
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.containers import VerticalAlign
from prompt_toolkit.widgets import Frame, TextArea
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.styles import DynamicStyle, Style
from prompt_toolkit.layout import HSplit, VSplit, Layout, Window

from core.logging.live_status import LiveStatus, TurnStopped, format_token_count
from core.terminal_style import TerminalStyle, strip_ansi
from core.tui_commands import LocalCommands

USE_SWEEP_BORDER = True

class _TUIApplication(Application):
    _observed_size = None
    _resize_at = 0.0

    def _on_resize(self) -> None:
        # Defer erasure to before_render, where the old screen is still available
        # to account for host reflow. The default handler erases it too early.
        self.invalidate()

    def _redraw(self, render_as_done: bool = False) -> None:
        if not render_as_done and self.is_running and not self._running_in_terminal:
            size = self.output.get_size()
            if self._observed_size is not None and size != self._observed_size:
                self._resize_at = time.monotonic()
            self._observed_size = size
            # The existing refresh timer retries. Avoid painting intermediate
            # widths while the host is still reflowing a resize drag.
            if time.monotonic() - self._resize_at < 0.15:
                return
        super()._redraw(render_as_done=render_as_done)


class TerminalStream(io.TextIOBase):
    """Batch console lines for safe printing above the editor on the UI thread."""

    def __init__(self):
        self.pending: SimpleQueue[str | Callable[[], None]] = SimpleQueue()
        self._buffer = ""
        self._lock = threading.RLock()

    @property
    def encoding(self):
        return "utf-8"

    def writable(self):
        return True

    def write(self, text: str) -> int:
        with self._lock:
            self._buffer += text
            if "\n" in self._buffer:
                complete, self._buffer = self._buffer.rsplit("\n", 1)
                self.pending.put(complete + "\n")
        return len(text)

    def flush(self):
        with self._lock:
            if self._buffer:
                self.pending.put(self._buffer)
                self._buffer = ""

    def enqueue_action(self, action: Callable[[], None]) -> None:
        # Keep partial output before the action, and later writes after it.
        with self._lock:
            self.flush()
            self.pending.put(action)

    def take(self) -> list[str | Callable[[], None]]:
        chunks = []
        while True:
            try:
                chunks.append(self.pending.get_nowait())
            except Empty:
                return chunks


class CortexTUI:
    """Normal terminal scrollback with a multiline editor and live status row."""

    def __init__(self, complete_turn: Callable[[str, LiveStatus], str], *,
                 vim_mode: bool = False, input=None, output=None, status_provider=None):
        self.complete_turn = complete_turn
        self.status_provider = status_provider
        self.latest_final_answer: str | None = None
        self._local_tasks: set[asyncio.Task] = set()
        self.running = False
        self.exit_when_idle = False
        self.last_outcome = "Ready"
        self.live_status: LiveStatus | None = None
        self.worker: asyncio.Task | None = None
        self._printer: asyncio.Task | None = None
        self._printer_running = False
        self._printing = False
        self._closing = False
        self._render_size = None
        self._editor_rows = 2
        self._blocked_until = 0.0
        self.editor = TextArea(
            multiline=True, height=lambda: self._editor_rows, wrap_lines=True,
            history=InMemoryHistory(), name="prompt", style="class:prompt-area",
        )
        bindings = KeyBindings()

        @bindings.add("f2", filter=has_focus(self.editor))
        @bindings.add("escape", "enter", filter=has_focus(self.editor))
        def submit(event):
            self.submit()

        @bindings.add("up", filter=has_focus(self.editor))
        def prompt_up(event):
            # Keep explicit Ctrl-Up/Down history separate from multiline movement.
            self.editor.buffer.cursor_up(count=event.arg)

        @bindings.add("down", filter=has_focus(self.editor))
        def prompt_down(event):
            self.editor.buffer.cursor_down(count=event.arg)

        @bindings.add("c-c")
        def clear_prompt(event):
            # This edits the draft only; it never cancels an authorized runtime turn.
            self.editor.buffer.reset()
            event.app.layout.focus(self.editor)

        @bindings.add("c-q")
        @bindings.add("c-d", filter=has_focus(self.editor) & Condition(lambda: not self.editor.text))
        def quit_shell(event):
            self.request_exit()

        prompt_container = (
            self._build_sweep_prompt()
            if USE_SWEEP_BORDER
            else self._build_pulse_prompt()
        )

        self.app = _TUIApplication(
            layout=Layout(HSplit([
                prompt_container,
                Window(FormattedTextControl(self.status_text), height=1),
            ], align=VerticalAlign.BOTTOM), focused_element=self.editor),
            key_bindings=bindings,
            editing_mode=EditingMode.VI if vim_mode else EditingMode.EMACS,
            full_screen=False, mouse_support=False, refresh_interval=0.05,
            erase_when_done=True, enable_page_navigation_bindings=False,
            style=DynamicStyle(self.tui_style),
            before_render=self._prepare_render,
            input=input, output=output,
        )
        self.stream = TerminalStream()
        self.command_style = TerminalStyle(self.app.output)
        self.stream.transcript_color = self.command_style.enabled
        self.commands = LocalCommands(self)

    def start_local_task(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._local_tasks.add(task)
        task.add_done_callback(self._local_tasks.discard)

    def _prepare_render(self, app: Application) -> None:
        size = app.output.get_size()
        self.stream.transcript_width = size.columns
        # Measure wrapped content once per frame, including the cursor cell.
        # PTK owns scrolling and cursor visibility beyond the available rows.
        limit = max(2, min(6, size.rows - 3))  # Two borders and the toolbar.
        rows = self.editor.control.preferred_height(
            width=max(1, size.columns - 2), max_available_height=limit,
            wrap_lines=True, get_line_prefix=None,
        )
        self._editor_rows = max(2, min(limit, rows or 2))
        previous_size = self._render_size
        self._render_size = size
        if (previous_size is not None and size != previous_size
                and app.renderer.last_rendered_screen is not None):
            self._rewind_reflowed_rows(app, previous_size, size)
            # Refresh can beat Application's resize polling (notably on Windows).
            # Reset at the old prompt origin before rendering the new dimensions,
            # using the same erase/request sequence as Application's resize path.
            # erase() clears only from that origin down, preserving scrollback.
            app.renderer.erase(leave_alternate_screen=False)
            if not app.is_done and not app.key_processor.input_queue:
                app.renderer.request_absolute_cursor_position()

    def _rewind_reflowed_rows(self, app, previous_size, size) -> None:
        # Windows/ConPTY reflows even hard-ended console rows on width shrink.
        # Its physical width includes the right-margin column that PTK reserves.
        get_info = getattr(app.output, "get_win32_screen_buffer_info", None)
        if size.columns >= previous_size.columns or get_info is None:
            return
        width = max(1, get_info().dwSize.X)
        screen = app.renderer.last_rendered_screen
        cursor = screen.get_cursor_position(self.editor.window)
        # Match PTK's painted width: layout-only styles (e.g. last-line on
        # bottom-alignment padding) do not paint or reflow trailing spaces.
        has_style = app.renderer._style_string_has_style
        extra_rows = cursor.x // width
        for y in range(cursor.y):
            used = max((x + max(1, cell.width)
                        for x, cell in screen.data_buffer[y].items()
                        if cell.char != " " or has_style[cell.style]), default=0)
            extra_rows += max(0, (used - 1) // width)
        # Only compensate for rows inside our previous prompt, never history.
        app.output.cursor_up(extra_rows)

    def _border_color(self, position: int, perimeter: int) -> str:
        if not self.running:
            return "#4b5563"

        head = int(time.monotonic() * 30) % perimeter
        distance = (position - head) % perimeter

        if distance <= 2:
            return "#dbeafe"
        if distance <= 5:
            return "#bfdbfe"
        if distance <= 9:
            return "#93c5fd"
        if distance <= 14:
            return "#60a5fa"
        if distance <= 20:
            return "#3b82f6"
        if distance <= 28:
            return "#2563eb"

        return "#4b5563"

    def _border_geometry(self):
        width = max(1, self.app.output.get_size().columns)
        height = self._editor_rows

        # Keep complete shortcuts on the border, leaving the toolbar for live metrics.
        label = "Draft" if self.running else "Prompt"
        hints = ["Ctrl+\u2191/\u2193 history"]
        if self.editor.text:
            hints.append("Ctrl+C clear draft")
        if self.running:
            hints.append("Enter newline" if self.editor.text else "/status")
        title = f" {label} " if width >= len(label) + 6 else ""
        for hint in hints:
            candidate = f"{title}\u00b7 {hint} "
            if get_cwidth(candidate) <= width - 4:
                title = candidate

        title_start = max(1, (width - len(title)) // 2)
        title_end = title_start + len(title)

        top_left_len = title_start
        top_right_len = width - title_end

        top_len = top_left_len + top_right_len

        right_start = top_len
        bottom_start = right_start + height
        left_start = bottom_start + width

        perimeter = left_start + height

        return {
            "width": width,
            "height": height,
            "title": title,
            "title_start": title_start,
            "title_end": title_end,
            "top_left_len": top_left_len,
            "top_right_len": top_right_len,
            "right_start": right_start,
            "bottom_start": bottom_start,
            "left_start": left_start,
            "perimeter": perimeter,
        }
        
    def _horizontal_border(self, top: bool):
        g = self._border_geometry()

        width = g["width"]
        title = g["title"]
        title_start = g["title_start"]
        title_end = g["title_end"]
        perimeter = g["perimeter"]

        fragments = []

        for x in range(width):
            in_title = top and title_start <= x < title_end

            if top:
                if x < title_start:
                    pos = x
                elif x >= title_end:
                    pos = title_start + (x - title_end)
                else:
                    pos = None
            else:
                pos = g["bottom_start"] + (width - 1 - x)

            if in_title:
                fragments.append(("fg:#9ca3af", title[x - title_start]))
                continue

            color = self._border_color(pos, perimeter)

            is_bright = color in {
                "#e0f2fe",
                "#bae6fd",
                "#7dd3fc",
            }

            if x == 0:
                char = "╔" if is_bright else ("╭" if top else "╰")
            elif x == width - 1:
                char = "╗" if is_bright else ("╮" if top else "╯")
            else:
                char = "═" if is_bright else "─"

            if is_bright:
                style = f"fg:{color} bold"
            else:
                style = f"fg:{color}"

            fragments.append((style, char))

        return fragments

    def _vertical_border_text(self, left: bool):
        g = self._border_geometry()

        fragments = []

        for row in range(g["height"]):
            if row > 0:
                fragments.append(("", "\n"))

            if left:
                pos = g["left_start"] + (g["height"] - 1 - row)
            else:
                pos = g["right_start"] + row

            color = self._border_color(pos, g["perimeter"])

            is_bright = color in {
                "#e0f2fe",
                "#bae6fd",
                "#7dd3fc",
            }

            char = "║" if is_bright else "│"

            if is_bright:
                style = f"fg:{color} bold"
            else:
                style = f"fg:{color}"

            fragments.append((style, char))

        return fragments
    
    def _build_sweep_prompt(self):
        left_border = Window(
            FormattedTextControl(
                lambda: self._vertical_border_text(left=True)
            ),
            width=1,
            height=lambda: self._editor_rows,
        )

        right_border = Window(
            FormattedTextControl(
                lambda: self._vertical_border_text(left=False)
            ),
            width=1,
            height=lambda: self._editor_rows,
        )

        top_border = Window(
            FormattedTextControl(
                lambda: self._horizontal_border(top=True)
            ),
            height=1,
        )

        bottom_border = Window(
            FormattedTextControl(
                lambda: self._horizontal_border(top=False)
            ),
            height=1,
        )

        return HSplit([
            top_border,
            VSplit([
                left_border,
                self.editor,
                right_border,
            ]),
            bottom_border,
        ])

    def _build_pulse_prompt(self):
        return Frame(
            self.editor,
            title="Prompt · Enter: newline · F2 / Alt-Enter: submit",
        )

    def tui_style(self) -> Style:
        if self.running:
            # 0.0 -> 1.0 -> 0.0 şeklinde yumuşak pulse
            pulse = (math.sin(time.monotonic() * 2.5) + 1.0) / 2.0

            dark = (37, 99, 235)
            light = (147, 197, 253)

            r = int(dark[0] + (light[0] - dark[0]) * pulse)
            g = int(dark[1] + (light[1] - dark[1]) * pulse)
            b = int(dark[2] + (light[2] - dark[2]) * pulse)

            frame_color = f"#{r:02x}{g:02x}{b:02x}"
        else:
            frame_color = "#6b7280"

        return Style.from_dict({
            "frame": f"fg:{frame_color}",
            "prompt-area": "bg:#24272e fg:#e5e7eb",
            "status-running": "fg:#22d3ee bold",
            "status-idle": "fg:#93c5fd",

        })

    @staticmethod
    def _fit_status(text: str, width: int, *, tail: bool = False) -> str:
        """Clip by terminal cells, keeping the filename end of a long target."""
        if width <= 0:
            return ""
        if get_cwidth(text) <= width:
            return text
        remaining = width - 1
        chars = []
        for char in reversed(text) if tail else text:
            remaining -= get_cwidth(char)
            if remaining < 0:
                break
            chars.append(char)
        return "\u2026" + "".join(reversed(chars)) if tail else "".join(chars) + "\u2026"

    def status_text(self) -> list[tuple[str, str]]:
        width = max(0, self.app.output.get_size().columns)
        mode = "Emacs"
        if self.app.editing_mode == EditingMode.VI:
            mode = f"Vi {self.app.vi_state.input_mode.name.lower()}"
        separator = " \u00b7 " if width >= 50 else " "
        gap = get_cwidth(separator)
        if not self.running:
            editing = bool(self.editor.text)
            parts = ["Exiting" if self.exit_when_idle else "Editing" if editing else "Ready"]
            send = "Alt+Enter/F2 send" if width >= 50 else "F2 send"
            hints = (send, "Enter newline", mode, "/help") if editing else (
                send, "/help", "Ctrl+Q quit", mode, "Enter newline"
            )
            for hint in hints:
                if get_cwidth(separator.join([*parts, hint])) <= width:
                    parts.append(hint)
        else:
            snap = self.live_status.snapshot()
            phase = {"planner": "Planner", "brain": "Brain", "finalizer": "Finalizer",
                     "memory": "Saving session", "controller": "Controller",
                     "async_wait": "Async wait"}.get(snap.stage, "Running")
            target = ""
            blocked = time.monotonic() < self._blocked_until
            if self.live_status.stop_requested.is_set():
                phase = "Stopping"
                blocked = True
            elif blocked:
                phase = "Busy - not sent" if width < 60 else "Busy - draft kept, send after this turn"
            elif snap.active_tool:
                phase = "Tool " + snap.active_tool
                target = snap.tool_target
            elif snap.stage == "async_wait":
                target = snap.detail
            elif snap.detail.startswith("retry "):
                phase += " " + snap.detail.partition(" \u00b7 ")[0]

            # Reserve elapsed time and recorded usage. Prioritize activity and
            # target over the step title, provider call count and editor mode.
            metrics = [f"{snap.elapsed_seconds:.1f}s"]
            if snap.total_tokens:
                metrics.append(format_token_count(snap.total_tokens))
            if self.exit_when_idle:
                metrics.insert(0, "Exit pending" if width >= 60 else "Exit")
            room = width - get_cwidth(separator.join(metrics)) - gap
            phase = " ".join(strip_ansi(phase).split())
            target = " ".join(strip_ansi(target).split())
            if target and room >= 12:
                reserve = min(9, get_cwidth(target), (room - gap) // 2)
                phase = self._fit_status(phase, room - gap - reserve)
                target = self._fit_status(target, room - gap - get_cwidth(phase), tail=True)
                parts = [phase, target]
            else:
                parts = [self._fit_status(phase, room)]
            room -= get_cwidth(separator.join(parts))
            step = ""
            if not blocked and snap.step_label and (
                snap.active_tool or snap.stage in {"brain", "controller", "async_wait"}
            ):
                step = strip_ansi(snap.step_label).replace("plan step ", "Step ", 1)
            reserve = min(get_cwidth(step), 13) + gap if step else 0
            extras = [f"call {snap.invocation_count}"] if snap.invocation_count and not blocked else []
            if not blocked and (not target or room >= get_cwidth(step) + get_cwidth(mode) + 2 * gap):
                extras.append(mode)
            for extra in extras:
                cost = gap + get_cwidth(extra)
                if room >= reserve + cost:
                    metrics.append(extra)
                    room -= cost
            if step and room >= reserve:
                parts.append(self._fit_status(step, room - gap))
            parts.extend(metrics)

        style = "class:status-running" if self.running else "class:status-idle"
        first = self._fit_status(parts[0], width)
        rest = "".join(separator + part for part in parts[1:])
        return [(style, first), ("", self._fit_status(rest, width - get_cwidth(first)))]

    def _write_terminal(self, text: str) -> None:
        # Called only with the editor suspended (or after it has exited).
        # Preserve renderer ANSI/text and raw-console diagnostics verbatim.
        self.app.output.enable_autowrap()
        self.app.output.write_raw(text)
        # run_in_terminal resumes with a column-zero renderer origin. A flushed
        # partial line must not leave the next frame starting partway across it.
        if text and not text.endswith("\n"):
            self.app.output.write_raw("\r\n")
        self.app.output.flush()

    async def _print_output(self) -> None:
        while self._printer_running or not self.stream.pending.empty():
            chunks = self.stream.take()
            if chunks:
                self._printing = True
                try:
                    # run_in_terminal also erases the old frame. Account for a
                    # resize before it does so, including during a resize drag.
                    self._prepare_render(self.app)
                    def print_chunks(chunks=chunks):
                        text = []
                        for chunk in chunks:
                            if isinstance(chunk, str):
                                text.append(chunk)
                            else:
                                if text:
                                    self._write_terminal(''.join(text))
                                    text.clear()
                                chunk()
                        if text:
                            self._write_terminal(''.join(text))

                    await run_in_terminal(print_chunks)
                finally:
                    self._printing = False
            else:
                await asyncio.sleep(0.05)

    def _wait_for_plan_output(self) -> None:
        """Acknowledge the worker's plan after the UI has flushed preceding text."""
        printer = self._printer
        if printer is None or printer.done():
            return
        printed = threading.Event()
        self.stream.enqueue_action(printed.set)
        # A failed printer must not strand the worker during shutdown.
        while not printed.wait(timeout=0.1):
            if printer.done():
                return

    async def flush_output(self) -> None:
        """Wait for queued output before shutdown, including partial final lines."""
        self.stream.flush()
        while not self.stream.pending.empty() or self._printing:
            if self._printer is not None and self._printer.done():
                await self._printer  # Surface a terminal write failure, not a hang.
                return
            await asyncio.sleep(0.01)

    def submit(self) -> bool:
        """Submit exactly one multiline draft; drafts remain editable while busy."""
        prompt = self.editor.text
        if not self._closing and prompt.lstrip().startswith('/'):
            handled = self.commands.dispatch(prompt)
            if handled is not None:
                if handled:
                    self.editor.buffer.reset()
                return handled
        if not prompt.strip() or self.exit_when_idle:
            return False
        if self.running:
            self._blocked_until = time.monotonic() + 2.0
            self.app.invalidate()
            return False
        if prompt.strip().lower() in {"exit", "quit"}:
            self.request_exit()
            return False
        self.editor.buffer.append_to_history()
        self.editor.buffer.reset()
        heading = self.command_style.paint("You", "heading")
        self.stream.write(f"\n{heading}\n{strip_ansi(prompt)}\n")
        self.running = True
        self.live_status = LiveStatus(enabled=False, wait_for_output=self._wait_for_plan_output)
        self.worker = asyncio.create_task(self._execute(prompt, self.live_status))
        return True

    async def _execute(self, prompt: str, status: LiveStatus) -> None:
        try:
            status.check_stop()
            await asyncio.to_thread(self.complete_turn, prompt, status)
            status.check_stop()
        except TurnStopped:
            self.last_outcome = "Turn stopped"
        except Exception as exc:
            self.last_outcome = f"Error: {type(exc).__name__}"
            self.stream.write(f"\n[error] {type(exc).__name__}: {exc}\n")
        else:
            self.last_outcome = status.snapshot().outcome or "Turn ended"
        finally:
            answer = status.command_snapshot()['final_answer']
            if answer is not None and not status.stop_requested.is_set():
                self.latest_final_answer = answer
            self.running = False
            self._blocked_until = 0.0
            self.app.invalidate()
            if self.exit_when_idle and self.app.is_running:
                self.request_exit()

    def request_exit(self) -> None:
        self.exit_when_idle = True
        if self.running:
            self.app.invalidate()
        elif self.app.is_running and not self._closing:
            self._closing = True
            self.app.create_background_task(self._finish_exit())

    async def _finish_exit(self) -> None:
        if self._local_tasks:
            await asyncio.gather(*self._local_tasks)
        await self.flush_output()
        self.app.exit()

    @contextmanager
    def route_output(self):
        """Queue prints and console handlers; leave diagnostic file handlers alone."""
        originals = (sys.stdout, sys.stderr)
        handlers = []
        for handler in logging.getLogger().handlers:
            if (isinstance(handler, logging.StreamHandler)
                    and not isinstance(handler, logging.FileHandler)
                    and handler.stream in originals):
                handlers.append((handler, handler.stream))
                handler.setStream(self.stream)
        try:
            with redirect_stdout(self.stream), redirect_stderr(self.stream):
                yield
        finally:
            for handler, original in handlers:
                handler.setStream(original)

    async def run_async(self) -> None:
        # Application creates its real terminal output before stdout is redirected.
        def start_printer():
            self._printer_running = True
            self._printer = asyncio.create_task(self._print_output())

        with self.route_output():
            try:
                await self.app.run_async(pre_run=start_printer)
            finally:
                # Never abandon a synchronous turn because terminal input closed.
                if self.worker is not None:
                    await asyncio.shield(self.worker)
                if self._local_tasks:
                    await asyncio.gather(*self._local_tasks)
                self.stream.flush()
                self._printer_running = False
                if self._printer is not None:
                    await self._printer

    def run(self) -> None:
        print("/help for commands  |  Alt+Enter or F2 to send")
        asyncio.run(self.run_async())
