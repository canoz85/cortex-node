"""Native-scrollback shell: real key processing and recorded terminal output."""

import asyncio
import io
import json
import logging
import sys
import threading
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.data_structures import Size
from prompt_toolkit.formatted_text import fragment_list_to_text, to_formatted_text
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth

import main as cli
from core.debug import log_llm_exchange
from core.graph_messages import ACCEPTED_FINALIZER_PROVENANCE, CONVERSATION_PROVENANCE_KEY
from core.logging.node_update import NodeUpdate
from core.logging.renderer import render_node_update, render_system_message
from core.protocol.enums import ExecutionStatus
from core.protocol.models import ExecutionPlan, ExecutionStep, ExecutionSummary, FinalizationResult, ToolResult
from core.tui import CortexTUI


class RecordingOutput(DummyOutput):
    def __init__(self):
        self.permanent = []
        self.paint = []
        self.alternate_screen = False
        self.mouse_enabled = False

    def write_raw(self, text):
        self.permanent.append(text)

    def write(self, text):
        self.paint.append(text)

    def enter_alternate_screen(self):
        self.alternate_screen = True

    def enable_mouse_support(self):
        self.mouse_enabled = True

    @property
    def text(self):
        return ''.join(self.permanent)


def status_text(shell):
    return fragment_list_to_text(to_formatted_text(shell.status_text()))


@pytest.mark.parametrize("width", [40, 60, 80, 120])
def test_live_activity_and_idle_priorities_at_terminal_widths(width, monkeypatch):
    from core.logging.live_status import LiveStatus
    from core.protocol.models import ToolRequest

    clock = [100.0]
    monkeypatch.setattr("core.logging.live_status.time.perf_counter", lambda: clock[0])
    output = RecordingOutput()
    output.get_size = lambda: Size(24, width)
    with create_pipe_input() as pipe:
        shell = CortexTUI(lambda *args: None, input=pipe, output=output)
        shell.running = True
        status = shell.live_status = LiveStatus(enabled=False)
        status.start()
        clock[0] += 18.4
        status.add_usage({"total_tokens": 36700}, worker="brain")

        def check(activity):
            line = status_text(shell)
            assert get_cwidth(line) <= width
            assert line.startswith(activity)
            assert "18.4s" in line and "36.7k tok" in line
            return line

        try:
            check("Planner")
            status.update("planner", "retry 2/2")
            check("Planner retry 2/2")
            status.set_brain_step_context(execution_id="test", step_id="read",
                plan=ExecutionPlan(plan_id="p", steps=(
                    ExecutionStep(step_id="read", title="Inspect runtime logs"),
                )))
            status.update("brain")
            status.begin_provider_invocation(worker="brain")
            assert "retry" not in check("Brain")
            status.update("brain", "retry 1/2")
            status.begin_provider_invocation(worker="brain")
            check("Brain retry 1/2")
            status.update_tool_request(ToolRequest(request_id="r1", tool_name="read_file",
                arguments={"path": "logs/\u65e5\u5fd7/runtime.log", "content": "private"}))
            line = check("Tool read_file")
            assert "time.log" in line and "private" not in line
            if width >= 60:
                assert "logs/\u65e5\u5fd7/runtime.log" in line
            if width == 120:
                assert "Step 1/1: Inspect runtime logs" in line
            status.update("async_wait", "job-417")
            line = check("Async wait")
            assert "job-417" in line and "runtime.log" not in line
            status.update("finalizer")
            assert "job-417" not in check("Finalizer")
        finally:
            status.stop()
        shell.running = False
        shell.last_outcome = "Runtime completed"
        line = status_text(shell)
        assert get_cwidth(line) <= width
        assert all(key in line for key in ("Ready", "F2", "/help", "Ctrl+Q"))
        assert "Runtime" not in line and "tok" not in line
        assert not output.text


async def until(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(0.01)
    await asyncio.wait_for(wait(), timeout=4)


async def stop(shell, task):
    if not task.done():
        shell.request_exit()
    await asyncio.wait_for(task, 4)


@pytest.mark.parametrize('sizes', [
    [(24, 100), (16, 50)],
    [(16, 50), (24, 100)],
    [(24, 100), (16, 50), (30, 120), (12, 40), (24, 100)],
    [(24, 80), (12, 80), (30, 80)],
    [(24, 80), (8, 20), (7, 20), (4, 20), (24, 80)],
])
def test_resize_resets_renderer_before_first_new_frame(sizes, monkeypatch):
    class ResizableOutput(RecordingOutput):
        size = Size(*sizes[0])

        def get_size(self):
            return self.size

        def get_rows_below_cursor_position(self):
            # Model a prompt origin below five visible history rows (Windows API).
            return self.size.rows - 5

        def erase_screen(self):
            pytest.fail('Resize must not clear the whole terminal')

    output = ResizableOutput()

    async def scenario(pipe, shell):
        events = []
        renderer = shell.app.renderer
        erase = renderer.erase
        request = renderer.request_absolute_cursor_position

        def record_erase(*args, **kwargs):
            events.append('erase')
            return erase(*args, **kwargs)

        def record_request():
            events.append('position')
            return request()

        monkeypatch.setattr(renderer, 'erase', record_erase)
        monkeypatch.setattr(renderer, 'request_absolute_cursor_position', record_request)
        shell.app.after_render += lambda app: events.append('render')
        # Exercise the refresh-before-resize-notification race deterministically.
        shell.app.terminal_size_polling_interval = None
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: renderer.last_rendered_screen is not None)
            shell.editor.text = 'keep draft\nand cursor'
            shell.editor.buffer.cursor_position = 3
            draft = shell.editor.buffer.document
            shell.stream.write('permanent history\n')
            await shell.flush_output()
            for rows, columns in sizes[1:]:
                events.clear()
                output.size = Size(rows, columns)
                # No explicit resize notification or invalidate: periodic refresh.
                await until(lambda: 'render' in events)
                assert events[:3] == ['erase', 'position', 'render']
                assert shell.editor.buffer.document == draft
                screen = renderer.last_rendered_screen
                assert screen.height == min(rows, max(5, rows - 5))
                if rows >= 5:
                    assert shell.editor.window.render_info.window_width == columns - 2
                    assert shell.editor.window.render_info.window_height == 2
                    top_row = screen.height - 5
                    top = ''.join(screen.data_buffer[top_row][x].char for x in range(columns))
                    assert top == fragment_list_to_text(shell._horizontal_border(top=True))
                    assert top.endswith('\u256e')
                    bottom = ''.join(screen.data_buffer[screen.height - 2][x].char for x in range(columns))
                    assert bottom == fragment_list_to_text(shell._horizontal_border(top=False))
                    status = ''.join(screen.data_buffer[screen.height - 1][x].char for x in range(columns))
                    assert status.startswith('Editing')
                    for y in range(top_row):
                        assert all(cell.char == ' ' for cell in screen.data_buffer[y].values())
                else:
                    assert shell.editor.window not in shell.app.layout.visible_windows
                    text = ''.join(cell.char for row in screen.data_buffer.values() for cell in row.values())
                    assert 'Window too small' in text
                events.clear()
                await until(lambda: 'render' in events)
                assert events == ['render']  # Unchanged dimensions need no reset.
            # Native notifications must use the same pre-render cleanup path.
            events.clear()
            output.size = Size(25, 90)
            shell.app._on_resize()
            await until(lambda: 'render' in events)
            assert events[:3] == ['erase', 'position', 'render']
            assert output.text == 'permanent history\n'
            assert not output.alternate_screen and not output.mouse_enabled
        finally:
            await stop(shell, task)

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(lambda *args: None, input=pipe, output=output)))


@pytest.mark.parametrize('draft', ['', 'first\nsecond\nthird\nfourth\n' + 'draft ' * 16])
def test_windows_reflow_does_not_leave_prompt_rows_in_history(draft):
    class ReflowOutput(RecordingOutput):
        """Small console model: shrink reflows hard rows, including above cursor."""
        def __init__(self):
            super().__init__()
            self.width = 121
            self.lines = ['HISTORY sentinel']
            self.x, self.y = 0, 1

        def get_size(self):
            return Size(40, self.width - 1)  # PTK's reserved Windows right margin.

        def get_win32_screen_buffer_info(self):
            return SimpleNamespace(dwSize=SimpleNamespace(X=self.width))

        def get_rows_below_cursor_position(self):
            return 40 - self.y

        def write(self, text):
            for char in text:
                if char == '\r':
                    self.x = 0
                elif char == '\n':
                    self.y += 1
                else:
                    while len(self.lines) <= self.y:
                        self.lines.append('')
                    line = self.lines[self.y].ljust(self.x + 1)
                    self.lines[self.y] = line[:self.x] + char + line[self.x + 1:]
                    self.x += 1

        def cursor_up(self, amount):
            self.y = max(0, self.y - amount)

        def cursor_backward(self, amount):
            self.x = max(0, self.x - amount)

        def cursor_forward(self, amount):
            self.x += amount

        def erase_down(self):
            self.lines[self.y:] = [self.lines[self.y][:self.x]] if self.y < len(self.lines) else []

        def erase_screen(self):
            pytest.fail('Must preserve terminal history')

        def resize(self, width):
            while len(self.lines) <= self.y:
                self.lines.append('')
            lines, cursor_y = [], self.y
            for y, line in enumerate(self.lines):
                if y == self.y:
                    cursor_y = len(lines) + self.x // width
                lines.extend([line[i:i + width] for i in range(0, len(line), width)] or [''])
            self.lines, self.x, self.y = lines, self.x % width, cursor_y
            self.width = width

    output = ReflowOutput()

    async def scenario(pipe, shell):
        shell.app.terminal_size_polling_interval = None
        shell.editor.text = draft
        document = shell.editor.buffer.document
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.renderer.last_rendered_screen is not None)
            for i, width in enumerate((81, 141, 71, 121, 61, 121)):
                frames = shell.app.render_counter
                output.resize(width)
                if i % 2:
                    shell.app._on_resize()
                await until(lambda: shell.app.render_counter > frames)
                assert output.lines[0] == 'HISTORY sentinel'
                assert sum('\u256d' in line for line in output.lines) == 1
                assert sum('\u2570' in line for line in output.lines) == 1
                assert sum(('Editing' if draft else 'Ready') in line for line in output.lines) == 1
                assert shell.editor.buffer.document == document
        finally:
            await stop(shell, task)

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(lambda *args: None, input=pipe, output=output)))


def test_border_and_status_recompute_after_width_changes():
    from core.logging.live_status import LiveStatus

    class ResizableOutput(RecordingOutput):
        columns = 120

        def get_size(self):
            return Size(24, self.columns)

    output = ResizableOutput()
    with create_pipe_input() as pipe:
        shell = CortexTUI(lambda *args: None, input=pipe, output=output)
        shell.running = True
        shell.live_status = LiveStatus(enabled=False)
        shell.live_status.snapshot = lambda: SimpleNamespace(
            stage='brain', step_label='plan step 1/1: ' + 'Inspect ' * 20,
            active_tool='read_file', tool_target='', elapsed_seconds=1.0, invocation_count=1,
            total_tokens=1000,
        )
        statuses = {}
        for width in (120, 90, 100, 90, 120, 8, 1):
            output.columns = width
            for top in (True, False):
                assert get_cwidth(fragment_list_to_text(shell._horizontal_border(top))) == width
            text = status_text(shell)
            if width >= 90:
                assert get_cwidth(text) <= width
                if width in statuses:
                    assert text == statuses[width]
                statuses[width] = text
        assert statuses[90] != statuses[120]


def test_resize_drag_defers_paint_until_dimensions_settle(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr('core.tui.time', SimpleNamespace(monotonic=lambda: clock[0]))

    class ResizableOutput(RecordingOutput):
        columns = 120

        def get_size(self):
            return Size(30, self.columns)

    output = ResizableOutput()

    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.renderer.last_rendered_screen is not None)
            frames = shell.app.render_counter
            for width in (110, 100, 90, 80, 90, 100):
                clock[0] += 0.03
                output.columns = width
                shell.app._redraw()
                assert shell.app.render_counter == frames
            clock[0] += 0.14
            shell.app._redraw()
            assert shell.app.render_counter == frames
            clock[0] += 0.02
            shell.app._redraw()
            assert shell.app.render_counter == frames + 1
            assert shell.editor.window.render_info.window_width == 98
        finally:
            await stop(shell, task)

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(lambda *args: None, input=pipe, output=output)))


@pytest.mark.parametrize("verbose", [False, True])
def test_accepted_plan_is_visible_before_slow_brain_and_first_tool(verbose):
    from langgraph.graph import END, StateGraph

    from core.graph_controller import create_controller_node
    from core.graph_runner import run_prompt
    from core.graph_worker_runtime import GraphWorkerRuntimePorts
    from core.protocol.models import BrainResult, PlannerResult, PlanningCapabilities, ToolRequest
    from core.state import AgentState

    output = RecordingOutput()
    output.get_size = lambda: Size(24, 40)
    started, release = threading.Event(), threading.Event()
    seen = []
    plan = ExecutionPlan(plan_id="clock", available_tools=("current_time",), steps=(
        ExecutionStep(step_id="s1", title="Check the clock",
                      description="Report current time including the local time zone and UTC offset.",
                      primary_tool="current_time"),
    ))

    def planner(state):
        request = state["controller_decision"].planning_request
        return {"planner_result": PlannerResult(outcome="execution_plan",
            request_id=request.request_id, proposed_plan=plan)}

    def brain(state):
        seen.append(("brain", output.text))
        started.set()
        assert release.wait(6)
        return {"brain_result": BrainResult(outcome="tool_request", step_id="s1",
            tool_request=ToolRequest(request_id="clock-1", tool_name="current_time", arguments={}))}

    def execute(request):
        seen.append(("tool", output.text))
        return ToolResult(request_id=request.request_id, success=True, message="Clock read")

    ports = GraphWorkerRuntimePorts(tool_runtime=SimpleNamespace(execute=execute))
    ports.bind_nodes(planner=planner, brain=brain)
    controller = create_controller_node(worker_ports=ports,
        planning_capabilities=PlanningCapabilities(available_tools=plan.available_tools))
    graph = StateGraph(AgentState)
    graph.add_node("controller", controller)
    graph.set_entry_point("controller")
    graph.add_conditional_edges("controller", lambda state:
        END if state["execution_state"].working.tool_execution_history else "controller")
    app = graph.compile()

    def complete(prompt, status):
        try:
            run_prompt(app, prompt, live_status=status, verbose=verbose)
        finally:
            status.stop()

    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            shell.editor.text = "What time is it?"
            assert shell.submit()
            await until(started.is_set)
            assert (
                "  1. Check the clock  (current_time)\n"
                "     Report current time including the\n"
                "     local time zone and UTC offset."
            ) in seen[0][1]
            assert status_text(shell).startswith("Brain")
            pipe.send_text("next draft")
            await until(lambda: shell.editor.text == "next draft")
            assert len(seen) == 1
            release.set()
            await until(lambda: not shell.running)
            await shell.flush_output()
            assert [name for name, _ in seen] == ["brain", "tool"], output.text
            assert "1. Check the clock" in seen[1][1]
            assert output.text.count("Check the clock") == 1
            assert output.text.count("Report current time") == 1
            assert output.text.count("Plan ready") == int(verbose)
            assert ("Tool requested: current_time" in output.text) == verbose
            assert "Clock read" in output.text
            assert shell.editor.text == "next draft"
        finally:
            release.set()
            await stop(shell, task)

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(complete, input=pipe, output=output)))


@pytest.mark.parametrize('vim_mode', [False, True])
def test_multiline_submit_and_background_output_preserve_active_draft(vim_mode):
    started, release = threading.Event(), threading.Event()
    seen = []
    output = RecordingOutput()

    def complete(prompt, status):
        seen.append((prompt, threading.get_ident(), status.enabled))
        status.start('brain')
        started.set()
        try:
            assert release.wait(4)
            render_system_message('Finished turn')
        finally:
            status.stop()

    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            pipe.send_text('first line\r  second line')
            await until(lambda: shell.editor.text == 'first line\n  second line')
            assert not seen
            pipe.send_text('\x1bOQ')  # F2.
            await until(started.is_set)
            assert len(seen) == 1
            assert seen[0][0] == 'first line\n  second line'
            assert seen[0][1] != threading.get_ident() and seen[0][2] is False
            pipe.send_text('next draft\x1b[D\x1b[D')
            await until(lambda: shell.editor.text == 'next draft' and shell.editor.buffer.cursor_position == 8)
            draft = shell.editor.buffer.document
            shell.stream.write('output during editing\n')
            await until(lambda: 'output during editing' in output.text)
            assert shell.editor.buffer.document == draft
            assert shell.app.layout.has_focus(shell.editor)
            assert shell.editor.window.render_info.window_height == 2
            pipe.send_text('\x1bOQ')
            await until(lambda: 'Busy' in status_text(shell))
            assert len(seen) == 1 and shell.editor.buffer.document == draft
            release.set()
            await until(lambda: not shell.running and 'Finished turn' in output.text)
            assert 'Busy' not in status_text(shell) and 'Busy' not in output.text
            assert len(seen) == 1 and shell.editor.buffer.document == draft
            await stop(shell, task)
        finally:
            release.set()
            await stop(shell, task)

    with create_pipe_input() as pipe:
        shell = CortexTUI(complete, vim_mode=vim_mode, input=pipe, output=output)
        assert shell.app.editing_mode == (EditingMode.VI if vim_mode else EditingMode.EMACS)
        asyncio.run(scenario(pipe, shell))
    assert output.text.count('output during editing') == 1
    assert output.text.count('Finished turn') == 1
    assert not output.alternate_screen and not output.mouse_enabled


@pytest.mark.parametrize('vim_mode', [False, True])
def test_alt_enter_submission_and_multiline_history(vim_mode):
    seen = []
    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            pipe.send_text('line one\rline two\rline three\rline four\x1b\r')
            await until(lambda: bool(seen) and not shell.running)
            await until(lambda: shell.editor.buffer.working_index > 0)
            pipe.send_text('unsent draft')
            await until(lambda: shell.editor.text == 'unsent draft')
            pipe.send_text('\x1b[1;5A')  # Ctrl-Up, library previous history.
            await until(lambda: shell.editor.window.render_info.window_height == 4)
            assert shell.editor.text == 'line one\nline two\nline three\nline four'
            assert shell.editor.buffer.history.get_strings() == [shell.editor.text]
            pipe.send_text('\x1b[1;5B')  # Ctrl-Down restores the working draft.
            await until(lambda: shell.editor.window.render_info.window_height == 2)
            assert shell.editor.text == 'unsent draft'
            assert shell.app.layout.has_focus(shell.editor)
            await stop(shell, task)
        finally:
            await stop(shell, task)
    with create_pipe_input() as pipe:
        shell = CortexTUI(lambda prompt, status: seen.append(prompt), vim_mode=vim_mode,
                          input=pipe, output=RecordingOutput())
        asyncio.run(scenario(pipe, shell))
    assert seen == ['line one\nline two\nline three\nline four']


def test_editor_grows_scrolls_and_shrinks_without_replacing_the_draft():
    output = RecordingOutput()
    size = [Size(24, 80)]
    output.get_size = lambda: size[0]

    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        window = shell.editor.window

        async def rows(count):
            await until(lambda: window.render_info is not None and window.render_info.window_height == count)
            assert shell._border_geometry()["height"] == count
            for left in (True, False):
                assert len(fragment_list_to_text(shell._vertical_border_text(left)).splitlines()) == count

        try:
            await rows(2)
            pipe.send_text("one\rtwo")
            await until(lambda: shell.editor.text == "one\ntwo")
            await rows(2)
            for number in range(3, 9):
                pipe.send_text("\r" + str(number))
                await until(lambda: shell.editor.text.endswith(str(number)))
                await rows(min(6, number))
            await until(lambda: window.vertical_scroll == 2)
            pipe.send_text("\x1b[A" * 7)
            await until(lambda: window.vertical_scroll == 0 and shell.editor.buffer.document.cursor_position_row == 0)
            pipe.send_text("\x1b[B" * 7)
            await until(lambda: window.vertical_scroll == 2)
            draft = shell.editor.buffer.document
            shell.stream.write("incoming output\n")
            await shell.flush_output()
            await rows(6)
            assert shell.editor.buffer.document == draft
            assert window.vertical_scroll == 2
            assert output.text == "incoming output\n"
            pipe.send_text("\x03")
            await rows(2)
            assert not shell.editor.text
            pipe.send_text("a" * 100)
            await until(lambda: len(shell.editor.text) == 100)
            shell.editor.buffer.cursor_position = 39
            document = shell.editor.buffer.document
            for height, columns, expected in [(24, 40, 3), (24, 18, 6), (7, 18, 4), (24, 80, 2)]:
                size[0] = Size(height, columns)
                await rows(expected)
                assert window.render_info.window_width == columns - 2
                assert shell.editor.buffer.document == document
        finally:
            await stop(shell, task)

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(lambda *args: None, input=pipe, output=output)))


@pytest.mark.parametrize("width", [40, 60, 80, 120])
def test_contextual_hints_and_temporary_busy_feedback(width, monkeypatch):
    from core.logging.live_status import LiveStatus

    clock = [100.0]
    monkeypatch.setattr("core.tui.time", SimpleNamespace(monotonic=lambda: clock[0]))
    output = RecordingOutput()
    output.get_size = lambda: Size(24, width)
    with create_pipe_input() as pipe:
        shell = CortexTUI(lambda *args: pytest.fail("Busy draft dispatched"), input=pipe, output=output)

        def hints():
            border = fragment_list_to_text(shell._horizontal_border(True))
            assert get_cwidth(border) == width
            assert "Ctrl+\u2191/\u2193 history" in border
            assert get_cwidth(status_text(shell)) <= width
            return border + status_text(shell)

        assert "Ready" in hints() and "F2" in hints()
        shell.editor.text = "draft\nin progress"
        shell.editor.buffer.cursor_position = 3
        draft = shell.editor.buffer.document
        assert "Editing" in hints() and "Enter newline" in hints()
        shell.running = True
        status = shell.live_status = LiveStatus(enabled=False)
        status.update_tool("read_file", "report.txt")
        status.add_usage({"total_tokens": 750}, worker="brain")
        assert "Draft" in hints() and "F2" not in hints()
        assert not shell.submit()
        assert "Busy" in hints() and "750 tok" in hints()
        assert not shell.stream.take()
        clock[0] += 2.1
        assert "Busy" not in hints() and "Tool read_file" in hints()
        assert shell.editor.buffer.document == draft
        assert shell.worker is None and not shell.editor.buffer.history.get_strings()


def test_shell_has_no_output_pane_or_application_output_navigation():
    with create_pipe_input() as pipe:
        shell = CortexTUI(lambda *args: None, input=pipe, output=RecordingOutput())
        assert not hasattr(shell, 'events')
        assert not shell.app.full_screen and not shell.app.mouse_support()
        for key in (Keys.PageUp, Keys.PageDown, Keys.ControlHome, Keys.ControlEnd,
                    Keys.ScrollUp, Keys.ScrollDown, Keys.F6):
            assert not shell.app.key_bindings.get_bindings_for_keys((key,))


def test_output_routes_renderer_stderr_logging_and_raw_records_once(tmp_path, monkeypatch):
    output = RecordingOutput()
    raw_path = tmp_path / 'raw.jsonl'
    monkeypatch.setenv('CORTEX_RAW_LLM_FILE', str(raw_path))
    original_stdout, original_stderr = sys.stdout, sys.stderr
    handler = logging.StreamHandler(original_stderr)
    file_handler = logging.FileHandler(tmp_path / 'diagnostic.log', encoding='utf-8')
    root = logging.getLogger()
    root.addHandler(handler)
    root.addHandler(file_handler)

    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            shell.editor.text = 'unfinished\ndraft'
            shell.editor.buffer.cursor_position = 4
            draft = shell.editor.buffer.document
            for success in (True, False):
                render_node_update(NodeUpdate(from_node='tools', to_node='controller',
                    tool_name='read_file', active_step_id='read',
                    tool_result=ToolResult(request_id=str(success), success=success, message='Read page')))
            print('stderr warning', file=sys.stderr)
            root.warning('console warning')
            log_llm_exchange(worker='brain', operation='step', messages=[HumanMessage(content='request')],
                             response=AIMessage(content='response'), enabled=True)
            await until(lambda: '[raw-llm:brain:step]' in output.text)
            assert shell.editor.buffer.document == draft
            assert file_handler.stream is not shell.stream
            await stop(shell, task)
        finally:
            await stop(shell, task)

    try:
        with create_pipe_input() as pipe:
            asyncio.run(scenario(pipe, CortexTUI(lambda *args: None, input=pipe, output=output)))
        assert output.text.count('OK \u2014 Read page') == 1
        assert output.text.count('FAIL \u2014 Read page') == 1
        assert output.text.count('stderr warning') == 1
        assert output.text.count('console warning') == 1
        assert output.text.count('[raw-llm:brain:step]') == 1
        assert sys.stdout is original_stdout and sys.stderr is original_stderr
        assert handler.stream is original_stderr
        assert 'console warning' in (tmp_path / 'diagnostic.log').read_text(encoding='utf-8')
        records = [json.loads(line) for line in raw_path.read_text(encoding='utf-8').splitlines()]
        assert len(records) == 1 and records[0]['response']['content'] == 'response'
    finally:
        root.removeHandler(handler)
        root.removeHandler(file_handler)
        file_handler.close()


def test_partial_lines_and_final_output_are_flushed_before_exit():
    output = RecordingOutput()
    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            shell.stream.write('partial')
            frames = shell.app.render_counter
            await until(lambda: shell.app.render_counter > frames + 1)
            assert not output.text
            shell.stream.write(' line\n')
            await until(lambda: output.text == 'partial line\n')
            shell.stream.write('final fragment')
            await stop(shell, task)
            assert output.text == 'partial line\nfinal fragment\r\n'
        finally:
            await stop(shell, task)
    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(lambda *args: None, input=pipe, output=output)))


@pytest.mark.parametrize('text', ['partial', 'long partial output ' * 6, 'progress\rupdated'])
def test_partial_output_redraws_prompt_at_column_zero(text):
    class CursorOutput(RecordingOutput):
        def __init__(self):
            super().__init__()
            self.column = 0
            self.border_columns = []
            self.autowrap = True

        def _advance(self, text):
            for char in text:
                if char == '\r':
                    self.column = 0
                elif char != '\n':
                    if self.autowrap and self.column >= self.get_size().columns:
                        self.column = 0
                    if char == '\u256d':
                        self.border_columns.append(self.column)
                    self.column += get_cwidth(char)

        def write(self, text):
            super().write(text)
            self._advance(text)

        def write_raw(self, text):
            super().write_raw(text)
            self._advance(text)

        def cursor_backward(self, amount):
            self.column = max(0, self.column - amount)

        def cursor_forward(self, amount):
            self.column += amount

        def enable_autowrap(self):
            self.autowrap = True

        def disable_autowrap(self):
            self.autowrap = False

    output = CursorOutput()

    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: bool(output.border_columns))
            shell.editor.text = 'keep this draft'
            shell.editor.buffer.cursor_position = 5
            draft = shell.editor.buffer.document
            output.border_columns.clear()
            shell.stream.write(text)
            shell.stream.flush()
            await shell.flush_output()
            await until(lambda: bool(output.border_columns))
            assert output.border_columns == [0] * len(output.border_columns)
            assert output.text == text + '\r\n'
            assert shell.editor.buffer.document == draft
            assert shell.editor.window.render_info.window_height == 2
            assert shell.editor.window.render_info.window_width == 78
            assert not output.alternate_screen and not output.mouse_enabled
        finally:
            await stop(shell, task)

    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(lambda *args: None, input=pipe, output=output)))


def test_live_toolbar_refreshes_without_printing_status_to_scrollback(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr('core.logging.live_status.time.perf_counter', lambda: clock[0])
    started, release = threading.Event(), threading.Event()
    output = RecordingOutput()
    def complete(prompt, status):
        status.start('planner')
        try:
            status.set_brain_step_context(execution_id='live', step_id='inspect',
                plan=ExecutionPlan(plan_id='p', steps=(ExecutionStep(step_id='inspect', title='Inspect logs'),)))
            status.begin_provider_invocation(worker='brain')
            status.update_tool('read_file')
            started.set()
            assert release.wait(4)
        finally:
            status.stop()
    async def scenario(pipe, shell):
        frames = []
        shell.app.after_render += lambda app: frames.append(status_text(shell))
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            assert 'Ready' in status_text(shell)
            pipe.send_text('inspect logs\x1bOQ')
            await until(started.is_set)
            await until(lambda: output.text == '\nYou\ninspect logs\n')
            frames.clear()
            clock[0] = 118.4
            shell.live_status.add_usage({'total_tokens': 36700}, worker='brain')
            await until(lambda: any('18.4s' in text and '36.7k tok' in text for text in frames))
            assert 'Tool read_file' in status_text(shell)
            assert 'Step 1/1: Inspect' in status_text(shell)
            shell.live_status.begin_provider_invocation(worker='brain')
            assert 'call 2' in status_text(shell)
            assert output.text == '\nYou\ninspect logs\n'
            release.set()
            await until(lambda: not shell.running)
            assert 'Ready' in status_text(shell) and '36.7k tok' not in status_text(shell)
            await stop(shell, task)
        finally:
            release.set()
            await stop(shell, task)
    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(complete, input=pipe, output=output)))


@pytest.mark.parametrize('runtime_status,answer_error', [
    (ExecutionStatus.COMPLETED, None), (ExecutionStatus.FAILED, None),
    (ExecutionStatus.CANCELLED, None), (ExecutionStatus.COMPLETED, 'Provider error'),
])
def test_idle_toolbar_prioritizes_readiness_and_retains_outcome_for_status(runtime_status, answer_error):
    output = RecordingOutput()
    answer = 'The requested question was absent and could not be solved.'
    result = FinalizationResult(execution_summary=ExecutionSummary(
        execution_id='outcome', status=runtime_status, summary_text='Terminal facts'),
        final_answer=answer, final_answer_error=answer_error)
    before = result.model_dump(mode='json')
    def complete(prompt, status):
        status.start('finalizer')
        try:
            status.add_usage({'total_tokens': 12300}, worker='brain')
            render_node_update(NodeUpdate(from_node='controller', to_node='controller', finalization_result=result))
        finally:
            status.stop()
    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            pipe.send_text('request\x1bOQ')
            await until(lambda: answer in output.text and not shell.running)
            text = status_text(shell)
            assert text.startswith('Ready') and '/help' in text and 'F2' in text
            assert 'Runtime' not in text and '12.3k tok' not in text
            assert f'Runtime {runtime_status.value}' in shell.last_outcome
            if answer_error:
                assert 'answer unavailable' in shell.last_outcome
            assert result.model_dump(mode='json') == before
            await stop(shell, task)
        finally:
            await stop(shell, task)
    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(complete, input=pipe, output=output)))
    assert output.text.count(answer) == 1


def test_quit_waits_for_active_turn_and_final_output():
    started, release = threading.Event(), threading.Event()
    output = RecordingOutput()
    def complete(prompt, status):
        started.set()
        assert release.wait(4)
        print('final output before exit')
    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            pipe.send_text('work\x1bOQ')
            await until(started.is_set)
            pipe.send_text('\x11')
            await until(lambda: shell.exit_when_idle)
            assert not task.done()
            release.set()
            await asyncio.wait_for(task, 4)
            assert output.text.count('final output before exit') == 1
        finally:
            release.set()
            await stop(shell, task)
    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(complete, input=pipe, output=output)))


def test_turn_error_is_printed_once_and_toolbar_returns_to_idle():
    output = RecordingOutput()
    def fail(prompt, status):
        raise ValueError('test failure')
    async def scenario(pipe, shell):
        task = asyncio.create_task(shell.run_async())
        try:
            await until(lambda: shell.app.is_running)
            pipe.send_text('request\x1bOQ')
            await until(lambda: '[error] ValueError: test failure' in output.text)
            assert 'Ready' in status_text(shell) and 'Error: ValueError' in shell.last_outcome
            await stop(shell, task)
        finally:
            await stop(shell, task)
    with create_pipe_input() as pipe:
        asyncio.run(scenario(pipe, CortexTUI(fail, input=pipe, output=output)))
    assert output.text.count('[error] ValueError: test failure') == 1


@pytest.mark.parametrize("vim_mode", [False, True])
def test_long_step_title_leaves_elapsed_tokens_and_call_count_visible(vim_mode):
    from core.logging.live_status import LiveStatus

    with create_pipe_input() as pipe:
        shell = CortexTUI(lambda *args: None, vim_mode=vim_mode, input=pipe, output=DummyOutput())
        status = shell.live_status = LiveStatus(enabled=False)
        shell.running = True
        status.start("planner")
        try:
            status.set_brain_step_context(execution_id="width", step_id="step",
                plan=ExecutionPlan(plan_id="p", steps=(
                    ExecutionStep(step_id="step", title="Inspect runtime logs " * 20),
                )))
            status.begin_provider_invocation(worker="brain")
            status.add_usage({"total_tokens": 36700}, worker="brain")
            text = status_text(shell)
            assert get_cwidth(text) <= 80
            assert "Step 1/1: I" in text and "…" in text
            assert "0.0s" in text and "call 1" in text and "36.7k tok" in text
            assert ("Vi insert" if vim_mode else "Emacs") in text
        finally:
            status.stop()



def test_tui_and_vim_settings_follow_existing_precedence(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text('{"tui": true, "vim_mode": false}', encoding="utf-8")
    monkeypatch.setenv("CORTEX_TUI", "false")
    monkeypatch.setenv("CORTEX_VIM_MODE", "true")
    monkeypatch.setattr(sys, "argv", ["main.py"])
    settings = cli._build_settings(cli.parse_args())
    assert not settings["tui"] and settings["vim_mode"]
    monkeypatch.setattr(sys, "argv", ["main.py", "--config", str(config)])
    settings = cli._build_settings(cli.parse_args())
    assert settings["tui"] and not settings["vim_mode"]
    monkeypatch.setattr(sys, "argv", ["main.py", "--config", str(config), "--plain", "--vim-mode"])
    settings = cli._build_settings(cli.parse_args())
    assert not settings["tui"] and settings["vim_mode"]



@pytest.mark.parametrize("stream_name", ["stdin", "stdout", "stderr"])
def test_redirected_streams_use_plain_console(monkeypatch, stream_name):
    for name in ("stdin", "stdout", "stderr"):
        monkeypatch.setattr(sys, name, SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, stream_name, io.StringIO())
    assert not cli.run_interactive_tui(lambda *args: pytest.fail("unexpected turn"), {"tui": True})



def test_plain_flag_dumb_terminal_and_missing_dependency_fall_back(monkeypatch):
    for name in ("stdin", "stdout", "stderr"):
        stream = io.StringIO()
        stream.isatty = lambda: True
        monkeypatch.setattr(sys, name, stream)
    assert not cli.run_interactive_tui(None, {"tui": False})
    monkeypatch.setenv("TERM", "dumb")
    assert not cli.run_interactive_tui(None, {"tui": True})
    monkeypatch.delenv("TERM")
    monkeypatch.setitem(sys.modules, "core.tui", None)
    assert not cli.run_interactive_tui(None, {"tui": True})
    assert "using plain console" in sys.stdout.getvalue()



def test_interactive_selection_passes_callback_and_vim_mode(monkeypatch):
    for name in ("stdin", "stdout", "stderr"):
        monkeypatch.setattr(sys, name, SimpleNamespace(isatty=lambda: True))
    monkeypatch.delenv("TERM", raising=False)
    seen = []
    callback = lambda *args: None

    class FakeShell:
        def __init__(self, complete_turn, *, vim_mode, status_provider):
            seen.append((complete_turn, vim_mode))
            assert ('Provider', 'Ollama') in status_provider()

        def run(self):
            seen.append("run")

    monkeypatch.setitem(sys.modules, "core.tui", SimpleNamespace(CortexTUI=FakeShell))
    assert cli.run_interactive_tui(callback, {"tui": True, "vim_mode": True})
    assert seen == [(callback, True), "run"]



@pytest.mark.parametrize("mode", ["tui", "plain", "one_shot", "eof"])
def test_cli_uses_existing_turn_and_session_path_in_each_mode(tmp_path, monkeypatch, mode, capsys):
    path = tmp_path / "session.json"
    settings = dict(cli.DEFAULT_SETTINGS, session_file=str(path), memory_llm_enabled=False,
                    tui=mode == "tui")
    monkeypatch.setattr(cli, "parse_args", lambda: SimpleNamespace(
        prompt="request" if mode == "one_shot" else "", resume=False,
    ))
    monkeypatch.setattr(cli, "_build_settings", lambda args: settings)
    monkeypatch.setattr(cli, "build_app", lambda **kwargs: object())
    seen, shells = [], []

    def run(app, prompt, **kwargs):
        status = kwargs["live_status"]
        seen.append((prompt, status))
        status.set_outcome("Runtime completed")
        status.add_usage({"total_tokens": 1427}, worker="brain")
        from core.logging.live_status import current_live_status
        assert current_live_status() is status
        return [HumanMessage(content=prompt), AIMessage(content="accepted answer", additional_kwargs={
            CONVERSATION_PROVENANCE_KEY: ACCEPTED_FINALIZER_PROVENANCE,
        })], ""

    def select_shell(callback, settings, *, session_provider):
        shells.append(mode)
        assert isinstance(session_provider(), cli.ApplicationSession)
        if mode != "tui":
            return False
        from core.logging.live_status import LiveStatus
        assert callback("line one\n  line two", LiveStatus(enabled=False)) == "accepted answer"
        return True

    prompts = iter(["request", "exit"])

    def read(*args):
        if mode == "eof":
            raise EOFError
        return next(prompts)

    monkeypatch.setattr(cli, "run_prompt", run)
    monkeypatch.setattr(cli, "run_interactive_tui", select_shell)
    monkeypatch.setattr("builtins.input", read)
    cli.main()
    transcript = capsys.readouterr().out
    assert transcript.count("Runtime completed") == len(seen)
    assert transcript.count("1,427 tokens") == len(seen)
    assert "Session saved." not in transcript and "[usage]" not in transcript
    if mode == "one_shot":
        assert shells == []
    if mode == "eof":
        assert seen == []
    else:
        assert len(seen) == 1
        assert seen[0][0] == ("line one\n  line two" if mode == "tui" else "request")
        if mode == "tui":
            assert not seen[0][1].enabled
        session = cli.load_session(str(path))
        assert session.recent_conversation[-1].content == "accepted answer"
