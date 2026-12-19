"""Single-owner, temporary console status for an active user turn."""

from __future__ import annotations

import asyncio
import contextvars
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, TextIO
from urllib.parse import urlsplit

from .console import strip_ansi

if TYPE_CHECKING:
    from core.protocol.models import ExecutionPlan, ToolRequest


_CURRENT: contextvars.ContextVar["LiveStatus | None"] = contextvars.ContextVar(
    "cortex_live_status", default=None
)


class TurnStopped(asyncio.CancelledError):
    """Local turn cancellation must bypass provider error handling and retries."""


def format_token_count(total: int) -> str:
    return f"{format_compact_tokens(total)} tok"


def format_compact_tokens(total: int) -> str:
    total = max(0, int(total or 0))
    if total < 1000:
        return str(total)
    return f"{total / 1000:.1f}k"


def current_live_status() -> "LiveStatus | None":
    return _CURRENT.get()


def add_response_usage(response: object, *, worker: str) -> None:
    status = current_live_status()
    if status is not None:
        status.add_response_usage(response, worker=worker)


def begin_provider_invocation(*, worker: str) -> int:
    """Record an actual provider call and expose its temporary live status."""
    status = current_live_status()
    if status is None:
        return 0
    return status.begin_provider_invocation(worker=worker)


def set_brain_step_context(*, execution_id: str, plan: ExecutionPlan | None, step_id: str | None) -> None:
    """Supply display context without counting a call or changing execution state."""
    status = current_live_status()
    if status is not None:
        status.set_brain_step_context(execution_id=execution_id, plan=plan, step_id=step_id)


@dataclass(frozen=True, slots=True)
class LiveStatusSnapshot:
    stage: str
    detail: str
    step_label: str
    active_tool: str
    elapsed_seconds: float
    total_tokens: int
    invocation_count: int
    outcome: str
    tool_target: str = ""


class LiveStatus:
    _SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(
        self, *, stream: TextIO | None = None, refresh_interval: float = 0.1,
        enabled: bool | None = None, wait_for_output: Callable[[], None] | None = None,
    ):
        self.stream = stream or sys.stdout
        self.enabled = (
            bool(getattr(self.stream, "isatty", lambda: False)())
            if enabled is None else enabled
        )
        self.refresh_interval = refresh_interval
        self.wait_for_output = wait_for_output
        self.verbose = False
        self._rendered_plans: set[tuple[str, int]] = set()
        self.stage = ""
        self.detail = ""
        self.total_tokens = 0
        self.usage_by_worker: dict[str, dict[str, int]] = {}
        self.provider_invocations_by_worker: dict[str, int] = {}
        self._brain_step_scope: tuple | None = None
        self._brain_step_label = ""
        self._brain_step_invocations = 0
        self._accounted_response_ids: set[int] = set()
        self._accounted_responses: list[object] = []
        self._started_at = 0.0
        self._stopped_at = 0.0
        self._active_tool = ""
        self._tool_target = ""
        self._outcome = ""
        self._final_answer: str | None = None
        self._frame = 0
        self._running = False
        self._visible = False
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        # The spinner's stop event is cleared by start(). A user request may
        # arrive before the worker starts and must survive that transition.
        self.stop_requested = threading.Event()
        self._committing = False
        self.on_stop: Callable[[], None] | None = None
        self._thread: threading.Thread | None = None
        self._token = None

    def request_stop(self) -> bool:
        with self._lock:
            if self._committing:
                return False
            self.stop_requested.set()
            wake = self.on_stop
        if wake is not None:
            wake()
        return True

    def begin_session_commit(self) -> None:
        """Resolve a concurrent stop before publishing the new session."""
        with self._lock:
            self.check_stop()
            self._committing = True

    def check_stop(self) -> None:
        if self.stop_requested.is_set():
            raise TurnStopped()

    def start(self, stage: str = "planner", detail: str = "") -> None:
        with self._lock:
            if self._running:
                self.update(stage, detail)
                return
            self.stage, self.detail = stage, detail
            self._rendered_plans.clear()
            self._started_at = time.perf_counter()
            self._stopped_at = 0.0
            self._active_tool = self._tool_target = ""
            self._outcome = ""
            self._running = True
            self._stop_event.clear()
            self._token = _CURRENT.set(self)
            if self.enabled:
                self.redraw()
                self._thread = threading.Thread(
                    target=self._refresh, name="cortex-live-status", daemon=True
                )
                self._thread.start()

    def claim_plan_display(self, plan: ExecutionPlan) -> bool:
        """Share one display per revision across inline dispatch and streamed updates."""
        key = (plan.plan_id, plan.revision)
        with self._lock:
            if key in self._rendered_plans:
                return False
            self._rendered_plans.add(key)
            return True

    def update(self, stage: str, detail: str = "") -> None:
        with self._lock:
            self.stage, self.detail = str(stage), str(detail or "")
            self._active_tool = self._tool_target = ""
            if self._running and self.enabled:
                self.redraw()

    def update_tool_request(self, request: ToolRequest) -> None:
        """Expose only a target, never free-form prompts, file content or URL credentials."""
        target = ""
        for key in ("path", "file", "filename", "file_path", "image_path", "directory",
                    "resource_id", "source_id", "prompt_id", "job_id", "url"):
            value = request.arguments.get(key)
            if isinstance(value, str) and value.strip():
                target = value.strip()
                if key == "url" or "://" in target:
                    try:
                        url = urlsplit(target)
                        target = (url.hostname or "") + url.path if url.hostname else ""
                    except ValueError:
                        target = ""
                break
        self.update_tool(request.tool_name, target)

    def update_tool(self, tool_name: str, detail: str = "") -> None:
        """Keep accepted step context visible throughout a tool invocation."""
        target = " ".join(strip_ansi(detail).split())
        target = "".join(c for c in target if c.isprintable())
        if len(target) > 160:
            target = "\u2026" + target[-159:]
        with self._lock:
            detail = " \u00b7 ".join(part for part in (self._brain_step_label, target) if part)
            self.update(tool_name, detail)
            self._active_tool = tool_name
            self._tool_target = target

    def set_outcome(self, outcome: str) -> None:
        """Record a presentation-only outcome without interpreting final-answer text."""
        with self._lock:
            self._outcome = outcome

    def record_final_answer(self, answer: str) -> None:
        """Retain undecorated, successfully rendered Finalizer text for the UI."""
        with self._lock:
            self._final_answer = answer

    def command_snapshot(self) -> dict:
        """Read existing turn-local metrics and answer without mutating state."""
        with self._lock:
            return {
                'stage': self.stage,
                'total_tokens': self.total_tokens,
                'usage': {worker: dict(usage) for worker, usage in self.usage_by_worker.items()},
                'invocations': dict(self.provider_invocations_by_worker),
                'final_answer': self._final_answer,
            }

    def snapshot(self) -> LiveStatusSnapshot:
        """Read existing progress atomically; never print or increment counters."""
        with self._lock:
            end = time.perf_counter() if self._running else self._stopped_at
            elapsed = max(0.0, end - self._started_at) if self._started_at else 0.0
            invocation = (self._brain_step_invocations if self.stage == "brain"
                          else self.provider_invocations_by_worker.get(self.stage, 0))
            return LiveStatusSnapshot(
                stage=self.stage, detail=self.detail, step_label=self._brain_step_label,
                active_tool=self._active_tool, tool_target=self._tool_target, elapsed_seconds=elapsed,
                total_tokens=self.total_tokens, invocation_count=invocation,
                outcome=self._outcome,
            )

    def set_brain_step_context(self, *, execution_id: str, plan: ExecutionPlan | None, step_id: str | None) -> None:
        """Reset display numbering on a new plan step, independently of retries."""
        scope = (execution_id, plan.plan_id if plan is not None else None,
                 plan.revision if plan is not None else None, step_id)
        label = f"step_id {step_id}" if step_id else ""
        if plan is not None and step_id:
            positions = [index for index, step in enumerate(plan.steps, 1) if step.step_id == step_id]
            if len(positions) == 1:
                title = " ".join(plan.steps[positions[0] - 1].title.split())
                label = f"plan step {positions[0]}/{len(plan.steps)}: {title}"
        with self._lock:
            if scope != self._brain_step_scope:
                self._brain_step_scope = scope
                self._brain_step_invocations = 0
            self._brain_step_label = label

    def begin_provider_invocation(self, *, worker: str) -> int:
        """Increment a turn-local provider-call count before the blocking call."""
        with self._lock:
            invocation = self.provider_invocations_by_worker.get(worker, 0) + 1
            self.provider_invocations_by_worker[worker] = invocation
            detail = ""
            if worker == "brain":
                self._brain_step_invocations += 1
                detail = f"invocation {self._brain_step_invocations}"
                if self._brain_step_label:
                    detail = f"{self._brain_step_label} · {detail}"
                # Keep the controller's retry visible during the blocking provider call.
                if self.stage == "brain" and self.detail.startswith("retry "):
                    retry = self.detail.partition(" \u00b7 ")[0]
                    detail = f"{retry} \u00b7 {detail}"
            self.update(worker, detail)
            return invocation

    def add_usage(self, usage: object, *, worker: str) -> None:
        if usage is None:
            return
        getter = usage.get if isinstance(usage, dict) else lambda key, default=0: getattr(usage, key, default)
        input_tokens = getter("input_tokens", 0) or getter("prompt_tokens", 0) or 0
        output_tokens = getter("output_tokens", 0) or getter("completion_tokens", 0) or 0
        total = getter("total_tokens", 0) or 0
        if not total:
            total = input_tokens + output_tokens
        try:
            input_value = max(0, int(input_tokens))
            output_value = max(0, int(output_tokens))
            value = max(0, int(total))
        except (TypeError, ValueError):
            input_value = 0
            output_value = 0
            value = 0
        with self._lock:
            worker_usage = self.usage_by_worker.setdefault(worker, {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "calls": 0,
            })
            worker_usage["input_tokens"] += input_value
            worker_usage["output_tokens"] += output_value
            worker_usage["total_tokens"] += value
            worker_usage["calls"] += 1
            self.total_tokens += value
            if self._running and self.enabled:
                self.redraw()

    def add_response_usage(self, response: object, *, worker: str) -> None:
        if isinstance(response, dict) and "raw" in response:
            response = response.get("raw")
        if response is None:
            return
        with self._lock:
            response_id = id(response)
            if response_id in self._accounted_response_ids:
                return
            self._accounted_response_ids.add(response_id)
            self._accounted_responses.append(response)
        usage = getattr(response, "usage_metadata", None) or {}
        metadata = getattr(response, "response_metadata", None) or {}
        self.add_usage(usage or metadata, worker=worker)

    def format_usage_summary(self) -> str:
        with self._lock:
            segments = [
                f"{worker} {format_compact_tokens(usage['total_tokens'])} ({usage['calls']})"
                for worker in ("planner", "brain", "finalizer", "memory")
                if (usage := self.usage_by_worker.get(worker)) is not None
                and usage["calls"] > 0
            ]
            if not segments:
                return ""
            segments.append(f"total {format_token_count(self.total_tokens)}")
            return " | ".join(segments)

    def clear(self) -> None:
        with self._lock:
            if self._visible:
                self.stream.write("\r\033[2K")
                self.stream.flush()
                self._visible = False

    def redraw(self) -> None:
        with self._lock:
            if not self._running or not self.enabled:
                return
            elapsed = time.perf_counter() - self._started_at
            label = self.stage + (f" · {self.detail}" if self.detail else "")
            line = (
                f"{self._SPINNER[self._frame % len(self._SPINNER)]} "
                f"{label:<36} {format_token_count(self.total_tokens)} · {elapsed:.1f}s"
            )
            self._frame += 1
            self.stream.write(f"\r\033[2K{line}")
            # self.stream.write(line + "\n")
            self.stream.flush()
            self._visible = True

    @contextmanager
    def permanent_output(self, *, redraw: bool = True):
        with self._lock:
            self.clear()
            try:
                yield
            finally:
                if redraw and self._running:
                    self.redraw()

    def stop(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stopped_at = time.perf_counter()
            self._stop_event.set()
            self.clear()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.2, self.refresh_interval * 2))
        if self._token is not None:
            _CURRENT.reset(self._token)
            self._token = None

    def _refresh(self) -> None:
        while not self._stop_event.wait(self.refresh_interval):
            self.redraw()

