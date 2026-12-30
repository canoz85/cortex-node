"""Framework-neutral, Controller-authorized one-turn execution driver."""

from __future__ import annotations

from dataclasses import dataclass

from core.debug import log_historical_decision
from core.protocol.enums import (
    BrainOutcome,
    ControllerDecisionType,
    ExecutionStatus,
    WorkerRole,
)
from core.protocol.models import (
    AcceptedStepResult,
    BrainInput,
    BrainResult,
    ControllerDecision,
    ControllerInput,
    ExecutionState,
    FinalizationRequest,
    FinalizationResult,
    PlannerResult,
    ToolResult,
)
from core.runtime.controller_transition import ControllerCoordinator
from core.protocol.historical_inputs import HistoricalInputError, active_inputs, brain_context
from core.runtime.worker_ports import (
    BrainPort,
    FinalizerPort,
    PlannerPort,
    ToolRuntimePort,
)
from core.planner.validation import permitted_call
from core.tool_call_guard import DuplicateSuccessfulCall, reject_duplicate_successful_calls


WorkerResult = PlannerResult | BrainResult | ToolResult | FinalizationResult


class WorkerDispatchError(RuntimeError):
    """A Controller decision cannot be safely dispatched by this driver."""


@dataclass(frozen=True, slots=True)
class ExecutionDriverTurn:
    """One Controller transition and its authorized worker result, if any."""

    execution_state: ExecutionState
    decision: ControllerDecision
    worker_result: WorkerResult | None = None


class ExecutionDriver:
    """Apply one Controller turn, then invoke exactly its authorized worker."""

    def __init__(
        self,
        *,
        coordinator: ControllerCoordinator,
        planner: PlannerPort,
        brain: BrainPort,
        tool_runtime: ToolRuntimePort,
        finalizer: FinalizerPort,
        shadow_verifier=None,
    ) -> None:
        self._coordinator = coordinator
        self._planner = planner
        self._brain = brain
        self._tool_runtime = tool_runtime
        self._finalizer = finalizer
        self._shadow_verifier = shadow_verifier

    def turn(
        self,
        execution_state: ExecutionState,
        controller_input: ControllerInput,
        *,
        dispatch_worker: bool = True,
    ) -> ExecutionDriverTurn:
        """Perform one decision/application turn and optionally dispatch its worker."""

        authorized = self.transition(execution_state, controller_input)
        decision = authorized.decision
        updated_state = authorized.execution_state
        worker_result = (
            self._dispatch(updated_state, decision, controller_input)
            if dispatch_worker
            else None
        )
        return ExecutionDriverTurn(
            execution_state=updated_state,
            decision=decision,
            worker_result=worker_result,
        )

    def transition(
        self,
        execution_state: ExecutionState,
        controller_input: ControllerInput,
    ) -> ExecutionDriverTurn:
        """Produce and apply one authorization without dispatching it."""

        value = self._coordinator.transition(execution_state, controller_input)
        log_historical_decision(controller_input, value.decision)
        if self._shadow_verifier is not None:
            try:
                self._shadow_verifier.observe(execution_state, value.execution_state, controller_input)
            except Exception:
                # Audit scheduling cannot change an already applied authorization.
                pass
        return ExecutionDriverTurn(
            execution_state=value.execution_state,
            decision=value.decision,
        )

    def dispatch_authorized(
        self,
        execution_state: ExecutionState,
        decision: ControllerDecision,
        controller_input: ControllerInput,
        *,
        tool_runtime: ToolRuntimePort | None = None,
    ) -> WorkerResult | None:
        """Dispatch a previously applied authorization without recomputing it."""

        return self._dispatch(
            execution_state,
            decision,
            controller_input,
            tool_runtime=tool_runtime,
        )

    def _dispatch(
        self,
        execution_state: ExecutionState,
        decision: ControllerDecision,
        controller_input: ControllerInput,
        *,
        tool_runtime: ToolRuntimePort | None = None,
    ) -> WorkerResult | None:
        if decision.terminal:
            return self._dispatch_finalizer(
                execution_state,
                decision,
                controller_input,
            )

        from core.logging.live_status import current_live_status
        status = current_live_status()
        match decision.decision_type:
            case ControllerDecisionType.DISPATCH_PLANNER:
                self._require_worker(decision, WorkerRole.PLANNER)
                request = decision.planning_request
                if request is None:
                    raise WorkerDispatchError(
                        "DISPATCH_PLANNER requires a PlanningRequest"
                    )
                if status is not None:
                    detail = f"retry {request.attempt}/{request.max_attempts}" if request.attempt > 1 else "planning"
                    status.update("planner", detail)
                run_authorized = getattr(self._planner, "run_authorized", None)
                result = (
                    run_authorized(request, execution_state, decision)
                    if callable(run_authorized)
                    else self._planner.run(request)
                )
                if not isinstance(result, PlannerResult):
                    raise WorkerDispatchError("Planner returned an invalid result type")
                if result.request_id != request.request_id:
                    raise WorkerDispatchError("Planner result request identity mismatch")
                return result

            case ControllerDecisionType.DISPATCH_BRAIN:
                self._require_worker(decision, WorkerRole.BRAIN)
                protocol = execution_state.protocol_visible
                brain_input = BrainInput(
                    identity=protocol.identity,
                    cursor=protocol.cursor,
                    context=brain_context(controller_input.context, protocol),
                    active_plan=protocol.active_plan,
                    active_step=protocol.active_step,
                    last_tool_result=(
                        controller_input.tool_result
                        if controller_input.tool_result is not None
                        else execution_state.working.last_tool_result
                    ),
                    tool_execution_history=controller_input.tool_execution_history,
                    retry=protocol.retry,
                    direct_response=decision.direct_response,
                    coverage_assessment=controller_input.coverage_assessment,
                )
                if status is not None:
                    detail = ""
                    if decision.reason == "retry_step" and decision.retry is not None:
                        detail = f"retry {decision.retry.retry_count}/{decision.retry.max_retries}"
                    status.update("brain", detail)
                run_authorized = getattr(self._brain, "run_authorized", None)
                result = (
                    run_authorized(brain_input, execution_state, decision)
                    if callable(run_authorized)
                    else self._brain.run(brain_input)
                )
                if not isinstance(result, BrainResult):
                    raise WorkerDispatchError("Brain returned an invalid result type")
                return result

            case ControllerDecisionType.DISPATCH_TOOL_RUNTIME:
                self._require_worker(decision, WorkerRole.TOOL_RUNTIME)
                request = decision.pending_tool_request
                if request is None:
                    raise WorkerDispatchError(
                        "DISPATCH_TOOL_RUNTIME requires a ToolRequest"
                    )
                if execution_state.protocol_visible.pending_tool_request != request:
                    raise WorkerDispatchError(
                        "Tool request does not match the authorized execution state"
                    )
                protocol = execution_state.protocol_visible
                plan = protocol.active_plan
                try:
                    active_inputs(protocol, controller_input.context)
                except HistoricalInputError as exc:
                    raise WorkerDispatchError(str(exc)) from exc
                if (plan is not None and plan.available_tools is not None
                        and request.tool_name not in plan.available_tools):
                    raise WorkerDispatchError("Tool is outside accepted plan capabilities")
                if not permitted_call(plan, protocol.active_step, request):
                    raise WorkerDispatchError("Tool effect outside the user-authorized target")
                # A restored authorization must not execute an already captured
                # success. Use durable state, not the older authorization input.
                dispatch_context = controller_input.model_copy(update={
                    "identity": execution_state.protocol_visible.identity,
                    "cursor": protocol.cursor,
                    "active_plan": plan,
                    "active_step": execution_state.protocol_visible.active_step,
                    "tool_execution_history": execution_state.working.tool_execution_history,
                })
                try:
                    reject_duplicate_successful_calls([(request.tool_name, request.arguments)], dispatch_context)
                except DuplicateSuccessfulCall as exc:
                    raise WorkerDispatchError(str(exc)) from exc
                selected_tool_runtime = tool_runtime or self._tool_runtime
                if status is not None:
                    active_step = execution_state.protocol_visible.active_step
                    status.set_brain_step_context(
                        execution_id=execution_state.protocol_visible.identity.execution_id,
                        plan=plan,
                        step_id=active_step.step_id if active_step is not None else None,
                    )
                    status.update_tool_request(request)
                if request.tool_name == "compute_python" and request.arguments.get("inputs") is not None:
                    from core.compute_inputs import compute_stdin

                    execute_bound = getattr(selected_tool_runtime, "execute_bound_compute", None)
                    if not callable(execute_bound):
                        raise WorkerDispatchError("Tool transport does not support bound compute inputs")
                    try:
                        stdin = compute_stdin(request.arguments, dispatch_context)
                    except ValueError as exc:
                        raise WorkerDispatchError("Invalid or stale compute evidence binding") from exc
                    result = execute_bound(request, execution_state, decision, stdin)
                else:
                    execute_authorized = getattr(selected_tool_runtime, "execute_authorized", None)
                    result = (
                        execute_authorized(request, execution_state, decision)
                        if callable(execute_authorized)
                        else selected_tool_runtime.execute(request)
                    )
                if not isinstance(result, ToolResult):
                    raise WorkerDispatchError("Tool runtime returned an invalid result type")
                if result.request_id != request.request_id:
                    raise WorkerDispatchError("Tool result request identity mismatch")
                return result

            case ControllerDecisionType.PAUSE:
                if decision.next_worker not in (None, WorkerRole.CONTROLLER):
                    raise WorkerDispatchError("PAUSE contains a mismatched worker")
                return None

            case _:
                raise WorkerDispatchError(
                    f"Unsupported Controller decision: {decision.decision_type.value}"
                )

    def _dispatch_finalizer(
        self,
        execution_state: ExecutionState,
        decision: ControllerDecision,
        controller_input: ControllerInput,
    ) -> FinalizationResult:
        allowed_workers = {
            ControllerDecisionType.TERMINATE: (None, WorkerRole.CONTROLLER),
            ControllerDecisionType.CANCEL: (WorkerRole.CONTROLLER,),
        }
        expected_workers = allowed_workers.get(decision.decision_type)
        if expected_workers is None or decision.next_worker not in expected_workers:
            raise WorkerDispatchError(
                "Terminal decision does not authorize Finalizer execution"
            )

        protocol = execution_state.protocol_visible
        if protocol.status == ExecutionStatus.NON_TERMINAL:
            raise WorkerDispatchError("Finalizer requires terminal ExecutionState")

        direct_response = bool(
            protocol.accepted_direct_response is not None
            or (protocol.status == ExecutionStatus.COMPLETED
            and protocol.active_plan is None
            and controller_input.brain_result is not None
            and controller_input.brain_result.outcome == BrainOutcome.FINAL_ANSWER)
        )
        request = FinalizationRequest(
            identity=protocol.identity,
            status=protocol.status,
            context=controller_input.context,
            accepted_plan=protocol.active_plan,
            tool_execution_history=controller_input.tool_execution_history,
            completed_step_ids=protocol.completed_step_ids,
            accepted_step_results=tuple(
                AcceptedStepResult(completion_evidence=evidence)
                for evidence in protocol.completion_provenance
            ),
            accepted_direct_response=protocol.accepted_direct_response,
            terminal_reason=decision.failure_reason or decision.reason,
            direct_response=direct_response,
            cancellation_source=protocol.cancellation_source,
        )
        from core.logging.live_status import current_live_status
        status = current_live_status()
        if status is not None:
            status.update("finalizer")
        result = self._finalizer.finalize(request)
        if not isinstance(result, FinalizationResult):
            raise WorkerDispatchError("Finalizer returned an invalid result type")
        return result

    @staticmethod
    def _require_worker(
        decision: ControllerDecision,
        expected: WorkerRole,
    ) -> None:
        if decision.next_worker != expected:
            raise WorkerDispatchError(
                f"{decision.decision_type.value} does not authorize {expected.value}"
            )


__all__ = [
    "ExecutionDriver",
    "ExecutionDriverTurn",
    "WorkerDispatchError",
    "WorkerResult",
]
