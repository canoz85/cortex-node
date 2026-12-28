"""Framework-neutral Brain execution-reasoning service."""

from typing import Protocol

from core.brain.contract import BrainMessage
from core.brain.prompt import BRAIN_OUTPUT_PROTOCOL, _build_execution_messages
from core.protocol.enums import BrainOutcomeKind
from core.protocol.historical_inputs import HistoricalInputError
from core.protocol.models import BrainInput, BrainOutcome


class BrainProvider(Protocol):
    def generate(
        self, brain_input: BrainInput, messages: tuple[BrainMessage, ...],
    ) -> BrainOutcome:
        """Invoke a model and normalize its output before returning."""
        ...


class BrainService:
    def __init__(
        self, *, provider: BrainProvider, agent_system_prompt: str,
    ):
        self.provider = provider
        self.agent_system_prompt = agent_system_prompt

    def run(self, brain_input: BrainInput) -> BrainOutcome:

        finalization_requested = (
            brain_input.direct_response
            or (
                brain_input.active_plan is not None
                and brain_input.active_step is None
            )
        )

        if finalization_requested:
            return BrainOutcome(
                outcome=BrainOutcomeKind.FINAL_ANSWER_READY,
                message="Finalization requested.",
            )

        if brain_input.active_step is None:
            return BrainOutcome(
                outcome=BrainOutcomeKind.INVALID_OUTPUT,
                error_code="active_step_required", message="Brain requires an authorized active step.",
            )
        try:
            messages = _build_execution_messages(
                system_prompt=self.agent_system_prompt, brain_input=brain_input,
            )
        except HistoricalInputError as exc:
            return BrainOutcome(outcome=BrainOutcomeKind.INVALID_OUTPUT,
                                step_id=brain_input.active_step.step_id,
                                error_code=exc.code, message=str(exc))
        messages.insert(-1, BrainMessage(role="system", content=BRAIN_OUTPUT_PROTOCOL))
        return self.provider.generate(brain_input, tuple(messages))
