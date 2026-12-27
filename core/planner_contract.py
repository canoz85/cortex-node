"""Provider-facing structured Planner proposal contract."""

from collections.abc import Mapping
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, model_validator
from pydantic_core import PydanticCustomError
from core.protocol.models import DeliverableKind, MAX_PLANNER_DIRECT_RESPONSE_CHARS, TargetValue


class PlannerProposalResultType(str, Enum):
    PLAN_PROPOSED = "PLAN_PROPOSED"
    NO_PLAN_REQUIRED = "NO_PLAN_REQUIRED"
    NEEDS_INPUT = "NEEDS_INPUT"
    PLANNING_FAILED = "PLANNING_FAILED"


def _step_schema(schema):
    # Constrain new generation. Older typed proposals are bound to their title
    # by Controller validation and cannot implicitly become acquisition-only.
    if schema["properties"]["deliverable_kind"].get("const") == "semantic":
        schema["required"].append("deliverables")
        schema["properties"]["deliverables"] = {"type": "array", "items": {"type": "string", "minLength": 1}}


class ProposedStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=_step_schema)
    step_id: str = Field(min_length=1)
    title: str = Field(
        min_length=1,
        description="Controller-accepted executable step scope. Include known resolved values here or in description unless supplied by input_refs.",
    )
    description: str = Field(
        min_length=1,
        description="What the worker must accomplish. Include resolved context except data selected by input_refs.",
    )

    deliverable_kind: DeliverableKind = Field(
        description=(
            "Classify the intended step answer: semantic for a derived finding, explanation, "
            "selection or interpretation; exact_enumeration when the collection itself is "
            "the answer and every member must be preserved exactly. Supporting discovery "
            "collections alone do not make a step exact_enumeration. For exact_enumeration "
            "primary_tool must identify the intended exact collection producer."
        ),
    )
    deliverables: tuple[str, ...] | None = Field(
        default=None, description="One distinct short label per requested result or target. "
        "Use [] only for intermediate acquisition feeding a dependent step.",
    )
    primary_tool: str | None = Field(default=None, min_length=1)
    collection_target: dict[str, TargetValue] | None = Field(
        default=None, description="For exact enumeration, identify the intended collection using "
        "only the producer's target_fields. Omit for a producer without target_fields.",
    )
    dependencies: tuple[str, ...] = ()
    input_refs: tuple[str, ...] = ()


class PlannerProposal(BaseModel):
    """One strict schema envelope with four explicit result variants."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    result: PlannerProposalResultType
    route: Literal["conversation", "info", "action", "clarify"] | None = Field(
        default=None, description="Use action only for user-requested effects. Unmarked plans are read-only.",
    )
    objective: str = ""
    steps: tuple[ProposedStep, ...] = ()
    message: str = Field(
        default="",
        description=(
            "For NEEDS_INPUT, the concrete non-empty question to ask the user. "
            f"For NO_PLAN_REQUIRED, the direct answer, at most {MAX_PLANNER_DIRECT_RESPONSE_CHARS} characters. "
            "For other result variants, optional explanatory text."
        ),
    )
    @model_validator(mode="after")
    def variant_shape(self):
        if self.result == PlannerProposalResultType.PLAN_PROPOSED:
            if not self.steps:
                raise ValueError("PLAN_PROPOSED requires at least one step")
        elif self.steps:
            raise ValueError(f"{self.result.value} cannot contain steps")
        if self.result in {
            PlannerProposalResultType.NO_PLAN_REQUIRED,
            PlannerProposalResultType.NEEDS_INPUT,
            PlannerProposalResultType.PLANNING_FAILED,
        } and not self.message.strip():
            raise ValueError(f"{self.result.value} requires a non-empty message")
        if self.result == PlannerProposalResultType.NO_PLAN_REQUIRED:
            # The variant's answer has the same bound as the downstream result.
            if len(self.message.strip()) > MAX_PLANNER_DIRECT_RESPONSE_CHARS:
                raise ValueError(f"NO_PLAN_REQUIRED message exceeds the {MAX_PLANNER_DIRECT_RESPONSE_CHARS}-character limit")
        return self


class PlannerInvalidOutputError(ValueError):
    """Provider data did not satisfy PlannerProposal."""

    def __init__(self, message: str, *, preserve_info_route: bool = False):
        super().__init__(message)
        self.preserve_info_route = preserve_info_route


class _AuthorizedPlannerProposal(PlannerProposal):
    @model_validator(mode="wrap")
    @classmethod
    def preserve_read_only_route(cls, value, handler):
        try:
            return handler(value)
        except ValidationError as exc:
            if not isinstance(value, Mapping) or value.get("route") != "info":
                raise
            # Branch errors used to reach normalization with a parsed info
            # route. Keep that restriction across retries without recovering
            # raw JSON or granting any effect authority to a rejected proposal.
            raise ValidationError.from_exception_data(cls.__name__, [
                *exc.errors(include_url=False),
                {"type": PydanticCustomError("planner_info_route", "Preserve info route"),
                 "loc": ("route",), "input": "info"},
            ]) from exc


def authorized_planner_schema(
    available_tools: tuple[str, ...], *, max_steps: int,
    historical_refs: tuple[str, ...] = (),
) -> type[PlannerProposal]:
    """Bind generation to the authorized tools and historical catalog for this request."""
    from tools.registry import get_tool_definition

    names = tuple(sorted(set(available_tools)))
    if names:
        refs = sorted(set(historical_refs))
        # These restrictions apply to the wire schema only. The runtime must
        # still receive invalid declarations to issue historical-input feedback
        # and preserve the affected step IDs during correction.
        ref_constraints = {"items": {"type": "string", "enum": refs}} if refs else {"maxItems": 0}
        input_refs = (tuple[str, ...], Field(default=(), json_schema_extra=ref_constraints))

        semantic = create_model(
            "SemanticStep", __base__=ProposedStep,
            deliverable_kind=(Literal["semantic"], ...),
            primary_tool=(Literal.__getitem__(names) | None, None),
            collection_target=(None, None), input_refs=input_refs,
        )
        step = semantic
        exact = tuple(definition for name in names
                      if (definition := get_tool_definition(name)) and definition.exact_collection_outputs)
        with_selectors = tuple(d.name for d in exact if d.collection_target_schema is not None)
        without_selectors = tuple(d.name for d in exact if d.collection_target_schema is None)
        if with_selectors:
            step = step | create_model(
                "ExactTargetStep", __base__=ProposedStep,
                deliverable_kind=(Literal["exact_enumeration"], ...),
                primary_tool=(Literal.__getitem__(with_selectors), ...),
                collection_target=(dict[str, TargetValue], Field(
                    description="Use only the producer's target_fields. Exclude pagination.",
                )), input_refs=input_refs,
            )
        if without_selectors:
            step = step | create_model(
                "ExactUnscopedStep", __base__=ProposedStep,
                deliverable_kind=(Literal["exact_enumeration"], ...),
                primary_tool=(Literal.__getitem__(without_selectors), ...),
                collection_target=(None, None), input_refs=input_refs,
            )
        steps_type = tuple[step, ...]
        steps_field = Field(default=(), max_length=max_steps)
    else:
        # No executable step is possible; the other result variants remain valid.
        steps_type = tuple[()]
        steps_field = Field(default=())
    return create_model(
        "AuthorizedPlannerProposal", __base__=_AuthorizedPlannerProposal,
        steps=(steps_type, steps_field),
    )
