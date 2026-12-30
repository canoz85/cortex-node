"""Provider-facing structured Planner proposal contract."""

from collections.abc import Mapping
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, model_validator
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticCustomError
from core.protocol.models import DeliverableKind, MAX_PLANNER_DIRECT_RESPONSE_CHARS, TargetValue


# Includes hidden reasoning: leave headroom above the observed 1,148-token plan.
MAX_PLANNER_GENERATION_TOKENS = 4096

PLANNER_LENGTH_DIAGNOSTIC = (
    "Planner response reached the permitted generation limit before completing "
    "the required structured proposal. Return the required proposal directly and concisely."
)


class PlannerProposalResultType(str, Enum):
    PLAN_PROPOSED = "PLAN_PROPOSED"
    NO_PLAN_REQUIRED = "NO_PLAN_REQUIRED"
    NEEDS_INPUT = "NEEDS_INPUT"
    PLANNING_FAILED = "PLANNING_FAILED"


def _step_schema(schema):
    fields = schema["properties"]
    if fields["deliverable_kind"].get("const") == "semantic":
        del fields["deliverable_kind"]
    for name in ("primary_tool", "collection_target"):
        if fields[name].get("type") == "null":
            del fields[name]
    if fields["input_refs"].get("maxItems") == 0:
        del fields["input_refs"]
    if "deliverables" not in schema["required"]:
        schema["required"].append("deliverables")
    fields["deliverables"] = {"type": "array", "items": {"type": "string", "minLength": 1}}


class ProposedStep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=_step_schema)
    # Older typed proposals can still carry a title and explicit identity.
    step_id: SkipJsonSchema[str | None] = Field(default=None, min_length=1)
    title: SkipJsonSchema[str | None] = Field(default=None, min_length=1)
    description: str = Field(min_length=1)
    deliverable_kind: DeliverableKind = "semantic"
    deliverables: tuple[str, ...] | None = None
    primary_tool: str | None = Field(default=None, min_length=1)
    collection_target: dict[str, TargetValue] | None = None
    dependencies: tuple[str, ...] = ()
    input_refs: tuple[str, ...] = ()


class PlannerProposal(BaseModel):
    """One strict schema envelope with four explicit result variants."""
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra={
        "if": {"properties": {"result": {"const": "PLAN_PROPOSED"}}},
        "then": {"required": ["steps"], "properties": {"message": False}},
        "else": {"required": ["message"], "properties": {"steps": False}},
    })
    result: PlannerProposalResultType
    route: Literal["conversation", "info", "action", "clarify"] | None = Field(
        default=None, description="Use action only for user-requested effects. Unmarked plans are read-only.",
    )
    objective: SkipJsonSchema[str] = ""
    steps: tuple[ProposedStep, ...] = ()
    message: str = Field(default="", description=f"Direct answers up to {MAX_PLANNER_DIRECT_RESPONSE_CHARS} characters.")

    @model_validator(mode="after")
    def variant_shape(self):
        if self.result == PlannerProposalResultType.PLAN_PROPOSED:
            if not self.steps:
                raise ValueError("PLAN_PROPOSED requires at least one step")
        elif self.steps:
            raise ValueError(f"{self.result.value} cannot contain steps")
        elif not self.message.strip():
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
    historical_refs: tuple[str, ...] = (), revising: bool = False,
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
        common = {
            "step_id": (str, Field(min_length=1)) if revising else (SkipJsonSchema[None], None),
            "title": (SkipJsonSchema[None], None),
            "deliverables": (tuple[str, ...], ...),
            "input_refs": (tuple[str, ...], Field(default=(), json_schema_extra=ref_constraints)),
        }
        definitions = tuple(d for name in names if (d := get_tool_definition(name)))
        mutations = tuple(d.name for d in definitions if d.mutating)

        semantic = create_model(
            "SemanticStep", __base__=ProposedStep,
            deliverable_kind=(Literal["semantic"], "semantic"),
            primary_tool=(Literal.__getitem__(mutations) | None if mutations else None, None),
            collection_target=(None, None), **common,
        )
        step = semantic
        exact = tuple(d for d in definitions if d.exact_collection_outputs)
        with_selectors = tuple(d.name for d in exact if d.collection_target_schema is not None)
        without_selectors = tuple(d.name for d in exact if d.collection_target_schema is None)
        if with_selectors:
            step = step | create_model(
                "ExactTargetStep", __base__=ProposedStep,
                deliverable_kind=(Literal["exact_enumeration"], ...),
                primary_tool=(Literal.__getitem__(with_selectors), ...),
                collection_target=(dict[str, TargetValue], Field(
                    description="Use only the producer's target_fields. Exclude pagination.",
                )), **common,
            )
        if without_selectors:
            step = step | create_model(
                "ExactUnscopedStep", __base__=ProposedStep,
                deliverable_kind=(Literal["exact_enumeration"], ...),
                primary_tool=(Literal.__getitem__(without_selectors), ...),
                collection_target=(None, None), **common,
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
