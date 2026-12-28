"""Shared structural admissibility checks; never judge semantic plan quality."""

from collections.abc import Sized
import re

from core.protocol.enums import PlanningOperation, StepStatus
from core.protocol.models import ExecutionPlan, ExecutionStep, PlanningRequest
from core.protocol.historical_inputs import HistoricalInputError, bind_inputs
from pydantic import ValidationError
from tools.registry import get_tool_definition


MAX_PROPOSED_STEPS = 4
INFO_REQUIRES_RUNTIME_EVIDENCE = (
    "NO_PLAN_REQUIRED cannot satisfy info: read-only runtime evidence is required"
)
EXACT_PRODUCER_REQUIRED = (
    "exact_enumeration requires an authorized primary_tool marked exact_enumeration. "
    "Set collection_target using target_fields when declared; otherwise omit it."
)
INVALID_COLLECTION_TARGET = (
    "For exact producers with target_fields, collection_target must be an object with the declared selectors "
    "(or {} for defaults), excluding pagination. Otherwise omit collection_target."
)


class PlanValidationError(ValueError):
    """A candidate violates a mechanically checkable planning invariant."""


class CollectionIntentError(PlanValidationError):
    """Repairable mismatch between an answer and its proposed producer."""


def validate_collection_intent(step: ExecutionStep) -> ExecutionStep:
    """Freeze effective selectors so defaults cannot drift across replay."""
    if step.deliverable_kind == "exact_enumeration":
        definition = get_tool_definition(step.primary_tool) if step.primary_tool else None
        if not definition or not definition.exact_collection_outputs:
            raise CollectionIntentError(EXACT_PRODUCER_REQUIRED)
        if definition.collection_target_schema is not None:
            if step.collection_target is None:
                raise CollectionIntentError(INVALID_COLLECTION_TARGET)
            try:
                target = definition.collection_target(dict(step.collection_target))
            except ValidationError as exc:
                raise CollectionIntentError(INVALID_COLLECTION_TARGET) from exc
            return step.model_copy(update={"collection_target": target})
    if step.collection_target is not None:
        raise CollectionIntentError(INVALID_COLLECTION_TARGET)
    return step


# Only the current human request and clarification can supply effect targets.
# Literal command forms are intentionally narrow. General prose, tool outputs,
# planner wording and a bare action route cannot authorize a mutation.
_TARGET_FIELDS = {
    "write_file": "path", "apply_patch": "path", "make_directory": "path",
    "run_python": "path", "install_package": "package_name", "source_snapshot": "url",
    "execute_abap_report": "report_name", "download_comfy_output_image": "save_path",
}
_EFFECT_COMMANDS = {
    "write_file": r"(?:write|create|save|overwrite)(?: (?:the |a )?file)?",
    "apply_patch": r"(?:patch|edit|update)(?: (?:the )?file)?",
    "make_directory": r"(?:create|make) (?:a )?(?:directory|folder)",
    "run_python": r"run(?: (?:the )?(?:python )?script)?",
    "install_package": r"install(?: package)?",
    "source_snapshot": r"(?:snapshot|save a snapshot of)",
    "download_comfy_output_image": r"download (?:to|as)",
}
_METHOD = re.compile(
    r"(?i)(?:\b(?:use|using|via|with|through|invoke|call|run)\s+(?:only\s+)?|^\s*(?:please\s+)?)"
    r"(?:the\s+)?[\x60'\"]?([a-z]\w*_\w+)\b"
)


def requested_methods(context):
    methods = set()
    for text in (context.user_request, context.clarification or ""):
        for match in _METHOD.finditer(text):
            name = match[1].lower()
            if get_tool_definition(name) and not re.search(
                r"(?i)\b(?:not|never|don't|avoid|without|instead of)\s*$", text[:match.start()]
            ):
                methods.add(name)
    return methods


def requested_effects(context):
    effects = set()
    for text in (context.user_request, context.clarification or ""):
        if re.search(r"(?i)\b(?:never|not|don't|without|avoid|unless|if|instead of)\b", text):
            continue
        for clause in re.split(r"(?i);|\s+and (?:then )?(?=(?:list|create|write|read|download|run|save|edit|patch)\b)", text):
            command = re.sub(r"(?i)^(?:please\s+)?", "", clause.strip())
            before = len(effects)
            for name, field in _TARGET_FIELDS.items():
                verb = _EFFECT_COMMANDS.get(name, name)
                match = re.fullmatch(
                    rf"(?i)(?:(?:use\s+)?[\x60]?{name}[\x60]?|{verb})\s+(?:named\s+)?"
                    r"(?:[\x60'\"]([^\x60'\"]+)[\x60'\"]|([^\s,;!?]+?))[.]?"
                    r"(?: (?:with|containing) [^\n;]+)?", command)
                if not match:
                    continue
                target = match[1] or match[2]
                if field in {"path", "save_path"}:
                    if (target.startswith(("/", "\\")) or ":" in target
                            or ".." in target.replace("\\", "/").split("/")
                            or (name == "run_python" and not target.endswith(".py"))
                            or (name in {"write_file", "apply_patch"} and not match[1]
                                and not re.search(r"\.\w+$", target))):
                        continue
                effects.add((name, target))
            if re.match(r"(?i)^(?:(?:use |run )?run_comfy_workflow|(?:generate|render|create) (?:an? )?(?:image|picture))\b", command):
                effects.add(("run_comfy_workflow", ""))
            if re.fullmatch(r"(?i)(?:(?:use )?rag_refresh_index|(?:refresh|rebuild) (?:the )?(?:rag|knowledge) index)[.]?", command):
                effects.add(("rag_refresh_index", ""))
            if len(effects) == before:
                break  # Never reinterpret the tail of arbitrary prose as a command.
    return effects


def effect_key(call):
    field = _TARGET_FIELDS.get(call.tool_name)
    target = call.arguments.get(field) if field else ""
    return call.tool_name, target if isinstance(target, str) else None


def permitted_call(plan, step, call):
    definition = get_tool_definition(call.tool_name)
    if not definition or not definition.mutating:
        return True
    if (not plan or not step or step.primary_tool != call.tool_name
            or call.tool_name not in (plan.available_tools or ())):
        return False
    return effect_key(call) in plan.effects


def validate_direct_response_route(request: PlanningRequest, *, route: str | None = None) -> None:
    """A read-only evidence requirement on either side rules out a direct answer."""
    if "info" in (request.planner_route, route):
        raise PlanValidationError(INFO_REQUIRES_RUNTIME_EVIDENCE)
    if requested_methods(request.context) or requested_effects(request.context):
        raise PlanValidationError("Direct answer cannot satisfy an explicitly requested operation")


def authorized_completed_steps(
    request: PlanningRequest, accepted_plan: ExecutionPlan | None = None,
) -> tuple[ExecutionStep, ...]:
    """Validate completed dependency context against the authorized base only."""
    if request.operation == PlanningOperation.CREATE:
        return ()
    base = accepted_plan if accepted_plan is not None else request.base_plan
    if (base is None or request.base_plan is None
            or request.base_plan_id != base.plan_id
            or request.base_revision != base.revision
            or request.base_plan_id != request.base_plan.plan_id
            or request.base_revision != request.base_plan.revision):
        raise PlanValidationError("stale_or_mismatched_base_revision")
    ids = request.completed_step_ids
    by_id = {step.step_id: step for step in base.steps}
    base_snapshot = {step.step_id: step for step in request.base_plan.steps}
    snapshot = {step.step_id: step for step in request.completed_steps}
    completed_ids = {step.step_id for step in base.steps if step.status == StepStatus.COMPLETED}
    if (len(by_id) != len(base.steps) or len(base_snapshot) != len(request.base_plan.steps)
            or len(ids) != len(set(ids))
            or len(snapshot) != len(request.completed_steps)
            or set(ids) != completed_ids or set(snapshot) != completed_ids
            or any(snapshot[step_id] != by_id[step_id] for step_id in completed_ids)
            or any(snapshot[step_id] != base_snapshot.get(step_id) for step_id in completed_ids)):
        raise PlanValidationError("completed_work_snapshot_mismatch")
    return tuple(by_id[step_id] for step_id in ids)


def first_ready_step(
    plan: ExecutionPlan, *, completed_steps: tuple[ExecutionStep, ...] = (),
) -> ExecutionStep | None:
    """First pending step with completed prerequisites, in stored plan order."""
    completed = {step.step_id for step in (*plan.steps, *completed_steps)
                 if step.status == StepStatus.COMPLETED}
    return next((step for step in plan.steps
                 if step.status == StepStatus.PENDING
                 and step.step_id not in completed
                 and set(step.depends_on_step_ids) <= completed), None)


def validate_proposed_step_count(steps: Sized) -> None:
    if not steps:
        raise PlanValidationError("PLAN_PROPOSED requires at least one step")
    if len(steps) > MAX_PROPOSED_STEPS:
        raise PlanValidationError(f"PLAN_PROPOSED exceeds the {MAX_PROPOSED_STEPS}-step limit")


def authorized_plan_tools(request: PlanningRequest, *, route: str | None = None) -> set[str]:
    """Consume capability facts and the existing info-route effect restriction."""
    available = set(request.capabilities.available_tools)
    if request.base_plan is not None and request.base_plan.available_tools is not None:
        available.intersection_update(request.base_plan.available_tools)
    targets = request.base_plan.effects if request.base_plan else requested_effects(request.context)
    effects = set() if "info" in (request.planner_route, route) else {name for name, _ in targets}
    available = {name for name in available
                 if not (definition := get_tool_definition(name)) or not definition.mutating or name in effects}
    return available - set(request.capabilities.unavailable_tools)


def _validate_graph(
    step_ids: tuple[str, ...], dependencies: dict[str, tuple[str, ...]], *,
    completed_steps: tuple[ExecutionStep, ...] = (),
) -> None:
    # Completed definitions are supplied by Controller, never by model claims.
    all_dependencies = {step.step_id: step.depends_on_step_ids for step in completed_steps}
    all_dependencies.update(dependencies)
    known = set(step_ids) | {step.step_id for step in completed_steps}
    for step_id, refs in all_dependencies.items():
        if len(refs) != len(set(refs)):
            raise PlanValidationError(f"step '{step_id}' contains duplicate dependencies")
        for ref in refs:
            if ref not in known:
                raise PlanValidationError(f"step '{step_id}' references unknown dependency '{ref}'")
            if ref == step_id:
                raise PlanValidationError(f"step '{step_id}' cannot depend on itself")
    visiting, visited = set(), set()

    def visit(step_id):
        if step_id in visiting:
            raise PlanValidationError("proposed step dependency graph is cyclic")
        if step_id in visited:
            return
        visiting.add(step_id)
        for ref in all_dependencies[step_id]:
            visit(ref)
        visiting.remove(step_id)
        visited.add(step_id)

    for step_id in all_dependencies:
        visit(step_id)


def validate_execution_plan(
    plan: ExecutionPlan, request: PlanningRequest, *, route: str | None = None,
    reconciled: bool = False,
) -> ExecutionPlan:
    """Check a proposal or reconciled candidate against its planning authorization.

    Historical completed steps do not consume a revised unfinished-step budget.
    Normalization also checks the provider's original proposal length. Reconciliation
    alone preserves completed definitions and assigns accepted revision numbers.
    Free-text constraints are projected as guidance, not parsed as executable policy.
    """
    try:
        plan = ExecutionPlan.model_validate(plan.model_dump())
    except ValidationError as exc:
        raise PlanValidationError("invalid_execution_plan_model") from exc
    completed = authorized_completed_steps(request)
    completed_ids = {step.step_id for step in completed}
    if request.operation == PlanningOperation.CREATE:
        # Plan IDs are opaque; request identity/sequence bind CREATE to execution.
        if plan.revision != 1 or any((request.base_plan, request.base_plan_id,
                                      request.base_revision, request.completed_steps,
                                      request.completed_step_ids)):
            raise PlanValidationError("initial_plan_scope_mismatch")
    elif (plan.plan_id != request.base_plan_id
          or (reconciled and plan.revision != request.base_revision + 1)):
        raise PlanValidationError("revision_plan_scope_mismatch")
    steps = tuple(step for step in plan.steps if step.step_id not in completed_ids)
    if request.feedback and request.feedback.code == "historical_input":
        # A correction cannot erase a declared dependency or move it to an
        # unrelated step. A new clarification may supply the input directly.
        selected = {step.step_id for step in steps if step.input_refs}
        if not selected or not set(request.input_step_ids) <= selected:
            raise HistoricalInputError("historical_input_missing")
    validate_proposed_step_count(steps)
    ids = tuple(step.step_id for step in plan.steps)
    if len(ids) != len(set(ids)):
        raise PlanValidationError("proposed step ids must be unique")
    if any(not step_id.strip() or step_id != step_id.strip() for step_id in ids):
        raise PlanValidationError("proposed step ids must be non-empty and normalized")
    _validate_graph(ids, {step.step_id: step.depends_on_step_ids for step in plan.steps},
                    completed_steps=completed)
    if plan.available_tools is None:
        raise PlanValidationError("plan_capability_ceiling_missing")
    available = authorized_plan_tools(request, route=route)
    unavailable = set(request.capabilities.unavailable_tools)
    ceiling = set(plan.available_tools)
    if not ceiling <= available:
        raise PlanValidationError("plan_capability_exceeds_controller_ceiling")
    methods = requested_methods(request.context)
    effects = request.base_plan.effects if request.base_plan else tuple(sorted(requested_effects(request.context)))
    if request.base_plan:
        methods.update(request.base_plan.required_methods)
    if len(plan.steps) > 1 and methods - {s.primary_tool for s in (*completed, *plan.steps)}:
        raise PlanValidationError("Assign each requested method to its responsible step")
    if not methods <= ceiling:
        raise PlanValidationError("Required method unavailable: " + ", ".join(sorted(methods - ceiling)))
    dependencies = {dep for step in plan.steps for dep in step.depends_on_step_ids}
    validated = {}
    for index, step in enumerate(steps, start=1):
        if not step.title.strip() or not step.description.strip():
            raise PlanValidationError("proposed step titles and descriptions must be non-empty")
        if step.status != StepStatus.PENDING or step.attempt != 0:
            raise PlanValidationError("planner_authored_lifecycle_state")
        if step.deliverables == () and step.step_id in dependencies:
            step = step.model_copy(update={"deliverable_kind": "semantic", "collection_target": None})
        try:
            step = validate_collection_intent(step)
        except CollectionIntentError as exc:
            raise CollectionIntentError(f"Step {index}: {exc}") from exc
        labels = step.deliverables
        if labels is None and step.completion_requirement is None:
            labels = (step.title,)
        if labels is not None:
            if (any(not label.strip() or label != label.strip() for label in labels)
                    or (not labels and step.step_id not in dependencies)
                    or (step.deliverable_kind == "exact_enumeration" and len(labels) != 1)):
                raise PlanValidationError("Invalid deliverables for step")
            step = step.model_copy(update={"deliverables": labels})
        validated[step.step_id] = bind_inputs(request, plan, step)
        tool = step.primary_tool
        if tool is None:
            if not ceiling:
                raise PlanValidationError("No executable steps are allowed without authorized tools")
            continue
        if not tool.strip():
            raise PlanValidationError("primary_tool cannot be empty")
        if tool in unavailable:
            raise PlanValidationError(f"primary_tool '{tool}' is unavailable")
        if tool not in available:
            raise PlanValidationError(f"primary_tool '{tool}' is unknown")
        if tool not in ceiling:
            raise PlanValidationError(f"primary_tool '{tool}' is outside plan capability ceiling")
    if first_ready_step(plan, completed_steps=completed) is None:
        raise PlanValidationError("plan_has_no_ready_unfinished_step")
    bound = tuple(validated.get(s.step_id, s) for s in plan.steps)
    remaining = [step for step in bound if step.step_id not in completed_ids]
    labels = [label for step in (*completed, *remaining) for label in step.deliverables or ()]
    if len(set(labels)) != len(labels):
        raise PlanValidationError("Duplicate deliverable")
    if request.base_plan and not {
        (label, step.deliverable_kind) for step in request.base_plan.steps for label in step.deliverables or ()
    } <= {(label, step.deliverable_kind) for step in (*completed, *remaining) for label in step.deliverables or ()}:
        raise PlanValidationError("Revision dropped a requested deliverable")
    return plan.model_copy(update={"steps": bound, "required_methods": tuple(sorted(methods)), "effects": effects})
