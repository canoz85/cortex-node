"""Immutable execution protocol contracts.

These models provide a typed contract layer aligned with CEP/CIS semantics while
remaining independent from current runtime orchestration modules.
"""

from __future__ import annotations

from typing import Any, Literal

from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue as DomainJsonValue,
    StrictBool,
    StrictInt,
    StrictStr,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

from core.artifacts import ToolArtifact

from .enums import (
    AsyncJobStatus,
    BrainOutcomeKind,
    CancellationSource,
    ControllerDecisionType,
    EventType,
    ExecutionPhase,
    ExecutionStatus,
    PlannerOutcome,
    PlanningFailureCategory,
    PlanningOperation,
    ReplanTrigger,
    StepStatus,
    WorkerRole,
)


JsonValue = dict[str, Any] | list[Any] | str | int | float | bool | None

StepIdList = tuple[str, ...]
MessageList = tuple[str, ...]
ConstraintList = tuple[str, ...]
MAX_PLANNER_DIRECT_RESPONSE_CHARS = 4000
DeliverableKind = Literal["semantic", "exact_enumeration"]
TargetValue = StrictStr | StrictInt | StrictBool | None

class ImmutableProtocolModel(BaseModel):
    """Base class for frozen, serialization-friendly protocol model contracts.

    Ownership: model-level immutability support for protocol/runtime contract types.
    Visibility: shared utility (applies to both Protocol-visible and Working State).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class ExecutionIdentity(ImmutableProtocolModel):
    """Stable protocol identity for one execution instance.

    Protocol purpose: identify execution and protocol version.
    Runtime purpose: correlate state, events, and checkpoint artifacts.
    Ownership: controller-governed identity continuity.
    Visibility: Protocol-visible State.
    """

    execution_id: str = Field(min_length=1)
    protocol_version: str = Field(min_length=1)
    correlation_id: str | None = None
    session_id: str | None = None


class RetryMetadata(ImmutableProtocolModel):
    """Retry continuity metadata for legal continuation and resume checks.

    Protocol purpose: preserve retry counters/attempt continuity.
    Runtime purpose: support recovery and replay validation.
    Ownership: controller-governed retry progression.
    Visibility: Protocol-visible State (with Working State mirrors allowed).
    """

    step_id: str | None = None
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=0, ge=0)
    last_error_code: str | None = None
    last_error_message: str | None = None


class AsyncJobPolicy(ImmutableProtocolModel):
    """Controller-owned limits for provider-managed asynchronous jobs."""

    visibility_grace_seconds: int = Field(default=15, ge=0)
    poll_interval_seconds: int = Field(default=5, ge=1)
    max_poll_interval_seconds: int = Field(default=30, ge=1)
    execution_timeout_seconds: int = Field(default=1800, ge=1)
    max_poll_failures: int = Field(default=3, ge=1)
    max_submission_attempts: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_async_policy_limits(self) -> "AsyncJobPolicy":
        if self.max_poll_interval_seconds < self.poll_interval_seconds:
            raise ValueError(
                "max_poll_interval_seconds must be greater than or equal to "
                "poll_interval_seconds"
            )
        if self.execution_timeout_seconds < self.visibility_grace_seconds:
            raise ValueError(
                "execution_timeout_seconds must be greater than or equal to "
                "visibility_grace_seconds"
            )
        return self


class CoverageRequirement(ImmutableProtocolModel):
    provider_id: str = Field(min_length=1)
    specification: dict[str, DomainJsonValue] = Field(default_factory=dict)


class AcceptedRequirement(ImmutableProtocolModel):
    execution_id: str
    plan_id: str
    plan_revision: int
    step_id: str
    scope_id: str
    provider_id: str
    provider_version: str
    specification_json: str


class ResolvedCoverage(ImmutableProtocolModel):
    """Authoritative membership, committed once for a requirement scope."""

    scope_id: str
    provider_version: str
    required_item_ids: tuple[str, ...]
    source_evidence_ids: tuple[str, ...] = ()
    evidence_id: str = ""


class CoverageAssessment(ImmutableProtocolModel):
    scope_id: str
    evidence_id: str
    status: Literal["unresolved", "missing", "satisfied", "error", "stale"]
    satisfied_item_ids: tuple[str, ...] = ()
    missing_item_ids: tuple[str, ...] = ()
    reason: str = ""


class ExecutionStep(ImmutableProtocolModel):
    """Typed representation of a single step in an execution plan.

    Protocol purpose: represent step identity and status progression.
    Runtime purpose: provide structured step context to worker roles.
    Ownership: accepted step status is controller-governed.
    Visibility: Protocol-visible State.
    """

    step_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    primary_tool: str | None = None
    # Older runtime/checkpoint steps retain semantic completion behavior.
    deliverable_kind: DeliverableKind = "semantic"
    # Empty means supporting evidence only. None is an older, unbound step.
    deliverables: tuple[str, ...] | None = None
    # Keep accepted selectors immutable, including across checkpoints.
    collection_target: tuple[tuple[str, TargetValue], ...] | None = None
    input_refs: tuple[str, ...] = ()
    input_binding_id: str | None = None
    completion_requirement: CoverageRequirement | None = None

    status: StepStatus = StepStatus.PENDING
    attempt: int = Field(default=0, ge=0)
    depends_on_step_ids: StepIdList = Field(default_factory=tuple)

    @field_validator("collection_target", mode="before")
    @classmethod
    def freeze_target(cls, value):
        return tuple(sorted(value.items())) if isinstance(value, dict) else value

    @field_serializer("collection_target")
    def serialize_target(self, value):
        return dict(value) if value is not None else None

ExecutionStepList = tuple[ExecutionStep, ...]


class ExecutionPlan(ImmutableProtocolModel):
    """Accepted or candidate plan realization with versioned step definitions.

    Protocol purpose: define step sequence and revision continuity.
    Runtime purpose: provide structured plan input to brain/summary flows.
    Ownership: planner proposes, controller accepts active plan revision.
    Visibility: Protocol-visible State.

    The accepted tool ceiling is durable authorization for this plan revision.
    """

    plan_id: str = Field(min_length=1)
    revision: int = Field(default=1, ge=1)
    objective: str = ""
    steps: ExecutionStepList = Field(default_factory=tuple)
    available_tools: tuple[str, ...] | None = None
    required_methods: tuple[str, ...] = ()
    effects: tuple[tuple[str, str], ...] = ()


class ExecutionCursor(ImmutableProtocolModel):
    """Typed cursor pointing to the next legal continuation position.

    Protocol purpose: represent legal resume/replay continuation position.
    Runtime purpose: support deterministic continuation and recovery validation.
    Ownership: controller-governed cursor progression.
    Visibility: Protocol-visible State.
    """

    phase: ExecutionPhase = ExecutionPhase.INITIALIZING
    step_id: str | None = None
    event_index: int = Field(default=0, ge=0)
    plan_revision: int | None = Field(default=None, ge=1)
    step_attempt: int | None = Field(default=None, ge=0)
    current_worker: WorkerRole | None = None
    controller_iteration: int | None = Field(default=None, ge=0)


class ToolRequest(ImmutableProtocolModel):
    """Deterministic tool invocation request produced from role-scoped outputs.

    Protocol purpose: represent a typed tool execution intent.
    Runtime purpose: bridge reasoning output to deterministic tool execution.
    Ownership: produced by role logic, accepted/executed under controller authority.
    Visibility: Protocol-visible exchange object.
    """

    request_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, DomainJsonValue] = Field(default_factory=dict)
    requested_by: WorkerRole = WorkerRole.BRAIN


class ToolInput(ImmutableProtocolModel):
    """Controller-governed input contract for tool execution.

    Protocol purpose: define legal tool execution envelope.
    Runtime purpose: provide the requested tool invocation together with
    execution-scoped protocol context.
    Ownership: prepared by controller.
    Visibility: Protocol-visible envelope.
    """

    identity: ExecutionIdentity
    cursor: ExecutionCursor
    context: "ExecutionContext"

    tool_request: ToolRequest

    active_plan: ExecutionPlan | None = None
    active_step: ExecutionStep | None = None

    retry: RetryMetadata = Field(default_factory=RetryMetadata)


class ContentIntegrity(ImmutableProtocolModel):
    """Explicit indicators for content bounding and truncation.

    Protocol purpose: formalize content integrity and truncation metadata.
    Runtime purpose: allow Controller and Brain to detect truncated output.
    """

    is_truncated: bool = False
    original_bytes: int = Field(default=0, ge=0)
    captured_bytes: int = Field(default=0, ge=0)
    stdout_truncated: bool = False
    stderr_truncated: bool = False


class PaginationMetadata(ImmutableProtocolModel):
    """Pagination tracking for chunked read/list operations.

    Protocol purpose: formalize chunking and pagination offset/limit metadata.
    Runtime purpose: allow Controller to make page continuation decisions.
    """

    has_more: bool = False
    total_items: int = Field(default=0, ge=0)
    returned_items: int = Field(default=0, ge=0)
    offset: int = Field(default=0, ge=0)
    limit: int | None = None


class ArtifactRecord(ImmutableProtocolModel):
    """Track resource or file mutations performed during tool execution."""

    artifact_id: str = Field(min_length=1)
    step_id: str = ""
    path: str = Field(min_length=1)
    action: str = "modified"
    hash_sha256: str | None = None


class ToolResult(ImmutableProtocolModel):
    """Deterministic tool invocation outcome consumed by continuation logic.

    Protocol purpose: represent tool execution outcome for step progression.
    Runtime purpose: support capture, validation, and next-step reasoning.
    Ownership: produced by tool runtime, integrated under controller authority.
    Visibility: Protocol-visible exchange object.
    """

    request_id: str = Field(min_length=1)
    signature: str = ""
    success: bool
    message: str
    rendered_output: str = ""
    data: DomainJsonValue = None
    error_code: str | None = None
    integrity: ContentIntegrity = Field(default_factory=ContentIntegrity)
    pagination: PaginationMetadata | None = None
    is_async_job: bool = False
    async_job_id: str | None = None
    async_job_status: AsyncJobStatus | None = None
    async_terminal: bool = False
    async_observed_at_utc: datetime | None = None
    artifacts: tuple[ToolArtifact, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def validate_async_job_fields(self) -> "ToolResult":
        if not self.is_async_job:
            if any((self.async_job_id, self.async_job_status, self.async_terminal, self.async_observed_at_utc)):
                raise ValueError("async fields require is_async_job=True")
            return self

        if not self.async_job_id:
            raise ValueError("async_job_id is required for async jobs")
        if self.async_job_status is None:
            raise ValueError("async_job_status is required for async jobs")

        is_terminal_status = self.async_job_status in {
            AsyncJobStatus.COMPLETED,
            AsyncJobStatus.FAILED,
            AsyncJobStatus.CANCELLED,
        }
        if self.async_terminal != is_terminal_status:
            raise ValueError("async_terminal must match async_job_status terminality")
        return self


class ToolExecutionRecord(ImmutableProtocolModel):
    execution_id: str | None = None
    plan_id: str | None = None
    plan_revision: int | None = None
    step_id: str

    tool_name: str
    arguments: dict[str, DomainJsonValue] = Field(default_factory=dict)
    result: ToolResult
    artifacts: tuple[ArtifactRecord, ...] = Field(default_factory=tuple)


class ExactCollection(ImmutableProtocolModel):
    """Exact ordered members projected from one accepted tool result."""

    source_record_index: int = Field(ge=0)
    source_request_id: str | None = None
    data_path: tuple[str | int, ...] = Field(default_factory=tuple)
    label: str = "Results"
    # None is an unresolved internal reference; () is a bound empty collection.
    items: tuple[DomainJsonValue, ...] | None = None


class ReplanRequest(ImmutableProtocolModel):
    """Typed replan request generated when plan continuation is insufficient.

    Protocol purpose: capture explicit replan trigger conditions.
    Runtime purpose: provide structured replan signal to controller/planner paths.
    Ownership: produced by role logic, accepted under controller authority.
    Visibility: Protocol-visible exchange object.
    """

    reason: str = Field(min_length=1)
    failed_step_id: str | None = None
    constraints: ConstraintList = Field(default_factory=tuple)
    requested_by: WorkerRole = WorkerRole.BRAIN


class BrainInput(ImmutableProtocolModel):
    """Controller-governed input contract for brain execution.

    Protocol purpose: define legal brain input envelope.
    Runtime purpose: assemble role-scoped context without direct worker coupling.
    Ownership: prepared by runtime services under controller authority.
    Visibility: Protocol-visible envelope with scoped runtime context.
    """

    identity: ExecutionIdentity
    cursor: ExecutionCursor
    context: ExecutionContext
    active_plan: ExecutionPlan | None = None
    active_step: ExecutionStep | None = None
    last_tool_result: ToolResult | None = None
    tool_execution_history: tuple[ToolExecutionRecord, ...] = Field(default_factory=tuple)
    retry: RetryMetadata = Field(default_factory=RetryMetadata)
    direct_response: bool = False
    coverage_assessment: CoverageAssessment | None = None


class SupportedResult(ImmutableProtocolModel):
    """One proposed finding and its checkable source, never trusted provenance."""

    deliverable: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    source: str = Field(min_length=1, description="Captured tool request_id")


class StepCompletionEvidence(ImmutableProtocolModel):
    """Runtime-bound provenance for a semantic Brain completion claim."""

    step_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    tool_request_ids: tuple[str, ...] = Field(default_factory=tuple)
    execution_id: str | None = None
    plan_id: str | None = None
    plan_revision: int | None = Field(default=None, ge=1)
    evidence_id: str | None = None
    exact_collection: ExactCollection | None = None


class AcceptedStepResult(ImmutableProtocolModel):
    """Controller-accepted step semantics supplied to the Finalizer."""

    completion_evidence: StepCompletionEvidence

    @computed_field
    @property
    def semantic_content(self) -> str:
        return self.completion_evidence.summary

    @model_validator(mode="after")
    def validate_controller_binding(self) -> "AcceptedStepResult":
        evidence = self.completion_evidence
        if any(
            value is None
            for value in (
                evidence.execution_id,
                evidence.plan_id,
                evidence.plan_revision,
                evidence.evidence_id,
            )
        ):
            raise ValueError(
                "Accepted step result requires Controller-bound completion evidence"
            )
        if (
            evidence.exact_collection is not None
            and (
                evidence.exact_collection.items is None
                or evidence.exact_collection.source_request_id is None
            )
        ):
            raise ValueError("Accepted exact collection requires Controller-bound items")
        return self


class BrainUsage(ImmutableProtocolModel):
    """Optional accounting values, never provider metadata or lifecycle signals."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class BrainOutcome(ImmutableProtocolModel):
    """Typed outcome contract emitted by brain runtime realization.

    Protocol purpose: represent step-scoped outcome categories.
    Runtime purpose: provide structured next-action candidates for controller evaluation.
    Ownership: produced by brain role, interpreted by controller role.
    Visibility: Protocol-visible exchange object.
    """

    outcome: BrainOutcomeKind
    message: str = ""
    step_id: str | None = None
    tool_request: ToolRequest | None = None
    tool_requests: tuple[ToolRequest, ...] | None = Field(default=None, min_length=2)
    replan_request: ReplanRequest | None = None
    completion_evidence: StepCompletionEvidence | None = None
    results: tuple[SupportedResult, ...] = ()
    error_code: str | None = None
    usage: BrainUsage = Field(default_factory=BrainUsage)
    # Proposed status never selects an outcome.
    proposed_step_status: StepStatus | None = None

    @property
    def kind(self) -> BrainOutcomeKind:
        return self.outcome

    @model_validator(mode="after")
    def validate_payload_kinds(self) -> "BrainOutcome":
        if self.results and self.outcome != BrainOutcomeKind.STEP_COMPLETED:
            raise ValueError("Only completion can propose results")
        if self.tool_request is not None and self.tool_requests is not None:
            raise ValueError("single and batch ToolRequest payloads are exclusive")
        for payload, kind in (
            (self.tool_request, BrainOutcomeKind.TOOL_REQUESTED),
            (self.tool_requests, BrainOutcomeKind.TOOL_REQUESTED),
            (self.replan_request, BrainOutcomeKind.REPLAN_REQUESTED),
            (self.completion_evidence, BrainOutcomeKind.STEP_COMPLETED),
        ):
            if payload is not None and self.outcome != kind:
                raise ValueError("Brain payload does not match outcome kind")
        return self


BrainResult = BrainOutcome


class ToolRequestContinuation(ImmutableProtocolModel):
    """Controller-accepted remainder, bound to one execution/plan/step attempt.

    An empty remainder still scopes the final pending member until consumed.
    These requests are accepted candidates, not execution authorizations.
    """

    execution_id: str = Field(min_length=1)
    plan_id: str = Field(min_length=1)
    plan_revision: int = Field(ge=1)
    step_id: str = Field(min_length=1)
    step_attempt: int = Field(ge=0)
    remaining: tuple[ToolRequest, ...] = ()


class ControllerInput(ImmutableProtocolModel):
    """Controller-governed input contract for continuation decisions.

    Protocol purpose: define legal controller input envelope.
    Runtime purpose: assemble role-scoped execution context and latest worker
    outputs without coupling controller logic to legacy state shape.
    Ownership: prepared by runtime services under controller authority.
    Visibility: Protocol-visible envelope with scoped runtime context.
    """

    identity: ExecutionIdentity
    cursor: ExecutionCursor
    context: "ExecutionContext"
    user_input: str | None = None
    planner_memory_context: PlannerMemoryContext | None = None
    active_plan: ExecutionPlan | None = None
    active_step: ExecutionStep | None = None
    pending_tool_request: ToolRequest | None = None
    tool_request_continuation: ToolRequestContinuation | None = None
    planner_result: PlannerResult | None = None
    brain_result: BrainResult | None = None
    tool_result: ToolResult | None = None
    retry: RetryMetadata = Field(default_factory=RetryMetadata)
    async_policy: AsyncJobPolicy = Field(default_factory=AsyncJobPolicy)
    async_wake_job_id: str | None = None
    async_poll_tool_name: str | None = None
    async_poll_argument_key: str | None = None
    cancel_requested: bool = False
    coverage_assessment: CoverageAssessment | None = None
    accepted_requirements: tuple[AcceptedRequirement, ...] = ()
    completion_validation_id: str | None = None
    completion_validation_error: str | None = None
    tool_execution_history: tuple[ToolExecutionRecord, ...] = Field(default_factory=tuple)
    planning_request: PlanningRequest | None = None
    planning_sequence: int = Field(default=0, ge=0)
    planning_clarification: PlanningClarification | None = None
    completed_step_ids: StepIdList = ()

    def get_step_records(self, step_id: str | None = None) -> tuple[ToolExecutionRecord, ...]:
        target_step_id = step_id or (self.active_step.step_id if self.active_step else None)
        if not target_step_id:
            return self.tool_execution_history
        return tuple(r for r in self.tool_execution_history if r.step_id == target_step_id)

    def _latest_async_results_by_job(
        self,
        step_id: str | None = None,
    ) -> tuple[ToolResult, ...]:
        """Build a monotonic latest-result view for every provider job."""
        latest_by_job_id: dict[str, ToolResult] = {}
        terminal_job_ids: set[str] = set()
        observation_order: list[str] = []

        for record in self.get_step_records(step_id):
            result = record.result
            if not result.is_async_job or result.async_job_id is None:
                continue
            if result.async_job_id in terminal_job_ids:
                continue

            latest_by_job_id[result.async_job_id] = result
            if result.async_job_id in observation_order:
                observation_order.remove(result.async_job_id)
            observation_order.append(result.async_job_id)
            if result.async_terminal:
                terminal_job_ids.add(result.async_job_id)

        return tuple(latest_by_job_id[job_id] for job_id in observation_order)

    def get_latest_async_result(self, step_id: str | None = None) -> ToolResult | None:
        """Return the latest valid async observation for a step from immutable evidence."""
        results = self._latest_async_results_by_job(step_id)
        return results[-1] if results else None

    def get_active_async_job_ids(self, step_id: str | None = None) -> tuple[str, ...]:
        """Return every provider job whose monotonic latest state is non-terminal."""
        return tuple(
            result.async_job_id
            for result in self._latest_async_results_by_job(step_id)
            if not result.async_terminal and result.async_job_id is not None
        )

    def get_nonterminal_async_job_id(self, step_id: str | None = None) -> str | None:
        """Return the active provider job ID for a step, if its latest observation is non-terminal."""
        result = self.get_latest_async_result(step_id)
        if result is None or result.async_terminal:
            return None
        return result.async_job_id

    def has_terminal_async_result(self, job_id: str) -> bool:
        """Report whether immutable evidence contains a terminal observation for a provider job."""
        return any(
            record.result.is_async_job
            and record.result.async_job_id == job_id
            and record.result.async_terminal
            for record in self.tool_execution_history
        )

    def get_async_job_started_at_utc(self, job_id: str) -> datetime | None:
        """Return the earliest recorded observation time for one provider job."""
        observed_times = tuple(
            record.result.async_observed_at_utc
            for record in self.tool_execution_history
            if record.result.is_async_job
            and record.result.async_job_id == job_id
            and record.result.async_observed_at_utc is not None
        )
        return min(observed_times) if observed_times else None

    def get_async_observation_count(
        self,
        job_id: str,
        *,
        excluded_tool_names: frozenset[str] = frozenset(),
    ) -> int:
        """Count status observations used to derive polling backoff."""
        return sum(
            1
            for record in self.tool_execution_history
            if record.result.is_async_job
            and record.result.async_job_id == job_id
            and record.tool_name not in excluded_tool_names
            and record.result.async_job_status in {
                AsyncJobStatus.RUNNING,
                AsyncJobStatus.UNKNOWN,
            }
        )

    def get_consecutive_async_poll_failures(
        self,
        job_id: str,
        *,
        excluded_tool_names: frozenset[str] = frozenset(),
    ) -> int:
        """Count transport/status failures since the latest successful observation."""
        count = 0
        for record in reversed(self.tool_execution_history):
            result = record.result
            if not result.is_async_job or result.async_job_id != job_id:
                continue
            if record.tool_name in excluded_tool_names:
                continue
            if result.async_terminal or result.success:
                break
            count += 1
        return count

    def get_async_submission_attempt_count(
        self,
        step_id: str | None = None,
        *,
        submission_tool_names: frozenset[str] = frozenset(),
        ambiguous_error_codes: frozenset[str] = frozenset(),
    ) -> int:
        """Count immutable submission executions for a step."""
        return sum(
            1
            for record in self.get_step_records(step_id)
            if (
                record.tool_name in submission_tool_names
                and (
                    record.result.is_async_job
                    or record.result.error_code is None
                    or record.result.error_code in ambiguous_error_codes
                )
                if submission_tool_names
                else record.result.async_job_status == AsyncJobStatus.SUBMITTED
            )
        )

    def is_async_job_confirmed_absent(self, job_id: str) -> bool:
        """Read normalized provider visibility without exposing raw payload access."""
        latest = next(
            (
                result
                for result in reversed(self._latest_async_results_by_job())
                if result.async_job_id == job_id
            ),
            None,
        )
        return bool(
            latest is not None
            and isinstance(latest.data, dict)
            and latest.data.get("provider_visibility") == "absent"
        )

    def get_consecutive_failures(self, signature: str | None = None) -> int:
        count = 0
        for record in reversed(self.tool_execution_history):
            if signature and record.result.signature != signature:
                continue
            if not record.result.success:
                count += 1
            else:
                break
        return count

    def has_unresolved_truncation(self, step_id: str | None = None) -> bool:
        records = self.get_step_records(step_id)
        if not records:
            return False
        latest = records[-1]
        if latest.result.integrity.is_truncated:
            return True
        if latest.result.pagination is not None and latest.result.pagination.has_more:
            return True
        return False

    def has_successful_artifact(self, path: str) -> bool:
        for record in self.tool_execution_history:
            if not record.result.success:
                continue
            for art in record.artifacts:
                if art.path == path:
                    return True
        return False


class PlanningCapabilities(ImmutableProtocolModel):
    """Controller-supplied capability ceiling, distinct from model suggestions."""

    available_tools: tuple[str, ...] = ()
    unavailable_tools: tuple[str, ...] = ()
    constraints: ConstraintList = ()

    @model_validator(mode="after")
    def disjoint_tools(self):
        if set(self.available_tools) & set(self.unavailable_tools):
            raise ValueError("available and unavailable tools must be disjoint")
        return self


class ProjectedPlannerAction(ImmutableProtocolModel):
    """Bounded observable action history; never an authoritative semantic fact."""

    signature: str | None = None
    tool_name: str = Field(min_length=1)
    step_ids: StepIdList = ()
    source_request_ids: tuple[str, ...] = ()
    omitted_source_request_count: int = Field(default=0, ge=0)
    occurrence_count: int = Field(ge=1)
    success_count: int = Field(default=0, ge=0)
    failure_count: int = Field(default=0, ge=0)
    latest_outcome: Literal["operational_success", "tool_or_transport_failure"]
    semantic_conclusion: Literal["unknown"] = "unknown"
    first_plan_revision: int | None = Field(default=None, ge=1)
    last_plan_revision: int | None = Field(default=None, ge=1)
    arguments_json: str
    latest_error_code: str | None = None
    latest_message: str = ""
    latest_result_summary: str = ""


class PlannerProgressProjection(ImmutableProtocolModel):
    """Controller-owned, stable revision-decision context derived from tool history."""

    schema_version: int = 1
    action_groups: tuple[ProjectedPlannerAction, ...] = ()
    total_action_group_count: int = Field(default=0, ge=0)
    omitted_action_group_count: int = Field(default=0, ge=0)


class PlanningFeedback(ImmutableProtocolModel):
    """Controller-owned structural defect data for one planning episode."""

    source: Literal["structural_validation"] = "structural_validation"
    code: Literal["invalid_output", "historical_input"] = "invalid_output"
    message: str = Field(min_length=1, max_length=240)


class PlanningRequest(ImmutableProtocolModel):
    """Durable Controller authorization. Snapshots never authorize execution.

    Evidence is serialized JSON to avoid sharing mutable result dictionaries.
    """

    request_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    attempt: int = Field(default=1, ge=1)
    max_attempts: int = Field(default=2, ge=1)
    identity: ExecutionIdentity
    operation: PlanningOperation
    planner_route: Literal["conversation", "info", "action", "clarify"] | None = None
    context: ExecutionContext
    capabilities: PlanningCapabilities
    feedback: PlanningFeedback | None = None
    # Controller-only correction guard. Untrusted step labels stay out of feedback.
    input_step_ids: StepIdList = ()
    sequence: int = Field(ge=1)
    created_at_utc: datetime
    base_plan: ExecutionPlan | None = None
    base_plan_id: str | None = None
    base_revision: int | None = Field(default=None, ge=1)
    completed_step_ids: StepIdList = ()
    completed_steps: ExecutionStepList = ()
    interrupted_step: ExecutionStep | None = None
    trigger: ReplanTrigger | None = None
    reason: str = ""
    suggested_constraints: ConstraintList = ()
    evidence_json: tuple[str, ...] = ()
    failure_json: str | None = None
    progress: PlannerProgressProjection = Field(default_factory=PlannerProgressProjection)
    retry: RetryMetadata = Field(default_factory=RetryMetadata)

    @model_validator(mode="after")
    def validate_operation(self):
        if self.attempt > self.max_attempts:
            raise ValueError("planning attempt exceeds episode budget")
        if self.feedback is not None and self.attempt == 1:
            raise ValueError("planning feedback requires a rejected prior attempt")
        if self.created_at_utc.tzinfo is None:
            raise ValueError("planning request creation time must be timezone aware")
        if self.operation == PlanningOperation.CREATE:
            if any((self.base_plan, self.base_plan_id, self.base_revision,
                    self.completed_step_ids, self.completed_steps, self.interrupted_step,
                    self.trigger, self.reason, self.suggested_constraints,
                    self.evidence_json, self.failure_json,
                    self.progress.action_groups, self.progress.total_action_group_count)):
                raise ValueError("CREATE cannot contain revision facts")
        elif (self.base_plan is None or self.base_plan_id != self.base_plan.plan_id
              or self.base_revision != self.base_plan.revision
              or self.trigger is None or not self.reason.strip()):
            raise ValueError("REVISE requires accepted base identity, trigger and reason")
        return self


class PlannerResult(ImmutableProtocolModel):
    """Typed outcome contract emitted by planner runtime realization.

    Protocol purpose: represent a candidate plan revision.
    Runtime purpose: provide a structured planning result for controller evaluation.
    Ownership: produced by planner role, interpreted by controller role.
    Visibility: Protocol-visible exchange object.
    """

    outcome: PlannerOutcome
    request_id: str = Field(min_length=1)
    planner_route: Literal["conversation", "info", "action", "clarify"] | None = None
    proposed_plan: ExecutionPlan | None = None
    message: str = ""
    direct_response_content: str | None = Field(default=None, min_length=1, max_length=MAX_PLANNER_DIRECT_RESPONSE_CHARS)
    failure_category: PlanningFailureCategory | None = None
    input_step_ids: StepIdList = ()

    @model_validator(mode="after")
    def validate_outcome_payload(self):
        if self.direct_response_content is not None and self.outcome != PlannerOutcome.DIRECT_RESPONSE:
            raise ValueError("direct response content requires direct response outcome")
        if self.outcome == PlannerOutcome.EXECUTION_PLAN:
            if self.proposed_plan is None or self.failure_category is not None:
                raise ValueError("execution_plan requires a plan and no failure category")
        elif self.outcome == PlannerOutcome.FAILED:
            if self.proposed_plan is not None or self.failure_category is None:
                raise ValueError("failed requires a failure category and no plan")
        elif self.proposed_plan is not None or self.failure_category is not None:
            raise ValueError("non-plan Planner outcomes cannot contain a plan or failure category")
        if self.outcome == PlannerOutcome.CLARIFICATION_REQUIRED and not self.message.strip():
            raise ValueError("clarification_required requires a clarification message")
        return self


class AcceptedDirectResponse(ImmutableProtocolModel):
    """Controller-accepted Planner semantics for one plan-free request."""

    execution_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    content: str = Field(min_length=1, max_length=MAX_PLANNER_DIRECT_RESPONSE_CHARS)

    @model_validator(mode="after")
    def validate_content(self) -> "AcceptedDirectResponse":
        if not self.content.strip() or self.content != self.content.strip():
            raise ValueError("accepted direct response content must be nonblank and trimmed")
        return self

class ExecutionSummary(ImmutableProtocolModel):
    """Terminal summary generated from accepted protocol-visible facts.

    Protocol purpose: represent terminal reporting state.
    Runtime purpose: provide stable completion summary contract.
    Ownership: summary role output under controller-governed terminal flow.
    Visibility: Protocol-visible State.
    """

    execution_id: str = Field(min_length=1)
    status: ExecutionStatus
    summary_text: str = Field(min_length=1)
    completed_step_ids: StepIdList = Field(default_factory=tuple)
    failed_step_ids: StepIdList = Field(default_factory=tuple)


class FinalizationRequest(ImmutableProtocolModel):
    """Accepted terminal facts supplied to the framework-neutral Finalizer."""

    identity: ExecutionIdentity
    status: ExecutionStatus
    context: "ExecutionContext"
    accepted_plan: ExecutionPlan | None = None
    tool_execution_history: tuple[ToolExecutionRecord, ...] = Field(default_factory=tuple)
    completed_step_ids: StepIdList = Field(default_factory=tuple)
    accepted_step_results: tuple[AcceptedStepResult, ...] = Field(default_factory=tuple)
    accepted_direct_response: AcceptedDirectResponse | None = None
    terminal_reason: str = ""
    direct_response: bool = False
    cancellation_source: CancellationSource | None = None

    @model_validator(mode="after")
    def validate_terminal_status(self) -> "FinalizationRequest":
        if self.status == ExecutionStatus.NON_TERMINAL:
            raise ValueError("Finalization requires a terminal execution status")
        if self.direct_response and self.accepted_plan is not None:
            raise ValueError("Direct-response finalization cannot contain an accepted plan")
        if self.accepted_direct_response is not None and (
            self.accepted_direct_response.execution_id != self.identity.execution_id
            or self.accepted_plan is not None
            or self.status != ExecutionStatus.COMPLETED
        ):
            raise ValueError("accepted direct response must match a completed plan-free execution")
        return self


class FinalizationResult(ImmutableProtocolModel):
    """Authoritative finalization output produced after terminal authorization."""

    execution_summary: ExecutionSummary
    final_answer: str = Field(min_length=1)
    final_answer_error: str | None = None


class EventRecord(ImmutableProtocolModel):
    """Append-only accepted event record for replay and compliance reconstruction.

    Protocol purpose: immutable accepted history entry.
    Runtime purpose: deterministic replay/recovery alignment anchor.
    Ownership: appended under controller authority.
    Visibility: Protocol-visible State.
    """

    index: int = Field(ge=0)
    event_type: EventType
    producer: WorkerRole
    timestamp_utc: datetime = Field(min_length=1)
    payload: JsonValue = None
    correlation_id: str | None = None
    sequence_id: str | None = None
    producer_instance: str | None = None

EventHistory = tuple[EventRecord, ...]


class CheckpointState(ImmutableProtocolModel):
    """Recovery snapshot contract for legal continuation restoration.

    Protocol purpose: capture checkpoint continuity metadata.
    Runtime purpose: accelerate restore without replacing accepted history truth.
    Ownership: checkpoint manager under controller authority.
    Visibility: Protocol-visible checkpoint artifact.
    """

    checkpoint_id: str = Field(min_length=1)
    identity: ExecutionIdentity
    cursor: ExecutionCursor
    event_index: int = Field(ge=0)
    completed_step_ids: StepIdList = Field(default_factory=tuple)
    active_plan_id: str | None = None
    active_step_id: str | None = None
    retry: RetryMetadata = Field(default_factory=RetryMetadata)


class PlanningClarification(ImmutableProtocolModel):
    """Durable Controller-owned wait marker for Planner clarification."""

    prompt: str = Field(min_length=1, max_length=2000)
    request: PlanningRequest


class ProtocolVisibleState(ImmutableProtocolModel):
    """Protocol-visible state for legality, replay, and conformance evaluation.

    Protocol purpose: authoritative accepted state representation.
    Runtime purpose: provide typed state for controller-governed decisions.
    Ownership: controller is the authoritative accepted-state writer.
    Visibility: Protocol-visible State.
    """

    identity: ExecutionIdentity
    original_user_request: str | None = None
    clarification: str | None = None
    status: ExecutionStatus = ExecutionStatus.NON_TERMINAL
    cursor: ExecutionCursor
    active_plan: ExecutionPlan | None = None
    active_step: ExecutionStep | None = None
    pending_tool_request: ToolRequest | None = None
    tool_request_continuation: ToolRequestContinuation | None = None
    completed_step_ids: StepIdList = Field(default_factory=tuple)
    completion_provenance: tuple[StepCompletionEvidence, ...] = ()
    accepted_direct_response: AcceptedDirectResponse | None = None
    accepted_event_history: EventHistory = Field(default_factory=tuple)
    retry: RetryMetadata = Field(default_factory=RetryMetadata)
    async_policy: AsyncJobPolicy = Field(default_factory=AsyncJobPolicy)
    cancellation_source: CancellationSource | None = None
    summary: ExecutionSummary | None = None
    accepted_requirements: tuple[AcceptedRequirement, ...] = ()
    resolved_coverages: tuple[ResolvedCoverage, ...] = ()
    planning_request: PlanningRequest | None = None
    planning_sequence: int = Field(default=0, ge=0)
    planning_clarification: PlanningClarification | None = None

    @model_validator(mode="after")
    def validate_direct_response_scope(self) -> "ProtocolVisibleState":
        direct = self.accepted_direct_response
        if direct is not None and (
            direct.execution_id != self.identity.execution_id
            or self.status != ExecutionStatus.COMPLETED
            or self.active_plan is not None
        ):
            raise ValueError("accepted direct response requires its completed plan-free execution")
        return self


class WorkingState(ImmutableProtocolModel):
    """Working State supporting orchestration without becoming protocol truth.

    Protocol purpose: none; this model is intentionally non-authoritative.
    Runtime purpose: hold helper/runtime metadata for orchestration continuity.
    Ownership: runtime services under controller governance.
    Visibility: Working State.

    """

    last_tool_result: ToolResult | None = None
    tool_execution_history: tuple[ToolExecutionRecord, ...] = Field(default_factory=tuple)
    repeat_fail_count: int = 0
    coverage_assessment: CoverageAssessment | None = None
    cancel_requested: bool = False


class ExecutionState(ImmutableProtocolModel):
    """Top-level state contract separating protocol-visible and working concerns.

    Protocol purpose: encapsulate authoritative accepted state.
    Runtime purpose: keep non-authoritative orchestration state explicit and separate.
    Ownership: controller-governed state envelope.
    Visibility: mixed (Protocol-visible + Working State).
    """

    protocol_visible: ProtocolVisibleState
    working: WorkingState = Field(default_factory=WorkingState)


class PlannerMemoryFact(ImmutableProtocolModel):
    """Bounded background fact for Planner context, not protocol truth."""

    category: str = Field(min_length=1)
    text: str = Field(min_length=1)
    authority: Literal["explicit_user", "controller_accepted", "tool_supported", "inferred"]
    source_turn_index: int = Field(ge=0)


class PlannerMemoryContinuity(ImmutableProtocolModel):
    """Previous conversational outcome, never active execution state."""

    topic: str = ""
    terminal_status: Literal["completed", "failed", "cancelled", "unknown"] = "unknown"
    outcome_note: str = ""
    pending_follow_up: str = ""


class PlannerMemoryQuestion(ImmutableProtocolModel):
    text: str = Field(min_length=1)
    source_turn_index: int = Field(ge=0)


class PlannerMemoryContext(ImmutableProtocolModel):
    """Bounded background memory included in Controller-authorized planning."""

    user_facts: tuple[PlannerMemoryFact, ...] = ()
    project_facts: tuple[PlannerMemoryFact, ...] = ()
    continuity: PlannerMemoryContinuity | None = None
    open_questions: tuple[PlannerMemoryQuestion, ...] = ()


class HistoricalSource(ImmutableProtocolModel):
    """Runtime identity of one retained message in recent_history."""

    ref: str
    message_id: str
    role: Literal["user", "assistant"]
    byte_length: int
    sha256: str


class ExecutionContext(ImmutableProtocolModel):
    """Role-scoped context assembled for worker execution.

    Protocol purpose: provide context contract for role-scoped execution inputs.
    Runtime purpose: carry retrieved and recent context slices without direct worker coupling.
    Ownership: assembled by runtime services under controller authority.
    Visibility: execution input context (controller-governed).
    """

    user_request: str = Field(min_length=1)
    retrieval_messages: MessageList = Field(default_factory=tuple)
    recent_history: MessageList = Field(default_factory=tuple)
    history_sources: tuple[HistoricalSource, ...] = ()
    history_sensitive: bool = False
    clarification_question: str | None = None
    clarification: str | None = None
    role: WorkerRole = WorkerRole.BRAIN
    planner_memory_context: PlannerMemoryContext | None = None

    @model_validator(mode="after")
    def validate_planner_memory_scope(self) -> "ExecutionContext":
        if self.planner_memory_context is not None and self.role != WorkerRole.PLANNER:
            raise ValueError("Planner memory context is Planner-only")
        return self


class ControllerDecision(ImmutableProtocolModel):
    """Typed controller continuation decision for legal runtime progression.

    Protocol purpose: represent legal continuation/termination decision outcomes.
    Runtime purpose: support controller implementation with explicit decision metadata.
    Ownership: produced by controller authority only.
    Visibility: Protocol-visible decision envelope.
    """

    accepted_plan: ExecutionPlan | None = None
    accepted_direct_response: AcceptedDirectResponse | None = None
    planning_request: PlanningRequest | None = None
    clear_planning_request: bool = False
    planning_clarification: PlanningClarification | None = None
    clear_planning_clarification: bool = False
    consume_tool_result: bool = False
    decision_type: ControllerDecisionType
    reason: str = ""
    execution_status: ExecutionStatus = ExecutionStatus.NON_TERMINAL

    next_worker: WorkerRole | None = None
    cursor: ExecutionCursor | None = None

    # Step transition
    completed_step_id: str | None = None
    completion_evidence: StepCompletionEvidence | None = None
    failed_step_id: str | None = None
    failure_reason: str | None = None
    next_step_id: str | None = None
    clear_active_step: bool = False
    retry: RetryMetadata | None = None
    direct_response: bool = False

    requires_checkpoint: bool = False
    requires_replan: bool = False

    pending_tool_request: ToolRequest | None = None
    clear_pending_tool_request: bool = False
    tool_request_continuation: ToolRequestContinuation | None = None

    async_job_id: str | None = None
    resume_after_utc: datetime | None = None
    execution_deadline_utc: datetime | None = None
    reconciliation_required: bool = False
    cancellation_source: CancellationSource | None = None

    terminal: bool = False

    @model_validator(mode="after")
    def validate_terminal_status_and_cursor(self) -> "ControllerDecision":
        if self.tool_request_continuation is not None and (
            self.decision_type != ControllerDecisionType.DISPATCH_TOOL_RUNTIME
            or self.next_worker != WorkerRole.TOOL_RUNTIME
            or self.pending_tool_request is None
            or self.clear_pending_tool_request
            or self.terminal
        ):
            raise ValueError("tool continuation requires one non-terminal tool authorization")
        if self.accepted_direct_response is not None and (
            self.decision_type != ControllerDecisionType.TERMINATE
            or self.execution_status != ExecutionStatus.COMPLETED
            or self.accepted_plan is not None
            or self.completed_step_id is not None
            or self.next_step_id is not None
        ):
            raise ValueError("accepted direct response requires completed plan-free finalization")
        terminal_phases = {
            ExecutionPhase.COMPLETED,
            ExecutionPhase.FAILED,
            ExecutionPhase.CANCELLED,
        }
        expected_phase = {
            ExecutionStatus.COMPLETED: ExecutionPhase.COMPLETED,
            ExecutionStatus.FAILED: ExecutionPhase.FAILED,
            ExecutionStatus.CANCELLED: ExecutionPhase.CANCELLED,
        }.get(self.execution_status)

        if self.terminal != (expected_phase is not None):
            raise ValueError(
                "terminal must agree with execution_status terminality"
            )

        if expected_phase is not None:
            if self.cursor is None:
                raise ValueError(
                    "terminal ControllerDecision requires a terminal cursor"
                )
            if self.cursor.phase != expected_phase:
                raise ValueError(
                    "terminal cursor phase must agree with execution_status"
                )
        elif self.cursor is not None and self.cursor.phase in terminal_phases:
            raise ValueError(
                "non-terminal execution_status cannot carry a terminal cursor"
            )

        return self
