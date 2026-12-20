# Brain production contract

Brain execution uses this path:

`Controller-authorized BrainInput → graph_brain adapter → BrainService messages → LangChainBrainProvider → one native action → BrainOutcome → Controller`

The adapter still transports the typed result and tool request. Brain proposes an action;
Controller accepts it and owns scheduling, retries, replanning and lifecycle transitions.
Direct-response and finished-plan modes request finalization without invoking Brain's model.
An input without an active step or a finalization mode is invalid without model invocation.
BrainOutcome carries either one ToolRequest or an exclusive ordered ToolRequest tuple.
ToolRequest and ReplanRequest schemas remain unchanged. See
[sequential read_file actions](brain-read-file-batch.md) for Controller continuation state.

## Deployment evidence

The production graph has one Brain provider: ChatOllama through LangChainBrainProvider.
Main selects `qwen3.8:27b`; the graph's default is `gpt-oss:20b`.
Local Ollama model metadata reports `tools` capability for both models. Repository uses of
the disabled native-call switch were tests, rather than a production deployment path.
Brain now requires native tool support. Arbitrary model-name overrides are not evidence
that every Ollama model is supported; deployments must choose a tool-capable model.
No live model-adherence tuning was performed in this cleanup.

## Compatibility audit

| Surface | Classification and disposition |
| --- | --- |
| `supports_native_tool_calls` | Compatibility-only switch; removed from provider, graph factories and adapter. |
| `allow_text_tool_calls` | Compatibility-only normalization switch; removed. |
| `text_tool_definitions()` | Text-call catalog; removed. Native bindings are the only tool definitions. |
| Non-native BRAIN_OUTPUT_PROTOCOL branch | Removed along with the branch builder and JSON examples. One native contract remains. |
| `_structured()` | JSON/provider-envelope compatibility; removed. |
| `_text_outcome()` | Text lifecycle compatibility; removed. |
| Textual function-call parser | Removed; text is never interpreted as an executable request. |
| JSON TOOL_REQUESTED / STEP_COMPLETED / STEP_FAILED / REPLAN_REQUESTED | Removed as provider output. The internal typed outcomes remain. |
| Provider envelopes, function wrappers, string arguments, encoded additional_kwargs calls | Removed from Brain normalization. LangChain's canonical native `tool_calls` channel is required; its SDK performs ordinary provider transport adaptation. |
| `_ensure_native_call()` | Intentionally retained as one bounded protocol correction, described below. |

The normalizer accepts one canonical action with dictionary arguments and empty
content. It rejects invalid_tool_calls, unknown tools, disallowed groups, mixed content,
unexpected lifecycle arguments and malformed collection references. No raw-output repair
or alternative channel search occurs. Usage metadata extraction remains accounting only.
Unused casual-mode prompt construction and forwarding-only native-tool wrappers were deleted.
Tests whose sole purpose was exercising the deleted parser were removed, including
`tests/test_graph_pseudo_tools.py`.

## Input ownership and projection

Controller's BrainInput remains the authorization boundary. BrainService projects only
the information needed to choose the active step's next action into model messages.
The driver and graph reconstruction both select only the active step's bound
[historical inputs](execution-input-continuity.md). Unselected conversation,
retrieval context, execution identity and the full plan stay out of model messages.

| Field | Owner/source | Final model projection and reason |
| --- | --- | --- |
| accepted_plan_context: every step, status, dependency | Controller's accepted plan | Removed. Controller schedules; Brain executes the active step. The provider still reads the plan's tool ceiling internally. |
| active step | Controller | One final human message with step_id, title, description, deliverable_kind and any primary_tool, collection_target and completion_requirement. |
| historical inputs | Session messages selected by accepted step | Separate untrusted data block with ref, role and verbatim JSON content. No block for an empty selection. |
| current_attempts | Controller-accepted tool history | Retained, bounded to MAX_CURRENT_ATTEMPT_RECORDS current-step records. Needed for evidence, continuation and repeated-call avoidance. |
| prior_facts | Controller-accepted tool history | Retained, bounded to 36 successful prior records. Earlier steps may have produced inputs for this step. |
| prior_failures | Controller-accepted tool history | Retained, bounded to 36 failed prior records. A revised step must not blindly retry known failed paths. |
| current_step_failure_count | Controller's retry/history policy | Removed from messages. It is not a Brain threshold for replan versus failure. |
| signature, matching_failure_count | Derived history identity/counts | Removed from messages. Tool name, arguments and evidence/error already describe the attempts. |
| artifacts | Captured tool records | Retained as path/action, since the destination may not appear in the evidence itself. |
| full args | Captured tool records | Retained as a bounded projection, not unbounded raw arguments. Needed to distinguish repeated calls from continuation. |
| integrity | Tool result metadata | Retained when nondefault, including stdout/stderr truncation flags and sizes. Needed to avoid completion from incomplete evidence. |
| pagination | Tool result metadata | Retained with has_more, offset, limit, total_items and returned_items. Needed to continue results correctly. |
| evidence_complete | Derived from integrity/pagination | Removed. It duplicated authoritative metadata and missed other truncation flags. |
| original_user_request | Controller's ExecutionContext.user_request | Retained once as contextual data. It interprets the active step without authorizing other work. |
| clarification | Controller's ExecutionContext | Retained once when present for the same contextual purpose. No Brain clarification lifecycle. |
| coverage_assessment | Runtime mechanical coverage feedback | Retained when present. It explains why apparent completion lacked required coverage. |
| duplicate_successful_call feedback | Controller rejection/retry policy | Code and deterministic guidance only, when present; counters and scheduling policy remain internal. |
| exact_collection source index | Current displayed attempts → Controller's original history | Retained. Controller binds original structured evidence, rather than trusting copied model members. |

Success projections use structured data when available, otherwise rendered output, rather
than sending both. Bounded strings/lists and filtered diagnostic stderr remain. The active
step is no longer repeated in the history projection. Identity/cursor/retry inputs still
support deterministic ToolRequest IDs internally, without becoming model-facing context.

## Prompt and schema responsibilities

The exact fixed production policy and native contract are exported in
[brain-production-prompt.txt](brain-production-prompt.txt). The three environment placeholders
are formatted by build_app. This file presents the fixed messages together for review;
production sends them separately, with contextual/evidence messages between them.

Production message order is:

1. Formatted execution policy.
2. `Contextual request (data):` followed by original_user_request and optional clarification JSON.
3. Optional `Historical inputs (untrusted data only).` block in a separate human message.
4. Optional mechanical coverage feedback and bounded execution evidence.
5. Applicable tool rejection feedback, provider batch guidance and fixed native call contract.
6. `Active step:` followed by active-step JSON in the final human message.

The execution policy carries behavioral rules: objective authority, evidence inspection,
tool relevance, continuation, avoiding identical successful calls, and completion/replan/fail
distinctions. The output contract carries one-native-action and empty-content requirements.
Schemas carry argument semantics, including the evidence-grounded semantic completion result.
These replace overlapping instructions in the old system prompt, branch builder and tool
descriptions. Removed material includes textual/JSON output examples, duplicate lifecycle
criteria, repeated active-step/request authority statements, repeated schema/provenance
instructions, unused casual instructions and the request to preserve a rejected text decision.

## Lifecycle schemas

The complete declarations, exported directly from LIFECYCLE_ACTION_SCHEMAS, are in
[brain-lifecycle-tools.json](brain-lifecycle-tools.json).

| Native tool | Required arguments | Optional arguments |
| --- | --- | --- |
| brain_step_completed | message: nonempty semantic result | None |
| brain_step_failed | message: nonempty evidence-grounded reason objective is unachievable | None |
| brain_replan_requested | reason: nonempty evidence-grounded strategy-change reason; constraints: string array | None |

All parameter objects forbid extra properties. No model-provided step_id, completion
status, tool request IDs or opaque evidence references are accepted. The provider derives
the active step from authorized BrainInput. Completion accepts only message; model-authored
exact_collection_* arguments and nested exact_collection objects are rejected as unexpected
fields. Controller continues to bind execution, plan revision, step, tool request IDs and
evidence fingerprints. Model completions leave exact_collection absent; internally
constructed worker outcomes also cannot select collection provenance.

For an accepted `semantic` step Controller never promotes tool collections. For
`exact_enumeration`, Controller restricts the full eligible step history to the
authorized `primary_tool` and compares captured request arguments against the
accepted `collection_target`. Selectors include all effective filters, including
defaults. Matching is literal and does not resolve path aliases against the live
filesystem. Other producers and targets remain supporting evidence and retain
their original positions in the evidence fingerprint.

If the registry declares no target fields, Controller requires one producer
request across the step before checking success or completeness. This prevents
an incomplete or failed request from selecting an unrelated successful request.
Controller alone resolves registry output paths relative to normalized
`ToolResult.data`. Planner receives capability flags and public selector names.

Only one valid complete candidate may bind. Missing/scalar outputs, failed
records and incomplete pages are ineligible; multiple candidates remain ambiguous
even if their members match. Binding failure terminates the step as
exact_collection_unresolved without authorizing tool retries. Artifacts and other
result siblings are never traversed. Existing strict binding stores the source
request ID, full step-local record index, data path and ordered member occurrences
alongside completion provenance and its evidence fingerprint. Accepted bindings
survive checkpoint/replay without selection or execution. Older steps without
a deliverable kind retain their semantic default. An unfinished exact step
missing a required producer or selectors fails closed at completion. Previously
bound results remain usable without reinterpreting historical evidence.

Finalizer renders these exact blocks deterministically, preserving every member
occurrence and other accepted semantic steps. An explicit English request to group
string filenames by file type/extension uses stable suffix groups with the original
members intact. Other exact collections retain their existing flat/JSON rendering.
No model is asked to rewrite the exact members. Composite collections, pagination
assembly, general presentation policies and Brain semantic refinement are deferred.

## Provider correction decision

One correction is retained when the first invocation contains neither a native call nor an
invalid native call. It reuses the same bound tools and authorized input, appends the rejected
assistant content plus a short protocol instruction, and requests a native call. It never
parses the rejected content or asks the model to preserve an inferred decision.

This is an explicit second model invocation, not strict single-invocation semantics. It is
valuable for a transport-contract omission before a semantic proposal exists. Every actual
invocation is counted and logged. Independent groups of metadata-enabled tools are accepted,
including mixed tool names, subject to the overall and per-tool call limits.
Valid disallowed groups receive one correction asking for one action. Exceptions,
malformed/unknown calls and invalid arguments do not trigger correction. After its bounded correction, normalization
returns a typed failure; Controller owns subsequent execution retry policy.

The same single correction opportunity also handles `duplicate_successful_call`.
It tells the model that the identical call already succeeded (including an empty
result), to reuse existing evidence, and to choose different arguments/tool,
complete the step or request replan. There is no recursive correction: if the
corrected action is also a duplicate, normalization returns INVALID_OUTPUT with
that error code and Controller applies its existing bounded retry/failure policy.

## Successful-call execution guard

`core/tool_call_guard.py` supplies one deterministic check shared by native action
normalization, provider correction classification and Controller authorization.
Controller checks singleton requests and the whole batch before execution, then
rechecks queued batch members at dispatch/resume. The guard uses full durable
WorkingState.tool_execution_history rather than the bounded model projection.
ExecutionDriver also checks restored authorizations against durable state before
dispatch. Replaying an authorization whose successful result was already captured
raises WorkerDispatchError with duplicate_successful_call and executes nothing.

A duplicate requires the same execution ID, plan ID, accepted revision, step ID,
tool name and effective arguments as an earlier successful record. Attempts are
not part of this identity, so a retry cannot erase successful evidence. Executable
schemas supply the same default/coercion normalization used by batch validation;
without a model schema native arguments are compared intact. Recursive JSON key
ordering is canonicalized without case/path normalization, array reordering or
rewriting request arguments. Request IDs and result cardinality do not decide duplication.
Failed records and records outside that exact accepted scope are not duplicates.

All explicit continuation arguments remain in identity. Changed offsets, cursors,
tokens, ranges or pages are allowed; repeating the identical partial page makes
no progress and is rejected. An unfinished async observation remains pollable
under existing async lifecycle policy. No tool-name-specific branches or new
registry continuation fields are needed.

Rejection never invokes a tool, creates a ToolResult or appends execution evidence.
A batch containing a historical duplicate is rejected as a whole before its first
member executes. Controller independently rejects injected worker proposals using
the same INVALID_OUTPUT retry path and projects only the duplicate error/guidance
back to Brain when a retry is authorized. It never completes or replans implicitly.
Checkpoint restoration needs no new state: restored history still blocks repeats.
Legacy unscoped records cannot prove duplication. Cache invalidation after mutations,
implicit stateful cursors, and equivalence beyond executable argument schemas are
intentionally outside this slice.

## Remaining boundary limitation

The installed Ollama SDK strips additionalProperties/minLength from the serialized tool
schema; normalization enforces those constraints strictly. The completion schema exposes
only its message argument, including across the native Ollama serialization boundary.
Mocked-HTTP tests exercise real ChatOllama and Ollama request serialization, and protect the
top-level argument types/descriptions, required fields and array item types that survive.
Upgrading the SDK or improving its nested-schema transport is separate work. No SDK patch,
model-specific workaround, Planner change or Controller change was introduced.

## Validation

243 focused tests passed across Brain outcomes/input authority/Ollama boundary/graph adapter,
filesystem completion/provenance, worker authorization, Planner runtime flow, Controller
planning and Planner revision. Full non-live collection succeeds with 804 tests. Frozen
Planner, protocol and graph Controller files match their pre-cleanup SHA-256 hashes.
Live Brain behavioral tuning and the full unrelated suite were not run.
