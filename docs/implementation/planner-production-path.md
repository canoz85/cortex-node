# Planner production path

The application supplies a user turn to `run_prompt`. The runtime starts an
execution through `CortexController.start_execution`, or passes the existing
paused execution back to the graph. Controller creates the sole authorized
`PlanningRequest`. PlannerService projects authorized capabilities and context,
invokes its provider once per attempt, validates the proposal and returns
one `PlannerResult`. Controller accepts a plan, pauses, retries, or terminates.
Runtime dispatches only the resulting authorization.

`main.py` already met the application boundary and required no changes: it reads
input, displays output, manages session memory/history and holds the opaque pause
handle. It does not choose planning operations or interpret clarification answers.

The Planner selects the execution mode and result in the same structured response.
An initial request exposes the Controller's enabled capabilities, including their
effect metadata. Only an explicit `action` mode can retain mutating capabilities.
Missing mode on an executable plan defaults to read-only. A preserved `info`
restriction filters both the prompt and the accepted plan and rules out a direct
answer. Clarification can resolve ambiguous intent. A revision cannot expand
the accepted plan's tool set.

Planner resolves supplied values, inferable relationships, constraints and missing
information before assessing feasibility. It carries resolved values and
completion conditions into the responsible step. For retained messages, it
selects opaque `input_refs` on that step without copying the payload.
Both catalogs use the same [historical input contract](execution-input-continuity.md).
A single outcome generally
needs one step, even when it requires several observations or calculations.
Ask only for essential input that inference and authorized discovery cannot resolve.
A missing authorized execution method is a feasibility failure.

Planner sees registry purposes, inputs, outputs, limits, effects, pagination,
async behavior and exact collection capability. Brain retains selection guidance
and executable argument schemas. For semantic work Planner assigns `primary_tool` to explicit methods
and mutations. Brain chooses the implementation for other work. Controller derives
required methods and effect authority from the request and clarification.
Changing only a semantic hint cannot justify a revision. On exact steps
it identifies the required answer producer. Neither use changes the route-filtered
tool ceiling. Controller owns dispatch, retries and acceptance.

Capability cards describe what a tool may establish; they do not observe current
repository, file, Git or other runtime state. A question about the declared
`read_file` contract (for example whether it returns `total_chars`) can be answered
from its card on the conversation path. A question about current file contents or
the current implementation requires runtime evidence. No request keywords choose
this validation rule; it consumes the existing classified route.

## Ownership and projections

| Representation | Authoritative owner | Necessary projection / retention |
| --- | --- | --- |
| `ExecutionState` | Controller | Runtime transports the immutable object; checkpoints serialize it. |
| `PlanningRequest` | Controller's `_build_planning_request` | Planner consumes this exact authorization. PlannerService may narrow its tool ceiling in a local validation view. |
| `user_request` | Controller-authorized request context | Initial input comes from the user turn. The provider receives the request once, in the human message. |
| `original_user_request` | Controller's protocol state | Retained from first authorization through termination, so clearing a pending request does not lose the request needed by workers or terminal memory evidence. |
| `clarification_question` | Durable pause prompt, projected by Controller | Planner needs the previous question to interpret answers such as a filename, name, or confirmation. It is not a second pause marker. |
| `clarification` | Controller's resumed request | Latest answer is bound to the paused request. Protocol retains it for downstream worker context after the planning request is consumed. |
| `planner_route` | Planner proposes, Controller preserves | Pause and retry retain an observed route. A failed schema parse may leave the mode unknown. |
| `capabilities` | Controller | The proposed mode may narrow the capabilities shown to Planner. A recreated Controller cannot broaden a paused execution's saved ceiling. Accepted plan tools constrain execution. |
| `execution_id` / `run_id` | Protocol execution identity / runtime thread ID | `run_id` is the logging and checkpoint projection of the same identity. Pause handle derives it rather than storing another value. |
| `recent_history` and `history_sources` | Application's bounded conversation | Planner receives each eligible message once as ref, role and content. Legacy strings have no selectable identity. The current request and worker/tool chatter are excluded. |
| Conversation messages | Application session | Graph messages are a transport projection. Checkpoint reentry replaces this projection rather than appending recreated history. |
| Planner memory | Application memory projected by Controller | Bounded background memory is included in the authorized planning snapshot. It is not injected by the graph after authorization, and never enters Brain/Finalizer context as Planner memory. |
| `AgentState` | Graph transport | Holds observations, messages and the authoritative execution reference. It has no independent plan, lifecycle counter, clarification marker or legacy Planner-domain metadata. |
| `PendingClarification` | Application-boundary reference | Contains only `ExecutionState`; displayed prompt and run ID are derived properties. |
| `PlanningClarification` | Controller | Contains a prompt and the saved authorized request, replacing copied operation, request text, revision, episode, route and constraint fields. |
| `ControllerDecision` | Controller | No production constructor exists elsewhere. Coordinator invokes and applies it once. |
| Protocol state writes | Controller module | Execution initialization, decision application, completion projection commits and terminal reporting writes live here. Runtime emits/assembles observations. |
| Graph checkpoint | Serialization | Does not choose authorization, reconstruct planning operations, or decide whether an answer is sufficient. |

## Clarification lifecycle

1. Planner returns `NEEDS_INPUT` with a concrete question.
2. Controller pauses and retains the authorized request with its classified route.
3. Runtime exposes the question and an opaque handle to Main.
4. Next user turn supplies an explicit, one-turn `user_input` observation. Runtime
   reuses the execution identity/state and replaces checkpoint conversation history.
5. Controller validates the saved request identity, sequence and accepted base,
   constructs the resumed request through its canonical builder, and clears the
   pause marker. Original request, capability ceiling, route and operation remain
   authoritative. REVISE also retains its failure context.
6. Planner interprets the original human request with the prior question and latest
   answer. Controller accepts the result or pauses again.

No conversation-message count decides whether a reply exists. No runtime layer
decides whether the answer resolves the missing information. Repeated NEEDS_INPUT
is permitted and does not become a new user authorization.

## Provider exchange

All four cases use system policy, optional retrieved data, a bounded
Controller-authorized context message, and one human message containing the
original authorized request.

| Case | Authorized context |
| --- | --- |
| Ordinary CREATE | Operation, necessary recent history and bounded memory. |
| Direct CREATE | Same contract; direct routes skip ambient retrieval. A semantic NO_PLAN_REQUIRED answer passes through Controller acceptance. |
| Clarification resume | Same original request; prior question and latest answer in context; preserved restrictions apply. |
| REVISE | Accepted base plan, bounded execution-progress projection, trigger/reason, retry and failure facts, and suggested constraints. |

Both configured catalogs render the same authorized facts. The bound schema
provides step variants, eligible producers and historical references without
generated examples. Normalization applies the proposed mode within that ceiling.
The graph passes the authorized request directly. Planner does no ambient retrieval.
The request appears once as the human message. Retained messages are data.
Continuity fields already present in recent history are omitted from the memory
message. Planner should select refs only for missing data needed by a step.
Brain receives selected records as a labeled system data block. The active step
is its sole human instruction.

Base identity is available in the base plan without parallel
`base_plan_id` / `base_revision` prompt keys. Raw execution history is represented
by bounded progress, without a bookkeeping block explaining omitted raw evidence.

The proposal carries `result`, optional `route`, `objective`, `steps` and `message` with semantic
outcomes PLAN_PROPOSED, NO_PLAN_REQUIRED, NEEDS_INPUT and PLANNING_FAILED.
INVALID_OUTPUT and PROVIDER_FAILURE remain infrastructure outcomes. Pydantic
validation, forbidden extras, json_schema output and ProposedStep semantics remain.
The provider does not reparse raw output after structured parsing fails.

Each proposed step requires `deliverable_kind: "semantic" | "exact_enumeration"`.
Planner classifies the intended answer. Listing the workspace root, including
grouping by file type, is exact. Finding the Snake UI implementation, analyzing
commit history and computing a table of exhaustive comparisons are semantic.
Supporting discovery can supply evidence for any of these tasks.

The provider binds an ordered union of step schemas built from the request's
authorized registry entries. The envelope and mixed-plan support remain the same.

| Step variant | `primary_tool` | `collection_target` |
| --- | --- | --- |
| Semantic | Optional authorized tool | Omitted or null |
| Exact with selectors | Required eligible exact producer with target fields | Required object |
| Exact without selectors | Required eligible exact producer without target fields | Omitted or null |

Unavailable producer categories are omitted from the union. An empty capability
ceiling allows only an empty steps array. The provider schema constrains
`input_refs` to an empty array when the historical catalog is empty, or an item
enum of the current runtime-issued references when history is available. The
parsed field remains a string tuple so runtime validation can reject malformed
historical selections with the existing historical-input diagnostics and
affected-step bookkeeping.

Structured validity establishes the declared step shape, producer eligibility
and generation-time reference vocabulary. Semantic correctness still depends on
Planner selecting the appropriate deliverable kind and collection scope for the
human request. A structurally valid semantic step can misclassify a request for
an exhaustive list. An exact step can likewise select the wrong eligible producer
or an overly broad target. Normalization and Controller enforce registry selector
validation, authorization, historical binding and exact collection ownership.

For an exact step, both catalog formats expose the `exact_enumeration` flag on
eligible producers. Planner must designate one of them in `primary_tool`. Registry
output paths stay internal. If the card has `target_fields`, Planner must specify
`collection_target` using only those selectors. For example, a directory listing
can declare `"primary_tool":"list_files","collection_target":{"path":"src"}`.
An empty object explicitly requests all defaults where supported. A search still
requires its query. Pagination controls are excluded. The target constrains
completion and never dispatches a tool.

For capabilities without selector metadata, omit `collection_target` and reserve
the producer for one request in this step. This allows Brain to construct a SQL
query from runtime evidence. Use a separate step if a second query is needed
for discovery. Multiple requests to such a producer make ownership ambiguous.

Normalization and Controller validate the same contract. An incompatible producer
or missing target returns structural feedback through the existing bounded Planner
retry. Provider-side shape errors identify the affected proposed step by its
one-based ordinal and provide the applicable field requirement. Validation errors
on a structured proposal declaring `info` preserve the read-only route for the
retry. Feedback remains bounded and contains no previous rejected proposal text.
Only an explicit corrected proposal can change the deliverable kind.
The accepted step freezes effective selectors, including defaults. Producer and
target changes are material revisions for unfinished exact steps. Completed steps
keep their accepted definitions.

### Structured output contract verification

Execution `4958f87a5912` originally returned an exact step without its producer or
target twice. The second attempt also placed `find_files` in `input_refs`. Those
proposals passed the old provider schema and failed shared collection validation.
Replaying the original responses through the corrected provider with an offline
HTTP transport rejects both at the structured boundary. The first retry preserves
`info`, and the second failure exhausts the existing episode budget.

The installed Ollama 0.40.16 llama.cpp schema converter generated the three
branches, including required exact fields and the empty-array or historical-ID
grammar for `input_refs`. It emitted a mixed step union. Verification used
LangChain Ollama 1.1.0, Ollama Python 0.6.2, LangChain Core 1.3.3 and Pydantic
2.13.4 without inference. The previously investigated `if`/`then` schema did not
change the installed converter's grammar.

Offline size comparison uses the two recorded request catalogs and the local
Gemma4:26b GGUF vocabulary and merges with Gemma space normalization. Counts sum
message contents individually. Schema counts use compact JSON and are separate
from prompt counts because the schema travels in the `format` parameter. Provider
chat framing and caching are excluded.

| Surface | Attempt 1 before | After | Attempt 2 before | After |
| --- | ---: | ---: | ---: | ---: |
| Prompt tokens (offline estimate) | 3,197 | 3,309 | 2,840 | 2,962 |
| Prompt UTF-8 bytes | 15,635 | 16,118 | 13,887 | 14,393 |
| Schema tokens (offline estimate) | 811 | 1,265 | 758 | 1,212 |
| Schema UTF-8 bytes | 3,423 | 5,194 | 3,237 | 5,008 |
| Grammar UTF-8 bytes | 5,449 | 9,132 | 5,203 | 8,886 |

The focused offline suite passed 365 tests, with five baseline failures and one
skip. The wider suite (excluding `tests/live`) passed 2,305 tests, with the same
23 failing test IDs and three skips as the baseline of 2,292 passing tests.
Regression coverage includes mixed plans, both exact producer categories,
authorization filtering, genuine historical references and historical correction
guards. Test and replay diagnostics used isolated destinations. The production
raw LLM log retained its original SHA-256 digest.

## Removed paths

- Unused `PlannerInput`, `PlanningPauseReason`, `RoutingDecision`, Planner-result
  rationale/change-summary fields, and redundant graph plan/counter/tool-result flags.
- Unused WorkingState retrieval/metadata mirrors and the legacy converter module.
- The Planner bridge reader and its duplicate authorization check. The graph now
  reads one request through the fail-closed authorization boundary.
- Graph-side Planner memory injection and the ignored Planner-node `tools_set` argument.
- Legacy graph-to-protocol state constructors, identity/cursor overrides, proposal
  to accepted-plan inference, reverse converters, Brain result reparsing, unused
  Tool-input conversion and its fallback, and `with_cursor`.
- Router wrapper layers, optional error-propagation mode, raw JSON/enum recovery,
  and silent fallback routing; duplicate provider TypeError retry and raw JSON recovery.
- PlannerService's return-value forwarding wrapper and REVISE route rewriting.
- Duplicate request/retrieval/base-identity prompt fields and raw-evidence metadata.
- Unused Controller pending-step selector, debug prints and migration comments.
- Duplicate `test_graph_planner.py`: all 35 test functions were AST-identical to
  functions in `test_planner.py`, with no unique test names. Legacy bridge tests
  asserting reconstruction of authoritative protocol state were removed.

## Intentionally retained

PlannerService owns capability projection and provider interaction.
The graph worker ports enforce runtime authorization at the
framework boundary; they do not construct planning requests.

Original request and latest clarification remain in protocol state because workers
and terminal memory still need them after the pending planning request is cleared.
Planner's question/answer context remains because the answer alone can be ambiguous.
Direct semantic content remains distinct from a generic Planner status message, so
only Controller-accepted answer content reaches finalization.

Completion preflight still previews a revision to bind completion requirements;
Controller performs final reconciliation/acceptance. This uses the same pure
reconciliation function, and the preflight is not an accepted-plan writer. Changing
the completion-validation workflow is outside this Planner cleanup. Runtime may
write WorkingState observations; only Controller functions write protocol state.

## Validation and limitations

Focused contract/lifecycle/graph tests and portable completion/terminal tests are
run separately from deterministic provider exchanges. The production-flow tests
exercise real node composition, provider adapters, Controller and checkpoints with
scripted structured model responses; they do not claim live model adherence.

The broader offline run excludes live model tests and `test_filesystem_completion.py`,
which already fails collection by importing the removed `_build_tool_result` helper.
The remaining unrelated failures are compared with an untouched HEAD checkout,
not attributed to this refactor without evidence. Results are reported in the
task delivery. The provided live gpt-oss clarification test was updated for the
new pause-marker representation but was not run.

Focused validation: 236 contract/lifecycle/graph tests passed, plus 28 portable
completion/terminal/async tests passed. The broader offline suite reported 826
passed and 20 failed; all 20 remaining failure identities reproduced in the
untouched HEAD comparison. `git diff --check` passed.

Test classifications:

- `test_planner_production_flow.py`: production graph integration with scripted
  structured model exchanges, including checkpoint resume and history replacement.
- `test_planner.py`, contract/routing/debug/memory/progress tests: Planner service
  and provider-boundary tests; no claim of live model judgment.
- Lifecycle/request/revision/controller tests: protocol decision and snapshot tests.
- Runner injected-event tests: presentation and transport tests, renamed to make
  their injected results explicit.
- Brain graph adapter tests: graph execution with an injected Planner result,
  renamed to distinguish this from testing Planner generation.

Older migration-format serialized checkpoints are intentionally unsupported. No
compatibility parser or schema-repair path was added. The paused-execution handle
continues to be held by the current application session; no new persistence feature
was introduced.

## Changed files

Runtime and protocol changes:

```text
core/graph_authorization.py
core/graph_brain.py
core/graph_controller.py
core/graph_node_helpers.py
core/graph_nodes.py
core/graph_planner.py
core/graph_runner.py
core/planner.py
core/planner_normalization.py
core/planner_provider.py
core/planner_routing.py
core/protocol/__init__.py
core/protocol/bridge.py
core/protocol/controller.py
core/protocol/converters.py (deleted)
core/protocol/enums.py
core/protocol/models.py
core/runtime/controller_transition.py
core/runtime/portable_orchestration.py
core/state.py
```

Tests and documentation changes (some tests only update the moved writer import
or the consolidated route type):

```text
docs/implementation/planner-production-path.md (new)
docs/protocol/CEP-005-protocol-data-contracts.md
tests/test_completion_provenance.py
tests/test_controller_iteration.py
tests/test_controller_transition.py
tests/test_direct_semantic_handoff.py
tests/test_execution_driver.py
tests/test_gpu_resources.py
tests/test_graph_brain_adapter.py
tests/test_graph_planner.py (deleted duplicate)
tests/test_graph_planning_p2.py
tests/test_graph_runner.py
tests/test_graph_state_machine_apply.py
tests/test_planner.py
tests/test_planner_contract.py
tests/test_planner_debug.py
tests/test_planner_lifecycle.py
tests/test_planner_live_memory_adherence.py
tests/test_planner_memory.py
tests/test_planner_production_flow.py (new)
tests/test_planner_revision.py
tests/test_planner_routing.py
tests/test_planning_requests.py
tests/test_protocol_bridge.py
tests/live/test_clarification_lifecycle.py (existing local live experiment updated)
```
