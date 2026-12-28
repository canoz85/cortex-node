# CortexNode production architecture audit

27 December 2026 · Working tree based on `2490d04`

## Implementation status as of 29 December 2026

The original investigation below describes the pre-refactoring snapshot. These updates track subsequent changes without revising the original evidence.

| Finding | Status | Current behavior and scope |
|---|---|---|
| 3. Final iteration | Complete in Phase 3 | The Controller validates the last authorized completion through the existing evidence path. With all steps complete it can finalize without the synthetic Brain handoff. Further work stays blocked. Partial step provenance survives a limit failure. |
| 4. Answer delivery and memory | Complete in Phase 3 | The application accepts a nonempty successful rendering matching the terminal execution and status. A fallback, stale result or missing answer leaves explicit questions open. An oversized answer can still be delivered when history retention drops it. |
| 5. Historical diagnostics | Complete for downstream exchanges in Phase 3 | Brain retains sensitivity when selection drops prior turns. Finalizer and background verifier withhold history-derived payloads. Memory exchanges always use metadata. Usage, timing and verifier status remain observable. Existing explicit raw-history file access is limited to Planner and Brain. |
| 6 and 9. Inspection and recovery | Partial in Phase 3 | Fully visible paginated evidence can redirect the model to continuation. Repeated or exhausted local actions are withdrawn for that dispatch. A model that persists fails explicitly without a fresh inspection budget. Whole-record omission, general retry identity and combined cost accounting remain open. |
| 17. Retired paths | Partial in Phases 1 and 2 | Commits `20fb8d9` and `adeafd9` removed routing constants, the unused tool-name helper, redundant validation, the rethrow wrapper and obsolete summary rendering. Configuration and session I/O moved out of the CLI. The SAP factory remains. Phase 5 removed ambient Planner retrieval from the graph. |
| 18. Behavioral coverage | Partial in Phase 3 | Added offline boundary cases for the iteration ceiling, application commits, sensitive worker handoffs and a synthetic 100-of-114 search. Broader test consolidation remains open. |
| 1. Semantic acceptance | Revised in Phase 6 | Controller checks scoped output, completeness and answer count. Brain assesses meaning. Exact collections retain deterministic binding. |
| 2. Effect authority | Implemented for explicit operations and targets in Phase 4 | Controller acceptance derives methods and effect targets from the human request and clarification. Plan selection, batch authorization, continuation and runtime dispatch respect the resulting ceiling. An action route grants no target. |
| 10. Mutation replay | Deferred | The step-local duplicate guard remains. A changed step or revision needs durable effect identity and reconciliation before the runtime can distinguish a requested repeat from replay. |
| 7. Dependency projection | Partial in Phase 6 | Brain sees eligible active records and completed direct dependencies. No new dependency summaries are generated. |
| 8, 11, 12, 15 and 16 | Open | Presentation preferences, runtime consolidation, revision snapshots and telemetry remain separate work. |
| 13 and 14. Provider and prompt | Partial in Phases 5 and 6 | Planner shares instructions across catalogs. Brain shares invocation and parsing paths and uses shorter instructions. Provider recovery remains bounded. |

### Phase 6 outcome

Baseline `8e665ef` already allowed paraphrases and assigned labels by position. Brain still had to return a summary plus an answer and exact request ID for every semantic deliverable. It could also see unrelated prior successes and failures. Phase 6 removes the duplicate summary and per-answer citations from the bound semantic schema. Brain returns ordered answer strings. Controller assigns accepted labels and binds the full active-step capture history, including failed attempts, to its existing request IDs and evidence digest. Completed dependencies retain their own provenance.

**Execution and evidence.** The provider uses one invocation path for initial generation, local lookups and existing corrections. Python and Gemma lifecycle recovery share a parser. JSON recovery shares strict decoding. Native call shape checks are centralized, and the provider uses bound schemas without a second production catalog lookup for batch candidates. Normalization still checks batch policy and duplicate calls before creating requests. Controller and runtime authorization remain independent.

Projection, source observations and local lookup now share the execution, plan and revision scope of the active step and its completed direct dependencies. Display windows still apply after selection. Ordinary rows omit request IDs, scope metadata and record indices. Dispatch-local aliases address inspection and search only. The specialized source observation history retains origin and supersession IDs. Raw records, pagination, artifacts, historical input binding and Planner selection are unchanged.

**Acceptance.** Successful terminal calls with successful exit status supply candidate observations. Supporting acquisition needs output. Semantic deliverables need a nonblank answer each and eligible captured output from the step or completed prerequisites. Required methods must produce output, including nonblank stdout for computation. The Controller still checks authorized operations and targets, gap-free pagination, truncation, configured coverage and exact collection provenance. A tool success alone cannot complete a requested deliverable. Brain judges relevance and correctness. Shadow Verifier remains advisory.

**Measurements.** Static characters measured from the unexpanded system template and native contract, excluding dynamic step data, batch guidance, schemas and transport.

| Component | Phase 5 | Phase 6 |
|---|---:|---:|
| System template | 6,818 | 1,655 |
| Native contract | 891 | 356 |
| Combined | 7,709 | 2,011 |

The combined instructions shrank 73.9%. Production diff against the baseline across eight Python files added 207 lines and deleted 456, a net reduction of 249 lines.

**Focused offline regression.** The 19-file selection covered semantic replay, provenance, mutation, Brain projection, local access, native and textual responses, corrections and batches. Windows denied pytest access to its temporary directory during the initial attempt. The identical selection ran with a fresh directory outside the sandbox before any edits. It returned 553 passes, 11 failures and one warning. Five assertions expected generic repair language where the provider preserved the named action. Three replay fixtures requested a write under a read-only user intent and stopped before dispatch. One assertion expected status text without the step title. One framework isolation check encountered the registry import of LangChain. One date fixture lacked its completed dependency. That fixture was corrected after the run and remains unverified. No further run, coverage measurement or live inference was performed.

**Limits and compatibility.** Answer order matters. Evidence availability cannot establish which observation supports each statement or detect a plausible but incorrect answer. A partial stream can still block a narrower conclusion. Missing dependency declarations or unscoped older records can hide useful context. Existing display limits can omit captured records. Integrations supplying the old result objects or consuming removed display metadata must adapt. In-flight worker payloads with the old shape may fail deserialization. Accepted completion evidence keeps its existing format. Live model behavior remains unverified.

### Phase 5 outcome

The `core/planner/` package groups the service, prompt and memory projections, provider contract, normalization, validation and recovery. The graph passes the authorized request directly. Previously an inactive retrieval callback, format-specific prompts and generated examples preceded structured generation. The provider also serialized and parsed its own typed result again. Now one prompt uses authorized registry facts and the existing request-bound schema. Generic port proposals and copied execution plans still need validation because Pydantic updates can bypass field checks. Controller retains final acceptance, method and target authority, evidence checks and retry budgets.

Planner defines outcomes and dependencies. It treats read-only computation as info, surfaces explicit method assignments, leaves unknown requirements to source retrieval and separates requested results from supporting acquisition. Memory omits empty defaults and continuity text already in recent history. Selected whole messages reach Brain in a labeled system data block before the active human instruction. Relevance remains a model judgment. No classifier, additional call or new rejection rule was added.

Static character counts use the unexpanded system template and the same 39 registry entries, including disabled tools. The template fell from 7,891 to 3,046, compact v1 from 9,215 to 8,333 and JSON v0 from 11,911 to 11,029. Counts exclude dynamic context, generated examples and transport schema. These are not live token measurements.

One focused offline run returned 344 passes and 16 failures. Four failures exposed unsafe assumptions about copied proposals and plans. Their original validation was restored after the run, along with explicit revision wording about completed work. No second run was made. Other failures involved framework isolation, catalog and memory expectations, dependency readiness, revision and handoff fixtures, and history progression. Only the framework isolation issue was already documented here. Live route choice, method selection and historical relevance remain unverified.

**Phase 4 boundaries.** `core/planner/validation.py` recognizes literal registered method directives and a narrow set of explicit commands with concrete targets. The runtime compares the operation and destination, including the local download path. Ambiguous, conditional, generated or unsupported target forms can require clarification or fail. Existing overwrite defaults, script internals and the effects of packages are outside this target check. Older checkpoints without grants cannot start new mutations.

New semantic Planner schemas request separate labels for each result. An explicit empty list identifies supporting acquisition for dependent work. Older proposals default to the step title. Revisions preserve accepted labels and collection kinds. `core/completion.py` checks eligible successful outputs, contiguous pagination for the same query and a source request ID per deliverable. Multiple answers can cite the same observation. Brain must compute from the requested inputs and may summarize the output freely. A partial search such as 100 of 114 cannot establish absence. Continuation still uses the existing turn and retry limits. A partial observation can conservatively block even a narrower answer.

These checks cannot detect every omitted objective, establish that arbitrary code used the correct dataset, detect a hardcoded answer, or prove that a prose interpretation follows from its source. Shadow Verifier remains advisory. Offline regressions cover the sample-only replay, partial and mismatched continuation, missing results, revision scope, unavailable methods and wrong-target batches. The Planner framework-isolation test still fails on the pre-Phase-4 registry import of `tools.sql_ops`.

**Application turn policy.** A terminal execution counts once, including failure, terminal cancellation and completed execution with unavailable rendering. Only a delivered successful answer can resolve a question. Nonterminal waits, clarification pauses, interrupted streams and local stops before commit leave the saved session and count unchanged. Pending clarification history stays with the paused execution until it resumes. Each terminal turn saves once. Shutdown no longer writes an uncommitted session.

**Verification.** The Phase 3 focused offline run passed 556 tests. DNS and application socket connections were blocked, with only the Windows internal asyncio socket pair allowed. Tests used scripted providers and synthetic data. The live token cost and model choice of continuation were not measured. No iteration or context limits changed.

## Decision

Keep the typed execution state, one Controller, capability registry, bounded local evidence access and deterministic exact answers. **Simplify the paths between them.** The most consequential gap is that a normal semantic plan can finish with inadequate evidence even though an extensive coverage subsystem exists. The next is that one action classification exposes every enabled mutation to every step. More prompt rules or another model pass would leave both boundaries unchanged.

The incremental changes have made the default local agent unnecessarily complex in three places. A single-node graph still transports workers through graph-shaped state, one Brain invocation contains its own miniature execution loop, and multiple representations of progress travel together without guaranteeing that a dependent step can recover a needed result. Consolidating these has a better payoff than replacing LangGraph or merging Planner and Brain. Async checkpoints, cancellation, exact membership and authorization each solve a distinct problem.

### Scope and confidence

Static review of the current checkout, including the pre-existing uncommitted changes to Planner schemas, feedback, providers, Brain context, graph wiring, registry and tests. Traced the CLI through default composition, typed decisions, tools, resume, answer rendering and session memory. Compared injected paths and tests, searched tracked references and parsed Python source with the AST (93 core, 22 tools and 117 test files). Those counts describe the scan. Detailed inspection concentrated on orchestration and representative tools, without individually certifying every integration. No inference, tests, external services or benchmarks ran. Test references describe assertions in source. Runtime scenarios below are deductions unless explicitly identified as replay fixtures. Character counts exclude dynamic content and do not estimate tokens or latency.

**P1** addresses incorrect outcomes, authority or data exposure first. **P2** addresses recovery, reliability and recurring local cost. **P3** removes maintenance overhead. Risk ratings describe the proposed change. Paths are repository-relative. Line numbers refer to this working tree.

## Production boundaries

| Stage | Actual responsibility and source | Boundary to retain |
|---|---|---|
| Session | `main.py:main._complete_turn` and `core/graph_runner.py:run_prompt` start or resume a turn, collect terminal evidence and update history. | Separate execution status, answer delivery and durable memory. |
| Composition | `core/graph.py:build_app` selects tools and builds a controller-only graph for the default ports. `core/graph_nodes.py:create_graph_nodes` wires the services. | Deployment selection is the outer capability ceiling. |
| Decision | `core/graph_controller.py:create_controller_node` calls `core/runtime/portable_orchestration.py:PortableExecutionRuntime.turn`, then the driver and `core/runtime/controller_transition.py:ControllerCoordinator.transition`. | Controller alone accepts work and advances state. |
| Planning | `core/planner.py:PlannerService.run` projects capabilities and context. `core/planner_provider.py:LangChainPlannerProvider.generate` constrains generation. `core/planner_normalization.py:normalize_planner_proposal` constructs a candidate. | Proposals carry objectives, dependencies and required outcomes. |
| Execution | `core/brain.py:BrainService.run` projects evidence. `core/brain_provider.py:LangChainBrainProvider.generate` chooses or repairs calls. `core/runtime/execution_driver.py:ExecutionDriver._dispatch` checks authorization. `core/runtime/tool_result_integration.py:integrate_tool_result` records results. | Brain proposes. Only an authorized request can cause an external effect. |
| Completion | `core/protocol/controller.py:CortexController._decide_from_brain` binds records. `core/finalizer.py:Finalizer.finalize` selects failure or answer rendering. `core/finalizer_provider.py:LangChainFinalAnswerRenderer.render` routes direct, exact and prose answers. | Keep accepted facts stable across presentation choices. |

## P1 findings

### 1. Semantic acceptance can outrun evidence

**Evidence.** `core/planner_contract.py:ProposedStep` and `authorized_planner_schema` expose no completion requirement. `normalize_planner_proposal` never creates one. Yet `core/graph_nodes.py:create_graph_nodes` registers `FileReadCollectionProvider`, and `core/completion.py:CompletionService.evaluate` supports frozen membership. For an ordinary unbound step, `CortexController._completion_permitted` returns true when no binding exists. `core/protocol/completion_identity.py:completion_provenance_records` selects scoped records, including failures, without judging sufficiency. The info route forbids direct answers in `core/planner_validation.py:validate_direct_response_route` but a semantic completion can still have zero successful observations.

**Impact.** `tests/test_semantic_completion_replay.py:test_euler_sample_only_computation` explicitly accepts a sample-only solution without coverage and rejects it with an injected fake assessment. A digest proves which records were present. It cannot establish that the requested dataset was processed. `core/shadow_verifier.py:ShadowEvidenceVerifier.observe` runs after acceptance and cannot correct this.

**Change.** Distinguish reasoning over accepted inputs from outcomes requiring an observation or a confirmed effect. Derive narrowly supported requirements in trusted plan acceptance, starting with the existing file collection provider. For unsupported semantic claims, represent incomplete work explicitly. Feed missing obligations to Brain and stop repeated rejection on identical evidence. Keep `_resolve_exact_collection` independent. **Risk high.** A blanket successful-call rule would break legitimate reasoning, empty collections and conditional no-ops. Replay these alongside the sample-only case through the default planner path.

### 2. Action authority is broader than the requested effect

**Evidence.** `core/planner_normalization.py:normalize_planner_proposal` accepts an initial action route from the proposal and copies the entire result of `core/planner_validation.py:authorized_plan_tools` into the plan. Info filters mutations and revisions intersect the base ceiling. On action plans, `core/brain_provider.py:_resolve_authorized_tools` binds the plan-wide intersection. `CortexController._decide_from_brain` and `_accept_tool_batch` check names, without comparing a mutating target to requested effects. `tools/registry.py:TOOL_DEFINITIONS` includes write, package installation and script execution. `tools/file_ops.py:get_file_tools.write_file` defaults to overwrite.

**Impact.** A request to create one file can expose unrelated operations on a discovery step. A mistaken action classification or target choice can pass all name checks. This is a scope gap within enabled tools. No unauthorized execution was observed.

**Change.** Maintain a separate, trusted effect allowance for the turn, narrow it per step and enforce it on each member at dispatch. Start with explicit workspace targets and operation families. Keep read-only supporting tools flexible. Clarify ambiguous effects before granting them. Preserve the narrower scope across revisions and resumes. **Risk high.** Multi-file edits, generated paths and workflows need explicit handling. Test same-tool wrong-target and mixed authorized/unauthorized batches with zero side effects.

### 3. The last authorized Brain response is discarded

**Evidence.** `core/protocol/controller.py:_brain_dispatch_cursor` increments on dispatch. `CortexController.decide` checks `controller_iteration >= _max_reasoning_steps` before consuming the returned Brain result. `core/graph_constants.py` sets 24. `tests/test_controller_iteration.py:test_brain_dispatches_advance_one_protocol_iteration_and_tool_round_trip_cannot_bypass_limit` dispatches cycle two under a limit of two and expects failure on its return with CONTINUE. The guard also precedes STEP_COMPLETED.

**Impact.** The last model call can incur full cost and produce a valid conclusion that never reaches acceptance. A completed write can be reported as failed.

**Change.** Define the limit as authorized Brain invocations. Permit terminal evaluation of the last result and guard admission of further work before dispatch. Specify whether a final nonterminal request can safely finish without another Brain cycle. **Risk high.** Preserve cancellation precedence, bounded retries and checkpoint idempotence. Test limit one with completion, continuation, tool request and restored state.

### 4. Rendering failure can close an unanswered question

**Evidence.** `core/finalizer.py:Finalizer.finalize` returns fallback text with `final_answer_error` while retaining completed execution. `core/graph_runner.py:run_prompt` adds every typed result via `_accepted_finalizer_message` and sets `accepted_answer` on matching execution ID alone. `core/memory/terminal.py:extract_memory_update` treats COMPLETED plus any answer as answered. `main.py:_complete_turn` merges that update.

**Impact.** The console can say “Answer unavailable” while history marks the fallback as accepted and memory resolves an explicit question. A later retry may unnecessarily repeat completed work.

**Change.** Gate accepted answer and conversation provenance on successful rendering and matching identity. Retain completed evidence and a separate delivery error so rendering alone can be retried. **Risk medium.** Preserve deterministic failure and cancellation messages for display. Extend `tests/test_finalizer_rendering.py:test_malformed_or_control_output_has_typed_render_error_and_preserves_summary` through session merge with a question ending in `?`.

### 5. Historical withholding stops at individual provider calls

**Evidence.** `core/debug.py:log_llm_exchange` calls `_append_record` regardless of console mirroring. History detection relies on supplied sources or message prefixes. Planner and Brain supply sources. `core/shadow_verifier.py:_verify/_log` serialize accepted summaries and records, `core/finalizer_provider.py:render` sends supporting excerpts, and `core/memory_provider.py` logs the serialized update request without passing those sources. Generic sanitization cannot recognize arbitrary private text. The default file is `logs/raw_llm.jsonl`.

**Impact.** A value derived from historical input can reappear in another worker’s persisted exchange even when raw history is disabled. This depends on payload content. The CLI correctly describes `--raw-llm` as console mirroring.

**Change.** Carry a history-sensitivity flag through execution, terminal evidence and verifier queue entries. Default sensitive exchanges to metadata only across sinks. Make payload retention an explicit, bounded diagnostic choice. **Risk medium.** Preserve correlation IDs, usage, status and selection counts. Use a synthetic unique marker in echoed arguments, summaries, verifier and memory fixtures and check both console and JSONL.

## P2 findings

### 6. Evidence can become inaccessible while duplicate suppression still applies

**Evidence.** `core/brain_inspection.py:displayed_records` keeps the last 32 current records and 36 each of prior successes and failures. `core/brain.py:_build_step_progress_messages` counts omissions only after that slice. `EvidenceInspection.bind_messages` keeps only displayed references. `core/tool_call_guard.py:reject_duplicate_successful_calls` considers the full matching step and revision across attempts. Two permitted batches can exceed 32 records.

**Impact.** The first of 33 small current results can disappear with no omission marker, no inspectable handle and an instruction to reuse it if requested again. A compacted field with a visible reference remains recoverable. A whole omitted record does not.

**Change.** Count pre-window and byte-budget omissions separately. Provide a bounded index of eligible records and page it locally, prioritizing dependencies and duplicate matches. Keep canonical path checks and immutable snapshots. **Risk medium.** Avoid expanding prompt size or exposing stale records. Extend `tests/test_brain_compact_evidence.py` with 33 current records and local recovery of record one without a second invocation.

### 7. Prior context and completion use different scope rules

**Evidence.** `displayed_records` applies `eligible_records` to scoped current-step records, then accepts other step IDs into prior groups by success alone. `core/protocol/completion_identity.py:eligible_records` only carries older revisions for completed steps. `core/protocol/bridge.py:build_brain_input` projects history and coverage, without accepted dependency summaries. The Planner prompt explicitly warns of this limitation.

**Impact.** After revision, an abandoned step can appear as a prior fact while a dependency’s accepted interpretation is missing. Brain can repeat analysis or rely on stale facts. This concerns model context, separate from Controller provenance.

**Change.** Project accepted dependency summaries with scope and evidence IDs, then eligible detail. Label discarded strategy observations separately if needed for recovery. **Risk medium.** Keep useful failed attempts available and legacy unscoped data visibly non-authoritative. Test revision with one carried result, one abandoned result and reused step IDs.

### 8. Clarification and semantic authority weaken at final rendering

**Evidence.** `CortexController._decide_initial` resumes with a question and answer. `core/planner.py:planning_request_context` includes both. `core/protocol/bridge.py:build_execution_context` projects the answer, and `core/brain.py:_build_execution_messages` includes it with the original request. `core/finalizer_provider.py:render` uses the original request and bounded facts without an explicit clarification. `core/finalizer_exact.py:_group_by_file_type` searches English expressions in step text and the original request. `render_exact_collection_answer` puts all exact blocks first and appends other conclusions verbatim. Prose rendering instead instructs the model both to preserve conclusions and to rewrite unsupported premises.

**Impact.** A clarification about language, grouping or order survives only if copied into other content. Mixed answers bypass prose qualification. A negated phrase such as “do not group by extension” still matches the regex.

**Change.** Carry resolved presentation preferences through both paths. Preserve requested ordering and render exact members deterministically. Resolve uncertainty at acceptance and give prose rendering a single editing mandate. **Risk medium.** Protect duplicates, order within groups and exact values. Add clarified, negated and multilingual grouping cases to `tests/test_finalizer_exact_composition.py`.

### 9. Recovery budgets and failure identities disagree

**Evidence.** `core/brain_provider.py:_ensure_native_call` allows two ordinary corrections and a separate duplicate explanation. `core/brain_inspection.py:EvidenceInspection` and `core/brain_search.py:EvidenceSearch` each allow four rounds per dispatch. `_followup_exhausted` uses measured headroom but permits ordinary follow-ups without prompt usage. `CortexController._decide_step_failure` can redispatch with fresh local budgets. `_decide_tool_failure` uses `ControllerInput.get_consecutive_failures` in `core/protocol/models.py`, skipping unrelated signatures across history. `core/tool_output.py:_build_tool_signature` uses raw arguments while the success guard normalizes defaults. The separately stored `repeat_fail_count` uses adjacent results and does not drive this decision.

**Impact.** Controller iterations understate model calls. Equivalent failures can split across signatures, while matching failures from earlier steps can trigger early replanning. A retry can spend its budget rediscovering the same evidence.

**Change.** Track calls, inspected bytes and progress per step across dispatches. Retain distinct small correction limits under one total. Use one schema-aware identity with explicit scope for retries and one durable failure counter. **Risk medium.** Preserve polling, changed pagination, genuine retries and independent async failure thresholds. Test alternating failures, omitted defaults, new revisions and correction followed by search.

### 10. Successful effects can be replayed after replanning

**Evidence.** `core/tool_call_guard.py:reject_duplicate_successful_calls` includes revision and step ID in scope. `core/planner_revision.py:reconcile_revision` increments revision and carries completed steps. `CortexController._request_replan` can interrupt a partially successful step. `ExecutionDriver._dispatch` repeats the same scoped guard against durable history. A changed revision therefore permits an identical previously successful operation.

**Impact.** If a later verification fails, a new step may repeat an already completed external effect. Some repeated observations and deliberate writes are legitimate.

**Change.** Reconcile successful mutations against outstanding requested effects before authorizing revised work. Use operation-specific idempotency where available and retain request identity on resume. **Risk high.** Never globally deduplicate reads or intentionally repeated effects. Replay a successful mutation followed by failed verification and revision, including an explicitly requested second mutation.

### 11. The portable driver still depends on mutable graph transport

**Evidence.** `core/graph.py:build_app` constructs a wrapped ToolNode even when `SerializedToolRuntimePort` is selected. `core/graph_worker_runtime.py:GraphWorkerRuntimePorts.begin_turn/run_authorized/consume_update` store state and updates on one instance per app. Brain receives a typed input from `ExecutionDriver._dispatch`, but the port uses the value to select a node and `core/graph_brain.py:create_brain_node` rebuilds input from graph state. `core/graph_controller.py:controller_node` copies transported working state back. `core/graph_capture.py:capture_tool_output_node` duplicates singleton history integration while batches call the shared integrator.

**Impact.** Two projections must agree on last-result delivery. Interleaved invocations on a shared app could overwrite the current transport slot. Serial CLI use limits exposure. Injected factories exercise a different data path.

**Change.** Pass the driver’s typed values directly to services and return turn-local updates. Share `integrate_tool_result` after transport-specific validation. Construct compatibility nodes lazily. **Risk high.** Compare direct and injected traces for singleton, batch, cancellation and resumed jobs. Keep `core/runtime/async_poller.py:wake_and_resume` and its live `_poll_and_resume_legacy` bridge until parity is demonstrated.

### 12. Controller and runtime prepare the same revision twice

**Evidence.** `core/runtime/portable_orchestration.py:PortableExecutionRuntime._prepare` reconciles REVISE before binding coverage, catches `RevisionRejection` and continues with the original proposal on rejection. `CortexController._decide_from_planner` reconciles again, validates and checks receipts. `core/protocol/controller.py` spans 2,039 lines including batch continuation, async jobs, exact binding, planning requests and `apply_controller_decision_to_state`. `core/protocol/models.py` adds 1,236 lines including history queries and lifecycle policy.

**Impact.** Rejected proposals can reach unnecessary binding work. Changes to reconciliation must remain safe on both original and already reconciled candidates. State transition review requires tracing several representations.

**Change.** Produce one checked candidate or rejection per transition and bind coverage only after reconciliation succeeds. Keep receipt verification at acceptance. Extract pure exact binding and batch transition functions first, then isolate state application. **Risk high.** Preserve standalone typed Controller entry points, revision rejection reasons, frozen requirements and checkpoint replay.

### 13. Provider correction repeats validation and mixes schema sources

**Evidence.** `core/brain_provider.py:_ensure_native_call` calls `_is_valid_native_batch`, which `_is_permitted_native_batch` and `_is_oversized_native_batch` invoke again. `_are_valid_native_calls` rebuilds a registry and checks executable schemas. `_is_valid_native_batch` also calls global `tools/registry.py:get_tool_argument_schema`. `generate` rechecks argument feedback and native calls around `core/brain_normalization.py:_native_outcome`. The driver’s restored duplicate check omits the registry callback used by Controller. `core/brain_batch_policy.py:_normalized_tool_batch_members` already checks membership before Controller checks the same names again.

**Impact.** Multiple passes per member and potentially different default normalization for injected or inferred schemas. Correction classification can diverge from dispatch.

**Change.** Compute one diagnostic classification per raw response using the composed registry. Share the schema lookup with replay checks. Preserve separate tests for structurally valid, executable and size-only rejection. Keep runtime authorization independent. **Risk medium.** Verify unknown schemas, coercion, duplicate defaults, async singleton exclusions and one invalid member in a 24-call batch.

### 14. Prompt and model compatibility costs accumulate on every turn

**Evidence.** `core/graph_constants.py:SYSTEM_PROMPT_TEMPLATE` contains 6,818 characters before substitution. `core/brain.py:BRAIN_OUTPUT_PROTOCOL`, evidence instructions, `core/brain_provider.py:_batch_guidance` and native schemas add more. `core/planner.py:_PLANNER_PROMPT_TEMPLATE` repeats relative-time and unsupported-subsystem rules, embeds examples and supplies a capability catalog alongside `core/planner_contract.py:authorized_planner_schema`. Both catalog formats share a template. `LangChainBrainProvider.generate` preflights the initial window only for historical refs. Ordinary evidence alone can reach 96,000 serialized characters. `core/finalizer_provider.py:FINALIZER_SYSTEM_PROMPT` adds 3,342 characters on prose turns.

**Impact.** Local context pressure grows with enabled tools and repeated corrections. Planner owns outcomes yet prescribes time conversion and specialized discovery strategy also assigned to Brain. The native-only instruction coexists with `_recover_textual_call`, including bound tool JSON, Python-like lifecycle syntax, unquoted keys and `_parse_gemma_lifecycle_arguments` in the 1,071-line provider. Textual repair can change what counts as an executable proposal.

**Change.** Give Planner feasibility rules, Brain execution rules and Finalizer presentation rules. Generate shared capability facts once per projection. Budget fixed text, schemas, inputs and evidence together for all turns. Isolate dialect repair behind provider configuration, count recoveries by form and require native confirmation for ambiguous effects. **Risk medium to high.** Keep strict full matches, rejection of malformed native calls and all existing authorization checks. Compare serialized sizes and recorded response fixtures before removing examples or dialects.

### 15. Revision requests copy full history alongside bounded progress

**Evidence.** `CortexController._build_planning_request` serializes each matching or unscoped record into `evidence_json`, copies the plan and completed steps and calls `core/planner_progress.py:build_planner_progress` (24 groups, eight source IDs per group). `core/planner.py:planning_request_context` uses the progress view. Tracked production references to `evidence_json` are construction, declaration and CREATE validation in `core/protocol/models.py:PlanningRequest`. `tests/test_controller_planning.py` asserts the full snapshot.

**Impact.** Additional serialization, retained payloads and checkpoint size on revisions. This is distinct from prompt size. The full snapshot is not sent as a second Planner prompt.

**Change.** Keep canonical execution history and bounded progress with stable record references. Deprecate the snapshot for internal requests after checking serialized consumers. **Risk medium.** Round-trip old checkpoints and clarification/retry requests with large records before removal.

### 16. Completion telemetry reports defaults and shadow work is implicit

**Evidence.** `core/graph_runner.py:run_prompt` creates `RunMetrics` and increments only `node_updates`. Its `prompt_completed` event still reports zero steps and tool counts, empty route and errors, and false maximum-step status. Direct execution in `GraphWorkerRuntimePorts.execute_authorized` returns integrated state without a ToolMessage. Separately, `core/graph_nodes.py:create_graph_nodes` always constructs `ShadowEvidenceVerifier.for_ollama`. `core/shadow_verifier.py:observe/_verify` enqueue accepted completions and can invoke another model outside foreground usage accounting.

**Impact.** Logs can make a tool-heavy failure look idle. A background audit can contend with the next local model request even though it cannot affect acceptance. The single in-flight slot limits concurrency.

**Change.** Derive final counters from the terminal cursor, decisions and distinct captured request IDs. Distinguish proposed, dispatched, completed and failed calls, repairs and local inspections. Report unavailable metrics as absent. Make shadow verification configurable and account for its queue, skips, latency and usage separately. **Risk low to medium.** Preserve diagnostic event compatibility and nonblocking behavior. Assert one batch, retry, timeout, pause and cancellation trace.

## P3 findings and removal inventory

### 17. Retired routing and summary paths still look operational

**Evidence and impact.** Tracked Python references show several obsolete surfaces. They obscure which settings actually govern runtime behavior.

| Candidate and reference | Recommendation | Regression risk |
|---|---|---|
| `core/graph_constants.py` module declarations `MAX_SUMMARY_TURNS`, `MAX_SUMMARY_CHARS`, `ANSI_BLUE`, `ANSI_RESET`, `DOMAIN_TOOL_MAP`, `BASE_GENERAL_TOOLS`, `COMFY_TOOLS` | Safe in-tree removal as a group. Only the unused map consumes the family sets. Keep `MUTATING_TOOLS` while registry tests import it. | Low, check external imports. |
| `core/finalizer_provider.py:LangChainFinalAnswerRenderer.render` | Remove the redundant `except Exception: raise` wrapper. `Finalizer.finalize` already owns conversion to an error result. | Low, preserve exception propagation. |
| `core/planner_validation.py:validate_execution_plan` | Remove `or ceiling & unavailable` from the subset check. `authorized_plan_tools` already subtracts unavailable names. Retain the specific primary-tool diagnostic. | Low, pin unavailable-name rejection. |
| `core/graph.py:_tool_names` and `_load_sap_system_prompt` | Registry names replaced the helper. SAP text is read and passed to `create_graph_nodes` but unused there. Retire the helper with its isolated test and restrict SAP loading to integrations that consume it. | Low for helper, medium for factory contract. `tests/test_graph.py` explicitly checks forwarding. |
| `core/planner.py:ambient_retrieval_eligibility/PlannerService.run` and `core/graph_planner.py:create_planner_node` | Eligibility always returns NONE. Remove unreachable retrieval invocation, error path and closure after retiring the callback contract. Preserve explicit RAG tools and the no-ambient-retrieval behavior. | Medium, injected services and tests use the signature. |
| `core/graph_runner.py:run_prompt/_pretty_summary_text` and `main.py:parse_args/_complete_turn` | `rolling_summary` is unused, `latest_summary` remains empty and the display branch cannot run. Deprecate the no-op flag and return slot separately from reading legacy sessions. | Medium, CLI, tuple callers and session migration. |

### 18. Some tests duplicate structure while boundary combinations remain sparse

**Evidence.** Static comparison of test function bodies found identical assertion bodies in `tests/test_brain_python_lifecycle_recovery.py:test_python_style_lifecycle_call_recovers_through_native_path`, `test_single_quoted_python_lifecycle_call_recovers_through_native_path` and `test_gemma_style_lifecycle_call_recovers_through_native_path`. Their inputs differ. `tests/test_brain_batch_policy_ownership.py:test_provider_has_no_tool_name_specific_batch_candidate_branch` inspects source text. `tests/test_planner_contract_alignment.py:test_extraction_revalidates_parsed_domain_proposals_and_normalizer_keeps_membership_guard` exercises distinct entry boundaries and is worth retaining.

**Impact and change.** Parameterize the three dialect families with named cases, retain negative examples and prefer observable decisions over source spelling. Coverage gaps identified by inspection are combinations, especially last-cycle completion, redaction after handoff, rendering failure through memory, omitted evidence plus duplicate rejection and revised work after a partial mutation. Use a small deterministic default-composition harness with scripted provider responses, counting tools and checkpoint replay. **Risk low.** Retain separate tests where bypassing an earlier validator is the point. No coverage percentage is inferred.

## Defense-in-depth decisions

| Keep independent | Consolidate |
|---|---|
| Planner schema for generation, normalization for useful feedback and Controller validation for typed ports that bypass both | Repeated reconciliation of the same revision and redundant set expressions inside one validator |
| Brain duplicate feedback, Controller rejection and driver check against restored durable history | Repeated provider parsing of unchanged calls and inconsistent schema lookup |
| Historical input binding at acceptance and freshness checks before dispatch | Duplicate transport reconstruction of already typed inputs |
| Exact producer and selector validation, Controller binding to complete captured output and deterministic rendering | Inferring presentation intent again from free text |
| Checkpoint identity, cancellation and async wake validation | Unused default ToolNode construction and parallel result integration |

## Incremental roadmap

Each stage should ship independently. Use scripted providers, temporary workspaces and recorded tool envelopes. Compare ordered decisions, effects and terminal state before changing an adapter.

1. **Establish trustworthy observations.** Add the boundary replays in findings 3–6 and 16. Correct event counters, history withholding and delivery status. Exit when recorded calls match actual dispatches, a failed render leaves the question open and sensitive markers stay out of default logs.
2. **Fix execution invariants.** Correct final-cycle acceptance, introduce narrow effect checks and reconcile prior successful mutations (2, 3, 10). Exit when a valid final completion succeeds, an unrequested target causes zero calls and replay cannot repeat a completed effect without fresh intent.
3. **Make evidence usable and completion explicit.** Add local access to omitted records, scoped dependency summaries, clarified presentation and the first trusted coverage policy (1, 6–8). Require both positive and negative fixtures for each mechanical policy. Preserve reasoning-only steps and deterministic exact collections.
4. **Bound local cost.** Unify recovery accounting, schema classification and prompt budgeting, isolate dialects and expose verifier cost (9, 13, 14, 16). Track serialized bytes, provider invocations, correction reasons and evidence recovery per scenario. Keep compatibility branches until fixtures demonstrate equivalent behavior.
5. **Remove accidental plumbing.** First take the low-risk deletions in 17 and parameterize 18. Then remove duplicate revision snapshots, consolidate candidate preparation and tool integration, and make worker updates turn-local (11, 12, 15). Require checkpoint migration and injected/default parity before retiring any public seam.

The stopping point is a local agent with one authoritative state transition per decision, one durable record per executed request, recoverable evidence and an explicit distinction between completed work and a delivered answer. Further framework replacement would need measured benefits beyond this review.
