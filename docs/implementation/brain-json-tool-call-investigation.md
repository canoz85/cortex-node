# Brain JSON tool-call recovery investigation

Execution `ad61fb9fa685` · `qwen2.5-coder:32b` · offline investigation of the working tree at `40adf5d` including the pending Phase 1 and Phase 2 changes.

## Decision

The three Brain replies failed at the same format boundary. CortexNode can already convert `compute_python{"code":"print(123)"}` to a tool proposal. It cannot convert `{"name":"compute_python","arguments":{"code":"print(123)"}}`. The leading `{` prevents matching a bound action label. The JSON decoder for executable arguments never runs. Neither argument rejection nor a WASI error explains this failure.

**Recommend a default-off, tool-allowlisted extension of the existing provider recovery path.** A syntactically perfect example echoed from untrusted data is indistinguishable from a genuine proposal in assistant text. An explicit compatibility choice is warranted even for a model that repeatedly emits this format. Keep the native protocol and the Controller unchanged. This report implements no recovery behavior.

## What the recording establishes

I filtered the local `logs/raw_llm.jsonl` by execution ID. The snapshot contains a Planner record, three Brain records, and a memory update. The Planner response proposed four semantic steps on the action route. Its catalog included `compute_python`. The first Brain request concerned `s1`. The memory update mentions `unexpected_response_content`. No historical payload or tool result was needed to reproduce the failure.

| Brain record in snapshot | Messages | Assistant UTF-8 bytes | Code UTF-8 bytes | Input / output tokens | Provider duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Line 2, initial | 5 | 636 | 559 | 7,347 / 212 | 48.002 s |
| Line 3, correction 1 | 7 | 636 | 559 | 7,622 / 212 | 28.065 s |
| Line 4, correction 2 | 9 | 443 | 371 | 7,897 / 144 | 22.081 s |

- Every reply had `done_reason=stop`, empty `tool_calls`, and no recorded nonempty `invalid_tool_calls`. Decoding the log record once gives a content **string**. Decoding that string for analysis gives one object with exactly `name` and `arguments`, no duplicate keys, the name `compute_python`, and just a string `code` argument. The escaping in the outer log record is ordinary JSON string encoding.
- All three argument objects passed the installed tool's input schema in strict mode without a value change. This checks data shape only. No recorded code was run, and its correctness is unknown.
- The first correction repeated the original content byte for byte. The second changed the code while retaining the envelope. Each follow-up retained its previous messages and appended the rejected assistant content and the same generic system correction. That correction matched the offline reproduction exactly.
- The three calls used 23,434 tokens and 98.149 seconds of reported provider time, including 18.635 seconds of initial load. The two corrections alone accounted for **15,875 tokens** (15,519 input and 356 output) and **50.146 seconds**. These are measured costs of those calls. Recovery might have avoided them if the first proposal was authorized and otherwise valid. This record cannot predict time to a correct final answer.

### Attribution and evidence limits

[`core/debug.py`](../../core/debug.py) serializes selected fields of the provider response. [`LangChainBrainProvider.generate`](../../core/brain_provider.py#L948) and its correction loop log each response before canonicalization. The record therefore establishes what reached CortexNode after LangChain adaptation. It omits the complete Ollama wire exchange, actual outgoing tool schemas, and runtime readiness. The Planner catalog alone cannot establish the exact binding at dispatch.

In the installed `langchain-ollama 1.1.0`, `chat_models.py::_get_tool_calls_from_response` reads `message.tool_calls[].function`. The chat stream separately carries `message.content` into assistant content. The offline transport fixture below confirmed both routes with `ollama 0.6.2` and `langchain-core 1.3.3`. For a content-only wire reply the adapter preserves the text. A proper native response survives the same stack. There is no evidence that CortexNode discarded a native call in these three exchanges. Attribution among model generation, template, Ollama parsing and an earlier adapter loss remains unresolved. A future comparison would need the outbound schema names and pre-adapter counts/channel types correlated with the post-adapter response. Raw code is unnecessary for that comparison.

## Current production path

1. [Graph authorization](../../core/graph_brain.py#L13) precedes [`BrainService.run`](../../core/brain.py#L47). The service checks for an active step, builds its messages and includes the native output protocol. [`_resolve_authorized_tools`](../../core/brain_provider.py#L873) intersects the accepted plan's available names with the provider registry. The provider also binds the three lifecycle actions and private evidence inspection/search schemas. This is a plan-level executable set, not a guarantee that every member is relevant to the step.
2. [`_ensure_native_call`](../../core/brain_provider.py#L119) handles private inspection/search requests first. Those require a single native call with empty content, valid scope and no invalid calls. Each recorded reply skipped that branch.
3. [`_canonical_brain_response`](../../core/brain_provider.py#L771) calls [`_recover_textual_call`](../../core/brain_provider.py#L415) when the native channel is empty. All lifecycle patterns fail here. The last full-string match requires an external ASCII identifier followed by optional whitespace and an object. An object starting with `{` fails immediately. The original response survives unchanged.
4. [Correction selection](../../core/brain_provider.py#L195) sees no calls and no invalid channel. There is no executable argument feedback, batch or duplicate. The **internal reason** is `missing_native_call`. [`_recognizable_intended_action`](../../core/brain_provider.py#L489) also needs a leading bound label. It cannot see the nested name. Both follow-ups therefore ask for one native action and empty content without identifying the intended tool. The ordinary correction budget is two, subject to context headroom. Argument and batch repairs share it. Duplicate feedback and private evidence operations have separate rules.
5. After the third reply [`generate`](../../core/brain_provider.py#L1018) passes the unchanged message to [`normalize_brain_output`](../../core/brain_normalization.py#L200). Its ordered checks are invalid native calls, truthy content, then absent calls. Nonempty content gives **`INVALID_OUTPUT / unexpected_response_content`**. Empty content without calls would give `native_tool_call_required`. No tool request ID, tool dispatch, success record or completion evidence arises from these replies.
6. [`CortexController._decide_from_brain`](../../core/protocol/controller.py#L666) handles invalid output through step failure policy. Provider corrections are distinct from Controller retries. With zero step retries the fixture terminates with `step_failed_retries_exhausted`. The raw exchange log alone does not establish the recorded Controller's full decision state.

## Formats and precedence today

The table distinguishes recognition from downstream acceptance. Examples use synthetic arguments. Textual recovery requires nonempty string content with neither native calls nor invalid native calls.

| Form | Current behavior |
| --- | --- |
| Native LangChain `tool_calls=[{"name":…,"args":…}]` | Canonical channel. Bound names, argument checks, lifecycle shape and batch rules still apply. Transport uses Ollama's nested `function` representation. |
| `compute_python{"code":"print(123)"}` | One external bound name and a strict JSON object. Whitespace between them and multiline JSON work. Leading or trailing outer whitespace fails this fallback. Any bound executable, including a mutating tool, can match this existing syntax. Lifecycle names also match. |
| `brain_step_completed: done` | Colon form accepts a trimmed nonempty multiline tail as literal text. Another colon lifecycle label at a line start is rejected. Replan uses the tail as reason and supplies empty constraints. Other text inside the tail is data. |
| `brain_step_completed(message='done')` | Lifecycle-only named fields, quoted strings with limited escapes, quoted-string lists for constraints. No positional arguments, expressions or Python execution. |
| `brain_step_completed{message:<\|"\|>done<\|"\|>}` | Gemma lifecycle delimiters, required schema fields and delimited strings or string lists. |
| `brain_step_completed{message:done}` | Lifecycle-only bare keys with JSON values or single bare identifier strings. Native lifecycle checks still reject wrong fields, types and blank messages. |
| Bare lifecycle name | One special repair requesting the same native action with missing arguments. Its immediate reply bypasses textual recovery and incidental-content stripping. A different native action is rejected. |
| Whole JSON object with name and arguments, `args` alias, function wrapper, tool_calls wrapper, array, multiple calls, fenced JSON or prose around a call | No executable recovery. An object inside content is never searched for or extracted. Executable Python-style, colon and bare-key calls also fail. |
| Malformed name-prefixed JSON, duplicate keys at any depth, nonfinite constants, float overflow, unknown or unbound names | No recovered call. The strict JSON path uses duplicate-aware object decoding, rejects nonstandard constants and checks finite serialization. |
| Valid native call plus textual content | Native precedence. For a valid single call the provider clears incidental content on a copy, even if the text looks like a different JSON call. Structural checks precede batch argument checks. No merging. An invalid native channel blocks recovery and wins the final error check. |

Lifecycle names are `brain_step_completed` and `brain_step_failed` with only a nonblank `message`, and `brain_replan_requested` with a nonblank `reason` and string-list `constraints`. The dedicated lifecycle parsers check 16,384 characters (some after trimming). Python and Gemma lists are capped at 64 elements. These limits do not uniformly cover the generic name-plus-JSON fallback. Inspection and search have no textual recovery.

[`_make_textual_call`](../../core/brain_provider.py#L505) shallow-copies the response, clears content, sets one call with `name`, `args`, `type="tool_call"` and synthetic `id="textual-recovery"`, and emits a debug marker. The original raw response is preserved. The marker establishes adaptation only. [Argument feedback](../../core/brain_provider.py#L67), [native validation](../../core/brain_normalization.py#L176), duplicate checks and the provider's final schema check remain in force. The domain normalizer alone never promotes textual output.

### Refactoring history

- In `0ecc4ca^`, `core/brain_normalization.py::_text_outcome` and `_structured` supported whole JSON, including name/arguments, function and tool_calls envelopes, fenced forms and a separate keyword-literal call syntax. Tool proposals were gated by `allow_text_tool_calls=not self.supports_native_tool_calls`. Native support defaulted on. The old pseudo-tool tests explicitly exercised compatibility mode.
- `0ecc4ca` removed this fallback, its switches and `tests/test_graph_pseudo_tools.py`. [The production path notes](brain-production-path.md#L29) describe that removal. A normal native deployment would not necessarily have recovered this example even before the deletion.
- `6a0bd7f` introduced narrower provider-side textual recovery. `7174e34`, `33afc97` and `78b7571` added Python/Gemma, colon/intent and bare-key lifecycle support respectively. The current provider reaches this narrower implementation in the recorded scenario. There is no evidence of a Phase 1 or Phase 2 bypass.

## Offline reproduction

The following script runs from the repository root in the project virtual environment. It uses the existing test fixture, real Brain service, ChatOllama binding and response conversion, Ollama request serialization, production normalization and a Controller decision. A local function replaces transport. The script uses synthetic strings only and stops before any dispatch. It neither reads the diagnostic log nor invokes a tool.

```python
import sys
from types import SimpleNamespace
from unittest.mock import patch
from langchain_ollama import ChatOllama
from ollama._types import ChatRequest
from core.brain import BrainService
from core.brain_provider import LangChainBrainProvider
from tools.compute_ops import compute_python
sys.path.insert(0, 'tests')
from test_brain_outcomes import brain_input, controller_input, CortexController

ctx = brain_input(max_retries=0)
step = ctx.active_step.model_copy(update={"title": "Calculate"})
plan = ctx.active_plan.model_copy(update={"available_tools": ("compute_python",),
                                          "steps": (step,)})
ctx = ctx.model_copy(update={"active_plan": plan, "active_step": step,
                             "context": ctx.context.model_copy(update={"user_request": "Calculate"})})

def run(reply):
    sent = []
    def chat(**kwargs):
        sent.append(ChatRequest(**kwargs).model_dump(exclude_none=True))
        return iter([{"message": {"role": "assistant", **reply},
                      "done": True, "done_reason": "stop"}])
    llm = ChatOllama(model="qwen2.5-coder:32b", temperature=0)
    llm._client = SimpleNamespace(chat=chat)
    provider = LangChainBrainProvider(brain_llm=llm, executable_tools=[compute_python])
    with patch("core.brain_provider.log_llm_exchange"), patch(
        "socket.socket.connect", side_effect=AssertionError("offline")
    ):
        result = BrainService(provider=provider, agent_system_prompt="Fixture").run(ctx)
    assert sent and all(any(t["function"]["name"] == "compute_python" for t in req["tools"])
               for req in sent)
    print(len(sent), result.kind, result.error_code)
    return result, sent

bad, trace = run({"content": '{"name":"compute_python","arguments":{"code":"print(123)"}}',
                  "tool_calls": []})
assert bad.error_code == "unexpected_response_content" and len(trace) == 3
prefix, _ = run({"content": 'compute_python{"code":"print(123)"}'})
native, _ = run({"content": "", "tool_calls": [{"function": {
    "name": "compute_python", "arguments": {"code": "print(123)"}}}]})
assert prefix.tool_request.request_id == native.tool_request.request_id
assert bad.tool_request is None
decision = CortexController(24).decide(controller_input(ctx, bad))
assert decision.reason == "step_failed_retries_exhausted"
assert [len(r["messages"]) for r in trace] == [5, 7, 9]
```

The three printed results were three invocations ending in `INVALID_OUTPUT`, then one invocation each ending in `TOOL_REQUEST`. I also checked each recorded content string as inert data through canonicalization, intent recognition and normalization. All three returned the original message, no recognized label and `unexpected_response_content` respectively. Manually passing a known-good synthetic pair to `_make_textual_call` produced the native request ID through normalization. This demonstrates representation feasibility only.

### Additional deterministic probes

For the transport probes the stub repeated the same reply until the provider stopped. The mixed-channel probes used constructed LangChain messages at the canonicalization boundary.

| Synthetic input | Observed result |
| --- | --- |
| JSON object, array, concatenated objects, Markdown fence or prose prefix | Three calls, `unexpected_response_content` |
| Unbound prefix, outer leading space, executable Python/colon/bare-key form | Three calls, same error |
| Prefix followed by whitespace and valid JSON | One tool request |
| Prefix with escaped duplicate key, NaN or `1e999` | Three calls, `unexpected_response_content` |
| `compute_python{}` | Recognized, then three calls ending in `invalid_native_tool_arguments` |
| Prefix with blank code or extra argument beside a valid string | One tool proposal in each case. The schema accepts the blank string and drops the extra key in its validated dump. The original request can retain the extra key. |
| Valid JSON-prefixed, bare-key, Python, Gemma or colon lifecycle action | One corresponding lifecycle outcome |
| `brain_step_completed{"message":""}` | One reply, `missing_or_invalid_message` |
| Empty content without calls | Three replies, `native_tool_call_required` |
| Valid native call with competing JSON text | Native arguments win, content discarded |
| Invalid native channel with JSON text | `invalid_native_tool_call` |

### Regression baseline

**216 passed, 5 failed** across two offline pytest runs before writing this report. Commands used `.\\.venv\\Scripts\\python.exe -m pytest -o addopts= -p no:cacheprovider -q --tb=short --disable-warnings -rf` with the selections below.

- 173 passed, 5 failed across [textual recovery](../../tests/test_brain_textual_recovery.py), [lifecycle recovery](../../tests/test_brain_python_lifecycle_recovery.py), [Ollama boundary](../../tests/test_brain_ollama_boundary.py), [native correction](../../tests/test_brain_native_correction_loop.py) and [incidental content](../../tests/test_brain_incidental_content.py).
- 43 passed across [duplicate feedback](../../tests/test_brain_duplicate_feedback.py), [outcome tests](../../tests/test_brain_outcomes.py) `test_deleted_text_and_provider_envelopes_are_not_recovered` and `test_prose_and_embedded_json_never_select_lifecycle_or_tools`, and [argument correction](../../tests/test_brain_argument_correction.py) `test_schema_errors_use_correction_without_executing_or_creating_requests` and `test_corrected_arguments_cannot_bypass_successful_duplicate_guard`.
- Four retry variants of `test_native_actions_survive_real_ollama_boundary` failed at line 84 and `test_all_three_exchanges_are_raw_logged_and_counted_before_canonicalization` failed at line 140. They expected generic missing-call language. Their malformed responses had a recognizable leading `brain_step_completed` label and received targeted serialization repair. The lifecycle suite explicitly tests this targeted behavior. The recorded JSON begins with a brace and still gets generic repair. These are existing assertion conflicts in the investigated tree. No test expectations were edited.

## Alternatives

| Choice | Safety and compatibility | Latency, cost and maintenance |
| --- | --- | --- |
| A. Retain the current native protocol and narrow textual exceptions | Smallest exposure. Preserves inert whole-object examples and native precedence. Repeated content-only output can still exhaust corrections. | No new code or prompt tokens. This run illustrates the retry cost. Provider-independent. |
| B. Extend the existing provider recovery path behind an explicit policy | Can use the exact bound tools and retain canonical validation and raw provenance. Introduces an intent ambiguity for echoed JSON. Limit exposure per tool. | One bounded local decode when enabled. No added prompt tokens or inference. Reuses existing correction and test infrastructure across models. |
| C. Normalize transport before the Brain provider sees it | Can address a proven transport mismatch, but early promotion may hide the original channel and lacks the accepted-plan intersection unless policy is duplicated. Risks affecting other workers. | Similar local parse cost. More SDK-specific streaming, version and logging tests. No demonstrated transport defect here. |
| D. Switch behavior by model name or tag | Can narrow rollout, but a tag cannot establish authorization or output semantics. Templates, aliases and server versions can change independently. | No intrinsic token advantage over B. Requires maintaining a provider/model matrix. Prefer an explicit deployment choice independent of names. |

## Proposed implementation plan

1. **Place the policy at the existing adapter.** In a future change, thread a default-empty set of eligible tool names through the existing settings and provider construction path (`main.py`, `core/graph.py`, `core/graph_nodes.py`, `core/graph_brain.py`). In [`core/brain_provider.py`](../../core/brain_provider.py), intersect it with the actual bound executables and trusted [registry](../../tools/registry.py) metadata. Start with an explicit deployment opt-in for `compute_python` only. Its existing enablement switch is separate. Deny unknown definitions, mutations, lifecycle actions, evidence inspection/search and batches for the new form. A nonmutating flag alone is insufficient because reads and network requests can disclose data. Leave the existing prefix and lifecycle grammars unchanged.
2. **Check channel exclusivity before incidental text removal.** With compatibility enabled, reject a competing whole JSON action and native calls together, even if identical. Do this in `_canonical_brain_response` before content is cleared. Fail closed on ambiguous object-shaped action candidates, conflicting provider call metadata, invalid calls, partial streams or a known truncation signal. Never recover an invalid native call through text. Preserve ordinary incidental prose handling and default-off behavior. The mixed-channel rule is a deliberate compatibility difference for enabled deployments.
3. **Decode exactly one object in `_recover_textual_call`.** Factor the existing duplicate-aware JSON helpers. Bound input bytes and nesting before expensive processing, handle parser failures safely, and use full-document JSON decoding with only JSON whitespace allowed around it. Reject repeated keys recursively, nonfinite numbers including overflow, invalid Unicode, unexpected fields and trailing input. Require exactly `{"name": <exact bound string>, "arguments": <object>}`. No regex extraction, trimming tool names, aliasing, unwrapping, nested string decoding, Markdown, arrays, argument synthesis or code interpretation. A malformed object must never fall through to a more permissive parser.
4. **Require a usable executable schema.** Existing native feedback skips some missing or dictionary-only schemas. For the new form, decline recovery when strict validation is unavailable. Reject undeclared argument keys and coercions, including nested ones. Preserve supplied values, allow only declared defaults and do not silently discard extras. The blank-code probe demonstrates that passing schema validation alone says nothing about runtime success. Keep all [compute runtime checks](../../tools/compute_ops.py#L77), including nonblank code, NUL, Unicode and 16,384 UTF-8 byte limits, verified runtime, isolated WASI state and resource bounds. A separate envelope budget must account for JSON escaping. Do not execute code in the adapter.
5. **Rejoin the normal path.** Use `_make_textual_call` once on the copied response, then the existing feedback, normalization and Controller checks. Declined candidates get no request or evidence. Use existing bounded correction or typed rejection without adding retries or changing prompts. Preserve the original raw exchange and existing history redaction. Extend the existing debug diagnostics with attempt, source format, recognized bound name, validation category and final disposition. Never log arbitrary model-provided labels, arguments, code or historical payloads as structural metadata. Keep “recovered” distinct from “authorized”, “executed” and “succeeded”.
6. **Lock down compatibility before rollout.** Add the three synthetic replies and native/prefix controls to the existing provider and Ollama tests. Check both policy states, repeated and changed arguments, generic versus targeted repair, unchanged raw messages and usage, and equal request IDs. Test nested and escaped duplicate keys, unknown fields, malformed and multiple objects, unsupported schemas, coercion, resource limits, mixed channels, private actions, lifecycle names, unbound and mutating tools, and an echoed example from historical content. Explicitly test that an allowlisted exact echo remains a residual risk. Reconcile the five existing wording assertions separately from JSON support.

### Invariants for review

- [Request identity](../../core/brain_normalization.py#L55) includes execution, cursor, active input binding when present, history length, retry, name and arguments. The synthetic adapter ID never becomes the runtime request ID. [Successful-call deduplication](../../core/tool_call_guard.py#L33) compares effective arguments within execution, plan, revision and step across attempts, including terminal async success. Test native-to-recovered and recovered-to-native replay, empty success, changed arguments, revisions and checkpoint resume.
- The [Controller](../../core/protocol/controller.py#L666) still decides dispatch. Only a real result can supply execution evidence. [Exact collection resolution](../../core/protocol/controller.py#L1037) still requires the intended producer, target where required, an unambiguous registered collection, successful execution, completeness and intact pagination/truncation state. Test unrelated discovery, compute-only evidence, wrong targets and complete empty collections.
- [Historical input binding](../../core/protocol/historical_inputs.py) remains scoped and validated. Parse only the current assistant response, never the prompt, retrieved data, previous claims, logs or evidence. No new input reference fields, historical grants, tool parameters or WASI delivery paths. Test stale, cross-session and changed bindings and the existing historical redaction policy.
- No production, prompt, configuration or test edits were made for this investigation. No live inference, model-generated code execution or commit was performed.
