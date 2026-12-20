# Historical context diagnostics

## What happened in execution `8a7bb2358015`

The reported third request corrected A03 to 55 and asked for a fresh comparison
with earlier averages. The local `logs/raw_llm.jsonl` contained these observations
at investigation time. Line numbers refer to that copy.

| Lines | Observation | What can be inferred |
| --- | --- | --- |
| 179–180 | Planner attempts 1 and 2 used 3,848 and 3,491 input tokens and produced 197 and 293 tokens. Both exchanges hid the entire prompt and reply. The second has one extra system message. | Both triggered historical redaction. The extra message is consistent with correction feedback. A smaller token count does not establish that history was removed. |
| 181–182 | Additional records under the same execution ID restart at attempt 1 and then attempt 2. | Consistent with another planning episode after clarification. The reply, selected IDs and precise trigger are unavailable. |
| 183–185 | Three redacted Brain calls follow the second pair. | Execution later reached Brain with a history block. These entries cannot establish which sources it received, tool use or success. |

**The original cause cannot be established conclusively.** The old log has
neither the proposed selections nor the validation decisions. The reported
error identifies a group of checks. Inferring a particular model mistake from
token counts would be unreliable. The investigation used the log only as
diagnostic evidence. The [offline replay](../../tests/test_history_diagnostics.py)
constructs synthetic inputs and scripted provider results entirely in memory.

## What can raise `historical_input_missing`

| Check | Exact condition |
| --- | --- |
| [Source alignment](../../core/protocol/historical_inputs.py) | A nonempty selection has no source metadata, or the metadata and retained text counts differ. |
| [Source lookup](../../core/protocol/historical_inputs.py) | At least one selected string is absent from the current ref index. IDs are compared exactly. A fabricated, mistyped, evicted or reissued handle can reach this branch. A changed source can also yield a new handle when rebuilding graph state. |
| [Correction guard](../../core/planner_validation.py) | After historical-input feedback, no unfinished step selects anything, or the step IDs with nonempty selections no longer include every previously recorded dependent step ID. |

An empty initial selection is valid and cannot by itself produce this error.
Duplicate refs or message identities, an inconsistent retained digest, a stale
binding and an oversized selection have separate error codes. Controller checks
the authorized snapshot at acceptance and checks live sources again. Loss after
planning can terminate dispatch. A second rejected historical proposal can
instead create a clarification pause.

[Controller](../../core/protocol/controller.py) reuses `request.context` on
correction, including the complete tuple of source metadata. The episode and
execution remain the same while the request sequence and attempt advance.
Planner receives the same refs. A subsequent clarification preserves the
original snapshot and adds the user reply as typed clarification. Live retention
can still change independently.

The replay demonstrates a restrictive edge case. A second proposal selecting
valid refs on a renamed step fails the correction guard even when the underlying
work is unchanged. Controller tracks all steps that declared inputs on the
rejected proposal. Their IDs are internal, and the compact correction message
does not reproduce the rejected proposal. Regeneration may therefore change
an ID. Keeping the same step ID and correcting the selection succeeds in the
fixture. Renaming and omission remain rejected to prevent moving a prerequisite
onto unrelated work. No matching, ownership or authorization rule was relaxed.

## Why the question was missing

Planner's second failure and Controller's pause arrive in separate graph
updates. The former was rendered as a permanent planning error. The renderer
recognized a Planner `NEEDS_INPUT` message but missed Controller's fallback
`PlanningClarification.prompt`. Returning this prompt from the CLI turn
handler did not display it in the TUI or plain console. Both rely on streamed
rendering. The renderer now waits for the Controller's clarification marker,
displays its concrete question once and avoids printing an intermediate
historical rejection as a terminal failure. Ordinary Planner questions use
the same marker. The durable pause and resume path remains unchanged.

## Reading the log

The existing raw logger appends to `CORTEX_RAW_LLM_FILE` or
`logs/raw_llm.jsonl`. File logging is independent of the `--raw-llm` console
mirror. The default policy withholds **all** messages and the response for a
history-bearing exchange. System messages, feedback, rejected calls and
model replies can repeat private content. The policy also applies to Brain
repair and inspection calls. Ordinary exchanges without history still follow
the existing secret scrubber. The original user turn, downstream tools and
other workers can still contain sensitive data. Treat every raw file as private.

- Planner records retain `invocation.attempt`, usage and `history.available`.
  Each eligible source has an opaque ref, user or assistant role and original
  UTF-8 byte length. `history.steps` uses zero-based positions. It records
  whether the field was declared, its count, distinct known selections,
  duplicate known selections and unknown counts. Malformed strings count
  toward unknown. A null step list means no usable structured list was
  available. Arbitrary invalid strings, step labels, hashes and internal
  message or session IDs are excluded.
- New `worker=controller`, `operation=historical_input_validation` records
  describe applied decisions. These are **not model calls**. Filter them out
  of invocation and token totals. Inspect `history.sequence`, `attempt`,
  `available`, `live`, `history_count`, `required_steps`, `selected_steps`,
  `missing_required_steps`, `failure_category`, `error`, `decision`,
  `plan_accepted` and `clarification`. A missing required step with valid
  selected IDs points to correction scope. A difference between snapshot and
  live IDs can identify eviction or a changed message.
- Brain records show only the active selection in `history.selected`. Correlate
  records by execution ID and file order. Attempts can restart after a pause.
  Diagnostics are observers. No execution path reads the log.

## Private local rerun

**Privacy warning.** The opt-in writes full Planner and Brain messages,
including system text, historical data, user requests, code, tool arguments
and responses. Existing credential scrubbing still runs and cannot recognize
every secret. Use synthetic data and a private local destination. Do not
publish, commit or attach the file. Turning the option off does not erase it.

Restart the CLI with `--raw-llm-history` for a single local run. Equivalent
settings are `CORTEX_RAW_LLM_HISTORY=1` or the JSON boolean
`"raw_llm_history": true`. The usual precedence is defaults, environment,
JSON, then CLI. `--no-raw-llm-history` overrides persisted settings. The
console mirror continues to hide historical exchanges in either mode.
The option does not grant tools or change other workers' logging policies.

For an isolated Windows rerun, run the following from the repository root.
The temporary configuration uses a separate session file and enables compute
for the example. Use the same model and catalog settings as the run being
investigated. This procedure starts a live application when run manually.

```powershell
$private = Join-Path $env:LOCALAPPDATA ("CortexNode-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $private | Out-Null
$config = Join-Path $private "diagnostic.json"
$settings = @{ session_file = (Join-Path $private "session.json"); enable_compute_python = $true }
[IO.File]::WriteAllText($config, ($settings | ConvertTo-Json))
$previousFile = $env:CORTEX_RAW_LLM_FILE
try {
    $env:CORTEX_RAW_LLM_FILE = Join-Path $private "raw_llm.jsonl"
    .\.venv\Scripts\python.exe main.py --config $config --raw-llm-history
} finally {
    $env:CORTEX_RAW_LLM_FILE = $previousFile
}
```

Use three successive turns in that process.

1. Supply `id,temperature` with rows `A01,20`, `A02,30`, `A03,40` and ask for
   the average using fresh computation.
2. Ask for rows from the same data with temperatures above 25.
3. Ask to correct A03 to 55, recompute the overall mean and compare against
   the prior answer. The original mean is 30 and the corrected mean is 35.

Inspect both Planner selections and the next Controller decision before
attributing a failure to missing data. If the guard fires, compare the step
identifiers in the two local replies. A successful rerun is evidence for that
run only. Model reference selection remains nondeterministic.
