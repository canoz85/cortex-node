# Optional Python computation

From the project root in Windows PowerShell, with the project virtual environment installed,
run the following commands once to install the optional host and guest runtimes.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-compute.txt
.\.venv\Scripts\python.exe scripts/setup_compute_python.py
```

The installer also accepts a local copy of the [CPython 3.15.2 WASI SDK 33 archive](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.15.2)
as its sole argument. It checks the release SHA-256, retains the license and
packages the standard library as a read-only ZIP under the virtual environment.
The binding is pinned to [Wasmtime 51.0.0](https://pypi.org/project/wasmtime/51.0.0/).
Runtime updates require reviewing the WASI imports, updating the version and
digests, and running the isolation tests before deployment.

Enable for the current shell with `$env:CORTEX_ENABLE_COMPUTE_PYTHON = "true"`
or set `"enable_compute_python": true` in the JSON config. Config overrides
the environment. Embedded callers can pass `enable_compute_python=True` to
`build_app` with the default tool factory.

## Execution boundary

`compute_python(code)` runs inline Python. Use `print` to return values.
On first use the host checks the binding version and both artifact hashes,
then caches the engine, compiled module and library bytes. Missing or mismatched
files fail closed. There is no native fallback or runtime download.

Each call has its own store, instance, WASI configuration, virtual file handles,
output buffers and repeatable random stream. Only argument handling, an empty
environment and guest exit use the default WASI imports. The guest can read
the in-memory library ZIP. No host directory, network, process creation,
inherited streams, live clock or host entropy is exposed. Clocks return zero.
Randomness is predictable and unsuitable for generating secrets. Blocking
waits are unsupported. These controls do not guarantee identical results for
all programs or safe operation in the presence of runtime vulnerabilities.

| Limit | Value |
|---|---|
| Source, stdout, stderr | 16 KiB, 16 KiB, 4 KiB respectively |
| Guest linear memory | 64 MiB |
| Open virtual files | 32 |
| Execution | 2 seconds via engine epoch interruption, or 20 billion fuel units |
| Concurrency | One invocation per process, up to 2 seconds waiting for the lock |

Output overflow interrupts execution and flags partial evidence. The host
bounds input reads, callback copies and retained output. There is no OS-level
cap on total host RSS or hard deadline on compilation, scheduling or host
callbacks. The guest deadline starts after initialization. Reported tool
latency includes initialization and queueing. Code and output may appear in
execution records and raw model logs. Keep secrets out of requests.

## Windows verification

Run `python -m pytest -o addopts= -q tests/test_compute_python.py` in the
configured environment. Runtime tests skip when the optional installation
is absent. Verify that no tests skip before enabling the capability.

One live run per case used Gemma 4 26B for Planner and Brain. All three
executed the tool once, exited successfully and produced correct final answers.
Token counts cover Planner, Brain and Finalizer, excluding asynchronous verification.

| Case | Route | Tool ms | End-to-end s | Input / output tokens |
|---|---|---:|---:|---:|
| UID-derived MD5, cold runtime | action | 774.91 | 62.38 | 20,920 / 5,821 |
| 2024-02-28 to 2025-03-01 | info | 43.27 | 9.40 | 16,222 / 856 |
| Statistics on [2,4,4,4,5,5,7,9] | info | 352.00 | 21.36 | 16,599 / 1,508 |

The MD5 request used a broader route than necessary. Read-only registration
permits computation under `info` but does not force Planner to select it.
