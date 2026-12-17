# CPython on Wasmtime for Windows

Run from this directory in PowerShell with x64 Python and pip.

```powershell
.\setup.ps1
python -B probe.py
```

Setup checks the SHA-256 of the [prebuilt CPython 3.15.2 WASI archive](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.15.2)
and installs the [Wasmtime 51.0.0 wheel](https://pypi.org/project/wasmtime/51.0.0/)
under the ignored `.runtime/` directory. The probe runs offline using fixed snippets.
Any unexpected result fails the run.

## Observed on Windows 11 x64 with host Python 3.14.3

| Probe | Result |
|---|---|
| Arithmetic, leap day, JSON | 42, 2024-02-29, 10 |
| MD5 of ASCII abc | 900150983cd24fb0d6963f7d28e17f72 |
| Filesystem | Read a library file. Host LICENSE path unavailable. Parent traversal and creation inside the mount denied. |
| TCP | Host connected to its loopback listener. Guest IPv4 stream socket operation returned ENOTSUP. |
| Linear memory | An 80 MiB bytearray succeeded under 128 MiB and raised MemoryError under 64 MiB. |
| Epoch interruption | 250 ms timer interrupted an infinite loop at 254.6 ms. A subsequent run succeeded. |
| Cold | 568.4 ms including engine, Wasm module compilation, linker and first arithmetic call. Excludes host startup and imports. |
| Warm | 44.7 ms median of five arithmetic calls, range 41.6–59.8 ms. Each used a fresh store and interpreter with the same compiled module. |

These timings are a sample from one run. The guest receives only a read-only
standard library mount, with no inherited environment or sockets. The memory
cap covers guest linear memory only. Epoch interruption targets executing Wasm
and cannot guarantee a deadline for blocking host calls. Output buffers are
uncapped, and clock and randomness access remain untested. These checks do
not establish deterministic or safe execution of arbitrary code.
