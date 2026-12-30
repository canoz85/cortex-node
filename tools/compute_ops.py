"""Opt-in, serialized computation using the pinned CPython WASI command."""
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys
from threading import Lock, Timer
from time import monotonic

from langchain_core.tools import tool

from core import error_codes as codes
from core.models import ComputePythonRequest, ToolOutputEnvelope
from tools.compute_wasi import GuestIO, OutputLimit

RUNTIME = Path(sys.prefix) / "share" / "cpython-wasi-3.15.2"
MODULE_SHA = "dd076791fb6d1286a5dfe105852dfb3367e10562de68ca0a618e615625cdf636"
LIBRARY_SHA = "511dca4cc7387acc5d863a64af2f823bff020309847348493c1138fcbe31b012"
CODE_BYTES = 16384
MEMORY_BYTES = 64 * 1024**2
SECONDS = 2.0
_SERIAL = Lock()


def _verified(path, digest, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected runtime digest")
    return data


@lru_cache(maxsize=1)
def _runtime():
    if version("wasmtime") != "51.0.0":
        raise ValueError("Unexpected Wasmtime version")
    import wasmtime as wasm

    binary = _verified(RUNTIME / "python.wasm", MODULE_SHA, 32 << 20)
    library = _verified(RUNTIME / "lib/python315.zip", LIBRARY_SHA, 12 << 20)
    cfg = wasm.Config()
    cfg.epoch_interruption = True
    cfg.consume_fuel = True
    cfg.memory_reservation = MEMORY_BYTES
    engine = wasm.Engine(cfg)
    return wasm, engine, wasm.Module(engine, binary), library


def _execute(wasm, engine, module, guest, code):
    with wasm.Store(engine) as store, wasm.Linker(engine) as linker:
        store.set_limits(memory_size=MEMORY_BYTES, instances=1, tables=1, memories=1)
        store.set_fuel(20_000_000_000)
        wasi = wasm.WasiConfig()
        wasi.argv = ["/python.wasm", "-I", "-S", "-B", "-u", "-c", code]
        store.set_wasi(wasi)
        guest.bind(linker, module)
        store.set_epoch_deadline(1)
        timer = Timer(SECONDS, engine.increment_epoch)
        timer.start()
        try:
            instance = linker.instantiate(store, module)
            instance.exports(store)["_start"](store)
            return 0
        except wasm.ExitTrap as exc:
            return exc.code
        except wasm.Trap as exc:
            if exc.trap_code in (wasm.TrapCode.INTERRUPT, wasm.TrapCode.OUT_OF_FUEL):
                raise TimeoutError from exc
            raise
        finally:
            # A stale epoch increment must never interrupt the next caller.
            timer.cancel()
            timer.join()


@tool(args_schema=ComputePythonRequest)
def compute_python(code: str, inputs=None) -> str:
    """Compute from supplied data with isolated Python. Print the requested result."""
    if inputs is not None:
        raise ValueError("Evidence inputs require authorized compute_python dispatch")
    return run_compute(code)


def run_compute(code: str, stdin: bytes = b"") -> str:
    start = monotonic()
    if (len(code) > CODE_BYTES or not code.strip() or "\x00" in code
            or any(0xD800 <= ord(char) <= 0xDFFF for char in code)
            or len(code.encode("utf-8")) > CODE_BYTES):
        return ToolOutputEnvelope(
            success=False, error_code=codes.EXEC_INVALID_CODE,
            message=f"Provide nonempty Python code up to {CODE_BYTES} UTF-8 bytes without NUL.",
        ).to_tool_output()

    if not _SERIAL.acquire(timeout=SECONDS):
        return ToolOutputEnvelope(success=False, error_code=codes.EXEC_TIMEOUT,
                                  message="Python computation queue timed out.").to_tool_output()
    try:
        try:
            wasm, engine, module, library = _runtime()
        except Exception:
            return ToolOutputEnvelope(
                success=False, error_code=codes.EXEC_RUNTIME_ERROR,
                message="Verified compute_python runtime unavailable. Check the optional installation.",
            ).to_tool_output()
        guest = GuestIO(library, stdin)
        exit_code = None
        try:
            exit_code = _execute(wasm, engine, module, guest, code)
            error = None if exit_code == 0 else codes.EXEC_EXIT_NONZERO
            message = f"Python computation exited with code {exit_code}."
        except OutputLimit:
            error, message = codes.EXEC_OUTPUT_LIMIT, "Python computation exceeded its output limit."
        except TimeoutError:
            error, message = codes.EXEC_TIMEOUT, "Python computation exhausted its time or instruction budget."
        except Exception:
            error, message = codes.EXEC_RUNTIME_ERROR, "Python computation trapped."
        return ToolOutputEnvelope(
            success=error is None, message=message, error_code=error,
            data={
                "exit_code": exit_code,
                "elapsed_ms": round((monotonic() - start) * 1000, 2),
                "stdout": guest.stdout.decode("utf-8", "replace"),
                "stderr": guest.stderr.decode("utf-8", "replace"),
                "stdout_truncated": guest.truncated == 1,
                "stderr_truncated": guest.truncated == 2,
            },
        ).to_tool_output()
    finally:
        _SERIAL.release()
