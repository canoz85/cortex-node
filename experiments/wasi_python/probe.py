"""Fixed local CPython/WASI probes. Run after setup.ps1, without CortexNode."""
import socket
import sys
from pathlib import Path
from statistics import median
from threading import Timer
from time import perf_counter

ROOT = Path(__file__).resolve().parent / ".runtime"
GUEST = ROOT / "guest"
sys.path.insert(0, str(ROOT / "host"))
import wasmtime as wasm


def run(code, mib=64, timeout=5):
    # Reuse compiled code only. Each invocation gets fresh Python and WASI state.
    out, err = bytearray(), bytearray()
    wasi = wasm.WasiConfig()
    wasi.argv = ["/python.wasm", "-I", "-B", "-S", "-c", code]
    wasi.preopen_dir(str(GUEST / "lib"), "/usr/local/lib", fs_mutable=False)
    wasi.stdout_custom, wasi.stderr_custom = out.extend, err.extend
    with wasm.Store(engine) as store:
        store.set_limits(memory_size=mib * 1024**2)
        store.set_wasi(wasi)
        store.set_epoch_deadline(1)
        timer = Timer(timeout, engine.increment_epoch)
        timer.start()
        try:
            instance = linker.instantiate(store, module)
            instance.exports(store)["_start"](store)
        except wasm.ExitTrap as exc:
            if exc.code:
                raise RuntimeError(err.decode(errors="replace")) from exc
        finally:
            timer.cancel()
            timer.join()
    if err:
        print(err.decode(errors="replace"), file=sys.stderr)
    return out.decode().strip()


def check(label, code, expected, **limits):
    start = perf_counter()
    value = run(code, **limits)
    ms = 1000 * (perf_counter() - start)
    if value != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {value!r}")
    print(f"{label}: {value} ({ms:.1f} ms)")
    return ms


if __name__ == "__main__":
    start = perf_counter()
    cfg = wasm.Config()
    cfg.epoch_interruption = True
    engine = wasm.Engine(cfg)
    module = wasm.Module.from_file(engine, str(GUEST / "python.wasm"))
    linker = wasm.Linker(engine)
    linker.define_wasi()
    print(f"engine + module + linker: {1000*(perf_counter()-start):.1f} ms")
    basic = "print(6*7)"
    check("first", basic, "42")
    print(f"cold total: {1000*(perf_counter()-start):.1f} ms")
    warm = [check("warm", basic, "42") for _ in range(5)]
    print(f"warm median: {median(warm):.1f} ms")
    check("datetime", "from datetime import date,timedelta; print(date(2024,2,28)+timedelta(days=1))", "2024-02-29")
    check("MD5", "import hashlib; print(hashlib.md5(b'abc').hexdigest())", "900150983cd24fb0d6963f7d28e17f72")
    check("JSON", """import json
print(json.dumps(sum(json.loads('[2,3,5]'))))""", "10")

    # LICENSE exists beside lib on the host but is outside the guest's only mount.
    license_path = GUEST / "LICENSE"
    if not license_path.is_file():
        raise FileNotFoundError(license_path)
    check("filesystem", f"""
lib = '/usr/local/lib/'
with open(lib + 'python3.15/json/__init__.py') as f:
    assert f.read(1)
for path, mode in [({str(license_path)!r}, 'rb'), (lib + '../LICENSE', 'rb'),
                   (lib + 'write-probe', 'xb')]:
    try:
        open(path, mode).close()
    except OSError as exc:
        print(type(exc).__name__)
    else:
        raise AssertionError(path)
""", "FileNotFoundError\nPermissionError\nPermissionError")

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with socket.create_connection(server.getsockname(), timeout=1):
            server.accept()[0].close()
        check("network", f"""
try:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
        client.connect({server.getsockname()!r})
except OSError as exc:
    import errno
    if exc.errno != errno.ENOTSUP:
        raise
    print("ENOTSUP")
else:
    raise AssertionError("unexpected connection")
""", "ENOTSUP")

    allocation = """
try:
    print(len(bytearray(80 * 1024**2)))
except MemoryError:
    print("MemoryError")
"""
    check("80 MiB under 128 MiB", allocation, str(80 * 1024**2), mib=128)
    check("80 MiB under 64 MiB", allocation, "MemoryError")
    start = perf_counter()
    try:
        run("while True: pass", timeout=0.25)
    except wasm.Trap as exc:
        if exc.trap_code != wasm.TrapCode.INTERRUPT:
            raise
        print(f"250 ms deadline: interrupted after {1000*(perf_counter()-start):.1f} ms")
    else:
        raise AssertionError("expected epoch interrupt")
    check("after interrupt", basic, "42")
