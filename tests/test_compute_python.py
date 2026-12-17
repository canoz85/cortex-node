"""Install requirements-compute.txt and the pinned guest for real WASI tests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import sys
from time import monotonic

import pytest

from core import error_codes as codes
from core.tool_output import _normalize_transport_payload
from tools import compute_ops as compute
from tools.compute_wasi import MAX_HANDLES, STDERR_BYTES, STDOUT_BYTES


def call(code):
    raw = compute.compute_python.invoke({"code": code})
    return _normalize_transport_payload(raw, tool_name="compute_python")


def test_opt_in_and_info_authorization(tmp_path, monkeypatch):
    import main
    from core.graph import _build_tools, _default_tool_list_factory
    from core.planner_validation import authorized_plan_tools
    from core.protocol.models import PlanningCapabilities
    from test_planner_boundary_hardening import authorize

    def ceiling(enabled):
        tools = _build_tools(_default_tool_list_factory, str(tmp_path), None, None,
                             "test", enable_compute_python=enabled)
        return PlanningCapabilities(available_tools=tuple(t.name for t in tools))

    monkeypatch.setattr(sys, "argv", ["main.py"])
    monkeypatch.delenv("CORTEX_ENABLE_COMPUTE_PYTHON", raising=False)
    disabled = main._build_settings(main.parse_args())["enable_compute_python"]
    assert disabled is False
    before = authorize(ceiling(disabled))[1]
    monkeypatch.setenv("CORTEX_ENABLE_COMPUTE_PYTHON", "true")
    enabled = main._build_settings(main.parse_args())["enable_compute_python"]
    after = authorize(ceiling(enabled))[1]
    assert "compute_python" not in before.capabilities.available_tools
    assert "compute_python" not in ceiling("false").available_tools
    allowed = authorized_plan_tools(after, route="info")
    assert allowed - authorized_plan_tools(before, route="info") == {"compute_python"}
    assert "run_python" not in allowed and "run_python" in after.capabilities.available_tools


def test_digest_mismatch_is_rejected(tmp_path):
    binary = tmp_path / "unverified"
    binary.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="digest"):
        compute._verified(binary, compute.MODULE_SHA, 32)


runtime = pytest.mark.skipif(
    not compute.RUNTIME.exists() or importlib.util.find_spec("wasmtime") is None,
    reason="optional WASI installation required",
)


@pytest.mark.parametrize("code", ["", " ", "a\x00b", "é" * (compute.CODE_BYTES // 2 + 1)], ids=["empty","space","nul","oversize"])
def test_invalid_code_rejected_before_loading(monkeypatch, code):
    monkeypatch.setattr(compute, "_runtime", lambda: pytest.fail("loaded runtime"))
    assert call(code).error_code == codes.EXEC_INVALID_CODE


def test_missing_or_unverified_runtime_fails_closed(monkeypatch):
    def unavailable():
        raise ValueError("private host path")
    monkeypatch.setattr(compute, "_runtime", unavailable)
    result = call("print(42)")
    assert not result.success and result.error_code == codes.EXEC_RUNTIME_ERROR
    assert "private host path" not in result.message


@runtime
def test_fresh_guest_and_reused_runtime():
    compute._runtime.cache_clear()
    assert compute._runtime.cache_info().currsize == 0
    result = call("""import hashlib, datetime, json, statistics, builtins
builtins.marker = 123
print(hashlib.md5(b'abc').hexdigest())
print(datetime.date(2024, 2, 28) + datetime.timedelta(days=1))
print(statistics.mean(json.loads('[2,3,7]')))""")
    assert result.success and result.data["stdout"].splitlines() == [
        hashlib.md5(b"abc").hexdigest(), "2024-02-29", "4"]
    assert call("print('marker' in dir(__import__('builtins')))").data["stdout"] == "False\n"
    assert compute._runtime.cache_info().misses == 1


@runtime
def test_no_host_capabilities(tmp_path, monkeypatch):
    marker = tmp_path / "private.txt"
    marker.write_text("host only")
    monkeypatch.setenv("COMPUTE_SECRET", "host only")
    result = call(f"""
import os, socket, sys
assert not os.environ and not sys.stdin.read()
assert not any(hasattr(os, n) for n in ('system', 'fork', 'execv', 'spawnv'))
lib = '/usr/local/lib/python315.zip'
with open(lib, 'rb') as f:
    assert f.read(2) == b'PK'
for action in (
    lambda: open({str(marker)!r}),
    lambda: open({str(marker)!r}, 'w'),
    lambda: open('/usr/local/lib/../python.wasm', 'rb'),
    lambda: open(lib, 'wb'),
    lambda: os.remove(lib),
    lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM),
):
    try:
        action()
    except (OSError, NotImplementedError):
        pass
    else:
        raise AssertionError('unexpected capability')
print('restricted')
""")
    assert result.success, result.data
    assert result.data["stdout"] == "restricted\n"
    assert marker.read_text() == "host only"


@runtime
def test_time_entropy_and_blocking_waits():
    code = """import time, os, random
print(time.time_ns(), time.monotonic_ns(), os.urandom(16).hex(), random.random())
try:
    time.sleep(20)
except (OSError, NotImplementedError):
    pass"""
    a, b = call(code), call(code)
    assert a.success and b.success, a.data
    assert a.data["stdout"].startswith("0 0 ")
    assert a.data["stdout"] == b.data["stdout"]


@runtime
@pytest.mark.parametrize("stream,limit", [("stdout", STDOUT_BYTES), ("stderr", STDERR_BYTES)])
def test_output_limit_interrupts_and_preserves_evidence(stream, limit):
    result = call(f"import sys; sys.{stream}.write('x' * 1000000)")
    assert not result.success and result.error_code == codes.EXEC_OUTPUT_LIMIT
    assert result.data[stream] == "x" * limit
    assert result.data[stream + "_truncated"]
    assert result.pagination is None
    assert getattr(result.integrity, stream + "_truncated")


@runtime
def test_guest_memory_and_handles():
    result = call("bytearray(80 * 1024**2)")
    assert not result.success and "MemoryError" in result.data["stderr"]
    result = call(f"files = [open('/usr/local/lib/python315.zip','rb') for _ in range({MAX_HANDLES + 1})]")
    assert not result.success and "[Errno 33]" in result.data["stderr"]


@runtime
def test_interrupt_and_recover(monkeypatch):
    compute._runtime()
    monkeypatch.setattr(compute, "SECONDS", 0.25)
    start = monotonic()
    result = call("while True: pass")
    assert result.error_code == codes.EXEC_TIMEOUT
    assert monotonic() - start < 2
    assert call("print(42)").data["stdout"] == "42\n"


@runtime
def test_concurrent_isolation(monkeypatch):
    import threading
    active = threading.Lock()
    execute = compute._execute

    def checked(*args):
        assert active.acquire(blocking=False)
        try:
            return execute(*args)
        finally:
            active.release()

    monkeypatch.setattr(compute, "_execute", checked)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(call, (f"print({i})" for i in range(4))))
    assert [item.data["stdout"] for item in results] == ["0\n", "1\n", "2\n", "3\n"]
