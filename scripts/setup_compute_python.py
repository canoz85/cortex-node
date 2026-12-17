"""Install the pinned prebuilt CPython WASI guest into the active virtualenv."""
import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, ZipInfo

URL = "https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.2/python-3.15.2-wasi_sdk-33.zip"
SHA256 = "b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888"


def install():
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Activate a virtual environment first.")
    target = Path(sys.prefix) / "share" / "cpython-wasi-3.15.2"
    if target.exists():
        raise SystemExit(f"Already installed at {target}")
    if len(sys.argv) > 1:
        data = Path(sys.argv[1]).read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read(16_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Unexpected CPython WASI archive digest")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp, ZipFile(io.BytesIO(data)) as archive:
        root = Path(tmp) / target.name
        (root / "lib").mkdir(parents=True)
        for name in ("python.wasm", "LICENSE"):
            (root / name).write_bytes(archive.read(name))
        # Freeze the approved library into the only file visible to the guest.
        prefix = "lib/python3.15/"
        with ZipFile(root / "lib/python315.zip", "w") as library:
            for name in sorted(archive.namelist()):
                if name.startswith(prefix) and not name.endswith("/"):
                    info = ZipInfo(name.removeprefix(prefix))
                    info.create_system = 0
                    library.writestr(info, archive.read(name))
        root.rename(target)
    print(target)


if __name__ == "__main__":
    install()
