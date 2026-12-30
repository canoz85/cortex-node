"""Restricted WASI preview 1 imports for the pinned CPython guest.

Only argument/environment marshalling and exit use Wasmtime defaults. The
read-only /usr/local/lib mount contains one in-memory Python zip. Guest
descriptor numbers never designate host descriptors.
"""
import random
import struct

MOUNT = b"/usr/local/lib"
LIBRARY = b"python315.zip"
# wasi_snapshot_preview1 errno and filetype values
BADF, INVAL, MFILE, NOENT, NOTSUP, ROFS = 8, 28, 33, 44, 58, 69
DIRECTORY, REGULAR = 3, 4
MAX_HANDLES = 32
STDOUT_BYTES, STDERR_BYTES = 16384, 4096
STDIN_BYTES = 1 << 20


class OutputLimit(Exception):
    pass


def _put(caller, address, data):
    caller["memory"].write(caller, data, address)
    return 0


def _vectors(caller, address, count):
    if not 0 <= count <= 1024:
        raise ValueError("invalid iovec count")
    table = caller["memory"].read(caller, address, address + count * 8)
    return struct.iter_unpack("<II", table)


class GuestIO:
    def __init__(self, library, stdin=b""):
        if len(stdin) > STDIN_BYTES:
            raise ValueError("compute_python input exceeds 1 MiB")
        self.stdin = stdin
        self.stdin_offset = 0
        self.library = library
        self.offsets = {}
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.truncated = None
        self.random = random.Random(0)

    def bind(self, linker, module):
        linker.define_wasi()
        linker.allow_shadowing = True
        for item in module.imports:
            if item.module != "wasi_snapshot_preview1":
                raise ValueError("unexpected import namespace")
            if item.name in {"args_get", "args_sizes_get", "environ_get", "environ_sizes_get", "proc_exit"}:
                continue
            # Deny everything else, including sockets, polling and filesystem mutations.
            func = getattr(self, item.name, _unsupported)
            linker.define_func(item.module, item.name, item.type, func, access_caller=True)

    def clock_time_get(self, caller, clock, precision, result):
        return _put(caller, result, bytes(8))  # Unix epoch, including monotonic clocks

    def clock_res_get(self, caller, clock, result):
        return _put(caller, result, struct.pack("<Q", 1))

    def random_get(self, caller, address, size):
        # Repeatable bytes for CPython startup and random. Never host entropy.
        if not 0 <= size <= 65536:
            return INVAL
        return _put(caller, address, self.random.randbytes(size))

    def fd_prestat_get(self, caller, fd, result):
        if fd != 3:
            return BADF
        return _put(caller, result, struct.pack("<II", 0, len(MOUNT)))

    def fd_prestat_dir_name(self, caller, fd, result, size):
        if fd != 3 or size < len(MOUNT):
            return BADF
        return _put(caller, result, MOUNT)

    def _type(self, fd):
        if fd in self.offsets:
            return REGULAR
        if fd == 3:
            return DIRECTORY
        if fd in (0, 1, 2):
            return 2  # character device
        return 0

    def fd_fdstat_get(self, caller, fd, result):
        kind = self._type(fd)
        if not kind:
            return BADF
        return _put(caller, result, struct.pack("<B7xQQ", kind, 0xffffffff, 0xffffffff))

    def _stat(self, caller, kind, result):
        if not kind:
            return NOENT
        size = len(self.library) if kind == REGULAR else 0
        return _put(caller, result, struct.pack("<QQB7xQQQQQ", 1, kind, kind, 1, size, 0, 0, 0))

    def fd_filestat_get(self, caller, fd, result):
        return self._stat(caller, self._type(fd), result)

    def _path(self, caller, fd, address, size):
        if fd != 3 or not 0 <= size <= 64:
            return 0
        path = bytes(caller["memory"].read(caller, address, address + size))
        if path == LIBRARY:
            return REGULAR
        # CPython probes for these directories during prefix discovery.
        return DIRECTORY if path in (b".", b"python3.15", b"python3.15/lib-dynload") else 0

    def path_filestat_get(self, caller, fd, flags, path, size, result):
        # CPython locates its prefix by stat-ing os.py, served by zipimport.
        if fd == 3 and size == len(b"python3.15/os.py") and caller["memory"].read(caller, path, path + size) == b"python3.15/os.py":
            return self._stat(caller, REGULAR, result)
        return self._stat(caller, self._path(caller, fd, path, size), result)

    def path_open(self, caller, fd, flags, path, size, oflags, rights, inherit, fdflags, result):
        if oflags & 13 or rights & (1 << 6):  # create, exclusive, truncate or FD_WRITE
            return ROFS
        if self._path(caller, fd, path, size) != REGULAR:
            return NOENT
        for handle in range(4, 4 + MAX_HANDLES):
            if handle not in self.offsets:
                self.offsets[handle] = 0
                return _put(caller, result, struct.pack("<I", handle))
        return MFILE

    def fd_close(self, caller, fd):
        return 0 if self.offsets.pop(fd, None) is not None else BADF

    def fd_seek(self, caller, fd, offset, whence, result):
        if fd not in self.offsets or whence not in (0, 1, 2):
            return BADF
        pos = (0, self.offsets[fd], len(self.library))[whence] + offset
        if not 0 <= pos < 2**63:
            return INVAL
        self.offsets[fd] = pos
        return _put(caller, result, struct.pack("<Q", pos))

    def fd_tell(self, caller, fd, result):
        return self.fd_seek(caller, fd, 0, 1, result)

    def fd_read(self, caller, fd, vectors, count, result):
        if fd != 0 and fd not in self.offsets:
            return BADF
        data, pos = (self.stdin, self.stdin_offset) if fd == 0 else (self.library, self.offsets[fd])
        size = 0
        for address, length in _vectors(caller, vectors, count):
            if length:
                chunk = data[pos:pos + min(length, 65536)]
                size = len(chunk)
                if size:
                    _put(caller, address, chunk)
                break
        if fd == 0:
            self.stdin_offset += size
        else:
            self.offsets[fd] += size
        return _put(caller, result, struct.pack("<I", size))

    def fd_write(self, caller, fd, vectors, count, result):
        if fd not in (1, 2):
            return BADF
        output, limit = (self.stdout, STDOUT_BYTES) if fd == 1 else (self.stderr, STDERR_BYTES)
        start = len(output)
        for address, length in _vectors(caller, vectors, count):
            available = limit - len(output)
            output.extend(caller["memory"].read(caller, address, address + min(length, available)))
            if length > available:
                self.truncated = fd
                raise OutputLimit
        return _put(caller, result, struct.pack("<I", len(output) - start))


def _unsupported(caller, *args):
    return NOTSUP
