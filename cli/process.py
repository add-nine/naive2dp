"""Local build and isolated execution. No user code in the CLI process."""

import ctypes
import hashlib
import json
import math
import os
import platform
import resource
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from checker import check_bellman
from contract import Failure

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(".n2dp")


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write(data if isinstance(data, bytes) else data.encode())
            file.flush()
            os.fsync(file.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def cache_settings():
    override = os.environ.get("N2DP_TOOLCHAIN")
    if override:
        cache = Path(override)
    else:
        paths = ("toolchain.txt", "build/toolchain.txt", "build/CMakeCache.txt")
        cache = next((ROOT / path for path in paths if (ROOT / path).is_file()), None)
        if cache is None:
            return {}
    return {
        line.partition("=")[0].partition(":")[0]: line.partition("=")[2]
        for line in cache.read_text().splitlines()
        if "=" in line and not line.startswith(("#", "//"))
    }


def toolchain():
    cache = cache_settings()
    compiler = os.environ.get("CXX") or cache.get("CMAKE_CXX_COMPILER") or shutil.which("g++")
    formatter = (
        os.environ.get("CLANG_FORMAT")
        or cache.get("NAIVE2DP_CLANG_FORMAT")
        or shutil.which("clang-format")
        or shutil.which("clang-format-23")
    )
    if not compiler or not shutil.which(compiler):
        raise Failure("MissingDependency", "set CXX to a C++23 compiler")
    if not formatter or not shutil.which(formatter):
        raise Failure("MissingDependency", "set CLANG_FORMAT to clang-format")
    return compiler, formatter


def compile_flags(compiler):
    flags = [
        compiler,
        "-std=c++23",
        "-O2",
        "-I.",
        "-I" + str(ROOT / "include"),
        "-I" + str(ROOT / "third_party/ac-library"),
    ]
    cache = cache_settings()
    if includes := cache.get("NAIVE2DP_BOOST_INCLUDE_DIRS"):
        flags.extend("-I" + path for path in includes.split(";") if path)
    elif boost := cache.get("Boost_DIR"):
        # Existing builds may only have CMakeCache.txt.
        flags.append("-I" + str(Path(boost).parents[2] / "include"))
    return flags


def check_tools():
    compiler, _ = toolchain()
    if not (ROOT / "third_party/ac-library/atcoder/modint").is_file():
        raise Failure("MissingDependency", "git submodule update --init third_party/ac-library")
    formatted("int main() {}")
    probe = """#include <bits/stdc++.h>
#include <print>
#include <atcoder/modint>
#include <boost/multiprecision/cpp_int.hpp>
int main() { std::println("{}", atcoder::modint998244353(1).val()); }
"""
    result = subprocess.run(
        [*compile_flags(compiler), "-fsyntax-only", "-x", "c++", "-"],
        input=probe,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if result.returncode:
        raise Failure("MissingDependency", "CXX / Boost / C++23 を確認してください。\n" + result.stderr[:600])


def build(source, name, analyze=False):
    compiler, _ = toolchain()
    path = STATE / (name + ".cpp")
    binary = STATE / name
    atomic(path, source)
    flags = compile_flags(compiler)
    if analyze:
        dump = STATE / "original.tree"
        dump.unlink(missing_ok=True)
        gimple = STATE / "flow.tree"
        gimple.unlink(missing_ok=True)
        result = subprocess.run(
            [
                *flags,
                "-fdump-tree-original=" + str(dump),
                "-fdump-tree-gimple=" + str(gimple),
                str(path),
                "-o",
                str(binary),
            ],
            check=False,
            capture_output=True,
            timeout=180,
        )
        if not result.returncode:
            return binary
        dump.unlink(missing_ok=True)
        gimple.unlink(missing_ok=True)
    result = subprocess.run(
        [*flags, str(path), "-o", str(binary)], check=False, capture_output=True, timeout=180
    )
    if result.returncode:
        raise Failure("CompileError", result.stderr.decode(errors="replace")[-3000:])
    return binary


def formatted(source):
    _, formatter = toolchain()
    result = subprocess.run(
        [formatter, "-style=file:" + str(ROOT / ".clang-format")],
        check=False,
        input=source,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if result.returncode:
        raise Failure("FormatError", result.stderr)
    return result.stdout


def linux_offline():
    # Deny socket creation and connect in the worker and its descendants.
    # The worker inherits files and local pipes only.
    libc = ctypes.CDLL(None, use_errno=True)
    calls = {"x86_64": (41, 42, 53), "aarch64": (198, 203, 199)}
    numbers = calls.get(platform.machine())
    if not numbers:
        raise RuntimeError("no network filter for this architecture")

    class Instruction(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint),
        ]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Instruction))]

    rules = [Instruction(0x20, 0, 0, 0)]
    for call in numbers:
        rules.extend([Instruction(0x15, 0, 1, call), Instruction(0x06, 0, 0, 0x50001)])
    rules.append(Instruction(0x06, 0, 0, 0x7FFF0000))
    prog = Program(len(rules), (Instruction * len(rules))(*rules))
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(prog), 0, 0):
        raise RuntimeError("could not install network filter")


@contextmanager
def isolated(command, inp, out, err, timeout, memory, output_limit, *, env=None, pass_fds=()):
    if sys.platform == "darwin":
        command = ["sandbox-exec", "-p", "(version 1) (allow default) (deny network*)", *command]
    elif sys.platform != "linux":
        raise Failure("UnsupportedPlatform", "isolated execution requires macOS or Linux")

    def limits():
        for key, limit in [
            (resource.RLIMIT_CPU, max(1, math.ceil(timeout))),
            (resource.RLIMIT_FSIZE, output_limit),
            (resource.RLIMIT_CORE, 0),
            (resource.RLIMIT_AS, memory),
        ]:
            # Darwin has no working address-space limit. Monitor resident bytes instead.
            if sys.platform == "darwin" and key == resource.RLIMIT_AS:
                continue
            _, hard = resource.getrlimit(key)
            value = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
            resource.setrlimit(key, (value, value))
        if sys.platform == "linux":
            linux_offline()

    # The driver is single-threaded. Apply rlimits before any user code executes.
    p = subprocess.Popen(
        command,
        stdin=inp,
        stdout=out,
        stderr=err,
        start_new_session=True,
        env=env,
        pass_fds=pass_fds,
        preexec_fn=limits,  # noqa: PLW1509
    )
    try:
        yield p
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()


class Watch:
    def __init__(self, memory, role):
        self.memory = memory
        self.role = role
        if sys.platform == "darwin":
            self.proc = ctypes.CDLL("/usr/lib/libproc.dylib")
            self.info = ctypes.create_string_buffer(256)

    def check(self, pid, deadline, timeout):
        if sys.platform == "darwin" and self.proc.proc_pidinfo(pid, 4, 0, self.info, len(self.info)) >= 16:
            if int.from_bytes(self.info[8:16], "little") > self.memory:
                raise Failure(self.role + "MemoryLimit", f"resident size exceeded {self.memory} bytes")
        left = deadline - time.monotonic()
        if left <= 0:
            raise Failure(self.role + "Timeout", f"{self.role} exceeded {timeout:.3g}s")
        return min(left, 0.005)


def read_result(out, err, code, output_limit, role):
    if out.tell() >= output_limit or err.tell() >= output_limit:
        raise Failure(role + "OutputLimit", f"output reached {output_limit} bytes")
    err.seek(0)
    message = err.read().decode(errors="replace")
    if code:
        for kind in (
            "UnsupportedCycle",
            "NonTerminating",
            "NegativeCost",
            "NegativeWeight",
            "EmptyDistribution",
            "OracleTimeout",
        ):
            if kind in message:
                raise Failure(kind, f"{role} reported {kind}")
        if role == "Derivation" and code == 1 and message.startswith("NotFound "):
            raise Failure("GrammarExhausted", message[-1000:])
        raise Failure(role + "Error", f"exit {code} {message[-1000:]}")
    out.seek(0)
    return out.read().decode(), message


def execute(command, data, timeout, memory, role, output_limit=1 << 20, env=None):
    if timeout <= 0:
        raise Failure("BudgetExceeded", "time budget exhausted")
    watch = Watch(memory, role)
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        inp.write(data.encode())
        inp.seek(0)
        deadline = time.monotonic() + timeout
        with isolated(command, inp, out, err, timeout, memory, output_limit, env=env) as p:
            while p.poll() is None:
                try:
                    p.wait(timeout=watch.check(p.pid, deadline, timeout))
                except subprocess.TimeoutExpired:
                    pass
        return read_result(out, err, p.returncode, output_limit, role)


class OracleWorker:
    """Fork a fresh child per query without reloading the sandbox and executable."""

    def __init__(self, stack, binary, memory, seconds, output_limit):
        self.limit = output_limit
        self.watch = Watch(memory, "Oracle")
        self.inp, self.out, self.err = [
            stack.enter_context(tempfile.TemporaryFile(buffering=0))  # noqa: SIM115
            for _ in range(3)
        ]
        # Control messages are a single byte and two fixed-width integers.
        # Bulk I/O uses regular files, so a large query cannot block on a pipe.
        with ExitStack() as child:
            request, self.send = os.pipe()
            child.callback(os.close, request)
            stack.callback(os.close, self.send)
            self.reply, response = os.pipe()
            stack.callback(os.close, self.reply)
            child.callback(os.close, response)
            self.server = stack.enter_context(
                isolated(
                    [binary, str(request), str(response)],
                    self.inp,
                    self.out,
                    self.err,
                    seconds,
                    memory,
                    output_limit,
                    pass_fds=(request, response),
                )
            )

    def run(self, data, timeout):
        deadline = time.monotonic() + timeout
        for file in self.inp, self.out, self.err:
            file.seek(0)
            file.truncate()
        self.inp.write(data.encode())
        self.inp.seek(0)

        def receive(pid):
            while True:
                interval = self.watch.check(pid, deadline, timeout)
                if select.select([self.reply], [], [], interval)[0]:
                    buf = os.read(self.reply, 4)
                    if len(buf) != 4:
                        raise Failure("OracleError", "oracle worker stopped")
                    return struct.unpack("=i", buf)[0]

        try:
            os.write(self.send, b"x")
        except BrokenPipeError as e:
            raise Failure("OracleError", "oracle worker stopped") from e
        pid = receive(self.server.pid)
        status = receive(pid)
        return read_result(self.out, self.err, status, self.limit, "Oracle")


class Budget:
    def __init__(self, seconds):
        self.seconds = seconds
        self.spent = 0.0
        self.start = None

    def resume(self):
        self.start = time.monotonic()

    def pause(self):
        if self.start is not None:
            self.spent += time.monotonic() - self.start
            self.start = None

    def remaining(self):
        elapsed = 0 if self.start is None else time.monotonic() - self.start
        remaining = self.seconds - self.spent - elapsed
        if remaining <= 0:
            raise Failure("BudgetExceeded", "synthesis and verification timed out")
        return remaining

    def execute(self, command, data, limit, memory, role, output_limit=1 << 20, *, worker=None):
        remaining = self.remaining()
        try:
            timeout = min(limit, remaining)
            result = (
                worker.run(data, timeout)
                if worker
                else execute(command, data, timeout, memory, role, output_limit)
            )
        except Failure as error:
            if error.kind == role + "Timeout" and remaining <= limit:
                raise Failure("BudgetExceeded", "synthesis and verification timed out") from error
            raise
        self.remaining()
        return result


class Oracle:
    def __init__(self, schema, binary, identity, budget, timeout, memory, *, worker=False):
        self.schema = schema
        self.binary = binary
        self.budget = budget
        self.timeout = timeout
        self.memory = memory
        self.path = STATE / "cache" / (identity + ".jsonl")
        self.path.parent.mkdir(exist_ok=True)
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    key, value = json.loads(line)
                    self.cache[key] = value
                except json.JSONDecodeError:
                    continue
        self.calls = self.hits = 0
        self.observed = set()
        self.certificates = {}
        self.last = None
        self._enabled = worker
        self._stack = self._worker = None
        self.forks = 0

    @contextmanager
    def batch(self):
        if not self._enabled:
            yield
            return
        with ExitStack() as stack:
            self._stack = stack
            try:
                yield
            finally:
                self._stack = self._worker = None

    def _runner(self, output_limit):
        if self._stack is None:
            return None
        if not self._worker:
            self._worker = OracleWorker(
                self._stack, self.binary, self.memory, self.budget.remaining(), output_limit
            )
        if output_limit != self._worker.limit:
            return None
        self.forks += 1
        return self._worker

    @contextmanager
    def window(self, schema):
        """Keep the shared budget and cache, but bound probes and interpreter inputs."""
        outer = self.schema
        if schema is outer:
            yield
            return
        previous = self.observed
        self.observed = {text for text in previous if schema.within_small(schema.parse(text))}
        self.schema = schema
        try:
            yield
        finally:
            self.schema = outer
            self.observed.update(previous)

    def ask(self, obj, fresh=False):
        self.budget.remaining()
        if not self.schema.within_small(obj) or not self.schema.domain.legal(obj):
            raise Failure("OracleRangeInsufficient", "required query outside the allowed oracle domain")
        text = self.schema.encode(obj)
        self.observed.add(text)
        self.last = text
        if not fresh and text in self.cache:
            self.hits += 1
            return self.cache[text]
        self.calls += 1
        output_limit = self.schema.output_limit(obj, self.memory)
        result, diagnostic = self.budget.execute(
            [self.binary],
            text,
            self.timeout,
            self.memory,
            "Oracle",
            output_limit,
            worker=self._runner(output_limit),
        )
        answer = self.schema.answer(result, obj)
        if self.schema.function == "step":
            try:
                checked = check_bellman(diagnostic)
            except (ValueError, KeyError, ZeroDivisionError) as e:
                raise Failure("CertificateRejected", str(e)) from e
            if not self.schema.same(float(checked), answer):
                raise Failure("CertificateRejected", "initial value mismatch")
            self.certificates[text] = diagnostic
        self.record(obj, answer)
        return answer

    def record(self, obj, answer):
        text = self.schema.encode(obj)
        self.observed.add(text)
        if text in self.cache and not self.schema.same(self.cache[text], answer):
            raise Failure("OracleInconsistent", "same input produced different answers")
        if text not in self.cache:
            with self.path.open("a") as f:
                print(json.dumps([text, answer]), file=f)
            self.cache[text] = answer
