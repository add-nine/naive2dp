"""Experimental derivation, with no dispatch to legacy search or fallback solvers."""

import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, chdir
from dataclasses import asdict
from pathlib import Path

import process
import project
import provenance
from contract import Failure

from .emission import emit, recurrence_cpp
from .model import Domain, Stop
from .observation import Runner, recurrence
from .planner import calibrate, check_extended, holdouts, infer, verify


def require(condition, detail):
    if not condition:
        raise Stop("Unsupported", detail)


def word_layout(s):
    fields = s.fields
    words = [k for k, v in fields.items() if v["type"] == "string"]
    require(
        len(words) == 1 and len(fields) in (2, 3) and s.kind == "modular",
        "expected one modular answer on a word",
    )
    w = words[0]
    n = fields[w]["length"]
    k = next(iter(fields.keys() - {w, n}), None)

    def axis(name, lower):
        field = fields[name]
        require(
            field["type"] == "int" and field["min"] == lower and s.small_bounds(name)[0] == lower,
            "unsupported axis",
        )
        return field["max"], s.small_bounds(name)[1]

    nmax, h = axis(n, 1)
    kmax, b = axis(k, 0) if k else (0, 0)
    alphabet = fields[w].get("alphabet", "")
    require(
        alphabet.isascii() and all(33 <= ord(c) < 127 for c in alphabet), "expected a finite ASCII alphabet"
    )
    domain = Domain(alphabet, s.output["modulus"], min(12, h), min(5, b))

    def convert(point):
        word, index = point
        return {n: len(word), w: word, **({k: index} if k else {})}

    return domain, convert, w, k, nmax, kmax


def recursion_points(s, proof, seed):
    # Explicit small ranges always win. Only the internal default may be enlarged.
    n = proof.length
    lo, hi = s.small_bounds(n)
    if n not in s.oracle.get("small", {}):
        hi = min(s.fields[n]["max"], max(hi, 96))
        s.small[n] = [lo, hi]
    require(
        lo <= 16
        and n in s.lengths
        and all(
            name == n
            or (
                field.get("length") == n
                and (
                    field["type"] == "string"
                    or (field["type"] == "array" and field["element"]["type"] in {"int", "int64"})
                )
            )
            for name, field in s.fields.items()
        ),
        "expected one common length and plain sequences",
    )
    rng = random.Random(seed)

    def draw(size):
        return s.encode(s.draw(rng, 3, size=size))

    # Restrict the number of leaves in a fully branching pilot.
    ceiling = 32 if proof.calls <= 2 else max(1, int(math.log(10**7, proof.calls)))
    require(lo <= ceiling, "smallest recursion may be too expensive to calibrate")
    pilot = [
        draw(i) for i in sorted({max(lo, min(hi, i, ceiling)) for i in (4, 8, 12, 16, 20, 23, 26, 29, 32)})
    ]
    extended = [draw(i) for i in (38, 48, 64, 96) if lo <= i <= hi]

    def fresh(used):
        nonlocal rng
        rng = random.Random(seed ^ 0x317B)
        seen = set(used)
        for _ in range(800):
            x = draw(rng.randint(lo, min(hi, 16, ceiling)))
            if x not in seen:
                seen.add(x)
                yield x
                if len(seen) - len(used) >= 40:
                    return

    return pilot, extended, fresh


def derive(args, report, stack, deadline):
    s, kind, _ = project.load(args)
    raw = args.source.read_text()
    source = project.strip_header(raw)
    report["source"] = process.digest(raw)
    report["mode"] = {"observations_only": args.observations_only, "no_memo": args.no_memo}
    require(
        kind == "embedded"
        and s.function == "naive"
        and not (
            s.domain.cases
            or s.domain.constraints
            or s.conditional
            or s.shifted
            or s.exponential
            or s.vector
            or s.filtered
            or s.witness
            or s.domain.bounds.order
        ),
        "expected an embedded, independent single-case layout",
    )
    proof = None if args.observations_only else recurrence(s, source)
    report["evidence"] = "recurrence" if proof else "input-output"
    memory = args.memory << 20
    if proof:
        plan = proof.plan(s.fields[proof.length]["max"], s.input_bytes()).check(memory, 200_000_000)
        pilot, extended, fresh = recursion_points(s, proof, args.seed)
        convert = s.parse
        word = index = None
    else:
        domain, convert, word, index, nmax, kmax = word_layout(s)
        report["observed_domain"] = asdict(domain)
    memo = recurrence_cpp(proof, recursive=True) if proof and not args.no_memo else ""
    start = time.monotonic()
    runner = Runner(stack, s, source, memo, memory, deadline)
    report["prepare_seconds"] = time.monotonic() - start

    def legal(point):
        if not proof and not domain.legal(point):
            return False
        obj = convert(point)
        return s.within_small(obj) and s.domain.legal(obj)

    ledger, alt = runner.bind(legal, convert)

    def save():
        report["observations"] = [dict(input=x, **asdict(m)) for x, m in ledger.events]
        report["cache_hits"] = ledger.cache_hits
        report["rejections"] = ledger.rejections

    stack.callback(save)
    if proof:
        model = proof
        report["memo_enabled"] = calibrate(ledger, proof, alt, pilot, extended)
        points = fresh(ledger.train)
        method = "再帰の引数を状態とし、必要な子から順に値を保存する"
        report["assumptions"] = ["closed pure recurrence", "well-defined C++ arithmetic on all valid inputs"]
    else:
        model = infer(domain, ledger, args.seed, extrapolate=kmax > domain.width)
        plan = model.plan(nmax, kmax).check(memory, 200_000_000)
        points = holdouts(domain, ledger.train, args.seed, 40)
        method = "接尾辞ごとの応答を状態にして文字ごとに更新する"
        if index:
            method += "。添字の変化はシフトの和で表す"
        report["assumptions"] = [
            "linear closure extends beyond queried words",
            "unobserved initial coefficients vanish",
        ]
    report.update(plan=asdict(plan), model=asdict(model))
    ledger.check()
    header = ("" if proof else "#include <atcoder/modint>\n") + s.header()

    code = (
        header
        + emit(model, word, index)
        + """
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    auto x = read_input();
    print_answer(evaluate(x));
}
"""
    )
    cpp = provenance.annotate(process.formatted(code), raw, method, None, embedded=True, function="naive")
    binary = process.build(cpp, "submission")

    def run(point):
        return runner.submission(binary, convert(point))

    report["diagnostics"] = check_extended(ledger, run)
    report["checked"] = verify(ledger, points, run)
    ledger.check()
    return cpp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["derive"])
    parser.add_argument("--source", type=Path, default=Path("problem.cpp"))
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--budget", type=float, default=60, help="seconds")
    parser.add_argument("--memory", type=int, default=512, help="MiB per child")
    parser.add_argument("--observations-only", action="store_true")
    parser.add_argument("--no-memo", action="store_true", help="disable faster oracle probes")
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.schema = args.spec = None
    if args.source in (Path("solver.cpp").resolve(), Path("lab.json").resolve()):
        parser.error("input would be overwritten")
    if not math.isfinite(args.budget) or args.budget <= 0 or args.memory <= 0:
        parser.error("expected positive budgets")
    start = time.monotonic()
    report = {"seed": args.seed, "budget": args.budget, "memory_mib": args.memory, "status": "Incomplete"}
    try:
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), ExitStack() as stack:
            cpp = derive(args, report, stack, start + args.budget)
        process.atomic("solver.cpp", cpp)
        report.update(status="Validated", solver=process.digest(cpp))
    except (Stop, Failure, OSError, subprocess.TimeoutExpired) as e:
        status = e.reason if isinstance(e, Stop) else e.kind if isinstance(e, Failure) else type(e).__name__
        report.update(status=status, detail=str(e))
        print(f"{status}: {e}", file=sys.stderr)
    finally:
        report["seconds"] = time.monotonic() - start
        process.atomic("lab.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return int(report["status"] != "Validated")
