"""Offline contest runner."""

import argparse
import fcntl
import json
import math
import random
import re
import subprocess
import sys
import time
from itertools import chain
from pathlib import Path

import console
from backend import oracle_source, synthesize
from challenges import boundaries, interval_sums, literals
from contract import Failure, Schema, load_yaml, require
from frontend import source_hints
from process import (
    ROOT,
    STATE,
    Budget,
    Oracle,
    atomic,
    build,
    digest,
    execute,
    formatted,
    save,
    toolchain,
)
from profiling import profile
from project import (
    EXAMPLE,
    editor_header,
    load,
    oracle_call,
    project_hash,
    strip_header,
    synchronize,
)
from provenance import REPOSITORY, annotate, generator_revision, version_comment
from templates import template


def quantity(text, units):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([A-Za-z]*)", text)
    if match and match[2] in units:
        value = float(match[1]) * units[match[2]]
        if 0 < value < math.inf:
            return value
    raise argparse.ArgumentTypeError("expected a positive quantity")


def duration(text):
    return quantity(text, {"": 1, "s": 1, "ms": 0.001, "m": 60})


def command_name(name):
    # Accept older scripts, and record a single canonical name in reports.
    return {"learn": "derive", "contest-audit": "check-source"}.get(name, name)


def arguments():
    p = argparse.ArgumentParser(
        prog="n2dp",
        description="入力宣言と愚直解から、ルールベースのアルゴリズムで DP を導出します。",
        epilog="\n".join(f"  {cmd:14} {text}" for cmd, text in console.COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("command", type=command_name, choices=console.COMMANDS, metavar="COMMAND")
    p.add_argument("path", nargs="?")
    p.add_argument(
        "--template",
        choices=[
            "records",
            "word",
            "array",
            "indexed",
            "runs",
            "coins",
            "expectation",
            "pairs",
            "tree",
            "dag",
            "grid",
        ],
    )
    input_group = p.add_mutually_exclusive_group()
    input_group.add_argument("--schema", type=Path, help="YAML または JSON で書いた入力仕様")
    input_group.add_argument("--spec", type=Path, help="外部ファイルに書いた入力宣言")
    p.add_argument("--no-progress", action="store_true", help="進捗を非表示にする")
    p.add_argument("--no-profile", action="store_true", help="愚直解の範囲を自動調整しない")
    p.add_argument("--format", choices=["json", "yaml"], default="json")
    p.add_argument(
        "--source",
        type=Path,
        default=Path("problem.cpp"),
        help="愚直解のソース（既定は problem.cpp）",
    )
    p.add_argument("--samples", type=Path)
    p.add_argument("--budget", type=duration, default=60.0)
    p.add_argument(
        "--memory",
        type=lambda s: int(quantity(s, {"": 1, "KiB": 1024, "MiB": 2**20, "GiB": 2**30})),
        default=512 << 20,
    )
    p.add_argument("--oracle-limit", type=duration)
    p.add_argument(
        "--fresh-oracle",
        action="store_true",
        help="問い合わせごとに愚直解の実行ファイルを起動する",
    )
    p.add_argument("--solver-limit", type=duration, default=3.0)
    p.add_argument("--max-operations", type=int, default=500_000_000)
    p.add_argument("--seed", type=int, help="乱数の seed（derive は 12345、stress は 76543）")
    p.add_argument("--cases", type=int, default=40)
    p.add_argument(
        "--release",
        metavar="SHA",
        help="check-source で照合する Git コミットの 40 桁の ID",
    )
    p.add_argument("--allow-validated", action="store_true")
    p.add_argument("--analyze", action="store_true", help="GCC によるソース解析も使う")
    p.add_argument("--json", action="store_true", help="機械処理用の JSON で出力する")
    args = p.parse_args()
    if args.seed is None:
        args.seed = 76543 if args.command == "stress" else 12345
    return args


def read_json(path):
    return json.loads(Path(path).read_text())


def compiler_version():
    compiler, _ = toolchain()
    return subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]


def check_current(args, manifest):
    require(
        manifest["input_sha256"] == project_hash(args),
        "stale solver: source or schema changed",
    )
    require(
        not manifest.get("refuted_by"),
        "stress で反例が見つかりました。n2dp derive を再実行してください。",
    )


def init(args):
    if (
        not args.schema
        and not args.spec
        and not args.template
        and not args.path
        and not Path("schema.yaml").exists()
    ):
        require(
            not args.source.exists() and not args.source.with_name("input.hpp").exists(),
            "refusing to overwrite project files",
        )
        if not Path("input.n2dp").exists():
            atomic(args.source, EXAMPLE)
            return {"created": [str(args.source)]}
    if args.spec or not args.schema and Path("input.n2dp").is_file():
        require(
            not args.source.exists() and not args.source.with_name("input.hpp").exists(),
            "refusing to overwrite project files",
        )
        contract, _, _ = load(args)
        source = (
            template("expectation")[1]
            if contract.function == "step"
            else "Answer naive(const Input& x) { return {}; }"
        )
        atomic(args.source, '#include "input.hpp"\n' + source)
        return {"created": [str(args.source)]}
    args.schema = args.schema or Path("schema.yaml")
    name = args.template or args.path or "records"
    data, source = template(name)
    if args.schema.is_file():
        require(not args.template and not args.path, "schema already exists")
        schema = Schema(load_yaml(args.schema))
        source = (
            template("expectation")[1]
            if schema.function == "step"
            else "Answer " + schema.function + "(const Input& x) {\n    return {};\n}\n"
        )
    else:
        schema = Schema(data)
    header_path = args.source.with_name("input.hpp")
    paths = {p.resolve() for p in (args.schema, args.source, header_path)}
    require(len(paths) == 3, "source, schema and input.hpp must be separate files")
    require(
        not args.source.exists() and not header_path.exists(),
        "refusing to overwrite project files",
    )
    header = editor_header(schema)
    source = formatted('#include "input.hpp"\n\n' + source)
    if not args.schema.exists():
        save(args.schema, data)
    atomic(args.source, source)
    atomic(header_path, header)
    return {"created": [str(args.source), str(header_path)], "schema": str(args.schema)}


def read_source(args, schema, meta):
    source = strip_header(args.source.read_text())
    if meta["kind"] != "yaml" and schema.function != "step":
        call = oracle_call(schema, "std::declval<const Input&>()")
        source += f'\nstatic_assert(std::is_same_v<decltype({call}), Answer>, "check @output against naive return type");\n'
    return source


def samples(schema, directory):
    if directory is None:
        return []
    files = sorted(directory.glob("*.in"))
    require(files, "no .in files in sample directory")
    tests = []
    for path in files:
        if schema.domain.cases:
            objects = schema.domain.split(path.read_text())
            text = path.with_suffix(".out").read_text()
            if schema.witness:
                answers = text.splitlines()
            elif schema.kind == "rows" and "height" in schema.output:
                lines = text.splitlines()
                answers = []
                offset = 0
                for obj in objects:
                    end = offset + obj[schema.output["height"]]
                    answers.append("\n".join(lines[offset:end]))
                    offset = end
                require(offset == len(lines), "wrong total number of rows")
            else:
                tokens = iter(text.split())
                answers = []
                for obj in objects:
                    k = schema.answer_size(obj)
                    if schema.target:
                        label = next(tokens, "")
                        if label == schema.output["failure"]:
                            answers.append(label)
                        else:
                            count = k if schema.output["success"] else k - 1
                            answers.append(" ".join([label] + [next(tokens, "") for _ in range(count)]))
                    elif schema.kind == "string" and schema.labels:
                        label = next(tokens, "")
                        answers.append(label if label == schema.labels[0] else label + " " + next(tokens, ""))
                    elif schema.kind == "rows":
                        first = next(tokens, "")
                        w = schema.output["width"]
                        width = w if type(w) is int else obj[w]
                        require(
                            first.isascii()
                            and first.isdecimal()
                            and len(first) <= 19
                            and int(first) * width <= len(text),
                            "invalid row count",
                        )
                        answers.append(
                            "\n".join(
                                [
                                    first,
                                    *(
                                        " ".join(next(tokens, "") for _ in range(width))
                                        for _ in range(int(first))
                                    ),
                                ]
                            )
                        )
                    elif schema.kind == "indices":
                        first = next(tokens, "")
                        require(
                            first.isascii() and first.isdecimal() and len(first) <= 19 and int(first) < k,
                            "invalid index count",
                        )
                        answers.append(" ".join([first, *(next(tokens, "") for _ in range(int(first)))]))
                    else:
                        answers.append(" ".join(next(tokens, "") for _ in range(k)))
                require(next(tokens, None) is None, "extra output tokens")
            require(len(objects) == len(answers), "wrong output case count")
            tests.extend((obj, schema.answer(y, obj)) for obj, y in zip(objects, answers, strict=True))
            continue
        obj = schema.parse(path.read_text())
        answer = schema.answer(path.with_suffix(".out").read_text(), obj)
        tests.append((obj, answer))
    return tests


def submit_candidate(args):
    manifest = read_json("manifest.json")
    check_current(args, manifest)
    candidate = Path("candidate.cpp").read_bytes()
    report = read_json("report.json")
    require(
        report["status"] == "OK" and report.get("solver_sha256") == digest(candidate),
        "直近の導出に失敗したか、候補の内容が変わっています。",
    )
    require(
        manifest.get("validated_sha256") == digest(candidate),
        "no verified candidate for this input",
    )
    require(
        args.allow_validated,
        "use --allow-validated to emit a sample-validated candidate",
    )
    atomic("solver.cpp", candidate)
    return {"emitted": "solver.cpp", "semantic": "VALIDATED"}


def audit(args):
    manifest = read_json("manifest.json")
    check_current(args, manifest)
    require(
        args.release and re.fullmatch(r"[a-f0-9]{40}", args.release),
        "--release に Git コミットの 40 桁の ID を指定してください。",
    )
    require(
        manifest["commit"] == args.release,
        "生成に使ったコミットを確認できないか、指定された版と一致しません。",
    )
    require(manifest["clean_release"], "生成時のツールにコミットとの差分がありました。")
    require(
        generator_revision() == (args.release, True),
        "現在のツールと指定されたコミットが一致しません。",
    )
    code = Path("solver.cpp").read_bytes()
    require(
        manifest.get("validated_sha256") == digest(code),
        "solver.cpp が検証時のファイルと一致しません。",
    )
    require(
        version_comment(args.release).encode() in code.splitlines(),
        "提出コードに指定したコミットへのリンクがありません。",
    )
    require(
        f"// 生成元 {REPOSITORY}".encode() in code.splitlines(),
        "提出コードに生成元の URL がありません。",
    )
    return {
        "release": args.release,
        "artifact_hashes": "match",
        "scope": "local provenance only",
        "repository": REPOSITORY,
    }


class Session:
    def __init__(self, args):
        self.args = args
        self.start = time.monotonic()
        self.budget = Budget(args.budget)
        self.report = {
            "status": "Running",
            "seed": args.seed,
            "assistance_level": "O0",
            "tests": {},
            "build_seconds": 0,
            "command": args.command,
            "evidence": {
                "semantic": "UNKNOWN",
                "proof_scope": [],
                "numeric": "UNKNOWN",
                "resource": "UNKNOWN",
                "assumptions": ["deterministic oracle", "valid inputs"],
            },
        }
        self.oracle = None
        self.current = None
        self.profiled = set()
        self.events = Path("events.jsonl")
        self.events.touch()

    def log(self, stage, **data):
        event = {
            "stage": stage,
            "elapsed": round(time.monotonic() - self.start, 4),
            **data,
        }
        with self.events.open("a") as file:
            print(json.dumps(event, ensure_ascii=False), file=file)
        if not self.args.json and not self.args.no_progress:
            console.progress(stage, data)

    def compile(self, source, name):
        self.budget.pause()
        start = time.monotonic()
        self.log("build", target=name)
        try:
            binary = build(source, name, self.args.analyze and name == "oracle")
            if sys.platform == "darwin" and name in ("oracle", "continuation", "image", "calls"):
                # First launch may include macOS binary assessment. No query is made.
                execute([binary], "", 3.0, self.args.memory, "Oracle")
            return binary
        finally:
            self.report["build_seconds"] += time.monotonic() - start
            self.budget.resume()

    def counterexample(self, obj, expected, actual, reason, original=None):
        case = {
            "input": self.schema.encode(obj),
            "expected": expected,
            "actual": actual,
            "seed": self.args.seed,
            "source_hash": self.identity,
            "reason": reason,
            "command": self.args.command,
        }
        if reason == "SolverMismatch" or reason.startswith("Solver"):
            case["artifact"] = self.artifact
            case["artifact_sha256"] = digest(Path(self.artifact).read_bytes())
        if original is not None:
            case["original_input"] = self.schema.encode(original)
        path = Path("counterexamples") / ("case-" + digest(json.dumps(case))[:16] + ".json")
        save(path, case)
        self.report["counterexample"] = str(path)
        self.report.setdefault("counterexamples", []).append(str(path))
        self.log("counterexample", path=str(path))

    def run_solver(self, obj):
        self.current = obj
        result, _ = self.budget.execute(
            [self.binary],
            ("1\n" if self.schema.domain.cases else "") + self.schema.encode(obj),
            self.args.solver_limit,
            self.args.memory,
            "Solver",
            self.schema.output_limit(obj, self.args.memory),
        )
        try:
            return self.schema.answer(result, obj)
        except Failure as error:
            if error.kind == "InvalidOutput":
                raise Failure("SolverInvalidOutput", str(error)) from error
            raise

    def compare(self, obj, expected, reduce=True, diagnose=None):
        self.current = obj
        actual = self.run_solver(obj)
        if self.schema.agrees(obj, expected, actual):
            return
        if diagnose is not None:
            predicted = diagnose(obj)
            # Outside the interpreter window, require an actual refutation
            # and agreement of IR and executable before re-entering search.
            if predicted is not None and self.schema.same(predicted, actual):
                self.counterexample(obj, expected, predicted, "IRMismatch")
                raise Failure("VerificationFailed", "IR disagrees with verification input")
        original = obj
        self.counterexample(obj, expected, actual, "SolverMismatch")
        if reduce:
            for _ in range(32):
                for item in self.schema.reductions(obj):
                    if not self.schema.within_small(item):
                        continue
                    if self.budget.remaining() < 0.1:
                        return self.fail_reduction()
                    y = self.oracle.ask(item)
                    got = self.run_solver(item)
                    if not self.schema.agrees(item, y, got):
                        obj, expected, actual = item, y, got
                        break
                else:
                    break
            if original != obj:
                self.counterexample(obj, expected, actual, "SolverMismatch", original)
        raise Failure("VerificationFailed", "generated C++ disagrees with expected answer")

    def fail_reduction(self):
        raise Failure("VerificationFailed", "mismatch saved before reduction budget expired")

    def verify(self, model, seen, tests):
        from support import hypotheses, probes

        training = self.schema
        if "training_ranges" in self.report:
            training = Schema(self.schema.data)
            training.small = self.report["training_ranges"]

        def check(obj, expected, reduce=True):
            # Some interpreters enumerate subsets. Outside the search window
            # check the compiled submission alone and fail closed on mismatch.
            if model is not None and training.within_small(obj):
                actual = model.evaluate(obj)
                if not self.schema.agrees(obj, expected, actual):
                    self.counterexample(obj, expected, actual, "IRMismatch")
                    raise Failure("VerificationFailed", "IR disagrees with verification input")
            diagnose = getattr(model, "bounded_evaluate", None) if not training.within_small(obj) else None
            self.compare(obj, expected, reduce, diagnose)

        for obj, y in tests:
            check(obj, y, False)
        count = 0
        rng = random.Random(self.args.seed ^ 0xE79A530D)
        relations = list(hypotheses(training))
        challenges = (
            iter(probes(training, relations, self.args.seed ^ 0x5CA77, 24)) if relations else iter(())
        )
        targeted = 0
        for i in range(self.args.cases * 8 + 10):
            if count == self.args.cases:
                break
            self.budget.remaining()
            # Probe the entire declared small-size boundary before the random stream.
            size = 2**63 if i < 4 else i - 4 if i < 13 else None
            obj = None
            if i >= 4 and i % 2 == 0 and targeted < self.args.cases // 2:
                obj = next((v for v in challenges if self.schema.encode(v) not in seen), None)
                if obj is not None:
                    targeted += 1
                    self.report["tests"]["correlated"] = targeted
            if obj is None:
                obj = self.schema.draw(rng, i, size=size)
            text = self.schema.encode(obj)
            if text in seen:
                continue
            seen.add(text)
            self.current = obj
            expected = self.oracle.ask(obj, fresh=text in self.profiled)
            check(obj, expected)
            count += 1
            self.report["tests"]["heldout"] = count
            if count % 100 == 0:
                self.log("validation", checked=count, target=self.args.cases)
        if not count:
            raise Failure("InsufficientObservations", "no unused test input")
        # These are additional checks, not a replacement for random holdouts.
        structured = 0
        holdouts = getattr(model, "holdouts", None)
        for obj in chain(
            holdouts(training, self.args.seed ^ 0x394FA) if holdouts else (),
            literals(self.schema, self.args.source.read_text()),
            boundaries(self.schema, self.args.seed),
            interval_sums(self.schema, self.args.seed),
        ):
            text = self.schema.encode(obj)
            if text in seen:
                continue
            seen.add(text)
            self.current = obj
            check(obj, self.oracle.ask(obj, fresh=True))
            structured += 1
        self.report["tests"]["structured"] = structured
        # A previously timed boundary must not disappear when search narrows.
        if self.profiled:
            extra = 0
            for text in sorted(self.profiled - seen):
                if text not in self.oracle.cache:
                    continue
                obj = self.schema.parse(text)
                if self.schema.within_small(obj):
                    check(obj, self.oracle.cache[text], False)
                    extra += 1
            self.report["tests"]["profile"] = extra
        self.log("heldout", checked=count, seed=self.args.seed)
        self.current = None
        if self.args.command == "derive":
            if self.schema.input_bytes() > self.args.memory:
                raise Failure(
                    "ProductionTooLarge",
                    "production input generation exceeds driver memory budget",
                )
            start = time.monotonic()
            for pattern in (0, 1):
                large = self.schema.draw(rng, pattern, production=True)
                self.run_solver(large)
            self.report["tests"]["production"] = 2
            self.report["production_seconds"] = time.monotonic() - start
            self.report["evidence"]["resource"] = "MEASURED"
            self.log("production", seconds=round(self.report["production_seconds"], 4))

    def run(self):
        args = self.args
        require(0 <= args.seed < 2**64 and args.cases > 0, "invalid seed or case count")
        self.identity = project_hash(args)
        self.log("start", seed=args.seed, input_sha256=self.identity)
        self.report["input_sha256"] = self.identity
        if Path("solver.cpp").exists():
            old = read_json("manifest.json") if Path("manifest.json").exists() else {}
            if old.get("input_sha256") != self.identity or old.get("validated_sha256") != digest(
                Path("solver.cpp").read_bytes()
            ):
                self.log(
                    "stale",
                    warning="solver.cpp does not match the current source and schema",
                )
        schema, meta = synchronize(args)
        self.schema = schema
        self.report.update(contract=schema.data, spec=meta)
        require(meta["input_sha256"] == self.identity, "input changed before sync")
        if schema.input_bytes(small=True) > args.memory:
            raise Failure(
                "ProductionTooLarge",
                "restrict oracle.small to fit generated inputs in memory",
            )
        args.oracle_limit = args.oracle_limit or schema.oracle.get("per_case_timeout_ms", 200) / 1000
        source = read_source(args, schema, meta)
        if args.command == "derive":
            from choice_source import read
            from flow import analyze as analyze_flow

            fragment = strip_header(args.source.read_text())
            args.fragment = fragment
            args.choice = read(schema, fragment)
            args.flow = analyze_flow(schema, fragment, self.report.setdefault("source_flow", {}))
        if schema.function == "naive" and args.command == "derive" and (args.analyze or "&&" in source):
            from layered import detect
            from recursive_ir import analyze

            original = args.fragment
            args.recursion = analyze(schema, original)
            args.layered = detect(schema, original)
        if schema.function == "step":
            self.report["assistance_level"] = "O2"
        tests = (
            []
            if args.command == "replay"
            else samples(
                schema,
                args.samples or (Path("samples") if Path("samples").is_dir() else None),
            )
        )
        use_worker = args.command == "derive" and not args.fresh_oracle and schema.function == "naive"
        binary = self.compile(oracle_source(schema, source, worker=use_worker), "oracle")
        args.hints = source_hints(schema) if args.analyze and schema.function != "step" else {}
        if getattr(args, "recursion", None):
            args.hints.setdefault("flow", {})["recursive_calls"] = True
        if args.hints:
            self.report.update(assistance_level="O1", search_hints=args.hints)
            self.log("source", **args.hints)
        binary_hash = digest(binary.read_bytes())
        cache_id = digest(self.identity + binary_hash)
        self.oracle = Oracle(
            schema,
            binary,
            cache_id,
            self.budget,
            args.oracle_limit,
            args.memory,
            worker=use_worker,
        )
        if schema.scored:
            from constructions import ScoreJudge

            judge = ScoreJudge(self.oracle)
            schema.compare_scores = judge.same
            self.oracle.judge = judge
            self.report["evidence"]["comparison"] = (
                "permutation validity, target score and agreement on feasibility"
                if schema.target
                else "permutation validity and score equality"
            )
        if meta["kind"] != "yaml" and not args.no_profile and args.command != "replay":
            with self.oracle.batch():
                self.report["profile"] = profile(schema, self.oracle, args, meta, binary_hash)
            # Timing probes populate the cache. Only explicit queries count as
            # observations for inferring a rule.
            self.profiled = self.oracle.observed
            self.oracle.observed = set()
            self.log(
                "profile",
                ranges=schema.small,
                timeout_count=len(self.report["profile"]["timeouts"]),
            )
        if schema.vector and schema.answer_size() * 64 > args.memory:
            raise Failure("ProductionTooLarge", "set @small for the output length")
        evidence = self.report["evidence"]
        tested = 0
        for obj, y in tests:
            if args.command in ("derive", "stress", "test") and not schema.within_small(obj):
                continue
            self.current = obj
            actual = self.oracle.ask(obj, fresh=True)
            if not schema.agrees(obj, actual, y):
                self.counterexample(obj, y, actual, "SampleMismatch")
                raise Failure("VerificationFailed", "oracle failed sample")
            tested += 1
        self.report["tests"]["samples"] = len(tests)
        self.report["tests"]["oracle_samples"] = tested
        self.log("samples", oracle_passed=tested, total=len(tests))
        self.current = None
        if args.command == "test":
            self.report["tests"]["skipped"] = len(tests) - tested
            self.log(
                "samples-result",
                checked=tested,
                skipped=len(tests) - tested,
                correctness_checked=bool(tested),
            )
            if not tests:
                for i in range(args.cases):
                    self.current = schema.draw(random.Random(args.seed + i), i)
                    self.oracle.ask(self.current, fresh=True)
                    self.oracle.ask(self.current, fresh=True)
                self.report["tests"]["repeatability"] = args.cases
            return
        if args.command == "replay":
            require(args.path, "specify a stored case")
            case = read_json(args.path)
            obj = schema.parse(case["input"])
            self.current = obj
            if case["source_hash"] != self.identity:
                self.log("replay", warning="source or schema has changed")
            if case["reason"].startswith("Solver") and not schema.within_small(obj):
                observed = case["expected"]
            else:
                observed = self.oracle.ask(obj, fresh=True)
                self.report["oracle"] = observed
            if case["reason"] == "SampleMismatch":
                if not schema.agrees(obj, observed, case["expected"]):
                    raise Failure("VerificationFailed", "sample mismatch reproduced")
                return
            if case["reason"] == "IRMismatch":
                # Do not report a successful solver replay for a rejected IR.
                self.report["recorded_ir"] = case["actual"]
                if not schema.agrees(obj, observed, case["actual"]):
                    raise Failure(
                        "VerificationFailed",
                        "recorded IR prediction disagrees with oracle",
                    )
                return
            if case["reason"].startswith("Solver"):
                self.artifact = case.get("artifact", "candidate.cpp")
                require(
                    self.artifact in ("candidate.cpp", "solver.cpp"),
                    "invalid replay target",
                )
                path = Path(self.artifact)
                if case.get("artifact_sha256") != digest(path.read_bytes()):
                    self.log("replay", warning="rechecking with a modified artifact")
                self.binary = self.compile(path.read_text(), "replay")
                if observed is None:
                    self.run_solver(obj)
                else:
                    self.compare(obj, observed, False)
            return
        if args.command == "stress":
            self.artifact = "solver.cpp"
            code = Path(self.artifact).read_bytes()
            self.binary = self.compile(code.decode(), "stress")
            try:
                self.verify(None, {schema.encode(x) for x, _ in tests}, tests)
            except Failure as error:
                manifest = read_json("manifest.json") if Path("manifest.json").exists() else {}
                if error.kind == "SolverInvalidOutput":
                    self.counterexample(self.current, None, None, error.kind)
                if (
                    error.kind in ("VerificationFailed", "SolverInvalidOutput")
                    and manifest.get("input_sha256") == self.identity
                    and manifest.get("validated_sha256") == digest(code)
                ):
                    manifest["refuted_by"] = self.report["counterexample"]
                    save("manifest.json", manifest)
                raise
            return
        revision, clean = generator_revision()
        self.current = schema.draw(random.Random(args.seed), 0, size=1)
        self.oracle.ask(self.current, fresh=True)
        self.oracle.ask(self.current, fresh=True)
        self.current = None
        previous = {}
        for path in sorted(Path("counterexamples").glob("case-*.json")):
            case = read_json(path)
            if case["source_hash"] != self.identity or case["reason"] not in (
                "SolverMismatch",
                "IRMismatch",
            ):
                continue
            obj = schema.parse(case["input"])
            if schema.within_small(obj):
                previous[schema.encode(obj)] = (obj, self.oracle.ask(obj, fresh=True))
        self.report["tests"]["previous_failures"] = len(previous)
        cpp = self.derive(
            source,
            tests + list(previous.values()),
            revision if clean else None,
            [obj for obj, _ in previous.values()],
        )
        self.budget.remaining()
        require(self.identity == project_hash(args), "source changed during derivation")
        require(
            Path("candidate.cpp").read_text() == "// UNVERIFIED CANDIDATE\n" + cpp,
            "candidate changed during derivation",
        )
        evidence.update(
            semantic="VALIDATED",
            numeric="TOLERANCE_TESTED" if schema.floating else "EXACT",
        )
        if self.oracle.certificates:
            save(STATE / "certificates.json", self.oracle.certificates)
            evidence["proof_scope"] = ["Bellman equations on the recorded finite graphs only"]
            evidence["fixed_graphs_checked"] = len(self.oracle.certificates)
        if clean:
            require(
                generator_revision() == (revision, True),
                "導出中に生成元のファイルまたは版が変わりました。",
            )
        self.report["solver_sha256"] = digest(cpp)
        manifest = {
            "commit": revision,
            "clean_release": clean,
            "source_profile": self.report["assistance_level"],
            "templates": {
                p.name: digest(p.read_bytes()) for p in sorted((ROOT / "cli").glob("*")) if p.is_file()
            },
            "samples": [digest(schema.encode(x) + json.dumps(y)) for x, y in tests],
            "compiler": compiler_version(),
            "oracle_binary": binary_hash,
            "seed": args.seed,
            "input_sha256": self.identity,
            "source_sha256": digest(args.source.read_bytes()),
            "schema_sha256": self.report["spec"]["schema_sha256"],
            "validated_sha256": digest(cpp),
        }
        save("manifest.json", manifest)
        atomic("candidate.cpp", cpp)
        atomic("solver.cpp", cpp)
        self.log("validated", output="solver.cpp")

    def derive(self, source, tests, revision, witnesses):
        schema, args = self.schema, self.args
        self.artifact = "candidate.cpp"
        rejected = set()
        attempts = self.report["derivation"] = []
        while True:
            self.budget.remaining()
            attempt = {"status": "searching", "witnesses": len(witnesses)}
            attempts.append(attempt)
            offset = len(self.report.get("search_flow", []))
            start = time.monotonic()
            before = self.oracle.calls
            build_start = self.report["build_seconds"]
            try:
                with self.oracle.batch():
                    cpp, model, seen = synthesize(
                        schema,
                        source,
                        self.oracle,
                        args,
                        self.log,
                        self.compile,
                        self.report,
                        witnesses=witnesses,
                    )
            finally:
                attempt["tasks"] = [s["task"] for s in self.report.get("search_flow", [])[offset:]]
                elapsed = time.monotonic() - start
                queries = self.oracle.calls - before
                attempt["queries"] = queries
                self.report["search_seconds"] = self.report.get("search_seconds", 0) + elapsed
                built = self.report["build_seconds"] - build_start
                self.report["search_build_seconds"] = self.report.get("search_build_seconds", 0) + built
                self.report["search_queries"] = self.report.get("search_queries", 0) + queries
            seen.update(schema.encode(x) for x, _ in tests)
            seen.update(self.oracle.observed)
            if digest(cpp) in rejected:
                raise Failure("VerificationFailed", "already refuted this candidate")
            attempt.update(status="compiling", schedule=self.report.get("plan", {}).get("schedule"))
            code = annotate(
                cpp,
                args.source.read_text(),
                console.method_name(self.report.get("plan", {})),
                revision,
                embedded=self.report["spec"]["kind"] == "embedded",
                function=schema.function,
            )
            atomic(self.artifact, "// UNVERIFIED CANDIDATE\n" + code)
            self.binary = self.compile(code, "submission")
            try:
                # Start a separate oracle for validation. Run the unmodified
                # submission independently on every input.
                attempt["status"] = "checking"
                with self.oracle.batch():
                    self.verify(model, seen, tests)
                attempt["status"] = "validated"
                return code
            except Failure as error:
                if error.kind != "VerificationFailed" or model is None:
                    raise
                case = read_json(self.report["counterexample"])
                # Only refutations of the rule can refine the next candidate. A compiler mismatch
                # must stop here even when another program could fit these samples.
                if case["reason"] != "IRMismatch":
                    raise
                obj = schema.parse(case["input"])
                attempt.update(status="refuted", counterexample=self.report["counterexample"])
                witnesses.append(obj)
                self.oracle.record(obj, case["expected"])
                tests.append((obj, case["expected"]))
                rejected.add(digest(cpp))
                self.report.setdefault("refinements", []).append(
                    {
                        "model": self.report.pop("model"),
                        "counterexample": self.report.pop("counterexample"),
                    }
                )
                self.report.pop("plan", None)
                self.report.pop("local_checks", None)
                self.report["evidence"]["proof_scope"] = []
                self.report["tests"]["heldout"] = 0
                self.log("refine", rejected=len(rejected))

    def finish(self, error=None):
        self.budget.pause()
        self.report["status"] = error.kind if error else "OK"
        if error:
            if attempts := self.report.get("derivation"):
                attempts[-1]["failure"] = error.kind
            self.report["message"] = str(error)
            if (
                self.oracle
                and not self.report.get("counterexample")
                and (self.current is not None or self.oracle.last)
                and error.kind.startswith(
                    (
                        "Oracle",
                        "Solver",
                        "InvalidOutput",
                        "UnsupportedCycle",
                        "NonTerminating",
                        "Negative",
                        "EmptyDistribution",
                    )
                )
            ):
                obj = self.current if self.current is not None else self.schema.parse(self.oracle.last)
                self.counterexample(obj, None, None, error.kind)
        if self.oracle:
            self.report.update(
                queries=self.oracle.calls,
                cache_hits=self.oracle.hits,
                worker_queries=self.oracle.forks,
            )
        self.report["seconds"] = time.monotonic() - self.start
        self.report["synthesis_verification_seconds"] = self.budget.spent
        save(
            "report.json" if self.args.command == "derive" else STATE / (self.args.command + ".json"),
            self.report,
        )
        self.args.counterexample = self.report.get("counterexample")
        self.log("finish", status=self.report["status"])


def dispatch(args):
    if args.command == "doctor":
        from choice_source import parser
        from process import check_tools

        check_tools()
        revision, clean = generator_revision()
        return {
            "compiler": compiler_version(),
            "choice_parser": parser() is not None,
            "formatter": Path(toolchain()[1]).name,
            "revision": revision,
            "generator_clean": clean,
            "platform": sys.platform,
        }
    if args.command == "init":
        return init(args)
    if args.command in ("sync", "naive"):
        schema, meta = synchronize(args)
        if args.command == "naive":
            source = read_source(args, schema, meta)
            binary = build(oracle_source(schema, source, manual=True), "manual")
            require(
                meta["input_sha256"] == project_hash(args),
                "input changed during compilation",
            )
            binary.replace("naive")
            return {"executable": "naive", **meta}
        return {
            "header": str(args.source.with_name("input.hpp")),
            "output": schema.output,
            **meta,
        }
    if args.command == "schema":
        schema, _, _ = load(args)
        return schema.data
    if args.command == "explain":
        data = read_json("report.json")
        manifest = read_json("manifest.json") if Path("manifest.json").exists() else {}
        if manifest.get("refuted_by") and manifest.get("validated_sha256") == data.get("solver_sha256"):
            data.update(status="VerificationFailed", counterexample=manifest["refuted_by"])
            data["evidence"]["semantic"] = "REFUTED"
        try:
            identity = project_hash(args)
        except (Failure, OSError) as exc:
            identity = None
            data["stale_reason"] = str(exc)
        if data.get("input_sha256") != identity:
            data.setdefault("stale_reason", "source or input contract changed")
        data["stale"] = (
            data["status"] != "OK"
            or data.get("input_sha256") != identity
            or not Path("solver.cpp").exists()
            or (data.get("solver_sha256") != digest(Path("solver.cpp").read_bytes()))
        )
        if data.get("solver_sha256") and manifest.get("validated_sha256") == data["solver_sha256"]:
            data["generator"] = {
                "repository": REPOSITORY,
                "revision": manifest.get("commit") if manifest.get("clean_release") else None,
            }
        return data
    if args.command == "emit":
        return submit_candidate(args)
    if args.command == "check-source":
        return audit(args)
    session = Session(args)
    try:
        session.run()
    except Failure as e:
        session.finish(e)
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        subprocess.SubprocessError,
    ) as e:
        error = Failure("InvalidInput", str(e))
        session.finish(error)
        raise error from e
    except KeyboardInterrupt:
        session.finish(Failure("Interrupted", "cancelled"))
        raise
    session.finish()
    return session.report


def main():
    args = arguments()
    try:
        STATE.mkdir(exist_ok=True)
        with (STATE / "lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Failure("Busy", "another command is running in this directory") from None
            result = dispatch(args)
        if args.command == "schema" and args.format == "yaml" and not args.json:
            try:
                import yaml
            except ImportError:
                raise Failure("MissingDependency", "install PyYAML to display YAML") from None
            print(yaml.safe_dump(result, sort_keys=False), end="")
        elif args.json or args.command == "schema":
            print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))
        else:
            console.result(args, result)
        return 0
    except KeyboardInterrupt:
        if not args.json:
            console.failure(args, "Interrupted", "")
        return 130
    except (
        Failure,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        subprocess.SubprocessError,
    ) as e:
        kind = getattr(e, "kind", "InvalidInput")
        if args.json:
            print(json.dumps({"status": kind, "message": str(e)}, ensure_ascii=False))
        else:
            console.failure(args, kind, str(e), getattr(args, "counterexample", None))
        return 1
