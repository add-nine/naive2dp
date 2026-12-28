"""The only gateway for measurements. No cache entry is inferred from a candidate."""

import time
from dataclasses import dataclass

from .model import Stop


@dataclass(frozen=True)
class Measurement:
    value: int
    origin: str
    phase: str
    seconds: float


class Ledger:
    def __init__(self, legal, original, *, deadline=None, limit=4096):
        self.legal = legal
        self._original = original
        self._equivalent = None
        self.deadline = deadline
        self.limit = limit
        self.events = []
        self.rejections = []
        self.train = {}
        self.holdout = set()
        self.cache_hits = 0

    def check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise Stop("BudgetExceeded", "measurement budget exhausted")

    def _evaluate(self, x, phase, original):
        self.check()
        if not self.legal(x):
            raise Stop("OracleRangeInsufficient", "query is outside the allowed domain")
        if len(self.events) >= self.limit:
            raise Stop("BudgetExceeded", "observation limit reached")
        fn = self._original if original else self._equivalent
        start = time.monotonic()
        value = fn(x)
        evidence = Measurement(
            value, "Original" if original else "Equivalent", phase, time.monotonic() - start
        )
        self.events.append((x, evidence))
        self.check()
        return value

    def observe(self, x, phase="explore"):
        if phase == "verify":
            if x in self.train or x in self.holdout:
                raise Stop("InvalidEvidence", "verification must use unpublished inputs")
            self.holdout.add(x)
            return self._evaluate(x, phase, True)
        if self.holdout:
            raise Stop("InvalidEvidence", "verification closes exploration")
        if x in self.train:
            self.cache_hits += 1
            return self.train[x]
        value = self._evaluate(x, phase, self._equivalent is None)
        self.train[x] = value
        return value

    def enable_memo(self, alternative, proof, *, future):
        # The proof is supplied by the closed recurrence reader, never by a fitted model.
        from .model import Recurrence

        if (
            not isinstance(proof, Recurrence)
            or not self.train
            or self.holdout
            or self._equivalent is not None
        ):
            raise Stop("InvalidEvidence", "no structural justification for memoization")
        if len(self.train) < 3:
            return False
        self._equivalent = alternative
        elapsed = 0
        pilot = list(self.train)[-2:]
        before = sum(m.seconds for x, m in self.events if x in pilot and m.origin == "Original")
        try:
            for point in pilot:
                got = self._evaluate(point, "calibration", False)
                elapsed += self.events[-1][1].seconds
                if got != self.train[point]:
                    raise Stop("InvalidEvidence", "memoized recurrence changed the answer")
        finally:
            self._equivalent = None
        if (before - elapsed) * future / len(pilot) > elapsed:
            self._equivalent = alternative
            return True
        return False


def recurrence(schema, source):
    """Accept only a closed C++ fragment. Preserve the body, especially its short circuits."""
    import recursive_ir as ir

    from .model import Recurrence

    if schema.function != "naive" or schema.kind not in {"bool", "int", "int64", "modular"} or "\\" in source:
        return None
    try:
        check = ir.check
        f = ir.extract(schema, source)
        check(not f.prefix and f.result in ("bool", "int", "long long"))
        check(f.params[0][0] == "int" and all(t == "bool" for t, _ in f.params[1:]))
        check(len(f.params) <= 5)
        idx = f.params[0][1]
        names = {v for _, v in f.params}
        flags = tuple(v for _, v in f.params[1:])
        params = " , ".join(t + " " + v for t, v in f.params)
        definition = (
            f"auto {f.name} = [ & ] ( auto && {f.self_name} , {params} ) -> {f.result} {{ {f.body} }} ;"
        )
        # Require matched tokens to cover the entire translation unit. No extra capture,
        # declaration, macro, or preprocessing trick may be erased by the reader.
        stream = " ".join(t for t in ir.LEX.findall(source) if not t.startswith(("//", "/*")))
        stream = stream.removeprefix("# include < bits / stdc ++ . h > ").removeprefix(
            "using namespace std ; "
        )
        check(
            any(
                stream == f"{t} naive ( const Input & {f.input} ) {{ {definition} {f.tail} }}"
                for t in ("Answer", f.result)
            )
        )
        tail = f.tail.removeprefix(f"return {f.name} ( {f.name} , ").removesuffix(" ) ;")
        initial = tail.split(" , ")
        check(f.tail == f"return {f.name} ( {f.name} , {tail} ) ;" and len(initial) == len(f.params))
        check(initial[0] == "0" and all(v in ("false", "true", "0", "1") for v in initial[1:]))
        parser = ir.Parser(f.body + " }", f)
        stmts = parser.statements(False)
        check(not parser.tokens and stmts and stmts[-1][0] == "return")
        check(stmts[0][0] == "if" and len(stmts[0][2]) == 1 and stmts[0][2][0][0] == "return")
        test = stmts[0][1]
        check(isinstance(test, tuple) and test[:2] == ("==", idx) and isinstance(test[2], str))
        length = test[2].removeprefix(f.input + ".")
        check(test[2] == f.input + "." + length and length in schema.fields)
        size = schema.fields[length]
        check(size["type"] == "int" and 0 <= size["min"] <= size["max"] <= 10_000_000)
        calls = 0

        def expression(e, scope):
            nonlocal calls
            if isinstance(e, str):
                check(e in scope or e in ("true", "false") or ir.literal(e) or e == test[2])
                return
            op, *args = e
            if op == "child":
                check(args[0] == ("+", idx, "1"))
                calls += 1
            elif op == "at":
                check(isinstance(args[0], str) and args[0].startswith(f.input + ".") and args[1] == idx)
                field = schema.fields.get(args[0].split(".")[1], {})
                check(field.get("length") == length and field.get("type") in ("array", "string"))
                return
            else:
                check(op in ir.BINARY or op in {"max", "min", "?:", "u!", "u-", "u~"})
            for arg in args:
                expression(arg, scope)

        def block(stmts, scope):
            scope = scope.copy()
            for s in stmts:
                if s[0] == "return":
                    expression(s[1], scope)
                elif s[0] == "let":
                    check(s[2] not in scope and s[1] in ("auto", "int", "bool", "long long"))
                    expression(s[3], scope)
                    scope.add(s[2])
                elif s[0] == "if":
                    expression(s[1], scope)
                    block(s[2], scope)
                else:
                    check(False)

        block(stmts[:1], names)
        check(calls == 0)
        block(stmts[1:], names)
        check(calls > 0)
        return Recurrence(f.input, length, f.result, flags, tuple(initial[1:]), definition, f.name, calls)
    except (ir.Unsupported, IndexError, KeyError, RecursionError, ValueError, TypeError):
        return None


class Runner:
    """A fresh child for each point. Only the structural reader can supply a second path."""

    def __init__(self, stack, schema, source, memo_body, memory, deadline):
        import process
        import project

        self.schema = schema
        self.memory = memory
        self.deadline = deadline
        self.has_memo = bool(memo_body)
        branch = (
            f"if (memo) print_answer({project.oracle_value(schema, 'evaluate(x)')}); else"
            if memo_body
            else ""
        )
        common = (process.ROOT / "cli/oracle_worker.hpp").read_text()
        cpp = (
            project.oracle_header(schema)
            + "\n"
            + common
            + "\n"
            + source
            + "\n"
            + memo_body
            + """
int main(int argc, char** argv) {
    if (argc == 3) n2dp_oracle::serve(atoi(argv[1]), atoi(argv[2]));
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int memo;
    cin >> memo;
    auto x = read_input();
"""
            + branch
            + " print_answer("
            + project.oracle_call(schema)
            + ");\n}\n"
        )
        binary = process.build(cpp, "oracle")
        self.worker = process.OracleWorker(stack, binary, memory, self.remaining(), 1 << 20)

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise Stop("BudgetExceeded", "no time left to execute")
        return seconds

    def ask(self, obj, memo=False):
        if memo and not self.has_memo:
            raise Stop("InvalidEvidence", "no memoized evaluator")
        out, _ = self.worker.run(f"{int(memo)}\n" + self.schema.encode(obj), min(2, self.remaining()))
        return self.schema.answer(out, obj)

    def submission(self, binary, obj):
        import process

        out, _ = process.execute(
            [binary], self.schema.encode(obj), min(2, self.remaining()), self.memory, "Submission"
        )
        return self.schema.answer(out, obj)

    def bind(self, legal, convert):
        ledger = Ledger(legal, lambda p: self.ask(convert(p)), deadline=self.deadline)
        accelerated = (lambda p: self.ask(convert(p), True)) if self.has_memo else None
        return ledger, accelerated
