"""State lifting from live constraints and separating continuations."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations, product
from math import factorial, prod
from random import Random

from choice_ir import COUNT, bounds, diff, ite, op, subst, uses, value, walk
from continuations import Unsupported, check
from indexed import Plan


@dataclass(frozen=True)
class Axis:
    initial: object
    step: object
    low: int
    high: int
    kind: str = "sum"
    modulus: object = 0

    def advance(self, current, x, env):
        v = value(self.step, x, env)
        if self.kind == "previous":
            return v
        if self.kind == "first":
            return v if env["i"] == 0 else current
        if self.kind == "minimum":
            return min(current, v)
        if self.kind == "maximum":
            return max(current, v)
        v += current
        return v % value(self.modulus, x, env) if self.modulus else v


@dataclass(frozen=True)
class Scan:
    order: tuple
    axes: tuple
    allowed: tuple
    guards: tuple
    contribution: object
    payload: object = None
    split: bool = False

    def positions(self, d, x):
        order = range(d.start, x[d.length])
        if not self.order:
            return order
        key, reverse = self.order
        return sorted(order, key=x[key].__getitem__, reverse=reverse)

    def states(self, x, target):
        env = {"target": target}
        return tuple(
            value(a.initial, x, env) % (value(a.modulus, x, env) if a.modulus else 1)
            if a.modulus
            else value(a.initial, x, env)
            for a in self.axes
        )

    def advance(self, x, env, state):
        env.update({f"s{i}": v for i, v in enumerate(state)})
        if not all(value(test, x, env) for test in self.allowed):
            return None
        nxt = tuple(a.advance(v, x, env) for a, v in zip(self.axes, state, strict=True))
        if any(
            not a.low <= v <= a.high or (a.kind == "cardinality" and v > env["target"])
            for a, v in zip(self.axes, nxt, strict=True)
        ):
            return None
        return nxt


def ordered_constraints(ir, s):
    # Each forbidden pair must cross the scan in a known direction. Then
    # existence of a prior value below a threshold is equivalent to a test
    # on its minimum. The dual transformation uses a maximum.
    if not ir.conflicts:
        yield (), (), ()
        return
    keys = {r["array"] for r in s.domain.constraints if r["kind"] == "permutation"}
    check(ir.decision.start == 0)
    sets = []
    for a, b, predicates in ir.conflicts:
        check(len(predicates) == 2)
        cols = []
        for t, l, r in predicates:
            check(
                t in ("<", ">", "<=", ">=")
                and op(l) == "item"
                and op(r) == "item"
                and l[1] == r[1]
                and {l[2], r[2]} == {"i", "j"}
            )
            # Normal form compares j to i.
            less = (t.startswith("<")) == (l[2] == "j")
            cols.append((l[1], less, len(t) == 2))
        choices = {}
        for u, v in (cols, cols[::-1]):
            if u[0] not in keys:
                continue
            for reverse in (False, True):
                j_first = u[1] != reverse
                past, now = (b, a) if j_first else (a, b)
                key, less, equal = v
                minimum = less == j_first
                item = s.fields[key]["element"]
                lo, hi = item["min"], item["max"]
                check(-(2**62) < lo <= hi < 2**62)
                empty = hi + 1 if minimum else lo - 1
                point = ("item", key, "i")
                change = ite(("==", "take", past), point, empty)
                axis = Axis(
                    empty, change, min(empty, lo), max(empty, hi), "minimum" if minimum else "maximum"
                )
                comparison = (">" if minimum else "<") + ("" if equal else "=")
                choices[u[0], reverse] = axis, ("||", ("!=", "take", now), (comparison, "pivot", point))
        sets.append(choices)
    for order in sorted(set.intersection(*(set(g) for g in sets)))[:16]:
        axes = []
        guards = []
        for g in sets:
            axis, guard = g[order]
            if axis not in axes:
                axes.append(axis)
            guards.append(subst(guard, {"pivot": f"s{axes.index(axis)}"}))
        yield order, tuple(axes), tuple(guards)


def residual(expr):
    # Lift differences of two final totals into a single incremental statistic.
    if op(expr) not in ("==", "!=", "<", ">", "<=", ">="):
        return expr
    t, a, b = expr
    if op(a) == op(b) == "fold":
        return (t, ("fold", diff(a[1], b[1]), diff(a[2], b[2])), 0)
    return expr


def delay(ir):
    # A term depending on the next choice becomes local when that choice
    # arrives. Move the final wrap-around term to the last step.
    n = ("field", ir.decision.length)
    cyclic = ("bit", ("%", ("+", "i", 1), n))
    updates = {}
    for f in ir.folds:
        step = f[2]
        if not uses(step, cyclic):
            continue
        check(not ir.decision.start and not ir.conflicts)
        old = subst(step, {cyclic: "take", "i": ("-", "i", 1), "take": "prev"})
        wrap = subst(step, {cyclic: ite(("==", "i", 0), "take", "first")})
        updates[f] = ("fold", f[1], ("+", ite((">", "i", 0), old, 0), ite(("==", ("+", "i", 1), n), wrap, 0)))
    if not updates:
        return ir
    return replace(
        ir, guards=tuple(subst(t, updates) for t in ir.guards), contribution=subst(ir.contribution, updates)
    )


def scans(ir, s):
    n = s.fields[ir.decision.length]["max"]
    guards = tuple(map(residual, ir.guards))
    score = ir.contribution
    split = any(op(t) in ("%", "/") and t[2] == COUNT for e in (*guards, score) for t in walk(e))
    if split:
        nonempty = (("!=", COUNT, 0), (">", COUNT, 0))
        check(any(g in nonempty for g in guards))
        swaps = {
            t: (t[0], t[1], "target")
            for e in (*guards, score)
            for t in walk(e)
            if op(t) in ("%", "/") and t[2] == COUNT
        }
        guards = (("==", COUNT, "target"), *(subst(g, swaps) for g in guards if g not in nonempty))
        score = subst(score, swaps)
    variables = {"target": (1, n)}
    for e in (*guards, score):
        bounds(e, s, n, variables)
    payload = None
    if ir.reduction in ("min", "max"):
        f = score[1] if op(score) == "/" and not uses(score[2], "take") else score
        # For equal residuals retain just the best accumulated value. A
        # positive divisor preserves its order under integer division.
        other_reads = [
            subst(g, {q: 0 for q in walk(g) if op(q) == "%" and q[1] == f and not uses(q[2], f)})
            for g in guards
        ]
        if op(f) == "fold" and not any(uses(g, f) for g in other_reads):
            payload = f
            score = subst(score, {f: "best"})
    for order, pivots, allowed in ordered_constraints(ir, s):
        axes = list(pivots)
        reads = {}
        if any(uses(f, "prev") for f in ir.folds):
            check(payload and all(not uses(t, "prev") for t in guards))
            axes.extend([Axis(0, "take", 0, 1, "previous"), Axis(0, "take", 0, 1, "first")])
            payload = subst(payload, {"prev": "s0", "first": "s1"})
        for e in (*guards, score):
            for t in walk(e):
                if (
                    op(t) == "%"
                    and op(t[1]) == "fold"
                    and (isinstance(t[2], int) or t[2] == "target" or op(t[2]) == "field")
                ):
                    lo, _ = bounds(t[1], s, n)
                    if lo >= 0:
                        _, m = bounds(t[2], s, n, variables)
                        reads[t] = Axis(t[1][1], t[1][2], 0, m - 1, "residue", t[2])
        remaining = tuple(subst(t, dict.fromkeys(reads, 0)) for t in (*guards, score))
        for e in remaining:
            for t in walk(e):
                if op(t) == "fold":
                    low, high = bounds(t, s, n)
                    reads[t] = Axis(t[1], t[2], low, high, "cardinality" if t == COUNT else "sum")
        mapping = {}
        for t, a in reads.items():
            if a not in axes:
                axes.append(a)
            mapping[t] = f"s{axes.index(a)}"
        check(len(axes) <= 8)
        yield Scan(
            order,
            tuple(axes),
            allowed,
            tuple(subst(g, mapping) for g in guards),
            subst(score, mapping),
            payload,
            split,
        )


def factor(scan, ir):
    # Factor a conjunction only when no decision influences two different
    # components. Prove disjoint support for every index residue.
    if ir.reduction != "any" or scan.allowed or len(scan.guards) < 2 or scan.split:
        return (scan,)

    def support(e, rem):
        if op(e) == "?" and e[1] == ("%", "i", 2):
            return support(e[2 if rem else 3], rem)
        if isinstance(e, tuple):
            return (e[0], *(support(a, rem) for a in e[1:]))
        return e

    groups = []
    for test in scan.guards:
        live = [i for i in range(len(scan.axes)) if uses(test, f"s{i}")]
        mask = set()
        for i in live:
            for r in (0, 1):
                e = support(scan.axes[i].step, r)
                if op(e) != "?" or e[1] != "take" or e[2] != e[3]:
                    mask.add(r)
        if any(mask & used for used, _ in groups):
            return (scan,)
        replacements = {f"s{i}": f"s{j}" for j, i in enumerate(live)}
        groups.append(
            (mask, replace(scan, axes=tuple(scan.axes[i] for i in live), guards=(subst(test, replacements),)))
        )
    return tuple(g for _, g in groups)


def objective(ir, mod, a, b):
    if a is None:
        return b
    if ir.reduction == "any":
        return int(bool(a or b))
    if ir.reduction == "min":
        return min(a, b)
    if ir.reduction == "max":
        return max(a, b)
    return (a + b) % mod if mod else a + b


def run_scan(ir, scan, x, mod):
    answer = value(ir.initial, x, {})
    order = list(scan.positions(ir.decision, x))
    for target in range(1, len(order) + 1) if scan.split else (len(order),):
        initial = value(scan.payload[1], x, {}) if scan.payload else 1
        dp = {scan.states(x, target): initial}
        for i in order:
            next_dp = {}
            for state, w in dp.items():
                for take in (0, 1):
                    env = {"i": i, "take": take, "target": target}
                    dest = scan.advance(x, env, state)
                    if dest is None:
                        continue
                    y = w + value(scan.payload[2], x, env) if scan.payload else w
                    next_dp[dest] = objective(ir, mod, next_dp.get(dest), y)
            dp = next_dp
        for state, w in dp.items():
            env = {"target": target, "best": w, **{f"s{i}": v for i, v in enumerate(state)}}
            if all(value(test, x, env) for test in scan.guards):
                score = value(scan.contribution, x, env)
                answer = objective(ir, mod, answer, score * w if ir.reduction == "count" else score)
    return answer


def viable(ir, x, used):
    base = ir.decision.alphabet[0]
    for key, a, b, strict in ir.orderings:
        for row in x[key]:
            if strict and (row[a] == row[b] or not 0 <= row[a] - base < x[ir.decision.length]):
                return False
            if row[b] - base in used and row[a] - base not in used:
                return False
    for key, deadline, pred, bad in ir.prefixes:
        for row in x[key]:
            env = {"row": row}
            if value(deadline, x, env) != len(used):
                continue
            env["count"] = sum(value(pred, x, {**env, "item": item + base}) for item in used)
            if value(bad, x, env):
                return False
    return True


def paths(ir, x, mod):
    n = x[ir.decision.length]
    if ir.decision.domain == "permutation":
        dp = [0] * (1 << n)
        dp[0] = 1
        for mask in range(1 << n):
            used = [i for i in range(n) if mask >> i & 1]
            if not viable(ir, x, used):
                dp[mask] = 0
            if dp[mask]:
                for i in range(n):
                    if not mask >> i & 1:
                        dest = mask | 1 << i
                        dp[dest] = objective(ir, mod, dp[dest], dp[mask])
        return objective(ir, mod, value(ir.initial, x, {}), dp[-1])
    # A literal suffix plus a set of observed matches is independent of the
    # generated machine, which keeps a progress cursor per pattern.
    contiguous = [(w, p.required) for p in ir.patterns if not p.subsequence for w in p.entries(x)]
    subsequences = [(w, p.required) for p in ir.patterns if p.subsequence for w in p.entries(x)]
    if any(req and len(w) > n for w, req in (*contiguous, *subsequences)):
        return 0
    prefixes = {""} | {w[:i] for w, _ in contiguous for i in range(1, len(w))}
    needed = frozenset(w for w, required in contiguous if required)

    @lru_cache(maxsize=2048)
    def suffix(s):
        hits = frozenset(w for w, _ in contiguous if s.endswith(w))
        if any(w in hits and not required for w, required in contiguous):
            return None, hits
        return next(s[j:] for j in range(len(s) + 1) if s[j:] in prefixes), hits

    dp = {("", frozenset(), (0,) * len(subsequences)): 1}
    for _ in range(n):
        level = {}
        for (prev, found, progress), weight in dp.items():
            for letter in ir.decision.alphabet:
                dest, hits = suffix(prev + letter)
                if dest is None:
                    continue
                advance = tuple(
                    j + int(j < len(w) and w[j] == letter)
                    for j, (w, _) in zip(progress, subsequences, strict=True)
                )
                if any(j == len(w) and not req for j, (w, req) in zip(advance, subsequences, strict=True)):
                    continue
                key = dest, found | hits, advance
                level[key] = (level.get(key, 0) + weight) % mod
        dp = level
    return (
        sum(
            v
            for (_, found, progress), v in dp.items()
            if found == needed
            and all((j == len(w)) == req for j, (w, req) in zip(progress, subsequences, strict=True))
        )
        % mod
    )


def valid_prefix(ir, s, n):
    # Read a row only once all positions it refers to are fixed. Its truth
    # then depends solely on multiplicities of values in the prefix.
    check(1 <= n <= 23 and not ir.guards and ir.contribution == 1 and ir.reduction == "count")
    start = ir.decision.alphabet[0]
    check(-(2**30) <= start <= 2**30)
    for name, a, b, _ in ir.orderings:
        cols = s.fields[name]["element"]["fields"]
        check(
            all(
                cols[k]["type"] in ("int", "int64")
                and -(1 << 60) < cols[k]["min"] <= cols[k]["max"] < (1 << 60)
                for k in (a, b)
            )
        )
    for name, end, pred, bad in ir.prefixes:
        cols = s.fields[name]["element"]["fields"]
        check(all(v["type"] in ("int", "int64") for v in cols.values()))

        def legal(e, scope, cols=cols):
            return (
                isinstance(e, int)
                and abs(e) < 2**60
                or op(e) == "row"
                and e[1] in cols
                or op(e) == "field"
                and e[1] == ir.decision.length
                or e == scope
            )

        if op(end) == "min":
            check(("field", ir.decision.length) in end[1:] and all(legal(t, None) for t in end[1:]))
        else:
            check(legal(end, None))
        for test, key in ((pred, "item"), (bad, "count")):
            check(op(test) in ("==", "!=", "<", ">", "<=", ">=") and all(legal(t, key) for t in test[1:]))
        for t in walk(end):
            if op(t) == "row":
                col = cols[t[1]]
                check(
                    col["min"] >= 0
                    and (op(end) == "min" or col["max"] <= s.fields[ir.decision.length]["min"])
                )
            if isinstance(t, int):
                check(0 <= t <= s.fields[ir.decision.length]["min"])


def verify_numeric(ir, s, n, mod):
    check(n >= 1)
    lo, hi = bounds(ir.initial, s, n)
    if ir.reduction == "count":
        check(lo == hi == 0)
        if not mod:
            check(n < 63)
            mult = factorial(n) if ir.decision.domain == "permutation" else 1 << n
            a, b = bounds(ir.contribution, s, n)
            bits = 31 if s.kind == "int" else 63
            check(mult * max(1, abs(a), abs(b)) < 1 << bits)
    elif ir.reduction == "any":
        check(ir.initial == 0 and ir.contribution == 1)
    else:
        a, b = bounds(ir.contribution, s, n, {"target": (1, n)})
        bits = 31 if s.kind == "int" else 63
        check(-(1 << bits) <= min(lo, a) and max(hi, b) < 1 << bits)


@dataclass
class ChoiceModel:
    ir: object
    scans: tuple
    mod: int
    schedule: Plan
    checks: tuple
    proof: tuple
    depth: int = 0

    def plans(self, schema):
        yield self.schedule

    def describe(self):
        from dataclasses import asdict

        d = self.ir.decision
        return {
            "topology": "choice",
            "enumeration": d.domain,
            "aggregate": self.ir.reduction,
            "ir": asdict(self.ir),
            "summaries": [asdict(s) for s in self.scans],
            "projections": self.proof,
            "history_depth": self.depth,
            "local_rules": self.checks,
        }

    def evaluate(self, x):
        if self.scans:
            values = [run_scan(self.ir, t, x, self.mod) for t in self.scans]
            return int(all(values)) if len(values) > 1 else values[0]
        return paths(self.ir, x, self.mod)

    def cpp(self, plan):
        if plan.schedule in ("choice-bitset", "choice-convolution", "choice-halves"):
            from choice_schedule import emit
        else:
            from choice_emit import emit
        return emit(self)


def configurations(ir, s, xs, budget):
    from choice_key import project

    d = ir.decision
    n = s.fields[d.length]["max"]
    mod = s.output.get("modulus", 0)
    memory = s.input_bytes() + 65536
    if d.domain == "permutation":
        valid_prefix(ir, s, n)
        verify_numeric(ir, s, n, mod)
        m = sum(s.fields[s.fields[name]["length"]]["max"] for name, *_ in (*ir.prefixes, *ir.orderings))
        states = 1 << n
        plan = Plan(
            "choice-set", "O((N + M) 2^N)", (n + m + 1) * states + n * m, states, 8 * states + 32 * m + memory
        )
        yield ChoiceModel(
            ir, (), mod, plan, ("prefix deadlines", "permutation multiplicity", "increasing population"), ()
        )
    elif d.domain == "word":
        size = len(d.alphabet)
        length = 1
        total = matched = contiguous = 0
        tracks = 1
        for p in ir.patterns:
            col = s.fields[p.field]
            if p.many:
                num = s.fields[col["length"]]["max"]
                lo, hi = col["element"]["min_size"], col["element"]["max_size"]
                check(not col.get("offset") and not col.get("power_of_two"))
            else:
                num = 1
                axis = s.fields[col["length"]]
                lo, hi = axis["min"], axis["max"]
                check(not col.get("offset"))
            check(1 <= lo <= hi <= 64 and num <= 2048)
            total += num
            length = max(length, hi)
            if p.subsequence:
                tracks *= (hi + int(p.required)) ** num
                check(tracks <= 2**26)
            else:
                contiguous += num
                matched += num * int(p.required)
        check(total <= 2048 and n <= 2**62 and mod and matched < 28)
        # All unsatisfied substring cursors are suffixes of a single
        # longest prefix. Completed obligations never need to be revisited.
        states = (1 + sum(min(contiguous, size**i) for i in range(1, length))) * tracks * (1 << matched)
        check(states <= 2**26)
        setup = size * total * length**3 + states * size * (total + 1) * (2 + states.bit_length())
        direct = n * states * (size + 1)
        power = 2 * max(1, n.bit_length()) * states**3
        use_power = power < direct
        cells = (
            states * (size + 2 * total + 4)
            + total * size * (length + 1)
            + (3 * states**2 if use_power else 0)
        )
        plan = Plan(
            "choice-power" if use_power else "choice-suffix",
            "O(S³ log N + construction)" if use_power else "O(N S |Σ| + construction)",
            setup + min(direct, power),
            cells,
            memory + 16 * cells + states * 192 + total * length * 48,
            "modint",
            ("reachable product of prefix, occurrence and subsequence states",),
        )
        yield ChoiceModel(
            ir,
            (),
            mod,
            plan,
            ("prefix progress and absorbing matches", "stationary transitions"),
            (),
            length - 1,
        )
    else:
        check(n <= 2**30 and d.start <= n and s.fields[d.length]["min"] >= 1)
        for f in ir.folds:
            check(not any(op(a) == "fold" for part in f[1:] for a in walk(part)))
        lowered = delay(ir)
        for scan in scans(lowered, s):
            if scan.payload:
                a, b = bounds(scan.payload if lowered == ir else lowered.contribution, s, n)
                check(a > -(1 << 63) and b < (1 << 63) - 1)
            if scan.split:
                check(n <= 2000)
                # A positive, fixed denominator in each branch.
                patched = replace(
                    lowered,
                    contribution=subst(
                        lowered.contribution,
                        {
                            t: (t[0], t[1], "target")
                            for t in walk(lowered.contribution)
                            if op(t) in ("%", "/") and t[2] == COUNT
                        },
                    ),
                )
                verify_numeric(patched, s, n, mod)
            else:
                verify_numeric(lowered, s, n, mod)
            parts = factor(scan, ir)
            proof = []
            projected = []
            for t in parts:
                p, info = project(t, s, d, xs, budget)
                proof.append(info)
                projected.append(p)
            checks = ["inductive register updates", "terminal readout"]
            if lowered != ir:
                checks.append("deferred cyclic reads")
            if scan.order:
                checks.extend(("strict permutation order", "prefix extremum"))
            if scan.split:
                checks.append("partition by final count")
            if scan.payload:
                checks.append("additive dominance")
            if len(parts) > 1:
                checks.append("disjoint choice supports")
            if any(a.modulus for a in scan.axes):
                checks.append("modular addition")
            cells = max(prod(a.high - a.low + 1 for a in t.axes) for t in projected)
            work = sum(prod(a.high - a.low + 1 for a in t.axes) for t in projected)
            ops = 2 * n * work * (n if scan.split else 1)
            if scan.order:
                ops += n * n.bit_length()
            plan = Plan(
                "choice-scan",
                "O(N² S)" if scan.split else ("O(N log N + N S)" if scan.order else "O(N S)"),
                ops,
                2 * cells,
                memory + 32 * cells + 8 * n,
                "int64",
                ("S bounds live combinations of retained coordinates",),
            )
            yield ChoiceModel(ir, tuple(projected), mod, plan, tuple(checks), tuple(proof))


def replay_paths(ir, x, mod, budget):
    """Confirm the source-to-IR boundary without a table, a sort or memoization."""
    d = ir.decision
    n = x[d.length]
    ans = value(ir.initial, x, {})
    if d.domain == "permutation":
        start = d.alphabet[0]
        paths = permutations(range(start, start + n))
    elif d.domain == "word":
        paths = map("".join, product(d.alphabet, repeat=n))
    else:
        paths = product(range(2), repeat=n - d.start)
    for path in paths:
        budget.remaining()
        y = ir.apply(x, path)
        if y is not None:
            ans = objective(ir, mod, ans, y)
    return ans


class SearchWindow:
    """Unused time goes back to the other providers and submission checks."""

    def __init__(self, budget):
        self.budget = budget
        left = budget.remaining()
        seconds = getattr(budget, "seconds", left)
        # The front end may have already spent its share on calibration.
        self.reserve = max(left - 0.55 * seconds, 0.25 * seconds)

    def remaining(self):
        left = self.budget.remaining() - self.reserve
        if left <= 0:
            raise WindowEnded
        return left


class WindowEnded(Exception):
    pass


def pattern_probes(s, ir, xs):
    # With a short horizon a random required pattern is usually too long
    # to match. Force shared prefixes, duplicates and opposing obligations.
    for i, x in enumerate(xs[:3]):
        obj = x.copy()
        for p in ir.patterns:
            spec = s.fields[p.field]
            if p.many:
                col = spec["element"]
                low, high = s.word_bounds(col, False)
            else:
                col = spec
                low = high = x[spec["length"]]
                if spec.get("implicit_length"):
                    low, high = s.small_bounds(spec["length"])
            alphabet = [c for c in ir.decision.alphabet if c in col["alphabet"]]
            if not alphabet or high > 1024:
                continue
            length = min(high, low + int(i == 2))
            words = []
            for j, _ in enumerate(p.entries(x)):
                start = 0 if i == 0 else (j if i == 1 else int(not p.required))
                words.append("".join(alphabet[(start + k) % len(alphabet)] for k in range(length)))
            obj[p.field] = words if p.many else words[0]
            if not p.many and spec.get("implicit_length"):
                obj[spec["length"]] = length
        if s.within_small(obj) and s.domain.legal(obj):
            xs[i] = obj


def candidates(ir, s, oracle, args, log):
    if ir is None:
        return []
    models = []
    try:
        d = ir.decision
        check(s.small_bounds(d.length)[1] <= (20 if d.domain == "word" else 16))
        check(d.domain != "permutation" or s.small_bounds(d.length)[1] <= 10)
        rng = Random(args.seed ^ 0x246D)
        xs = [s.draw(rng, 3 + i, size=2 + i % 5) for i in range(8)]
        if d.domain == "word":
            pattern_probes(s, ir, xs)
        window = SearchWindow(oracle.budget)
        seen = set()
        from choice_schedule import alternatives

        for model in configurations(ir, s, xs, window):
            window.remaining()
            if model.scans in seen:
                continue
            seen.add(model.scans)
            # Do not run an infeasible interpreter just to discover its cost.
            options = [item for item in alternatives(model, s) if item.schedule.fits(args)]
            if not options:
                continue
            if not models:
                for x in xs:
                    if (d.domain == "word" and len(d.alphabet) ** x[d.length] <= 4096) or (
                        d.domain != "word" and x[d.length] <= 5 and len(d.alphabet) <= 3
                    ):
                        expected = oracle.ask(x)
                        if not s.same(replay_paths(ir, x, model.mod, window), expected):
                            log("choice-declined", reason="literal enumeration mismatch")
                            return []
            for x in xs:
                window.remaining()
                if not s.same(oracle.ask(x), model.evaluate(x)):
                    break
            else:
                models.extend(options)
        log("choice", orders=len(seen), consistent=len(models))
        return models
    except WindowEnded:
        log("choice", consistent=len(models), stopped="search budget")
        return models
    except (
        Unsupported,
        ImportError,
        KeyError,
        ZeroDivisionError,
        OverflowError,
        ValueError,
        TypeError,
        IndexError,
        RecursionError,
    ):
        return []
