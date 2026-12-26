"""Eliminate loop-carried accumulators and reduce quantified checks over a scan."""

from dataclasses import dataclass

from choice_ir import add, bounds, cpp, diff, ite, op, subst, uses, value, walk
from continuations import check
from flow_ir import Domain, Edge, Relation, depends, simplify
from flow_plan import Layer, invariant, limit, machine, safe_items
from flow_source import complement


def reduction(effects, s):
    check(len(effects) >= 3)
    start, *body, write, ret = effects
    key = ("acc", start.target)
    result = ret.rhs
    if op(result) == "%" and result[2] == s.output.get("modulus"):
        result = result[1]
    check(start.action == "init" and not start.guards and not start.loops)
    check(ret.target == "return" and not ret.guards and not ret.loops and result == key)
    check(write.target == start.target and not any(e.target in ("return", start.target) for e in body))
    check(not any(uses(v, key) for e in body for v in (e.rhs, *e.guards)))
    if write.action == "+=":
        how = "count"
        score = write.rhs
        check(start.rhs == 0)
    else:
        how = op(write.rhs)
        check(write.action == "=" and how in ("min", "max") and write.rhs[1] == key)
        score = write.rhs[2]
    check(not uses(score, key) and not any(uses(v, key) for v in write.guards))
    return start.rhs, body, write, how, score


@dataclass(frozen=True)
class Digits:
    start: int
    end: object
    base: int
    contribution: object

    def evaluate(self, x, mod):
        count = value(self.end, x, {})
        check(count <= 1000000)
        # The current digit repeats in blocks with period base*place.
        total = 0
        place = 1
        while place <= count:
            for v in range(self.base):
                n = count + 1 - place * max(1, v)
                if v == 0:
                    n = count + 1 - place * self.base
                if n <= 0:
                    continue
                full, rem = divmod(n, self.base * place)
                total += (full * place + min(place, rem)) * value(self.contribution, x, {"digit": v})
            place *= self.base
        return total % mod if mod else total


def digits(effects, s):
    _, body, write, how, score = reduction(effects, s)
    check(not body and how == "count" and s.kind in ("int", "int64", "modular"))
    outer, inner = write.loops
    check(isinstance(outer, Domain) and outer.start in (0, 1) and outer.step == 1 and invariant(outer.stop))
    check(op(inner) == "digits" and inner[1] == "u0" and inner[2] <= 64)
    base = inner[2]
    check(op(outer.stop) == "field" and s.small_bounds(outer.stop[1])[1] <= 1000000)
    end = outer.stop if outer.inclusive else diff(outer.stop, 1)
    lo, hi = limit(s, end)
    check(0 <= lo <= hi < 2**62)
    for guard in reversed(write.guards):
        score = ite(guard, score, 0)
    expr = subst(score, {("%", "u1", base): "digit"})
    check(not depends(expr, {"u0", "u1", "i", "take", "prev", "first"}))
    check(not any(op(t) == "item" for t in walk(expr)))
    a, b = bounds(expr, s, 1, {"digit": (0, base - 1)})
    check(max(abs(a), abs(b)) * max(1, hi) * 64 < 1 << (31 if s.kind == "int" else 63))
    ir = Digits(outer.start, end, base, expr)
    mod = s.output.get("modulus", 0)
    code = f"""
    Answer solve(const Input& x){{
        long long n={cpp(end)},ans=0;
        // 各桁で、その桁の値が等しい整数を周期ごとにまとめる。先頭の 0 は除く。
        for(long long place=1;place<=n;){{
            long long high=(n/place)/{base},cur=(n/place)%{base},low=n%place;
            for(long long digit=0;digit<{base};++digit){{
                long long count=(high-(digit==0))*place;
                if(digit<cur)count+=place;
                if(digit==cur)count+=low+1;
                ans+=count*({cpp(expr)});
            }}
            if(place>n/{base})break;
            place*={base};
        }}
        return {f"(ans%{mod}+{mod})%{mod}" if mod else "ans"};
    }}"""
    return machine(
        s,
        ir,
        "flow-digits",
        "O(B log_B N)",
        base * hi.bit_length(),
        1,
        64,
        ["digit-local fold", "leading zeros excluded"],
        ["桁ごとの出現数"],
        code,
    )


def bits(e, idx):
    bit = ("&", (">>", "u0", idx), 1)
    return subst(e, {bit: "take", idx: "i"})


def binary(effects, s):
    """Lift choice-independent initializations and additive writes to parallel registers."""
    initial, body, write, how, score = reduction(effects, s)
    (mask,) = write.loops
    check(isinstance(mask, Domain) and mask.start in (0, 1) and mask.step == 1)
    upper = mask.stop
    excluded = [0] if mask.start else []
    if op(upper) == "-" and upper[2] in (1, 2):
        check(upper[2] - int(mask.inclusive) in (0, 1))
        if upper[2] > int(mask.inclusive):
            excluded.append(1)
        upper = upper[1]
    else:
        check(not mask.inclusive)
    check(not excluded or how in ("min", "max"))
    check(op(upper) == "<<" and upper[1] == 1 and op(upper[2]) == "field")
    n = upper[2]
    check(1 <= limit(s, n)[0] and s.small_bounds(n[1])[1] <= 16)
    full = Domain(0, n)
    seeds = {}
    deltas = {}
    combiners = {}
    flags = {}
    history = None
    for pos, e in enumerate(body):
        name = e.target
        check(e.loops[0] == mask)
        if e.action == "init":
            check(not e.guards and name not in seeds and invariant(e.rhs))
            if e.loops == (mask, full):
                check(history is None and e.rhs == 0)
                history = name
            else:
                check(e.loops == (mask,))
            seeds[name] = e.rhs
            continue
        check(name in seeds and len(e.loops) in (2, 3) and e.loops[1] == full)
        if len(e.loops) == 3:
            check(e.loops[2] == Domain("u1", n) and history is not None)
        idx = "u" + str(len(e.loops) - 1)
        if e.action == "=":
            check(seeds[name] == 1 and name not in deltas and e.rhs == 0 and e.guards and name != history)
            flags.setdefault(name, []).append((e, len(e.loops), pos))
            continue
        check(name not in flags and e.action in ("+=", "-=", "^=") and (name == history) == (idx == "u2"))
        term = bits(e.rhs, idx)
        if e.action == "-=":
            term = diff(0, term)
        for cond in reversed(e.guards):
            term = ite(bits(cond, idx), term, 0)
        check(not any(op(t) == "acc" or t in ("u0", "u1", "u2") for t in walk(term)))
        safe_items(term, s, Layer(0, n, limit(s, n)[1], "i", ()))
        combine = "^" if e.action == "^=" else "+"
        check(combiners.setdefault(name, combine) == combine)
        deltas[name] = term if name not in deltas else (combine, deltas[name], term)
    # Every failure flag must appear positively in the final conjunction.
    terminal = list(write.guards)
    if op(score) == "acc" and score[1] in flags:
        terminal.append(score)
        score = 1
    for f in flags:
        terminal.remove(("acc", f))
    ks = tuple(k for k in seeds if k not in flags and k != history)
    mapping = {("acc", k): f"r{i + 1}" for i, k in enumerate(ks)}
    if history is not None:
        check(combiners.get(history) == "+")
        check(not ks and how == "count" and score == 1 and not terminal and history in deltas)
        return suffix_relation(n, mask, body, flags, history, deltas[history])
    trans = []
    for failures in flags.values():
        for e, depth, pos in failures:
            check(depth == 2)
            replacements = {}
            for name, reg in ((k, mapping[("acc", k)]) for k in ks):
                if any(uses(v, ("acc", name)) for v in e.guards):
                    check(not any(t.target == name for t in body[pos + 1 :]))
                    replacements[("acc", name)] = (combiners.get(name, "+"), reg, deltas.get(name, 0))
            trans.append(subst(bits(complement(e.guards), "u1"), replacements))
    check(not any(uses(v, "u0") or uses(v, "u1") for v in [*trans, score, *terminal]))
    target = subst(score, mapping)
    for g in terminal:
        check(how == "count")
        target = ite(subst(g, mapping), target, 0)
    edges = []
    for bit in (0, 1):
        env = {"i": "r0", "take": bit}
        updates = []
        for k in ks:
            delta = simplify(deltas.get(k, 0), env)
            prev = mapping[("acc", k)]
            updates.append((combiners[k], prev, delta) if delta != 0 else prev)
        edges.append(Edge((("+", "r0", 1), *updates), tuple(simplify(g, env) for g in trans)))
    return Relation(
        (0, *(seeds[k] for k in ks)),
        tuple(edges),
        ("==", "r0", n),
        target,
        how,
        initial,
        registers=("position", *ks),
        excluded_constant_paths=tuple(excluded),
    )


def suffix_relation(n, mask, body, flags, h, delta):
    # All nonempty suffix sums extend by the same amount. Only extremes
    # can violate an interval bound, and appending the empty suffix resets it.
    bad = []
    tests = []
    for failures in flags.values():
        for e, depth, pos in failures:
            if depth == 2:
                t = bits(complement(e.guards), "u1")
                check(not any(op(t) == "acc" or t in ("u0", "u1") for t in walk(t)))
                tests.append(t)
            else:
                check(not any(a.target == h for a in body[pos + 1 :]))
                bad.append(e.guards)
    ((g,),) = bad
    check(op(g) in (">", ">=") and g[1] == ("abs", ("acc", h)) and invariant(g[2]))
    cap = diff(g[2], int(g[0] == ">="))
    edges = []
    for bit in (0, 1):
        env = {"i": "r0", "take": bit}
        step = simplify(delta, env)
        lo = ("min", 0, add("r1", step))
        hi = ("max", 0, add("r2", step))
        edges.append(
            Edge(
                (("+", "r0", 1), lo, hi),
                (*(simplify(g, env) for g in tests), (">=", lo, diff(0, cap)), ("<=", hi, cap)),
            )
        )
    return Relation(
        (0, 0, 0), tuple(edges), ("==", "r0", n), 1, "count", 0, registers=("position", "minimum", "maximum")
    )
