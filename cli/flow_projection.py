"""Backward closure of the integer linear forms observed by a guarded recurrence."""

from dataclasses import replace
from math import gcd, lcm

from choice_ir import add, bounds, diff, op, subst, terms, uses, walk
from continuations import check
from flow_ir import Edge, Relation, depends, expr


def scale(k, x):
    if k == 0:
        return 0
    if k == 1:
        return x
    if k == -1:
        return diff(0, x)
    if type(x) is int:
        return k * x
    return ("*", k, x)


def combination(row, terms):
    result = 0
    for k, x in zip(row, terms, strict=True):
        if k:
            result = add(result, scale(k, x))
    return result


def linear(t, coefficient, terms):
    """Expand just addition and integer scaling. Other subtrees are opaque atoms."""
    if type(t) is int:
        terms[1] = terms.get(1, 0) + coefficient * t
    elif op(t) in ("+", "-"):
        linear(t[1], coefficient, terms)
        linear(t[2], coefficient if t[0] == "+" else -coefficient, terms)
    elif op(t) == "*" and type(t[1]) is int:
        linear(t[2], coefficient * t[1], terms)
    elif op(t) == "*" and type(t[2]) is int:
        linear(t[1], coefficient * t[2], terms)
    else:
        terms[t] = terms.get(t, 0) + coefficient


class Forms:
    """Incremental integer elimination. A non-divisible pivot keeps its own row."""

    def __init__(self, keys, clock):
        self.keys = keys
        self.clock = clock
        self.rows = []
        self.pivots = []

    def coordinate(self, row):
        result = 0
        for j, (p, v) in enumerate(zip(self.pivots, self.rows, strict=True)):
            if row[p]:
                check(row[p] % v[p] == 0)
                k = row[p] // v[p]
                row = [a - k * b for a, b in zip(row, v, strict=True)]
                result = add(result, scale(k, f"r{j + 1}"))
        if any(row):
            check(len(self.rows) < len(self.keys) - 1)
            p = next(i for i, a in enumerate(row) if a)
            k = gcd(*row) * (1 if row[p] > 0 else -1)
            check(max(map(abs, row)) < 2**24)
            self.rows.append(tuple(a // k for a in row))
            self.pivots.append(p)
            result = add(result, scale(k, f"r{len(self.rows)}"))
        return result

    def read(self, t):
        if t is None:
            return None
        if t == self.clock:
            return "r0"
        if (
            op(t) in ("==", "!=", ">=", "<=", ">", "<")
            and depends(t[1], self.keys)
            and depends(t[2], self.keys)
        ):
            return (t[0], self.read(diff(t[1], t[2])), 0)
        if t in self.keys or op(t) in ("+", "-", "*"):
            atoms = {}
            linear(t, 1, atoms)
            row = [atoms.pop(k, 0) for k in self.keys]
            out = self.coordinate(row)
            for x, k in atoms.items():
                if k:
                    out = add(out, scale(k, self.atom(x)))
            return out
        return self.atom(t)

    def atom(self, t):
        if not depends(t, self.keys):
            return subst(t, {self.clock: "r0"})
        check(isinstance(t, tuple) and op(t) not in ("item", "field"))
        return (t[0], *(self.read(v) for v in t[1:]))


def project(ir, layer):
    """Compute the least set of forms closed under all transition pullbacks."""
    keys = tuple(ir.keys[j] for j in layer.active)
    check(len(keys) >= 2 and ir.controller is None and not ir.starts and not ir.excluded_constant_paths)
    check(all(not e.weight for e in ir.edges))
    forms = Forms(keys, ir.keys[layer.clock])
    output = forms.read(ir.payoff)
    pre = tuple(map(forms.read, ir.preconditions))
    accept = tuple(map(forms.read, ir.accept))
    boundary = forms.read(ir.boundary)
    dest = []
    guards = []
    domains = []
    for e in ir.edges:
        guards.append(tuple(map(forms.read, e.guards)))
        dest.append([forms.read(e.dest[layer.clock])])
        d = e.domain
        if d:
            d = replace(
                d,
                start=forms.read(d.start),
                stop=forms.read(d.stop),
                step=forms.read(d.step),
            )
        domains.append(d)
    # New reads can add further independent rows. Every successful addition
    # raises rank. A full-rank transformation is discarded.
    j = 0
    while j < len(forms.rows):
        row = forms.rows[j]
        for i, e in enumerate(ir.edges):
            dest[i].append(forms.read(combination(row, [e.dest[a] for a in layer.active])))
        j += 1
    check(j < len(keys))
    initial = [ir.initial[layer.clock]]
    for row in forms.rows:
        value = combination(row, [ir.initial[j] for j in layer.active])
        atoms = {}
        linear(value, 1, atoms)
        initial.append(combination(atoms.values(), atoms.keys()))
    edges = tuple(Edge(tuple(d), g, dom) for d, g, dom in zip(dest, guards, domains, strict=True))
    return Relation(
        tuple(initial),
        edges,
        boundary,
        output,
        ir.reduction,
        ir.default,
        pre,
        registers=(
            ir.registers[layer.clock],
            *(f"linear{j}" for j in range(len(forms.rows))),
        ),
        accept=accept,
        each=ir.each,
        empty=ir.empty,
    ), tuple(forms.rows)


def quotients(ir, s, l, xs, remaining, stats):
    """Find a small congruence of a nonnegative additive register.

    A key must respect every read, not just the observed final answers.
    For nonnegative increments min(x,B) and x mod B are closed under addition.
    """
    from choice_key import symbolic
    from continuations import Unsupported
    from flow_plan import invariant, lifted

    if ir.controller is not None or ir.starts or ir.excluded_constant_paths:
        return
    reads = (
        *ir.preconditions,
        *ir.accept,
        ir.payoff,
        *(g for e in ir.edges for g in e.guards),
    )
    if not any(op(t) in ("%", "<", "<=", ">", ">=", "==", "!=", "min") for v in reads for t in walk(v)):
        return
    try:
        import z3
    except ImportError:
        return
    edges = lifted(ir, l)
    # For a given layer, a difference of continuation values witnesses a
    # necessary distinction. The observations are never a proof of equality.
    traces = []
    for x in xs:
        remaining()
        states = {}
        try:
            ir.evaluate(x, s.output.get("modulus", 0), states.setdefault)
        except (
            Unsupported,
            RecursionError,
            ArithmeticError,
            LookupError,
            TypeError,
            ValueError,
        ):
            pass
        traces.append(states)

    def summarize(j):
        k = ir.keys[j]
        check(invariant(ir.initial[j]))
        lo, hi = bounds(ir.initial[j], s, l.n)
        check(lo >= 0)
        delta = 0
        for edge in edges:
            check(not edge.weight and not any(uses(edge.dest[t], k) for t in l.active if t != j))
            env = {}
            if edge.domain:
                d = edge.domain
                check(not any(uses(v, k) for v in (d.start, d.stop, d.step)))
                # A domain independent of the counter can still depend on
                # another register. Only bound it if the increment needs u.
                if uses(edge.dest[j], "u"):
                    outer = {
                        ir.keys[i]: (0, 1)
                        for i in l.active
                        if ir.initial[i] in (0, 1)
                        and all(
                            t.dest[i] in (0, 1)
                            or op(t.dest[i]) in ("==", "!=", "<", "<=", ">", ">=", "&&", "||", "!")
                            for t in edges
                        )
                    }
                    env["u"] = (bounds(d.start, s, l.n, outer)[0], bounds(d.stop, s, l.n, outer)[1])
            pieces = terms(edge.dest[j], "+")
            check(pieces.count(k) == 1)
            intervals = [bounds(t, s, l.n, env) for t in pieces if t != k]
            a, b = sum(lo for lo, _ in intervals), sum(hi for _, hi in intervals)
            check(a >= 0)
            delta = max(delta, b)
        upper = hi + delta * l.n
        check(upper < 2**62)
        tests = [e for e in reads if uses(e, k)]
        candidates = set()
        shared = {}
        solver = z3.Solver()
        solver.set(timeout=100)
        for e in tests:
            for t in walk(e):
                if op(t) in ("field", "item"):
                    check(not uses(t, k))
                    a, b = bounds(t, s, l.n)
                    v = shared.setdefault(t, z3.Int("input" + str(len(shared))))
                    solver.add(a <= v, v <= b)
                if isinstance(t, str) and t != k:
                    shared[t] = z3.Int("register_" + t)
                if op(t) in ("/", "%"):
                    check(invariant(t[2]) and bounds(t[2], s, l.n)[0] > 0)
                if (
                    op(t) in ("==", "!=", "<", "<=", ">", ">=", "min", "%")
                    and uses(t[1], k)
                    and invariant(t[2])
                ):
                    b = bounds(t[2], s, l.n)[1]
                    if op(t) == "%" and isinstance(t[2], int):
                        candidates.add((b - 1, "%"))
                    elif op(t) != "%":
                        candidates.add((b + int(op(t) in (">", "<=", "==", "!=")), "min"))
        if not candidates:
            return
        x, y = z3.Ints("before after")
        solver.add(x >= 0, y >= 0)
        solver.add(
            z3.Or(*(symbolic(t, {**shared, k: x}, z3) != symbolic(t, {**shared, k: y}, z3) for t in tests))
        )
        # Intersect an initial segment with all periodic tests. Past the
        # last threshold the least common period suffices for their product.
        start = max([0] + [cap for cap, kind in candidates if kind == "min"])
        period = lcm(*(cap + 1 for cap, kind in candidates if kind == "%"))
        if period > 1:
            candidates.add((start + period - 1, "periodic"))
        witnesses = []
        for cap, kind in sorted(candidates):
            if not 0 <= cap < upper:
                continue
            remaining()

            def key(v, kind=kind, cap=cap):
                if kind == "periodic":
                    return v if v < start else start + (v - start) % period
                return min(v, cap) if kind == "min" else v % (cap + 1)

            if any(key(a) == key(b) for a, b in witnesses):
                continue
            for trace in traces:
                table = {}
                for state, val in trace.items():
                    id = (*state[:j], key(state[j]), *state[j + 1 :])
                    prev, answer = table.setdefault(id, (state[j], val))
                    if val != answer:
                        witnesses.append((prev, state[j]))
                        break
                else:
                    continue
                break
            else:
                solver.push()
                if kind == "periodic":
                    solver.add(x >= start, y >= start, x % period == y % period)
                elif kind == "min":
                    solver.add(x >= cap, y >= cap)
                else:
                    solver.add(x % (cap + 1) == y % (cap + 1))
                result = solver.check()
                if result == z3.sat:
                    m = solver.model()
                    witnesses.append((m.eval(x).as_long(), m.eval(y).as_long()))
                solver.pop()
                if result != z3.unsat:
                    continue

                def compress(v, kind=kind, cap=cap):
                    z = v[j]
                    if kind == "periodic":
                        # min(z,start) + max(0,z-start)%period keeps interval
                        # analysis tight even when the original sum is huge.
                        reduced = add(
                            expr("min", z, start), expr("%", expr("max", 0, diff(z, start)), period)
                        )
                    else:
                        reduced = expr(kind, z, cap + int(kind == "%"))
                    return (*v[:j], reduced, *v[j + 1 :])

                reduced = replace(
                    ir,
                    initial=compress(ir.initial),
                    edges=tuple(replace(e, dest=compress(e.dest)) for e in ir.edges),
                )
                stats.setdefault("congruences", []).append(
                    {
                        "axis": j,
                        "kind": kind,
                        "states": cap + 1,
                        "witnesses": witnesses[:8],
                    }
                )
                yield {"min": "saturate", "%": "residue", "periodic": "periodic"}[kind], reduced
                return
        if witnesses:
            stats.setdefault("separators", []).extend(witnesses[:4])

    for j in l.active:
        try:
            yield from summarize(j)
        except (
            Unsupported,
            KeyError,
            IndexError,
            ValueError,
            TypeError,
            ArithmeticError,
            z3.Z3Exception,
        ):
            continue


def slack(ir, s, layer, goal, direction):
    """Rebase a counter around a required final rate, then trim impossible prefixes.

    For target floor((p*N+c)/d), every accepting path ends with d*counter-p*N
    in a short interval. Shortest distances on finite control states supply
    a potential making the change of this expression nonnegative on each step.
    """
    from flow_ir import increment, simplify
    from flow_plan import invariant, limit

    check(not ir.each and not ir.starts and not ir.controller and not ir.excluded_constant_paths)
    check(layer.pos == "i" and goal[0] == "==" and goal[1] in ir.keys)
    _, key, target = goal
    j = ir.keys.index(key)
    check(j in layer.active and ir.initial[j] == 0)
    check(not any(uses(t, key) for t in (ir.payoff, *ir.preconditions, *(g for g in ir.accept if g != goal))))
    u, d = target[1:] if op(target) == "/" else (target, 1)
    check(isinstance(d, int) and 1 <= d <= 1024 and invariant(u) and limit(s, u)[0] >= 0)
    atoms = {}
    linear(u, 1, atoms)
    p = atoms.pop(layer.size, 0)
    rest = combination(atoms.values(), atoms.keys())
    lo, hi = limit(s, rest)
    check(abs(p) <= 1024 and max(abs(lo), abs(hi)) < 2**50)
    bound = hi if direction == 1 else d - 1 - lo
    check(0 <= bound < layer.n)
    controls = [
        a
        for a in layer.active
        if a != j
        and isinstance(ir.initial[a], int)
        and all(isinstance(e.dest[a], int) or e.dest[a] == ir.keys[a] for e in ir.edges)
    ]
    keys = [ir.keys[a] for a in controls]
    start = tuple(ir.initial[a] for a in controls)
    increments = []
    for e in ir.edges:
        reads = [*e.guards, *(e.dest[a] for a in layer.active if a != j)]
        if e.domain:
            reads.extend((e.domain.start, e.domain.stop, e.domain.step))
        check(not e.weight and not any(uses(t, key) for t in reads))
        dx = increment(e.dest[j], key)
        check(not uses(dx, key))
        increments.append(scale(direction, diff(scale(d, dx), p)))
    # Ignore unknown guards, obtaining a supergraph of all legal transitions.
    nodes = [start]
    graph = []
    for q in nodes:
        env = dict(zip(keys, q))
        for e, delta in zip(ir.edges, increments):
            if any(not v for g in e.guards if isinstance(v := simplify(g, env), int)):
                continue
            dest = tuple(env.get(e.dest[a], e.dest[a]) for a in controls)
            if dest not in nodes:
                check(len(nodes) < 32)
                nodes.append(dest)
            weight = simplify(delta, env)
            a, b = bounds(weight, s, layer.n)
            check(max(abs(a), abs(b)) < 2**45)
            graph.append((q, dest, a))
    dist = {start: 0}
    for _ in nodes:
        changed = False
        for a, b, w in graph:
            if a in dist and (b not in dist or dist[a] + w < dist[b]):
                dist[b] = dist[a] + w
                changed = True
        if not changed:
            break
    else:
        # A negative cycle rules out monotone pruning in this direction.
        check(False)
    cap = bound - min(dist.values())
    check(0 <= cap < layer.n)

    def potential(v):
        out = 0
        for q, c in dist.items():
            if not c:
                continue
            tests = [expr("==", v[a], value) for a, value in zip(controls, q)]
            match = tests[0]
            for test in tests[1:]:
                match = expr("&&", match, test)
            out = expr("?", match, c, out)
        return out

    offset = potential(ir.keys)
    edges = []
    for e, delta in zip(ir.edges, increments):
        v = add(key, add(delta, diff(offset, potential(e.dest))))
        guards = (*e.guards, (">=", v, 0), ("<=", v, cap))
        edges.append(replace(e, guards=guards, dest=(*e.dest[:j], v, *e.dest[j + 1 :])))
    goal_value = diff(scale(direction, diff(scale(d, target), scale(p, layer.size))), offset)
    accept = tuple(("==", key, goal_value) if g == goal else g for g in ir.accept)
    names = list(ir.registers)
    names[j] = f"slack({names[j]})"
    return replace(ir, edges=tuple(edges), accept=accept, registers=tuple(names))
