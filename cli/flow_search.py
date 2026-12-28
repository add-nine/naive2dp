"""Explore equivalent representations of a recurrence before choosing storage."""

from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import count

from choice_ir import bounds, cpp, op, uses, walk
from continuations import Unsupported, check
from flow_constraints import Incidence, System, decompose, incidence
from flow_counts import (
    Binomial,
    PathSum,
    WeightedSum,
    path_sums,
    prefix,
    reflect,
    symmetric,
)
from flow_ir import Domain, Relation, depends, increment
from flow_memory import Neighbors, Relaxation, closure
from flow_permutation import Assignment
from flow_plan import invariant, lifted, limit, machine, order
from flow_projection import project, quotients, slack
from flow_ranges import increasing

MAX_DEPTH = 4
MAX_FORMS = 256
DISABLED = frozenset()


@dataclass(frozen=True)
class Form:
    ir: Relation
    # Aggregate at the end of a layer, then test the original readout.
    measure: int | None = None
    direction: str = ""
    thin: bool = False
    lookup: tuple = ()
    power: tuple = ()


def measures(form, layer):
    """For fixed other coordinates, characterize the preferred terminal value."""
    ir = form.ir
    if ir.reduction not in ("min", "max") or ir.controller is not None:
        return
    for j in layer.active:
        k = ir.keys[j]
        signs = set()
        if uses(ir.payoff, k):
            if not increasing(ir.payoff, k):
                continue
            signs.add(ir.reduction)
        for guard in (*ir.preconditions, *ir.accept):
            if not uses(guard, k):
                continue
            if op(guard) not in ("<", "<=", ">", ">="):
                break
            left, right = guard[1:]
            if uses(right, k) or not increasing(left, k):
                break
            signs.add("max" if guard[0][0] == ">" else "min")
        else:
            if len(signs) == 1:
                yield replace(form, measure=j, direction=next(iter(signs)))


def thin(form, layer):
    """One-step simulation: equal keys, ordered values imply ordered successors."""
    ir, j = form.ir, form.measure
    k = ir.keys[j]
    for edge in ir.edges:
        d = edge.domain
        reads = [*edge.guards, *(edge.dest[i] for i in layer.active if i != j)]
        if d:
            reads.extend((d.start, d.stop, d.step))
        check(not any(uses(v, k) for v in reads))
        check(increasing(edge.dest[j], k) and not edge.weight)
    return replace(form, thin=True)


def successor(form, layer, s):
    """A periodic equality filter gives a monotone successor on an unbounded line."""
    ir, j = form.ir, form.measure
    check(form.direction == "min" and layer.active == (j,) and not ir.starts)
    (edge,) = lifted(ir, layer)
    key = ir.keys[j]
    d = edge.domain
    check(d and d.start == key and d.step == 1 and not d.inclusive)
    period = increment(d.stop, key)
    check(op(period) == "field" and limit(s, period)[0] > 0)
    (test,) = edge.guards
    check(op(test) == "==" and not edge.weight)
    a, b = test[1:]
    if not uses(a, "u"):
        a, b = b, a
    check(op(a) == "item" and a[2] == ("%", "u", period))
    check(op(b) == "item" and b[2] == "i")
    for col, length in ((a[1], period), (b[1], layer.size)):
        f = s.fields[col]
        check(not f.get("offset") and not f.get("power_of_two") and ("field", f["length"]) == length)
        check(f["type"] == "string" or f["element"]["type"] in ("int", "int64"))
        bounds(("item", col, 0), s, 1)
    step = increment(edge.dest[j], "u")
    check(invariant(step) and limit(s, step)[0] >= 0 and invariant(ir.initial[j]))
    lo, hi = limit(s, ir.initial[j])
    top = hi + layer.n * (limit(s, period)[1] + limit(s, step)[1])
    check(0 <= lo and top < 2**62)
    return replace(form, lookup=(a[1], b[1], period, top))


def repeat(form, l, s):
    """Factor an autonomous transition into its destination and additive reward."""
    ir, j = form.ir, form.measure
    check(form.thin and len(l.active) == 2 and not ir.preconditions and l.pos == "i")
    (p,) = [i for i in l.active if i != j]
    key, score = ir.keys[p], ir.keys[j]
    check(ir.payoff == score and ir.initial[j] == 0 and invariant(ir.default))
    (edge,) = ir.edges
    check(not edge.guards and not edge.domain and not edge.weight)
    dest, delta = edge.dest[p], increment(edge.dest[j], score)
    check(not depends(delta, (ir.keys[l.clock], score)))
    check(not depends(dest, (ir.keys[l.clock], score)))
    if ir.each:
        clock = ir.keys[l.clock]
        check(ir.accept in ((), (clock,), (("!=", clock, 0),), ((">", clock, 0),)))
    else:
        check(not ir.accept)
    # Infer a closed finite domain for the action, including array reads.
    if ir.starts:
        n = ir.starts.stop
        check(ir.starts == Domain(0, n) and ir.initial[p] == "seed")
    else:
        check(ir.initial[p] == 0)
        name = next(t[1] for t in walk(dest) if op(t) == "item" and t[2] == key)
        n = ("field", s.fields[name]["length"])
    check(op(n) == "field")
    low, high = limit(s, n)
    check(1 <= low <= high < 2**30)
    env = {key: (0, high - 1)}

    def valid(t):
        if t == key:
            return True
        for c in s.domain.constraints:
            if c["kind"] != "permutation" or s.fields[c["array"]]["length"] != n[1]:
                continue
            ref = ("item", c["array"], key)
            if t == (("-", ref, c["base"]) if c["base"] else ref):
                return True
        a, b = bounds(t, s, high, env)
        return 0 <= a <= b < low

    for term in (dest, delta):
        for t in walk(term):
            check(op(t) not in ("cell", "lookup"))
            if op(t) == "item":
                f = s.fields[t[1]]
                check(f["length"] == n[1] and not f.get("offset") and not f.get("power_of_two"))
                check(valid(t[2]))
    check(valid(dest))
    check(max(map(abs, bounds(delta, s, high, env))) * max(l.n, 1) < 1 << (31 if s.kind == "int" else 62))
    return replace(form, power=(key, n, dest, delta))


def doubling(form, s, l):
    ir = form.ir
    key, n, dest, delta = form.power
    how = ir.reduction
    high = limit(s, n)[1]
    size = cpp(l.size)
    num = cpp(n)
    start = "n" if ir.starts else "1"
    # For an empty block, only a guard accepting length zero may contribute.
    init = f"{how}(ans,0LL)" if ir.each and not ir.accept else "ans"
    finish = "" if ir.each else f"for(auto v:score)ans={how}(ans,v);"
    update = f"ans={how}(ans,score[i]+step.best);" if ir.each else ""
    answer = f"ans=={cpp(ir.default)}?{cpp(ir.empty)}:ans" if ir.empty is not None else "ans"
    code = f"""
    Answer solve(const Input& x){{
        using I=long long;
        struct Block {{ int to; I sum,best; }};
        int n={num};
        I ans={cpp(ir.default)};
        ans={init};
        vector<Block> jumps(n),next(n);
        for(int {key}=0;{key}<n;++{key}){{
            I w={cpp(delta)};
            jumps[{key}]={{int({cpp(dest)}),w,w}};
        }}
        vector<int> pos({start});
        iota(pos.begin(),pos.end(),0);
        vector<I> score({start});
        // 同じ遷移を繰り返し、移動先・合計・途中の最適値をまとめる。
        for(I k={size};k;k>>=1){{
            if(k&1)for(int i=0;i<{start};++i){{
                auto step=jumps[pos[i]];
                {update}
                score[i]+=step.sum;
                pos[i]=step.to;
            }}
            if(k==1)break;
            for(int i=0;i<n;++i){{
                auto a=jumps[i],b=jumps[a.to];
                next[i]={{b.to,a.sum+b.sum,{how}(a.best,a.sum+b.best)}};
            }}
            jumps.swap(next);
        }}
        {finish}
        return {answer};
    }}"""
    return machine(
        s,
        ir,
        "flow-power",
        "O(S log(N+1))",
        high * (3 + 12 * l.n.bit_length()),
        4 * high,
        64 * high,
        ["closed index domain", "associative prefix extrema"],
        ["位置ごとの移動先・合計・途中の最適値"],
        code,
    )


def expand(form, s, l, xs, remaining, stats):
    if isinstance(form, System):
        yield "difference" if len(form.changes) == 1 else "balance", lambda: incidence(form, s)
        return
    if isinstance(form, Incidence):
        yield "components", lambda: decompose(form, s)
        return
    if isinstance(form, Relaxation):
        yield "closure", lambda: closure(form, s)
        return
    if isinstance(form, Neighbors):
        if not form.ir.radius:
            yield "support", form.restrict
        return
    if isinstance(form, Assignment):
        yield "symmetry", lambda: symmetric(form, s)
        return
    if isinstance(form, Binomial):
        yield "binomial", lambda: WeightedSum((form,))
        return
    if isinstance(form, PathSum):
        if form.boundary:
            yield "reflect", lambda: reflect(form)
        else:
            yield "prefix", lambda: prefix(form)
        return
    if not isinstance(form, Form) or form.power:
        return
    ir = form.ir
    if ir.reduction == "count":
        yield "commute", lambda: path_sums(ir, s)
    if l is None:
        return
    if form.thin:
        yield "power", lambda: repeat(form, l, s)
    elif form.measure is not None:
        if not form.lookup:
            yield "dominance", lambda: thin(form, l)
            yield "index", lambda: successor(form, l, s)
        else:
            # The first match is nondecreasing in the start and the
            # destination adds a fixed nonnegative offset to that match.
            yield "dominance", lambda: replace(form, thin=True)
    else:
        yield "linear", lambda: project(ir, l)
        for g in ir.accept:
            if op(g) == "==":
                for sign in (1, -1):
                    yield "slack", lambda g=g, sign=sign: Form(slack(ir, s, l, g, sign))
        for kind, reduced in quotients(ir, s, l, xs, remaining, stats):
            yield kind, lambda eq=reduced: Form(eq)
        for candidate in measures(form, l):
            if ir.keys[candidate.measure] != ir.payoff:
                yield "dual", lambda c=candidate: c
            else:
                yield "objective", lambda c=candidate: c


def explore(root, s, remaining, depth=None, disabled=None, stats=None, xs=()):
    """Admit oversized intermediate forms. Charge only mathematical rewrites."""
    depth = MAX_DEPTH if depth is None else depth
    disabled = DISABLED if disabled is None else disabled
    serial = count()
    queue = []
    seen = {}
    stats = {} if stats is None else stats

    def push(form, path, rows):
        if seen.get(form, depth + 1) <= len(path) or len(seen) >= MAX_FORMS:
            return
        layer = None
        if isinstance(form, Form):
            try:
                layer = order(form.ir, s)
            except Unsupported:
                pass
        axes = len(layer.active) - int(form.thin) if layer else 0
        cost = (layer.n.bit_length() if form.power else layer.n) if layer else 0
        heappush(queue, (axes, cost, len(path), next(serial), form, path, rows, layer))
        seen[form] = len(path)

    push(Form(root) if isinstance(root, Relation) else root, (), ())
    while queue:
        remaining()
        _, _, _, _, form, path, rows, layer = heappop(queue)
        if seen[form] < len(path):
            continue
        stats["forms"] = stats.get("forms", 0) + 1
        yield form, layer, path, rows
        for name, rule in expand(form, s, layer, xs, remaining, stats):
            if (
                (name == "linear" and rows)
                or name in disabled
                or (len(path) >= depth and name != "objective")
            ):
                continue
            try:
                child = rule()
                projection = rows
                if name == "linear":
                    new, projection = child
                    child = Form(new)
                push(child, path if name == "objective" else (*path, name), projection)
            except (
                Unsupported,
                KeyError,
                StopIteration,
                ValueError,
                TypeError,
                IndexError,
                ArithmeticError,
            ):
                continue
