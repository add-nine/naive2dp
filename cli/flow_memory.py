"""Lower exhaustive sweeps of a mutable array to guarded min-plus edges."""

from dataclasses import dataclass, replace
from itertools import product
from math import prod

from choice_ir import bounds, cpp, op, uses, value, walk
from continuations import check
from flow_ir import Domain, increment
from flow_plan import invariant, limit, machine


@dataclass(frozen=True)
class Relaxation:
    shape: tuple
    start: tuple
    end: tuple
    guards: tuple
    cost: object
    infinity: int
    empty: int
    radius: tuple = ()

    @property
    def source(self):
        return tuple(f"u{i + 1}" for i in range(len(self.shape)))

    @property
    def dest(self):
        return tuple(f"u{i + 1 + len(self.shape)}" for i in range(len(self.shape)))

    def evaluate(self, x, mod):
        get = lambda ts: tuple(value(t, x, {}) for t in ts)
        shape = get(self.shape)
        check(prod(shape) ** 3 <= 350000)
        vertices = list(product(*(range(n) for n in shape)))
        d = {get(self.start): 0}
        for _ in vertices:
            changed = False
            for u in vertices:
                if u not in d:
                    continue
                env = dict(zip(self.source, u))
                for v in vertices:
                    env.update(zip(self.dest, v))
                    if all(value(g, x, env) for g in self.guards):
                        alt = d[u] + value(self.cost, x, env)
                        if alt < d.get(v, self.infinity):
                            changed = True
                            d[v] = alt
            if not changed:
                break
        return d.get(get(self.end), self.empty)


def memory(tables, effects):
    ((name, (shape, inf)),) = tables.items()
    init, step, out = effects
    check(len(shape) in (1, 2) and all(op(n) == "field" for n in shape))
    check(type(inf) is int and 0 < inf < 2**63)
    check(
        not init.loops
        and not init.guards
        and init.rhs == 0
        and out.target == "return"
        and not out.guards
        and not out.loops
    )
    check(init.action == step.action == "=")

    def coords(ref):
        result = []
        for _ in shape:
            check(op(ref) == "lookup")
            result.append(ref[2])
            ref = ref[1]
        check(ref == ("table", name))
        return tuple(reversed(result))

    ref = out.rhs
    empty = inf
    if op(ref) == "?":
        test, empty, ref = ref[1:]
        check(test == ("==", ref, inf) and type(empty) is int)
    check(op(step.rhs) == "min" and step.target in step.rhs[1:])
    alt = step.rhs[1] if step.rhs[2] == step.target else step.rhs[2]
    read = next(t for t in walk(alt) if op(t) == "lookup")
    cost = increment(alt, read)
    guards = tuple(g for g in step.guards if g != ("!=", read, inf))
    check(len(guards) < len(step.guards))
    size = shape[0] if len(shape) == 1 else ("*", *shape)
    check(step.loops == tuple(Domain(0, n) for n in (size, *shape, *shape)))
    ir = Relaxation(shape, coords(init.target), coords(ref), guards, cost, inf, empty)
    check(coords(read) == ir.source and coords(step.target) == ir.dest)
    check(
        all(
            not uses(e, "u0") and not any(op(t) in ("acc", "lookup", "child") for t in walk(e))
            for e in (*guards, cost)
        )
    )
    return ir


def closure(ir, s):
    """Bound the support of each edge coordinate from necessary inequalities."""
    sizes = [limit(s, n)[1] for n in ir.shape]
    check(all(1 <= limit(s, n)[0] for n in ir.shape))
    env = {k: (0, n - 1) for k, n in zip(ir.source + ir.dest, sizes * 2)}
    radius = [n - 1 for n in sizes]

    def restrict(t, r):
        if op(t) in ("+", "max") and all(bounds(v, s, 1, env)[0] >= 0 for v in t[1:]):
            for v in t[1:]:
                restrict(v, r)
        elif op(t) == "abs" and op(t[1]) == "-":
            for j, pair in enumerate(zip(ir.source, ir.dest)):
                if set(t[1][1:]) == set(pair):
                    radius[j] = min(radius[j], r)

    for e in (*ir.guards, ir.cost):
        bounds(e, s, 1, env)
        for t in walk(e):
            if op(t) in ("cell", "item"):
                f = s.fields[t[1]]
                check(not f.get("offset") and not f.get("power_of_two"))
                check(t[2:] in (ir.source, ir.dest) and ir.shape[0] == ("field", f["length"]))
                if op(t) == "cell":
                    check(
                        f["element"]["type"] == "string" and ir.shape[1] == ("field", f["element"]["length"])
                    )
        if op(e) in ("<", "<=") and e in ir.guards and invariant(e[2]):
            restrict(e[1], limit(s, e[2])[1] - int(e[0] == "<"))
    check(min(radius) >= 0)
    for pos in (ir.start, ir.end):
        for idx, dim in zip(pos, ir.shape):
            check(invariant(idx) and limit(s, idx)[0] >= 0)
            if limit(s, idx)[1] < limit(s, dim)[0]:
                continue
            check(op(idx) == "-" and idx[2] == 1 and op(idx[1]) == "field")
            check(
                idx[1] == dim
                or any(
                    c["kind"] == "bound" and (c["left"], c["right"]) == (idx[1][1], dim[1])
                    for c in s.domain.constraints
                )
            )
    lo, hi = bounds(ir.cost, s, 1, env)
    check(0 <= lo <= hi <= 1 and prod(sizes) < min(ir.infinity, 2**31))
    check(s.kind in ("int", "int64"))
    return Neighbors(ir, tuple(sizes), tuple(radius))


@dataclass(frozen=True)
class Neighbors:
    ir: Relaxation
    sizes: tuple
    support: tuple

    def restrict(self):
        check(any(r < n - 1 for r, n in zip(self.support, self.sizes)))
        return replace(self, ir=replace(self.ir, radius=self.support))


def worklist(graph, s):
    ir, sizes = graph.ir, graph.sizes
    radius = ir.radius or tuple(n - 1 for n in sizes)
    count = prod(sizes)
    degree = prod(min(2 * r + 1, n) for r, n in zip(radius, sizes))
    dims = list(map(cpp, ir.shape))

    def encode(indices):
        a, *rest = indices
        return a if not rest else f"(({a})*{dims[1]}+({rest[0]}))"

    decode = "int u1=id;"
    if len(dims) > 1:
        decode = f"int u1=id/{dims[1]},u2=id%{dims[1]};"
    loops = "".join(
        f"for(int {v}=max(0,{u}-{r});{v}<=min({n}-1,{u}+{r}LL);++{v})"
        for u, v, n, r in zip(ir.source, ir.dest, dims, radius)
    )
    test = " && ".join(map(cpp, ir.guards)) or "true"
    code = f"""
    Answer solve(const Input& x){{
        int n={"*".join(dims)}, start={encode(list(map(cpp, ir.start)))};
        vector<int> dist(n,INT_MAX);
        vector<char> done(n);
        deque<int> q{{start}};
        dist[start]=0;
        // 費用が 0 の遷移を先に処理し、距離が確定した点から一度ずつ更新する。
        while(!q.empty()){{
            int id=q.front();
            q.pop_front();
            if(done[id])continue;
            done[id]=true;
            {decode}
            {loops}{{
                if(!({test}))continue;
                int v={encode(ir.dest)},w={cpp(ir.cost)};
                if(dist[v]<=dist[id]+w)continue;
                dist[v]=dist[id]+w;
                if(w)q.push_back(v);
                else q.push_front(v);
            }}
        }}
        int ans=dist[{encode(list(map(cpp, ir.end)))}];
        return ans==INT_MAX?{cpp(ir.empty)}:ans;
    }}"""
    return machine(
        s,
        ir,
        "flow-worklist",
        "O(V D)",
        count * (4 + degree * 8),
        count * 3,
        count * 32,
        ["complete relaxation sweeps", "binary nonnegative weights"],
        ["各位置への最小費用"],
        code,
    )
