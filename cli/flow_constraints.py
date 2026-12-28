"""Compile independent finite choices subject to simultaneous array equalities."""

from dataclasses import dataclass
from itertools import product

from choice_ir import add, bounds, cpp, diff, negate, op, subst, uses, value
from continuations import check
from flow_ir import Domain, increment
from flow_plan import Layer, limit, machine, safe_items


@dataclass(frozen=True)
class Change:
    index: object
    delta: int
    loop: Domain | None


@dataclass(frozen=True)
class System:
    length: str
    initial: str
    target: str
    modulus: int
    changes: tuple
    cost: object
    reduction: str
    default: int
    empty: int | None

    def evaluate(self, x, mod):
        """Join two partial assignments by their full effect on the array."""
        n, m = x[self.length], self.modulus
        check(0 < n <= 32 and m ** ((n + 1) // 2) * n <= 400000)
        need = tuple((b - a) % m for a, b in zip(x[self.initial], x[self.target], strict=True))
        columns = []
        for i in range(n):
            col = [0] * n
            for change in self.changes:
                js = change.loop.values(x, {"i": i}) if change.loop else (0,)
                check(len(js) <= 10000)
                for j in js:
                    pos = value(change.index, x, {"i": i, "j": j})
                    check(0 <= pos < n)
                    col[pos] += change.delta
            columns.append((col, [value(self.cost, x, {"i": i, "u": u}) for u in range(m)]))

        def assignments(items):
            for choices in product(range(m), repeat=len(items)):
                out = [0] * n
                total = 0
                for u, (col, fees) in zip(choices, items):
                    total += fees[u]
                    for i, v in enumerate(col):
                        out[i] += u * v
                yield tuple(v % m for v in out), total

        better = min if self.reduction == "min" else max
        left = {}
        for key, v in assignments(columns[: n // 2]):
            left[key] = better(left.get(key, v), v)
        best = self.default
        for key, v in assignments(columns[n // 2 :]):
            match = tuple((a - b) % m for a, b in zip(need, key))
            if match in left:
                best = better(best, left[match] + v)
        return self.empty if self.empty is not None and best == self.default else best


def constraints(reader, names, initial, result, default, empty):
    """A complete orbit of translations restores the captured array at each call."""
    ((name, start),) = reader.copies.items()
    fields = reader.s.fields
    length = fields[start]["length"]
    n = ("field", length)
    check(reader.s.kind in ("int", "int64") and len(names) == 2 and initial == (0, 0))
    check(type(default) is int and -(1 << 63) <= default < 1 << 63)
    answer_bits = 31 if reader.s.kind == "int" else 63
    failure = default if empty is None else empty
    check(-(1 << answer_bits) <= failure < 1 << answer_bits)
    terminal, call, *updates = reader.effects
    check(terminal.target == result and terminal.action == "=" and not terminal.loops)
    how = op(terminal.rhs)
    check(how in ("min", "max") and set(terminal.rhs[1:]) == {("acc", result), "r1"})
    stop, test = terminal.guards
    check(op(stop) in ("==", ">=") and stop[1:] == ("r0", n))
    ref = ("copy", name)
    check(op(test) == "==" and ref in test[1:])
    target = test[1] if test[2] == ref else test[2]
    check(op(target) == "column")
    target = target[1]
    check(call.target == "call" and call.guards == (negate(stop),) and updates)
    (options,) = call.loops
    check(
        isinstance(options, Domain) and options.start == 0 and options.step == 1 and type(options.stop) is int
    )
    m = options.stop + int(options.inclusive)
    check(2 <= m <= 64)
    for key in (start, target):
        f = fields[key]
        check(f["length"] == length and not f.get("offset") and not f.get("power_of_two"))
        check(f["element"]["type"] in ("int", "int64"))
    lo = fields[start]["element"]["min"]
    hi = lo + m - 1
    check(0 <= lo <= hi < 2**31 and fields[start]["element"]["max"] <= hi)
    check(lo <= fields[target]["element"]["min"] <= fields[target]["element"]["max"] <= hi)
    _, clock, total = call.rhs
    check(clock == ("+", "r0", 1))
    cost = subst(increment(total, "r1"), {"r0": "i", "u0": "u"})
    layer = Layer(0, n, limit(reader.s, n)[1], "i", ())
    safe_items(cost, reader.s, layer)
    a, b = bounds(cost, reader.s, layer.n, {"u": (0, m - 1)})
    check(max(abs(a), abs(b)) * layer.n < 1 << (30 if reader.s.kind == "int" else 62))
    changes = []
    for effect in updates:
        check(effect.guards == call.guards and effect.loops[:1] == call.loops and len(effect.loops) <= 2)
        check(effect.target[:2] == ("lookup", ref) and effect.action == "=")
        # Evaluate the entire alphabet, including wraparound, rather than
        # matching one spelling of a modular increment.
        table = [value(subst(effect.rhs, {effect.target: v}), {}, {}) for v in range(lo, hi + 1)]
        delta = table[0] - lo
        check(0 <= delta < m and all(y == lo + (j + delta) % m for j, y in enumerate(table)))
        loop = None
        if len(effect.loops) == 2:
            d = effect.loops[1]
            check(isinstance(d, Domain) and d.step == 1)
            loop = Domain(subst(d.start, {"r0": "i"}), subst(d.stop, {"r0": "i"}), 1, d.inclusive)
        changes.append(Change(subst(effect.target[2], {"r0": "i", "u1": "j"}), delta, loop))
    return System(length, start, target, m, tuple(changes), cost, how, default, empty)


@dataclass(frozen=True)
class Incidence:
    """An outgoing edge per variable and, optionally, one remaining linear constraint."""

    system: System
    endpoint: object
    coefficient: int
    width: object | None = None


def permutation(ir, t, s):
    return any(
        c["kind"] == "permutation"
        and s.fields[c["array"]]["length"] == ir.length
        and t == diff(("item", c["array"], "i"), c["base"])
        for c in s.domain.constraints
    )


def incidence(ir, s):
    """Two opposite coefficients give a flow balance. Difference contiguous supports first."""
    n = ("field", ir.length)
    low, high = limit(s, n)
    check(1 <= low <= high < 2**30)
    layer = Layer(0, n, high, "i", ())
    m = ir.modulus
    if len(ir.changes) == 1:
        (edit,) = ir.changes
        d = edit.loop
        if d is None:
            check(edit.index == "i")
            width = 1
        else:
            end = add(d.stop, int(d.inclusive))
            if d.start == 0:
                check(edit.index in (("%", ("+", "i", "j"), n), ("%", ("+", "j", "i"), n)))
                width = end
            else:
                check(d.start == "i" and edit.index in (("%", "j", n), "j"))
                if edit.index == "j":
                    check(end == n or (op(end) == "min" and n in end[1:]))
                width = diff(end, "i")
        safe_items(width, s, layer)
        a, b = bounds(width, s, high)
        check(max(abs(a), abs(b)) + high < 2**31)
        if a < 0:
            width = ("max", 0, width)
        return Incidence(ir, ("%", add("i", width), n), edit.delta, width)
    first, second = ir.changes
    check(not first.loop and not second.loop and (first.delta + second.delta) % m == 0)
    if second.index == "i":
        first, second = second, first
    check(first.index == "i")
    t = second.index
    safe_items(t, s, layer)
    a, b = bounds(t, s, high)
    check(a >= 0 and (b < low or (op(t) == "%" and t[2] == n) or permutation(ir, t, s)))
    return Incidence(ir, t, first.delta)


@dataclass(frozen=True)
class Groups:
    graph: Incidence
    size: int
    states: int
    cycles_only: bool


def decompose(graph, s):
    """Eliminate forced variables, then leave one free choice per cycle."""
    m = graph.system.modulus
    # A uniform rotation, like a declared permutation, has no trees to peel.
    cycles_only = (
        not uses(graph.width, "i")
        if graph.width is not None
        else permutation(graph.system, graph.endpoint, s)
    )
    return Groups(
        graph, s.fields[graph.system.length]["max"], m if graph.width is not None else 1, cycles_only
    )


def min_cost(groups, s):
    from flow_table import accumulate, missing, residue_fold

    graph = groups.graph
    ir = graph.system
    m, how = ir.modulus, ir.reduction
    n = groups.size
    fail = cpp(ir.default if ir.empty is None else ir.empty)
    nil = missing(how)
    diff_rhs = setup = residual = adjust = shifts = init = ""
    combine = f"""
        auto best=*{how}_element(costs.begin(),costs.end());
        if(best=={nil})return {fail};
        fixed+=best;"""
    answer = "fixed"
    if graph.width is not None:
        diff_rhs = """
        // 隣同士の差を取ると区間の両端だけが残る。位置 0 の式も一つ保存する。
        target=need[0];
        int last=need.back();
        for(int i=n-1;i>0;--i)need[i]=(need[i]-need[i-1]+M)%M;
        need[0]=(need[0]-last+M)%M;"""
        setup = f"""
        // 区間に位置 0 が何回含まれるかを数える。
        long long width={cpp(graph.width)};
        weight[i]=width?((i+width-1)/n+(i==0))%M:0;"""
        residual = "vector<int> weight(n); int target=0;"
        adjust = "target=(target+M-weight[i]*need[i]%M)%M;"
        shifts = """
                shift=(shift+weight[i]*offset)%M;
                step=(step+weight[i])%M;"""
        init = f"""
        array<long long,{groups.states}> dp;
        dp.fill({nil});
        dp[0]=fixed;
        {residue_fold(how, groups.states)}
        """
        combine = "combine(costs,shift,step);"
        answer = "dp[target]"
    peel = (
        ""
        if groups.cycles_only
        else f"""
        // 入ってくる辺がなければ、出ていく量が一意に決まる。
        queue<int> ready;
        for(int i=0;i<n;++i)if(!degree[i])ready.push(i);
        while(!ready.empty()){{
            int i=ready.front();
            ready.pop();
            auto fee=prices(i)[need[i]];
            if(fee=={nil})return {fail};
            fixed+=fee;
            {adjust}
            int j=to[i];
            need[j]=(need[j]+need[i])%M;
            if(!--degree[j])ready.push(j);
        }}
    """
    )
    body = f"""
    Answer solve(const Input& x){{
        const int n=x.{ir.length};
        constexpr int M={m};
        vector<int> need(n),to(n),degree(n,{int(groups.cycles_only)});
        {residual}
        for(int i=0;i<n;++i){{
            need[i]=(x.{ir.target}[i]-x.{ir.initial}[i]+M)%M;
            to[i]={cpp(graph.endpoint)};
            {"" if groups.cycles_only else "++degree[to[i]];"}
            {setup}
        }}
        {diff_rhs}
        // 各操作で生じる増減ごとに、必要な費用をまとめる。
        auto prices=[&](int i){{
            array<long long,M> fee;
            fee.fill({nil});
            for(long long u=0;u<M;++u){{
                int v=u*{graph.coefficient}%M;
                {accumulate(how, "fee[v]", cpp(ir.cost))}
            }}
            return fee;
        }};
        long long fixed=0;
        {peel}
        {init}
        // 閉路では直前の量を一つ仮定すると、残りを順に確定できる。
        for(int start=0;start<n;++start)if(degree[start]){{
            array<long long,M> costs{{}};
            int i=start, offset=0;
            {"int shift=0,step=0;" if shifts else ""}
            do{{
                degree[i]=0;
                offset=(offset+need[i])%M;
                auto fee=prices(i);
                for(int t=0;t<M;++t){{
                    auto extra=fee[(t+offset)%M];
                    if(extra=={nil})costs[t]={nil};
                    else if(costs[t]!={nil})costs[t]+=extra;
                }}
                {shifts}
                i=to[i];
            }}while(i!=start);
            if(offset)return {fail};
            {combine}
        }}
        auto ans={how}<long long>({answer},{cpp(ir.default)});
        return ans=={cpp(ir.default)}?{fail}:ans;
    }}
    """
    return machine(
        s,
        ir,
        "flow-balance",
        "O(N M + C M S)",
        n * (22 + 4 * m + 3 * m * groups.states),
        5 * n + 4 * m,
        24 * n + 64 * m,
        [
            "full orbit restores array",
            "one outgoing edge per coordinate",
            "cycle consistency",
            "permutation" if groups.cycles_only else "eliminate leaves",
            "single residual congruence" if graph.width is not None else "independent components",
        ],
        [f"選択肢 {m} 通り", f"集約後の余り {groups.states} 通り"],
        body,
    )
