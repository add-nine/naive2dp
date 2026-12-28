"""Remove independent choices by counting their multiplicities."""

from dataclasses import dataclass
from math import isqrt

from choice_ir import add, cpp, diff, negate, op, terms
from continuations import check
from flow_ir import increment
from flow_plan import invariant, limit, machine


@dataclass(frozen=True)
class Binomial:
    # Sum C(n, k) * weight(k) on an inclusive interval.
    n: object
    lower: object
    upper: object
    weight: str = "unit"
    sign: int = 1


@dataclass(frozen=True)
class PathSum:
    ranges: tuple
    # Distances to a forbidden half-plane at the start and end.
    boundary: tuple = ()


@dataclass(frozen=True)
class WeightedSum:
    rows: tuple
    guards: tuple = ()


def path_sums(ir, s):
    """Commute independent unit steps. Endpoints have binomial multiplicity."""
    check(ir.reduction == "count" and not ir.starts)
    check(not ir.excluded_constant_paths and not ir.controller and ir.default == 0)
    check(len(ir.keys) == len(ir.edges) == 2 and all(not e.domain and not e.weight for e in ir.edges))
    steps = {tuple(increment(d, k) for d, k in zip(e.dest, ir.keys, strict=True)): e for e in ir.edges}
    check(steps.keys() == {(0, 1), (1, 0)})
    if not ir.each:
        return endpoint(ir, s, (steps[1, 0], steps[0, 1]))
    check(
        not ir.preconditions and ir.accept == (negate(ir.boundary),) and not any(e.guards for e in ir.edges)
    )
    low = list(ir.initial)
    high = [None, None]
    check(all(invariant(t) and 0 <= limit(s, t)[0] <= limit(s, t)[1] < 2**60 for t in low))
    for g in terms(ir.boundary, "||"):
        check(op(g) in (">", ">=") and invariant(g[2]))
        j = ir.keys.index(g[1])
        v = diff(g[2], int(g[0] == ">="))
        high[j] = v if high[j] is None else ("min", high[j], v)
    check(None not in high)
    for g in terms(ir.payoff, "&&"):
        if g == 1:
            continue
        check(op(g) in (">", ">=", "<", "<=", "==") and invariant(g[2]))
        j = ir.keys.index(g[1])
        if g[0][0] in ">=":
            low[j] = ("max", low[j], add(g[2], int(g[0] == ">")))
        if g[0][0] in "<=":
            high[j] = ("min", high[j], diff(g[2], int(g[0] == "<")))
    # Summing C(u+v,u) up to both endpoints gives C(u+v+2,u+1)-1.
    ranges = []
    for a, b, start in zip(low, high, ir.initial, strict=True):
        u, v = diff(a, start), diff(b, start)
        check(all(max(map(abs, limit(s, t))) < 2**60 for t in (u, v)))
        ranges.append((u, v))
    return PathSum(tuple(ranges))


def endpoint(ir, s, edges):
    """Recover the number of each action from a required final state."""
    from flow_projection import combination, linear

    check(ir.payoff == 1 and not ir.accept)
    end = {}
    for op_, k, t in terms(ir.boundary, "&&"):
        check(op_ == "==" and k in ir.keys and k not in end)
        end[k] = t
    ranges = []
    for k, a, e in zip(ir.keys, ir.initial, edges):
        b = end[k]
        check(e.guards == (("<", k, b),))
        check(invariant(a) and invariant(b) and 0 <= limit(s, a)[0] and limit(s, b)[1] < 2**55)
        n = diff(b, a)
        ranges.append((n, n))
    if not ir.preconditions:
        return PathSum(tuple(ranges))
    # Measure signed distance to a single linear boundary. Reflection
    # requires that one move increases it by one and the other decreases it.
    (g,) = ir.preconditions
    cmp, a, b = g
    check(cmp in ("<", "<=", ">", ">="))
    expr = diff(b, a) if cmp.startswith("<") else diff(a, b)
    atoms = {}
    linear(expr, 1, atoms)
    signs = [atoms.pop(k, 0) for k in ir.keys]
    check(sorted(signs) == [-1, 1])
    offset = diff(combination(atoms.values(), atoms.keys()), int(len(cmp) == 1))
    check(invariant(offset) and max(map(abs, limit(s, offset))) < 2**55)

    def height(values):
        return add(offset, combination(signs, values))

    if signs[0] > 0:
        ranges.reverse()
    return PathSum(tuple(ranges), (height(ir.initial), height([end[k] for k in ir.keys])))


def reflect(box):
    """Pair paths that hit height -1 by exchanging both steps up to that hit."""
    (a, _), (b, _) = box.ranges
    start, end = box.boundary
    n = add(a, b)
    crossed = diff(diff(a, start), 1)
    return WeightedSum(
        (Binomial(n, a, a), Binomial(n, crossed, crossed, sign=-1)),
        tuple((">=", v, 0) for v in (start, end, a, b)),
    )


def symmetric(ir, s):
    """If the cost matrix distinguishes only a matching, forget the labels."""
    check(not ir.fixed and not ir.start and not ir.edges and ir.how == "count" and ir.test == 1)
    check(op(ir.cost) in ("==", "!="))
    check(set(ir.cost[1:]) == {"next_value", add("i", ir.base)})
    n = ("field", ir.length)
    lo, hi = 0, n
    for test in ir.accept:
        cmp, a, b = test
        check(a == "score" and cmp in ("<", "<=", ">", ">=", "==") and invariant(b))
        if op(ir.cost) == "==":
            b = diff(n, b)
            cmp = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}[cmp]
        if cmp[0] in ">=":
            lo = ("max", lo, add(b, int(cmp == ">")))
        if cmp[0] in "<=":
            hi = ("min", hi, diff(b, int(cmp == "<")))
    limit(s, lo)
    limit(s, hi)
    return Binomial(n, lo, hi, "derangements")


def prefix(box):
    (a, b), (c, d) = box.ranges
    if a == b and c == d:
        return WeightedSum((Binomial(add(a, c), a, a),), ((">=", a, 0), (">=", c, 0)))
    rows = []
    # Apply Pascal's identity twice. The constant term cancels by inclusion-exclusion.
    for i, u in enumerate((b, diff(a, 1))):
        for j, v in enumerate((d, diff(c, 1))):
            k = add(("min", u, v), 1)
            rows.append(Binomial(add(add(u, v), 2), k, k, sign=(-1) ** (i + j)))
    return WeightedSum(tuple(rows), (("<=", a, b), ("<=", c, d)))


def binomial_plan(ir, s):
    mod = s.output.get("modulus")
    check(mod and 2 <= mod < 2**31 and all(mod % i for i in range(2, isqrt(mod) + 1)))
    setup = "".join(f"if(!({cpp(g)}))return 0;" for g in ir.guards)
    calls = []
    work = 0
    for row in ir.rows:
        limit(s, row.n)
        limit(s, row.lower)
        size = max(0, limit(s, row.upper)[1])
        check(size < mod)
        work += 12 * (size + mod.bit_length())
        args = ",".join(map(cpp, (row.n, row.lower, row.upper)))
        calls.append(("+" if row.sign == 1 else "-") + f"sum({args})")
    weights = {r.weight for r in ir.rows}
    check(len(weights) == 1)
    if "unit" in weights:
        check(all(r.lower == r.upper for r in ir.rows))
        update = ""
        axes = ["各方向の移動回数"]
        comment = "移動回数を固定し、二項係数で経路を数える。"
        if len(ir.rows) == 2:
            comment += "境界を越える経路は、初めて越えるまでの移動を反転して数え、全体から引く。"
        elif len(ir.rows) == 4:
            comment += "累積和の差から指定範囲の合計を求める。"
    else:
        check(weights == {"derangements"})
        axes = ["一致しない位置の個数"]
        update = "ways=ways*k+(k%2?-1:1);"
        comment = "一致しない位置を選び、その中で固定点を持たない置換を数える。"
    body = f"""
    #include <atcoder/modint>
    Answer solve(const Input& x){{
        using I=long long;
        using Mint=atcoder::static_modint<{mod}>;
        {setup}
        // {comment}
        auto sum=[](I n,I lo,I hi)->Mint{{
            if(lo<0 || lo>hi || n<hi)return 0;
            Mint ans=0,factorial=1,falling=1,ways=1;
            for(I k=0;k<=hi;++k){{
                if(k){{
                    falling*=n-k+1;
                    factorial*=k;
                    {update}
                    ans*=k;
                }}
                if(k>=lo)ans+=falling*ways;
            }}
            return ans/factorial;
        }};
        return (Mint(0){"".join(calls)}).val();
    }}"""
    return machine(
        s,
        ir,
        "flow-binomial",
        "O(K + log p)",
        work,
        1,
        160,
        ["invertible factorials"],
        axes,
        body,
    )


def multiplicities(ir, s):
    """Schedule commuting translations by their multiplicities.

    Guards need not commute. Test them in the original order at each
    reconstructed state, never multiply by the number of permutations.
    """
    from math import comb

    from choice_ir import bounds, walk
    from flow_plan import order

    check(ir.plain and not ir.excluded_constant_paths and ir.controller is None)
    check(ir.reduction == "count" and s.kind == "modular" and ir.default == 0)
    layer = order(ir, s)
    d = len(ir.edges)
    check(2 <= d <= 8 and all(e.domain is None and not e.weight for e in ir.edges))
    check(layer.active)
    n = layer.n
    width = (n + 1) ** (d - 1)
    check(width < 1 << 29)
    names = [f"c{j}" for j in range(d)]
    outer = "+".join(names[:-1])
    loops = "".join(f"for(int {k}=0;{'+'.join(names[: j + 1])}<=i;++{k})" for j, k in enumerate(names[:-1]))
    rows = [f"[[maybe_unused]] long long {ir.keys[layer.clock]}={cpp(layer.pos)};"]
    ranges = {ir.keys[layer.clock]: (0, n)}
    for j in layer.active:
        k = ir.keys[j]
        deltas = [increment(e.dest[j], k) if e.dest[j] != k else 0 for e in ir.edges]
        check(all(invariant(e) for e in [ir.initial[j], *deltas]))
        low, high = limit(s, ir.initial[j])
        lo, hi = zip(*(limit(s, t) for t in deltas), strict=True)
        # The nonnegative multiplicities have sum at most n, including
        # intermediate partial sums while reconstructing the register.
        interval = low + n * min(0, *lo), high + n * max(0, *hi)
        check(-(1 << 62) < interval[0] <= interval[1] < 1 << 62)
        ranges[k] = interval
        terms = [cpp(ir.initial[j])] + [
            f"{name}*({cpp(step)})" for name, step in zip(names, deltas, strict=True) if step
        ]
        rows.append(f"long long {k}={'+'.join(terms)};")

    def checked(e):
        check(not any(op(t) in ("item", "cell", "member", "lookup") for t in walk(e)))
        bounds(e, s, n, ranges)
        return cpp(e)

    index = names[0]
    for k in names[1:-1]:
        index = f"({index})*(n+1)+{k}"
    setup = []
    gates = [f"!({checked(e)})" for e in ir.preconditions]
    cost = storage = 0
    for j, (field, pairs) in enumerate(ir.exclusions):
        count = s.fields[s.fields[field]["length"]]["max"]
        check(count < 1 << 30)
        store = f"blocked{j}"
        coords = ", ".join("r." + attr if attr else "r" for attr, _ in pairs)
        keys = ", ".join(k for _, k in pairs)
        setup.append(f"""
            vector<array<long long,{len(pairs)}>> {store};
            {store}.reserve(x.{field}.size());
            for(const auto& r:x.{field}){store}.push_back({{{coords}}});
            sort({store}.begin(),{store}.end());
        """)
        gates.append(f"binary_search({store}.begin(),{store}.end(),array<long long,{len(pairs)}>{{{keys}}})")
        cost += (count.bit_length() + 1) * len(pairs)
        storage += count * len(pairs)
    gate = f"if({'||'.join(gates)}){{dp[id]=0;continue;}}" if gates else ""
    moves = []
    for j, e in enumerate(ir.edges):
        shift = "*".join(["(n+1)"] * (d - 2 - j)) or "1"
        target = "id" if j == d - 1 else f"id+{shift}"
        cond = "&&".join(checked(g) for g in e.guards)
        moves.append((f"if({cond})" if cond else "") + f"v+=dp[{target}];")
    code = f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{s.output["modulus"]}>;
            const int n={cpp(layer.size)};
            {"// 禁止条件を照合できるように行を辞書順に並べる。" if setup else ""}
            {"".join(setup)}
            vector<Mint> dp({"*".join(["(n+1)"] * (d - 1))});
            // 各操作の回数から現在の状態を復元する。最後の回数は合計から決まる。
            for(int i=n;i>=0;--i){{
                {loops}{{
                    [[maybe_unused]] int {names[-1]}=i-({outer});
                    int id={index};
                    {"".join(rows)}
                    {gate}
                    if(i==n){{dp[id]={checked(ir.payoff)};continue;}}
                    // 子の添字は現在の添字以上なので、昇順なら同じ配列を再利用できる。
                    Mint v=0;
                    {"".join(moves)}
                    dp[id]=v;
                }}
            }}
            return dp[0].val();
        }}"""
    work = comb(n + d, d) * (cost + 2 * d * (1 + len(layer.active)) + 6) + storage * 32
    return machine(
        s,
        ir,
        "flow-multiplicities",
        "O(binomial(N+D,D) (D R + log(M+1)) + M log(M+1))",
        work,
        width + storage,
        4 * width + 8 * storage,
        [
            "translation increments independent of state",
            "guards tested before aggregation",
            "one count determined by the clock",
        ],
        ["各遷移を選んだ回数"],
        code,
    )
