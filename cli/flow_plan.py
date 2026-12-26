"""Order, liveness and cost analysis shared by the guarded equation schedules."""

from dataclasses import dataclass, replace
from math import prod

from choice_ir import bounds, cpp, op, subst, uses, walk
from continuations import Unsupported, check
from flow_ir import Machine, depends, increment
from indexed import Plan


def machine(s, ir, method, cost, work, cells, byte_count, rules, axes, code):
    plan = Plan(method, cost, work, cells, byte_count + s.input_bytes() + 65536)
    return Machine(ir, plan, tuple(rules), tuple(axes), code, s.output.get("modulus", 0))


def limit(s, e):
    """Apply declared product bounds before choosing a table shape."""
    lo, hi = bounds(e, s, 1)
    if op(e) == "*" and op(e[1]) == op(e[2]) == "field" and lo >= 0:
        for c in s.domain.constraints:
            if c["kind"] == "product_bound" and sorted(c["terms"]) == sorted([e[1][1], e[2][1]]):
                hi = min(hi, c["max"])
    return lo, hi


def invariant(e):
    return all(type(t) is int or op(t) in ("field", "+", "-", "*", "min", "max") for t in walk(e))


@dataclass(frozen=True)
class Layer:
    clock: int
    size: object
    n: int
    pos: object
    active: tuple


def order(ir, s):
    for j, k in enumerate(ir.keys):
        b = ir.boundary
        if op(b) in ("==", ">=", "<=") and b[2] == k:
            b = ({"==": "==", ">=": "<=", "<=": ">="}[b[0]], k, b[1])
        if op(b) in ("==", ">=") and b[1] == k and ir.initial[j] == 0 and invariant(b[2]):
            d, n, pos = 1, b[2], "i"
        elif b in (("!", k), ("==", k, 0), ("<=", k, 0)) and invariant(ir.initial[j]):
            d, n, pos = -1, ir.initial[j], ("-", ir.initial[j], "i")
        else:
            continue
        if not all(e.dest[j] == ("+" if d == 1 else "-", k, 1) for e in ir.edges):
            continue
        lo, hi = limit(s, n)
        check(0 <= lo <= hi <= 2**30)
        return Layer(j, n, hi, pos, tuple(i for i in ir.live() if i != j))
    raise Unsupported


def lifted(ir, l):
    # A common affine clock is implicit in every layer. Its normalized value
    # can occur in a bound, guard, subscript or step.
    sub = {ir.keys[l.clock]: l.pos}

    def rewrite(e):
        return subst(e, sub)

    result = []
    for e in ir.edges:
        d = e.domain
        if d:
            d = replace(d, start=rewrite(d.start), stop=rewrite(d.stop), step=rewrite(d.step))
        result.append(
            replace(
                e,
                dest=tuple(map(rewrite, e.dest)),
                guards=tuple(map(rewrite, e.guards)),
                domain=d,
            )
        )
    return tuple(result)


def safe_items(e, s, l):
    members = {v[1] for v in walk(e) if op(v) == "member"}
    for t in walk(e):
        check(op(t) not in ("cell", "lookup"))
        if op(t) == "item":
            f = s.fields[t[1]]
            check(
                t[2] == "i"
                and not f.get("offset")
                and not f.get("power_of_two")
                and ("field", f["length"]) == l.size
            )
            check(f["type"] == "string" or f["element"]["type"] in ("int", "int64") or t in members)


def additive(ir, s, l):
    """Fuse equivalent additive calls with the shared selection/choice optimizer."""
    from choice_ir import ChoiceIR, Decision, ite, terms

    check(len(ir.edges) == 2 and not ir.preconditions and ir.controller is None and op(l.size) == "field")
    edges = lifted(ir, l)
    check(all(not e.domain and not e.guards for e in edges))
    subs = {}
    for j in l.active:
        k = ir.keys[j]
        a, b = (increment(e.dest[j], k) for e in edges)
        for t in (a, b):
            check(not depends(t, ir.keys))
            safe_items(t, s, l)
        subs[k] = ("fold", ir.initial[j], ite("take", b, a))
    check(not uses(ir.payoff, ir.keys[l.clock]))
    end = subst(ir.payoff, subs)
    predicates = ir.reduction in ("count", "any")
    if predicates:
        check(op(end) in ("==", "!=", "<", ">", "<=", ">=", "&&", "||"))
    return ChoiceIR(
        Decision(l.size[1]),
        ir.reduction,
        ir.default,
        terms(end, "&&") if predicates else (),
        1 if predicates else end,
    )


def monotone_mask(ir, s):
    """Discover a well-founded order from strict subset growth with bounded counters."""
    from choice_ir import terms

    check(ir.reduction == "count" and not ir.preconditions and op(ir.boundary) == "==")
    k, end = ir.boundary[1:]
    j = ir.keys.index(k)
    check(ir.initial[j] == 0 and op(end) == "-" and end[2] == 1 and op(end[1]) == "<<" and end[1][1] == 1)
    length = end[1][2]
    check(invariant(length))
    lo, n = limit(s, length)
    check(1 <= lo <= n <= 22 and all(not e.domain for e in ir.edges))
    mark = ("ones", k)
    active = ir.live()
    ranges = {}
    for a in active:
        key = ir.keys[a]
        if a == j:
            continue
        low, high = limit(s, ir.initial[a])
        check(0 <= low <= high <= 2**30)
        for e in ir.edges:
            delta = increment(e.dest[a], key)
            check(isinstance(delta, int) and -1 <= delta <= 0)
            if delta < 0:
                check(any(t in (key, (">", key, 0), (">=", key, 1)) for t in e.guards))
        ranges[a] = high + 1
    for e in ir.edges:
        bits = terms(e.dest[j], "|")
        check(k in bits and ("<<", 1, mark) in bits)
        for t in bits:
            if t == k:
                continue
            check(op(t) == "<<" and t[1] == 1)
            if t[2] != mark:
                check(op(t[2]) == "+" and t[2][1] == mark and invariant(t[2][2]))
                a, b = limit(s, t[2][2])
                check(0 <= a <= b and b + n < 63)
        for t in (*e.guards, *[e.dest[i] for i in active]):
            for leaf in walk(t):
                if op(leaf) in ("<<", ">>"):
                    check(
                        leaf[2] == mark
                        or op(leaf[2]) == "+"
                        and leaf[2][1] == mark
                        and invariant(leaf[2][2])
                        and 0 <= limit(s, leaf[2][2])[0] <= limit(s, leaf[2][2])[1] < 63 - n
                    )
                elif op(leaf) == "%":
                    check(invariant(leaf[2]) and limit(s, leaf[2])[0] > 0)
                else:
                    check(
                        type(leaf) is int
                        or leaf in ir.keys
                        or op(leaf)
                        in (
                            "field",
                            "ones",
                            "|",
                            "&",
                            "!",
                            "==",
                            "!=",
                            "<",
                            "<=",
                            ">",
                            ">=",
                            "+",
                            "*",
                            "-",
                            "&&",
                            "||",
                        )
                    )
    check(
        all(
            op(t) in ("!", "&&", "||", "==", "!=", "<", "<=", ">", ">=")
            or t in ir.keys
            or type(t) is int
            and t in (0, 1)
            for t in walk(ir.payoff)
        )
    )
    check(op(ir.payoff) in ("!", "&&", "||", "==", "!=", "<", "<=", ">", ">=") or ir.payoff in (0, 1))
    mod = s.output.get("modulus")
    check(mod or len(ir.edges) ** n < 1 << (31 if s.kind == "int" else 63))
    size = (1 << n) * prod(ranges.values())
    check(size < 2**31)

    def encode(items):
        v = items[j]
        for a, r in ranges.items():
            v = f"(({v})*{r}+({items[a]}))"
        return v

    start = encode(list(map(cpp, ir.initial)))
    decode = ""
    for a, r in reversed(ranges.items()):
        decode += f"long long r{a}=rem%{r};rem/={r};"
    updates = ""
    for e in ir.edges:
        tests = " && ".join(map(cpp, e.guards)) or "true"
        args = list(map(cpp, e.dest))
        args[j] = "next"
        updates += f"""
            if({tests}){{
                long long next={cpp(e.dest[j])};
                if(next<=full){{
                    auto& v=dp[{encode(args)}];
                    v+=ways;
                    {f"if(v>={mod})v-={mod};" if mod else ""}
                }}
            }}"""
    body = f"""
    Answer solve(const Input& x){{
        const int full={cpp(end)};
        vector<long long> dp((full+1)*{prod(ranges.values())});
        dp[{start}]=1;
        long long ans=0;
        // 必ず新しいビットが立つので、集合の番号順に経路をまとめる。
        for(int id=0;id<(int)dp.size();id++){{
            auto ways=dp[id];if(!ways)continue;
            int rem=id;{decode}long long {k}=rem;
            if({k}==full){{if({cpp(ir.payoff)})ans+=ways;{f"ans%={mod};" if mod else ""}continue;}}
            {updates}
        }}
        return ans;
    }}"""
    return machine(
        s,
        ir,
        "flow-subsets",
        "O(2^B R D)",
        size * (1 + len(ir.edges)),
        size,
        8 * size,
        ["strict mask growth", "bounded counters"],
        [ir.registers[a] for a in active],
        body,
    )


def homogeneous(ir, s, l):
    """Exchange independent actions to move all nonnegative resource steps to the front."""
    check(ir.reduction in ("min", "max") and 2 <= len(ir.edges) <= 5 and len(ir.preconditions) == 1)
    check(len(l.active) == 2 and ir.payoff in ir.keys)
    score = ir.keys.index(ir.payoff)
    (resource,) = [j for j in l.active if j != score]
    key = ir.keys[resource]
    g = ir.preconditions[0]
    check(op(g) in (">", ">=", "<", "<=") and g[1] == key and invariant(g[2]))
    sign = 1 if g[0].startswith(">") else -1
    check(all(invariant(v) for v in (*ir.initial, ir.default)))
    rows = []
    for e in ir.edges:
        check(not e.guards and not e.domain)
        a, b = (increment(e.dest[j], ir.keys[j]) for j in (resource, score))
        check(invariant(a) and invariant(b))
        rows.append((a, b))
    for j, idx in enumerate((resource, score)):
        a, b = limit(s, ir.initial[idx])
        high = max(max(map(abs, limit(s, r[j]))) for r in rows) * l.n + max(abs(a), abs(b))
        check(high < 1 << (30 if j == 1 and s.kind == "int" else 61))
    check(max(map(abs, limit(s, g[2]))) < 2**61)
    how = ir.reduction
    comparison = ">" if how == "min" else "<"
    actions = ",".join("{" + f"{sign}*({cpp(a)}),{cpp(b)}" + "}" for a, b in rows)
    k = len(rows)
    code = f"""
    Answer solve(const Input& x){{
        using I=long long;
        const I n={cpp(l.size)}, start={sign}*({cpp(ir.initial[resource])});
        const I bound={sign}*({cpp(g[2])})+{int(len(g[0]) == 1)};
        I ans={cpp(ir.default)};
        if(start<bound)return ans;
        pair<I,I> moves[]={{{actions}}};
        // 増やす操作を先に行えば、途中の最小値は始点か終点で決まる。
        auto enumerate=[&](auto&& self,int i,I rest,I capacity,I score)->void{{
            if(i<{k - 2}){{
                auto [r,c]=moves[i];
                for(I t=0;t<=rest;t++)self(self,i+1,rest-t,capacity+r*t,score+c*t);
                return;
            }}
            // 残る二種類の操作は、許される個数の区間の端で最適になる。
            auto [a,p]=moves[i]; auto [b,q]=moves[i+1];
            if(a<b){{swap(a,b);swap(p,q);}}
            I gap=bound-capacity-b*rest;
            if(gap>(a-b)*rest)return;
            I first=gap<=0?0:1+(gap-1)/(a-b);
            I t=p{comparison}q?first:rest;
            ans={how}(ans,score+p*t+q*(rest-t));
        }};
        enumerate(enumerate,0,n,start,{cpp(ir.initial[score])});
        return ans;
    }}"""
    return machine(
        s,
        ir,
        "flow-exchange",
        "O((N+1)^(D-2))",
        12 * (l.n + 1) ** (k - 2),
        k,
        64 * k,
        [
            "commuting increments",
            "prefix minimum at endpoint",
            "affine interval optimum",
        ],
        ["操作ごとの回数"],
        code,
    )
