"""Eliminate a resource coordinate using the algebra of the layer reduction."""

from math import isqrt

from choice_ir import bounds, cpp, diff, op, uses, walk
from continuations import check
from flow_ir import increment
from flow_plan import invariant, lifted, limit, machine, safe_items
from flow_projection import combination, linear


def cumulative(ir, s, layer):
    """Compose translated prefix sums, counting slack as one more nonnegative variable."""
    mod = s.output.get("modulus")
    check(mod and ir.reduction == "count" and not ir.preconditions and invariant(ir.payoff))
    (pos,) = layer.active
    key = ir.keys[pos]
    (edge,) = lifted(ir, layer)
    d = edge.domain
    check(d and not edge.guards and invariant(d.step) and invariant(ir.initial[pos]))
    if edge.dest[pos] == "u":
        if invariant(d.stop):
            skip = increment(d.start, key)
            space = diff(diff(d.stop, int(not d.inclusive)), ir.initial[pos])
        else:
            # A descending prefix has a common gap only at unit stride.
            check(d.step == 1 and invariant(d.start))
            skip = diff(int(not d.inclusive), increment(d.stop, key))
            space = diff(ir.initial[pos], d.start)
    else:
        check(edge.dest[pos] == ("-", key, "u") and d.stop == key and d.inclusive)
        skip = d.start
        space = ir.initial[pos]
    check(invariant(skip) and limit(s, skip)[0] >= 0 and limit(s, d.step)[0] > 0)
    top = limit(s, space)[1]
    check(0 <= top and top + layer.n < mod and layer.n <= 10**7)
    check(all(mod % i for i in range(2, isqrt(mod) + 1)))
    check(limit(s, skip)[1] * layer.n < 2**62 and limit(s, space)[0] > -(1 << 62))
    limit(s, ir.payoff)
    body = f"""
    #include <atcoder/modint>
    Answer solve(const Input& x){{
        using Mint=atcoder::static_modint<{mod}>;
        long long n={cpp(layer.size)};
        Mint scale={cpp(ir.payoff)};
        if(n==0)return scale.val();
        // 各段の必須分を先に取り除き、残量を刻み幅で割る。
        long long remaining={cpp(space)}-n*({cpp(skip)});
        if(remaining<0)return 0;
        long long free=remaining/({cpp(d.step)});
        // 使わなかった分も含めて n+1 箇所に分配する。
        long long k=min(n,free);
        Mint a=1,b=1;
        for(long long i=1;i<=k;i++){{
            a*=n+free+1-i;
            b*=i;
        }}
        return (scale*a/b).val();
    }}"""
    return machine(
        s,
        ir,
        "flow-cumulative",
        "O(min(N, R) + log p)",
        5 * min(layer.n, top) + mod.bit_length() * 3,
        1,
        128,
        ["translated cumulative sum", "constant positive stride", "invertible factorials"],
        ["段数と残量"],
        body,
    )


def affine(t, s, layer):
    atoms = {}
    linear(t, 1, atoms)
    slope = atoms.pop("u", 0)
    check(abs(slope) < 1 << 60)
    c = combination(atoms.values(), atoms.keys())
    check(
        not uses(c, "u")
        and all(
            op(a) in ("item", "field", "+", "-", "*", "min", "max") or a == "i" or isinstance(a, int)
            for a in walk(c)
        )
    )
    safe_items(c, s, layer)
    check(max(map(abs, bounds(c, s, layer.n))) < 1 << 60)
    return slope, c


def threshold(ir, s, layer):
    """Turn an extremum of extrema into a conjunction of one-variable inequalities."""
    minimize = ir.reduction == "min"
    combine = "max" if minimize else "min"
    check(ir.reduction in ("min", "max") and not ir.preconditions and layer.n > 0)
    (edge,) = lifted(ir, layer)
    d = edge.domain
    check(d and d.start == 0 and d.inclusive and d.step == 1 and not edge.guards)
    check(len(layer.active) == 2 and invariant(ir.default))
    resource, score = sorted(layer.active, key=lambda i: ir.keys[i] == ir.payoff)
    key = ir.keys[resource]
    check(ir.payoff == ir.keys[score] and d.stop == key and edge.dest[resource] == ("-", key, "u"))
    obj = edge.dest[score]
    check(op(obj) == combine and ir.payoff in obj[1:])
    term = obj[1] if obj[2] == ir.payoff else obj[2]
    budget, start = ir.initial[resource], ir.initial[score]
    check(
        invariant(budget) and invariant(start) and 0 <= limit(s, budget)[0] <= limit(s, budget)[1] < 1 << 60
    )
    if op(term) == "/":
        num, den = term[1:]
    else:
        num, den = term, 1
    env = {"u": (0, limit(s, budget)[1])}
    a, b = affine(num, s, layer)
    c, d0 = affine(den, s, layer)
    check(bounds(den, s, layer.n, env)[0] > 0)
    check(den == 1 or bounds(num, s, layer.n, env)[0] >= 0)
    lo, hi = bounds(term, s, layer.n, env)
    check(-(1 << 60) < lo <= hi < 1 << 60)
    ll, hh = limit(s, start)
    dd, ee = limit(s, ir.default)
    if s.kind == "int":
        check(-(1 << 31) <= min(ll, lo, dd) and max(hh, hi, ee) < 1 << 31)
    # floor(num/den) <= t iff (t+1)*den-num >= 1.
    # floor(num/den) >= t iff num-t*den >= 0.
    mul = "(Wide(t)+1)" if minimize else "Wide(t)"
    slope = f"{mul}*({c}LL)-({a}LL)" if minimize else f"({a}LL)-{mul}*({c}LL)"
    need = f"Wide(base)+1-{mul}*divisor" if minimize else f"{mul}*divisor-base"
    body = f"""
    Answer solve(const Input& x){{
        using Wide=__int128;
        long long n={cpp(layer.size)},initial={cpp(start)};
        if(!n)return {ir.reduction}<long long>(initial,{cpp(ir.default)});
        // 目標値を満たすために各段で最低限必要な量だけを割り当てる。
        auto possible=[&](long long t){{
            long long left={cpp(budget)};
            for(int i=0;i<n;i++){{
                long long base={cpp(b)}, divisor={cpp(d0)};
                Wide need={need};
                if(need<=0)continue;
                Wide slope={slope};
                if(slope<=0)return false;
                Wide used=(need+slope-1)/slope;
                if(used>left)return false;
                left-=static_cast<long long>(used);
            }}
            return true;
        }};
        // 目標を緩めると必要量は増えないので、達成できる境界を探す。
        long long lo={lo}LL,hi={hi}LL;
        while(lo<hi){{
            long long mid=lo+(hi-lo+{int(not minimize)})/2;
            {"if(possible(mid))hi=mid;else lo=mid+1;" if minimize else "if(possible(mid))lo=mid;else hi=mid-1;"}
        }}
        return {ir.reduction}<long long>({cpp(ir.default)},{combine}(lo,initial));
    }}"""
    return machine(
        s,
        ir,
        "flow-threshold",
        "O(N log V)",
        layer.n * max(1, (hi - lo).bit_length()) * 6,
        1,
        256,
        ["independent threshold constraints", "affine integer inequality", "least feasible allocation"],
        ["各段の必要量の合計"],
        body,
    )
