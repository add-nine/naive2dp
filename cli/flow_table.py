"""Construct a bounded rolling table by abstract execution of simultaneous assignments."""

from math import prod

from choice_ir import bounds, cpp, op, uses, walk
from continuations import check
from flow_ir import depends, increment
from flow_plan import invariant, lifted, limit, machine, safe_items
from flow_projection import linear


def accumulate(how, dst, v, mod=0):
    if how == "count":
        if mod:
            return f"{dst}=(long long)(((__int128){dst}+({v}))%{mod});"
        return f"{dst}+=({v});"
    if how == "any":
        return f"{dst}|=bool({v});"
    return f"{dst}={how}<long long>({dst},{v});"


def missing(how):
    return {"min": "LLONG_MAX", "max": "LLONG_MIN"}.get(how, "0")


def residue_fold(how, m):
    """Combine one independent factor with the optimal cost per residue."""
    nil = missing(how)
    return f"""
    // 選択肢を一組ずつ取り込み、同じ余りなら最適な費用だけを残す。
    auto combine = [&](const auto& costs, int shift, int step){{
        array<long long,{m}> next;
        next.fill({nil});
        for(int r=0;r<{m};++r) if(dp[r]!={nil}){{
            for(int t=0;t<(int)costs.size();++t) if(costs[t]!={nil}){{
                int to=(r+shift+step*t)%{m};
                {accumulate(how, "next[to]", "dp[r]+costs[t]")}
            }}
        }}
        dp=next;
    }};
    """


def narrow(interval, term, guards, s, l, env):
    lo, hi = interval
    for g in guards:
        if op(g) not in ("==", "<", "<=", ">", ">=") or g[1] != term:
            continue
        a, b = bounds(g[2], s, l.n, env)
        if g[0] in ("==", "<", "<="):
            hi = min(hi, b - (g[0] == "<"))
        if g[0] in ("==", ">", ">="):
            lo = max(lo, a + (g[0] == ">"))
    return lo, hi


def rolling(ir, s, l, form=None):
    check(not ir.starts and (ir.plain or form and form.thin or ir.reduction in ("count", "any")))
    check(ir.reduction in ("count", "any", "min", "max") and 0 < l.n <= 10**7)
    edges = lifted(ir, l)
    mod = s.output.get("modulus", 0)
    init = {ir.keys[j]: limit(s, ir.initial[j]) for j in l.active}
    variables = dict(init)
    check(all(invariant(v) for v in (*ir.initial, ir.default)))
    check(
        not uses(ir.payoff, ir.keys[l.clock]) and not any(uses(v, ir.keys[l.clock]) for v in ir.preconditions)
    )
    for v in [*ir.preconditions, *ir.accept, ir.payoff]:
        check(not any(op(t) in ("item", "cell") for t in walk(v)))
    lookup = form.lookup if form else ()
    for e in edges:
        if lookup:
            continue
        for v in (*e.guards, *(e.dest[j] for j in l.active)):
            safe_items(v, s, l)
        if e.domain:
            for v in (e.domain.start, e.domain.stop, e.domain.step):
                safe_items(v, s, l)
    # First check whether the result register can be separated as a payload.
    score = None
    direction = ir.reduction
    if form and form.thin:
        score = form.measure
        direction = form.direction
    elif ir.reduction in ("min", "max"):
        check(ir.payoff in ir.keys and ir.keys.index(ir.payoff) in l.active)
        score = ir.keys.index(ir.payoff)
        key = ir.payoff
        for e in edges:
            check(not uses(increment(e.dest[score], key), key))
            read = [
                *e.guards,
                *ir.preconditions,
                *(e.dest[j] for j in l.active if j != score),
            ]
            if e.domain:
                read.extend((e.domain.start, e.domain.step, e.domain.stop))
            check(not any(uses(t, key) for t in read))
    retained = [j for j in l.active if j != score]
    branching = 0
    # Translation by an input-dependent constant permits an exact linear
    # growth bound without tracing N abstract iterations.
    translations = True
    for e in edges:
        if e.domain and any(depends(v, ir.keys) for v in (e.domain.start, e.domain.stop, e.domain.step)):
            translations = False
        for j in l.active:
            terms = {}
            linear(e.dest[j], 1, terms)
            if terms.pop(ir.keys[j], 0) != 1 or any(depends(v, ir.keys) for v in terms):
                translations = False
    # A translating payload can grow throughout the scan, even if all
    # retained coordinates converge to fixed intervals in a few steps.
    fixed = None
    if score is not None and not translations and not lookup and all(not e.domain for e in edges):
        k = ir.keys[score]
        updates = [e.dest[score] for e in edges]
        deltas = [increment(v, k) for v in updates if v == k or (op(v) in ("+", "-") and v[1] == k)]
        if len(deltas) == len(edges) and not any(depends(t, ir.keys) for t in deltas):
            limits = [(0, 0), *(bounds(t, s, l.n) for t in deltas)]
            a, b = init[k]
            variables[k] = a + l.n * min(u for u, v in limits), b + l.n * max(v for u, v in limits)
            fixed = k
    setup = ""
    overhead = memory = 0
    if lookup:
        col, target, period, top = lookup
        length = limit(s, period)[1]
        overhead = 4 * length * (length.bit_length() + 1)
        memory = 16 * length
        variables[ir.keys[score]] = (0, top)
        branching = 2 * length.bit_length() + 4
        setup = f"""
        // 値ごとに出現位置を昇順に並べ、現在地以降で最初の一致を探す。
        const long long period={cpp(period)};
        vector<pair<long long,int>> index;
        index.reserve(period);
        for(int j=0;j<period;++j)index.emplace_back(x.{col}[j],j);
        sort(index.begin(),index.end());
        """
    for _ in range(0 if lookup else min(l.n, 512)):
        updated = variables.copy()
        branches = 0
        for e in edges:
            env = dict(variables)
            if e.domain:
                d = e.domain
                a, _ = bounds(d.start, s, l.n, env)
                _, b = bounds(d.stop, s, l.n, env)
                low, high = bounds(d.step, s, l.n, env)
                check(low >= 1 and max(abs(a), abs(b), high) < 2**60)
                b -= not d.inclusive
                if b < a:
                    continue
                env["u"] = (a, b)
                branches += (b - a) // low + 1
            else:
                branches += 1
            for g in (*ir.preconditions, *e.guards):
                bounds(g, s, l.n, env)
            for j in l.active:
                k = ir.keys[j]
                a, b = bounds(e.dest[j], s, l.n, env)
                if k == fixed:
                    continue
                if not translations:
                    a, b = narrow((a, b), e.dest[j], e.guards, s, l, env)
                if b < a:
                    continue
                low, high = updated[k]
                updated[k] = (min(low, a), max(high, b))
        branching = max(branching, branches)
        if translations:
            variables = {
                k: (a + (updated[k][0] - a) * l.n, b + (updated[k][1] - b) * l.n)
                for k, (a, b) in init.items()
            }
            for e in edges:
                final = variables.copy()
                if e.domain:
                    final["u"] = (
                        bounds(e.domain.start, s, l.n, final)[0],
                        bounds(e.domain.stop, s, l.n, final)[1],
                    )
                for v in (*e.guards, *ir.preconditions, *(e.dest[a] for a in l.active)):
                    bounds(v, s, l.n, final)
            break
        if updated == variables:
            break
        variables = updated
    else:
        check(lookup or l.n <= 512)
    # Bound *intermediate* path counts independently of the output filter.
    # A tiny answer can still require hundreds of bits in earlier layers.
    words = 1
    if not mod and ir.reduction == "count":
        a, b = bounds(ir.payoff, s, l.n, variables)
        bits = max(1, abs(a), abs(b)).bit_length() + l.n * max(0, branching - 1).bit_length()
        if ir.each:
            bits += (l.n + 1).bit_length()
        check(bits <= 4096)
        words = (bits + 63) // 64
        if bits >= (31 if s.kind == "int" else 63):
            words = max(2, words)
    if score is not None:
        a, b = variables[ir.keys[score]]
        check(-(1 << 62) < a <= b < 1 << 62)
        a, b = bounds(ir.payoff, s, l.n, variables)
        if s.kind == "int":
            check(-(1 << 31) <= a <= b < 1 << 31)
    for test in ir.accept:
        bounds(test, s, l.n + 1, {**variables, ir.keys[l.clock]: (0, l.n)})
    bounds(ir.payoff, s, l.n, variables)
    ranges = [variables[ir.keys[j]] for j in retained]
    cells = prod(b - a + 1 for a, b in ranges)
    check(cells < 2**31 and all(-(2**62) < a <= b < 2**62 for a, b in ranges))

    def encode(exprs):
        pos = ""
        for j, (lo, hi) in zip(retained, ranges, strict=True):
            index = exprs[j] if lo == 0 else f"(({exprs[j]})-({lo}LL))"
            pos = f"({pos}*{hi - lo + 1} + {index})" if pos else index
        return pos or "0"

    decode = ""
    for j, (lo, hi) in reversed(list(zip(retained, ranges, strict=True))):
        q = "q" if len(retained) > 1 else "id"
        decode += f"long long r{j}={q}%{hi - lo + 1}+({lo}LL);"
        if q == "q":
            decode += f"q/={hi - lo + 1};"
    how = ir.reduction
    infinity = missing(direction)

    pre = " && ".join(map(cpp, ir.preconditions))
    transitions = ""
    for e in edges:
        d = e.domain
        loop = (
            ""
            if not d
            else f"for(long long u={cpp(d.start)};u{'<=' if d.inclusive else '<'}{cpp(d.stop)};u+={cpp(d.step)})"
        )
        guards = list(e.guards)
        dest = list(map(cpp, e.dest))
        prepare = ""
        if not lookup:
            # A restricted coordinate is tested twice and used as an index.
            # Keep the original guards outside its evaluation.
            for j in retained:
                if (
                    len(guards) < 2
                    or op(guards[-2]) != ">="
                    or op(guards[-1]) != "<="
                    or guards[-2][1] != e.dest[j]
                    or guards[-1][1] != e.dest[j]
                ):
                    continue
                name = f"to{j}"
                prepare = f"const auto {name}={dest[j]};"
                prepare += f"if({cpp(guards[-2][2])}<={name} && {name}<={cpp(guards[-1][2])})"
                dest[j] = name
                guards = guards[:-2]
                break
        enabled = " && ".join(map(cpp, guards)) or "true"
        if lookup:
            loop = f"""
            long long target=x.{target}[i],offset=ways%period;
            auto find_at=[&](int j){{
                return lower_bound(index.begin(),index.end(),pair<long long,int>(target,j));
            }};
            auto it=find_at(offset);
            if(it==index.end() || it->first!=target)it=find_at(0);
            if(it==index.end() || it->first!=target)continue;
            long long u=ways-offset+it->second+(it->second<offset?period:0);
            """
            enabled = "true"
        v = cpp(e.dest[score]) if score is not None else "ways"
        index = encode(dest)
        guard = f"if({enabled})" if enabled != "true" else ""
        update = f"auto& dst=next[{index}];{accumulate(direction, 'dst', v, mod)}"
        if prepare:
            update = f"{prepare}{{{update}}}"
        transitions += f"{loop}{guard}{{{update}}}"
    payoff = cpp(ir.payoff)
    if how == "count":
        payoff = f"{'(__int128)' if mod else ''}ways*({payoff})"
    accept = " && ".join(map(cpp, ir.accept))
    readout = accumulate(how, "ans", payoff, mod)
    if accept:
        readout = f"if({accept}){{{readout}}}"
    if ir.each:
        collect = f"{readout} if(i=={cpp(l.size)})continue;"
    else:
        collect = f"if(i=={cpp(l.size)}){{{readout}continue;}}"
    answer = f"(ans+{mod})%{mod}" if mod else "ans"
    if ir.empty is not None:
        answer = f"ans=={cpp(ir.default)}?{cpp(ir.empty)}:ans"
    number = "long long"
    header = ""
    range_check = ""
    if words > 1:
        header = "#include <boost/multiprecision/cpp_int.hpp>"
        number = "boost::multiprecision::cpp_int"
        answer = "ans.convert_to<Answer>()"
        setup += """
        // 終了条件で除かれる経路も途中では数えるため、多倍長で集計する。
        """
        # The declared output still has to fit its signed integer type.
        range_check = 'if(ans < numeric_limits<Answer>::min() || ans > numeric_limits<Answer>::max())throw overflow_error("answer");'
    body = f"""
    {header}
    Answer solve(const Input& x){{
        {setup}
        {number} ans={cpp(ir.default)};
        vector<{number}> dp({cells},{infinity}),next({cells});
        dp[{encode(list(map(cpp, ir.initial)))}]={cpp(ir.initial[score]) if score is not None else 1};
        // 各層の遷移に必要な値だけを添字にし、同じ状態への経路をまとめる。
        {"// 添字を固定すると、条件を満たしやすい値だけを残せばよい。" if direction != how else ""}
        for(int i=0;i<={cpp(l.size)};i++){{
            fill(next.begin(),next.end(),{infinity});
            for(int id=0;id<{cells};id++){{
                auto ways=dp[id];if(ways=={infinity})continue;
                {"int q=id;" if len(retained) > 1 else ""}{decode}
                {f"long long r{score}=ways;" if score is not None else ""}
                {f"long long r{l.clock}={cpp(l.pos)};" if any(uses(t, ir.keys[l.clock]) for t in ir.accept) else ""}
                {f"if(!({pre}))continue;" if pre else ""}
                {collect}
                {transitions}
            }}
            dp.swap(next);
        }}
        {range_check}
        return {answer};
    }}"""
    checks = ["unit layer order", "interval propagation", "live-state projection"]
    if score is not None:
        checks.append("monotone dominance")
    return machine(
        s,
        ir,
        "flow-successor" if lookup else "flow-table",
        "O((M+N) log(M+1))" if lookup else "O(N S D)",
        overhead + (l.n + 1) * cells * (2 + branching) * words,
        cells * 2 + (length if lookup else 0),
        (16 if words == 1 else 2 * (96 + 8 * words)) * cells + memory,
        checks,
        [f"{ir.registers[j]} [{a}, {b}]" for j, (a, b) in zip(retained, ranges, strict=True)] or ["単一状態"],
        body,
    )
