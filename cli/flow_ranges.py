"""Derive range queries over a future layer, sharing one cost decomposition."""

from choice_ir import add, bounds, cpp, diff, op, subst, uses, walk
from continuations import check
from flow_ir import increment
from flow_plan import invariant, lifted, limit, machine, safe_items


def split_cost(t, prev):
    """Return F(prev), G(u), H(prev) such that t = F + G + u * H."""
    if not uses(t, "u"):
        return t, 0, 0
    if not uses(t, prev):
        return 0, t, 0
    if op(t) in ("+", "-"):
        f = add if t[0] == "+" else diff
        return tuple(f(a, b) for a, b in zip(split_cost(t[1], prev), split_cost(t[2], prev), strict=True))
    check(op(t) == "*" and "u" in t[1:])
    h = t[1] if t[2] == "u" else t[2]
    check(not uses(h, "u"))
    return 0, 0, h


def increasing(t, key):
    if not uses(t, key) or t == key:
        return True
    if op(t) in ("+", "min", "max"):
        return all(increasing(x, key) for x in t[1:])
    if op(t) == "-":
        return increasing(t[1], key) and not uses(t[2], key)
    if op(t) == "?":
        return not uses(t[1], key) and all(increasing(x, key) for x in t[2:])
    return False


def ranges(ir, s, l):
    """Read preimages of choices as intervals. No condition on variable names."""
    (e,) = lifted(ir, l)
    d = e.domain
    check(d and d.step == 1 and d.start == 0 and invariant(d.stop) and not ir.preconditions)
    count = ir.reduction == "count"
    mod = s.output.get("modulus")
    check((count and mod) or ir.reduction in ("min", "max"))
    check(len(l.active) == (1 if count else 2))
    (pos,) = [a for a in l.active if e.dest[a] == "u"]
    key = ir.keys[pos]
    n = add(d.stop, int(d.inclusive))
    low, high = limit(s, n)
    check(
        1 <= low <= high <= 10**7
        and invariant(ir.initial[pos])
        and 0 <= limit(s, ir.initial[pos])[0] <= limit(s, ir.initial[pos])[1] < low
    )
    env = {key: (0, high - 1), "u": (0, high - 1)}
    left, right = 0, n
    for test in e.guards:
        check(op(test) in ("<", "<=", ">", ">="))
        t, a, b = test
        if b == "u":
            a, b = b, a
            t = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}[t]
        check(a == "u" and not uses(b, "u"))
        if t[0] == "<":
            right = ("min", right, add(b, int(t == "<=")))
        else:
            left = ("max", left, add(b, int(t == ">")))
    prefix = ""
    init = ir.payoff
    finish = "dp[" + cpp(ir.initial[pos]) + "]"
    tests = [left, right]
    infinity = "0"
    f = g = h = 0
    if count:
        check(not uses(init, ir.keys[l.clock]) and not any(op(t) == "item" for t in walk(init)))
        init = subst(init, {key: "u"})
        tests.append(init)
        setup = f"""
        // 各状態の遷移先を半開区間で表し、累積和から一度に読む。
        vector<I> prefix(m+1);
        for(int u=0;u<m;u++)prefix[u+1]=(prefix[u]+dp[u])%{mod};"""
        query = f"row[{key}]=(prefix[b]-prefix[a]+{mod})%{mod};"
        method = "flow-prefix"
    else:
        check(ir.payoff in ir.keys)
        score = ir.keys.index(ir.payoff)
        check(score in l.active and score != pos)
        delta = increment(e.dest[score], ir.payoff)
        f, g, h = split_cost(delta, key)
        tests.extend([delta, f, g, h])
        check(invariant(ir.default) and invariant(ir.initial[score]))
        init = 0
        how = ir.reduction
        infinity = "LLONG_MAX" if how == "min" else "LLONG_MIN"
        local = cpp(f)
        term = cpp(g)
        finish = (
            f"({finish}==inf?{cpp(ir.default)}:{how}<I>({cpp(ir.default)},{finish}+{cpp(ir.initial[score])}))"
        )
        if h != 0:
            check(not e.guards)
            method = "flow-hull"
            sign = 1 if how == "max" else -1
            setup = f"""
            // 遷移先を傾きとする直線を順に加え、上側の包絡線だけを残す。
            using Line=pair<I,I>;
            vector<Line> hull;
            auto skip=[](Line a,Line b,Line c){{
                return (__int128)(a.second-b.second)*(c.first-b.first)
                    >= (__int128)(b.second-c.second)*(b.first-a.first);
            }};
            for(int u=0;u<m;u++){{
                Line cur={{u,{sign}*(dp[u]+({term}))}};
                while(hull.size()>1&&skip(hull[hull.size()-2],hull.back(),cur))hull.pop_back();
                hull.push_back(cur);
            }}"""
            query = f"""
            auto eval=[&](int j){{return hull[j].first*({sign}*({cpp(h)}))+hull[j].second;}};
            int lo=0,hi=int(hull.size())-1;
            while(lo<hi){{int mid=(lo+hi)/2;if(eval(mid)<=eval(mid+1))lo=mid+1;else hi=mid;}}
            row[{key}]=({local})+{sign}*eval(lo);"""
        else:
            setup = f"""
            for(int u=0;u<m;u++)if(dp[u]!=inf)dp[u]+=({term});"""
            if increasing(left, key) and increasing(right, key):
                method = "flow-window"
                setup += """
                // 区間の両端が右に進むので、最適値になり得る添字を順に残す。
                deque<int> q;
                int tail=0;"""
                query = f"""
                while(tail<b){{
                    while(!q.empty()&&dp[q.back()] {">=" if how == "min" else "<="} dp[tail])q.pop_back();
                    q.push_back(tail++);
                }}
                while(!q.empty()&&q.front()<a)q.pop_front();
                I v=dp[q.front()];"""
            else:
                method = "flow-segment"
                prefix = f"""
                #include <atcoder/segtree>
                long long combine_range(long long a,long long b){{return {how}(a,b);}}
                long long empty_range(){{return {infinity};}}
                """
                setup += """
                // 各遷移先の値をセグメント木に入れ、必要な区間を問い合わせる。
                atcoder::segtree<I,combine_range,empty_range> tree(dp);"""
                query = "I v=tree.prod(a,b);"
            query += f"if(v!=inf)row[{key}]=v+({local});"
    for t in tests:
        safe_items(t, s, l)
        check(max(map(abs, bounds(t, s, l.n, env))) < 2**60)
    if not count:
        max_term = sum(max(map(abs, bounds(t, s, l.n, env))) for t in (f, g)) + high * max(
            map(abs, bounds(h, s, l.n, env))
        )
        check(
            (l.n + 2) * max_term + max(map(abs, limit(s, ir.initial[score])))
            < 1 << (31 if s.kind == "int" else 60)
        )
    initial = cpp(init)
    code = (
        prefix
        + f"""
    Answer solve(const Input& x){{
        using I=long long;
        const I inf={infinity};
        int m={cpp(n)};
        vector<I> dp(m),row(m);
        for(int u=0;u<m;u++)dp[u]={f"((({initial})%{mod})+{mod})%{mod}" if count else initial};
        for(int i={cpp(l.size)}-1;i>=0;i--){{
            fill(row.begin(),row.end(),inf);
            {setup}
            for(I {key}=0;{key}<m;{key}++){{
                I a={cpp(left)},b={cpp(right)};
                if(a>=b)continue;
                {query}
            }}
            row.swap(dp);
        }}
        return {finish};
    }}"""
    )
    log = method in ("flow-hull", "flow-segment")
    return machine(
        s,
        ir,
        method,
        "O(N M log M)" if log else "O(N M)",
        (l.n + 1) * high * (5 + log * high.bit_length()),
        6 * high,
        64 * high,
        [
            "interval preimage",
            "separable transition cost" if not count else "range sum",
        ],
        [ir.registers[pos]],
        code,
    )
