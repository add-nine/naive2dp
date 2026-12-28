"""Schedule repeated reductions by the structure of their transition domains."""

from math import isqrt

from choice_ir import bounds, cpp, op, subst, uses, walk
from continuations import check
from flow_ir import increment
from flow_plan import Layer, invariant, lifted, limit, machine, safe_items
from series_product import product_tree, rational_halving


def zeta_axis(reduction, upper, stride, size):
    """An elementary cumulative transform and its inverse on one coordinate."""
    if reduction in ("&", "|"):
        dst, src = ("i", "i-bit") if reduction == "|" else ("i-bit", "i")
        change = f"""
        for(int bit=1;bit<=U;bit*=2)
            for(int i=0;i<=U;++i)if(i&bit)combine({dst},{src});"""
    elif reduction == "gcd":
        change = """
        // 0 は全ての正整数の倍数。逆変換では大きい値から順に引く。
        for(int k=1;k<=U;++k){
            int i=inverse?U+1-k:k;
            combine(i,0);
            for(int j=i+i;j<=U;j+=i)combine(i,j);
        }"""
    else:
        change = (
            "for(int k=1;k<=U;++k){int i=inverse?k:U+1-k;combine(i-1,i);}"
            if reduction == "min"
            else "for(int k=1;k<=U;++k){int i=inverse?U+1-k:k;combine(i,i-1);}"
        )
    loops = ""
    if upper + 1 != size:
        loops = f"""
        for(int base=0;base<{size};base+={stride * (upper + 1)})
        for(int offset=base;offset<base+{stride};++offset)"""

    def at(i):
        if not loops:
            return i
        return "offset+" + i + (f"*{stride}" if stride > 1 else "")

    return f"""
    {loops}{{
        constexpr int U={upper};
        auto combine=[&](int to,int from){{
            if(inverse)count[{at("to")}]-=count[{at("from")}];
            else count[{at("to")}]+=count[{at("from")}];
        }};
        {change}
    }}"""


def zeta_power(ir, s, l):
    """Count joint outcomes in a product of orders preserved by repeated choices."""
    mod = s.output.get("modulus")
    check(mod and 1 < mod < 2**31 and ir.reduction == "count" and ir.default == 0)
    check(not ir.preconditions and not ir.excluded_constant_paths and not ir.controller)
    check(l.active and not ir.each and not ir.starts and ir.empty is None)
    (edge,) = lifted(ir, l)
    d = edge.domain
    check(d and d.step == 1 and invariant(d.start) and invariant(d.stop) and not edge.weight)
    lo, hi = limit(s, d.start)[0], limit(s, d.stop)[1] - int(not d.inclusive)
    check(0 <= lo <= hi < 2**30)

    def option(t):
        # The row must describe exactly the same choices at every layer.
        check(not uses(t, "i"))
        if any(op(v) in ("item", "cell", "lookup", "member") for v in walk(t)):
            check(not d.inclusive)
            safe_items(subst(t, {"u": "i"}), s, Layer(0, d.stop, hi + 1, "i", ()))
        return bounds(t, s, l.n, {"u": (lo, hi)})

    for test in edge.guards:
        option(test)
    sizes = []
    index = []
    size = 1
    final = {ir.keys[l.clock]: subst(l.pos, {"i": l.size})}
    origin = final.copy()
    relations = {
        "gcd": "倍数",
        "min": "下限",
        "max": "上限",
        "&": "指定ビットを全て含む",
        "|": "指定ビットに含まれる",
    }
    for j in l.active:
        key = ir.keys[j]
        reduction, left, right = edge.dest[j]
        check(reduction in relations and key in (left, right) and invariant(ir.initial[j]))
        item = right if left == key else left
        low, upper = option(item)
        check(low >= 0)
        if reduction in ("&", "|"):
            upper = (1 << upper.bit_length()) - 1
        sizes.append((reduction, upper, size))
        index.append(cpp(item) + (f"*{size}" if size > 1 else ""))
        digit = "v" if size == 1 else ("/", "v", size)
        if len(l.active) > 1:
            digit = ("%", digit, upper + 1)
        final[key] = (reduction, ir.initial[j], digit)
        origin[key] = ir.initial[j]
        size *= upper + 1
        check(size < 2**29)

    result = ir.payoff
    for test in reversed(ir.accept):
        result = ("?", test, result, 0)
    check(all(op(v) not in ("item", "cell", "lookup", "member") for v in walk(result)))

    def readout(replacements):
        expr = subst(result, replacements)
        bounds(expr, s, l.n, {"v": (0, size - 1)})
        return cpp(expr)

    empty = f"if(!({cpp(l.size)}))return Mint({readout(origin)}).val();" if limit(s, l.size)[0] == 0 else ""
    relation = "・".join(relations[t] for t, _, _ in sizes)
    change = "".join(zeta_axis(*axis, size) for axis in sizes)
    guard = " && ".join(map(cpp, edge.guards))
    code = f"""
    #include <atcoder/modint>
    Answer solve(const Input& x){{
        using Mint=atcoder::static_modint<{mod}>;
        {empty}
        vector<Mint> count({size});
        for(long long u={cpp(d.start)};u{"<=" if d.inclusive else "<"}{cpp(d.stop)};++u)
            {f"if({guard})" if guard else ""}++count[{" + ".join(index)}];
        auto transform=[&](bool inverse){{
            {change}
        }};
        // 「{relation}」の条件を満たす選択肢を数え、全段で満たす選び方を累乗で求める。
        transform(false);
        for(auto& v:count)v=v.pow({cpp(l.size)});
        transform(true);
        Mint ans=0;
        for(long long v=0;v<{size};++v)ans+=count[v]*Mint({readout(final)});
        return ans.val();
    }}
    """
    return machine(
        s,
        ir,
        "flow-zeta",
        "O(K D + S (log S + D + log N))",
        4 * (hi - lo + 1) * len(sizes)
        + size * (8 * len(sizes) + 4 * size.bit_length() + 3 * l.n.bit_length()),
        size,
        4 * size,
        ["independent identical choices", "componentwise order predicates", "invert joint cumulative counts"],
        [relation + "による累積個数"],
        code,
    )


def product_classes(ir, s, l):
    """States with identical successor intervals form one exact class."""
    mod = s.output.get("modulus")
    check(mod and ir.reduction == "count" and len(l.active) == 1 and not ir.preconditions)
    (a,) = l.active
    k = ir.keys[a]
    (edge,) = lifted(ir, l)
    d = edge.domain
    check(d and d.start == 1 and d.step == 1 and d.inclusive and invariant(d.stop))
    check(edge.dest[a] == "u" and ir.initial[a] == 1 and invariant(ir.payoff))
    (test,) = edge.guards
    check(
        op(test) in ("<=", "<") and op(test[1]) == "*" and set(test[1][1:]) == {k, "u"} and invariant(test[2])
    )
    check(0 <= limit(s, ir.payoff)[0] <= limit(s, ir.payoff)[1] < 2**62)
    low, n = limit(s, test[2])
    check(1 <= low <= n <= 2**31 - 1 and 1 <= limit(s, d.stop)[0] <= limit(s, d.stop)[1] <= 2**31 - 1)
    size = min(limit(s, d.stop)[1], 2 * isqrt(n) + 1)
    code = f"""
    Answer solve(const Input& x){{
        using I=long long;
        const I upper={cpp(d.stop)}, bound={cpp(test[2])}-{int(test[0] == "<")};
        const I steps={cpp(l.size)};
        if(!steps)return {cpp(ir.payoff)}%{mod};
        if(!bound)return 0;
        // 次に選べる範囲が等しい連続区間をまとめ、各区間の右端を残す。
        vector<I> ends;
        for(I a=1;a<=min(upper,bound);){{
            I b=min(upper,bound/(bound/a));
            ends.push_back(b);a=b+1;
        }}
        const int m=ends.size();
        vector<int> to(m);
        for(int i=0;i<m;i++)
            to[i]=upper_bound(ends.begin(),ends.end(),bound/ends[i])-ends.begin();
        // 遷移先は常に先頭からの区間なので、区間の幅で重み付けして累積する。
        vector<I> dp(m,({cpp(ir.payoff)})%{mod}), sums(m+1);
        for(I t=0;t<steps;t++){{
            for(int j=0;j<m;j++)
                sums[j+1]=(sums[j]+dp[j]*(ends[j]-(j?ends[j-1]:0)))%{mod};
            for(int j=0;j<m;j++)dp[j]=sums[to[j]];
        }}
        return dp.front();
    }}"""
    return machine(
        s,
        ir,
        "flow-quotients",
        "O(S log S + N S)",
        size * (size.bit_length() + 4 * l.n),
        4 * size,
        64 * size,
        ["equal successor intervals", "closed quotient endpoints", "weighted prefix sum"],
        ["遷移先区間の右端"],
        code,
    )


def progression(ir, s, l):
    """Eliminate a nonnegative residual using a product of rational series."""
    mod = s.output.get("modulus")
    check(ir.reduction == "count" and not ir.preconditions and len(l.active) == 1 and mod == 998244353)
    (a,) = l.active
    k = ir.keys[a]
    (edge,) = lifted(ir, l)
    d = edge.domain
    check(d and d.start == 0 and d.stop == k and d.inclusive and not edge.guards)
    check(edge.dest[a] == ("-", k, "u") and invariant(ir.initial[a]))
    check(ir.payoff in (1, ("==", k, 0), ("!", k)) and l.n > 0)
    safe_items(d.step, s, l)
    lo, hi = bounds(d.step, s, l.n)
    check(lo > 0 and 1 <= hi and l.n * hi < 2**21)
    low, max_k = limit(s, ir.initial[a])
    check(0 <= low <= max_k < 2**63)
    degree = l.n * hi + int(ir.payoff == 1)
    work = (degree + 1) * (degree.bit_length() + 1) * (l.n.bit_length() + 4 * max(1, max_k.bit_length()))
    leaf = f"""int i=l;
    Poly f(({cpp(d.step)})+1);
    f[0]=1;f.back()=-1;"""
    code = f"""
    #include <atcoder/convolution>
    Answer solve(const Input& x){{
        using Mint=atcoder::modint998244353;
        using Poly=vector<Mint>;
        const int n={cpp(l.size)};
        long long k={cpp(ir.initial[a])};
        // 等間隔に選べる量の生成関数を作り、分母を分割統治で掛ける。
        {product_tree(leaf)}
        Poly p={{1}},q=product(product,0,n);
        {"q=atcoder::convolution(q,Poly{1,-1});" if ir.payoff == 1 else ""}
        {rational_halving()}
        return (p[0]/q[0]).val();
    }}"""
    return machine(
        s,
        ir,
        "flow-series",
        "O(D log(D+1) log((N+1)(K+1)))",
        work,
        16 * degree,
        160 * degree,
        ["independent progressions", "geometric series", "coefficient parity"],
        ["残量の生成関数"],
        code,
    )


def xor_preimage(ir, s, l):
    """Pull a coset back through alternating unions and intersections of translates."""
    check(not ir.preconditions and len(l.active) == 1 and ir.reduction in ("game", "any"))
    (a,) = l.active
    k = ir.keys[a]
    check(op(ir.payoff) in ("!=", "==", "!") and ir.payoff[1] == k)
    target = 0 if op(ir.payoff) == "!" else ir.payoff[2]
    check(invariant(target) and invariant(ir.initial[a]))
    first, second = lifted(ir, l)
    check(all(not t.domain and not t.guards for t in (first, second)))
    if first.dest[a] != k:
        first, second = second, first
    check(first.dest[a] == k and op(second.dest[a]) == "^" and k in second.dest[a][1:])
    v = second.dest[a][1] if second.dest[a][2] == k else second.dest[a][2]
    control = (
        subst(ir.controller, {ir.keys[l.clock]: l.pos})
        if ir.controller is not None
        else int(ir.reduction == "min")
    )
    for item in (control, v, ir.initial[a], target):
        safe_items(item, s, l)
        check(bounds(item, s, l.n)[0] >= 0)
    # The set of inputs yielding equality is a coset, or the empty set.
    eq = op(ir.payoff) != "!="
    code = f"""
    Answer solve(const Input& x){{
        using I=long long;
        I basis[63]={{}};
        auto reduce=[&](I v){{
            for(int j=62;j>=0;j--)if(v>>j&1)v^=basis[j];
            return v;
        }};
        // 終端の等式を満たす集合を、排他的論理和の基底で逆向きに更新する。
        for(int i=({cpp(l.size)})-1;i>=0;--i){{
            auto r=reduce({cpp(v)});
            if(r==0)continue;
            // 和集合なら独立な方向を加える。共通部分なら二つの集合が交わらない。
            if(bool({cpp(control)})=={str(eq).lower()})return {int(not eq)};
            basis[bit_width((unsigned long long)r)-1]=r;
        }}
        return (reduce(({cpp(ir.initial[a])})^({cpp(target)}))==0)=={str(eq).lower()};
    }}"""
    return machine(
        s,
        ir,
        "flow-affine",
        "O(N B)",
        64 * (1 + l.n),
        63,
        512,
        ["translation by XOR", "union or intersection of cosets"],
        ["終端の等式を満たす集合の基底"],
        code,
    )


def affine_cycle(ir, s, l):
    """Eliminate a one-to-one cyclic constraint; accumulate its piecewise linear cost."""
    check(ir.reduction in ("min", "max") and not ir.preconditions and len(l.active) == 2)
    a, b = l.active
    if ir.keys[a] == ir.payoff:
        a, b = b, a
    k = ir.keys[a]
    check(ir.keys[b] == ir.payoff and invariant(ir.initial[b]) and invariant(ir.default))
    (e,) = lifted(ir, l)
    d = e.domain
    check(d and d.start == 0 and not d.inclusive and d.step == 1 and op(d.stop) == "field")
    m = d.stop
    lo, hi = limit(s, m)
    check(1 <= lo <= hi <= 2**31 and 4 * (l.n + 1) * hi < 2**62 and l.pos == "i" and limit(s, l.size)[0] >= 1)
    cost = increment(e.dest[b], ir.payoff)
    check(cost in ("u", ("-", 0, "u")))
    point = e.dest[a]
    check(op(point) == "%" and point[2] == m and op(point[1]) == "+" and "u" in point[1][1:])
    shift = point[1][2] if point[1][1] == "u" else point[1][1]
    safe_items(shift, s, l)
    check(0 <= bounds(shift, s, l.n)[0] <= bounds(shift, s, l.n)[1] <= 2**31)
    (g,) = e.guards
    check(op(g) == "||" and g[1] in (("==", "i", 0), ("!", "i")) and op(g[2]) == "==")
    lhs, rhs = g[2][1:]
    if op(rhs) == "%":
        lhs, rhs = rhs, lhs
    check(op(lhs) == "%" and lhs[2] == m and op(lhs[1]) == "+" and set(lhs[1][1:]) == {point, k})
    check(op(rhs) == "item" and rhs[2] in (("-", "i", 1), "i"))
    f = s.fields[rhs[1]]
    check(("field", f["length"]) == l.size and f.get("offset", 0) == (-1 if rhs[2] != "i" else 0))
    check(
        f["element"]["min"] >= 0
        and any(
            t.get("kind") == "bound"
            and t.get("left") == rhs[1] + "[*]"
            and t["right"] == m[1]
            and t.get("coeff") == [0, 1, -1, 1]
            for t in s.domain.constraints
        )
    )
    check(max(map(abs, limit(s, ir.initial[b]))) + hi * l.n < 1 << (31 if s.kind == "int" else 62))
    sign = 1 if cost == "u" else -1
    code = f"""
    Answer solve(const Input& x){{
        using I=long long;
        const I m={cpp(m)};
        // 最初の値を決めると、各位置の値はその一次式を法 m で割った余りになる。
        vector<pair<I,I>> jumps;
        I offset=0,dir=1,total={cpp(ir.initial[b])},slope=0;
        for(int i=0;i<{cpp(l.size)};i++){{
            if(i){{offset=({cpp(rhs)}-offset+m)%m;dir=-dir;}}
            I a=((offset-{cpp(shift)})%m+m)%m;
            total+={sign}*a;
            slope+={sign}*dir;
            I at=dir==1?m-a:a+1;
            if(at<m)jumps.emplace_back(at,-dir*{sign}*m);
        }}
        // 余りが折り返す直前と直後だけ調べ、区間内は傾きで移動する。
        sort(jumps.begin(),jumps.end());
        I prev=0,ans={ir.reduction}<I>({cpp(ir.default)},total);
        for(int j=0;j<(int)jumps.size();){{
            I t=jumps[j].first;
            ans={ir.reduction}(ans,total+slope*(t-prev-1));
            total+=slope*(t-prev);
            while(j<(int)jumps.size()&&jumps[j].first==t)total+=jumps[j++].second;
            ans={ir.reduction}(ans,total);prev=t;
        }}
        return {ir.reduction}(ans,total+slope*(m-prev-1));
    }}"""
    return machine(
        s,
        ir,
        "flow-jumps",
        "O(N log N)",
        l.n * (12 + l.n.bit_length()),
        2 * l.n,
        48 * l.n,
        ["bijective residue update", "affine elimination", "piecewise linear extrema"],
        ["先頭の自由変数", "傾きと不連続点"],
        code,
    )


def xor_extremum(ir, s, l):
    """Project the image of binary translations to the bits that influence the objective."""
    check(s.kind in ("int", "int64") and ir.reduction in ("max", "min") and not ir.preconditions)
    check(invariant(ir.default) and limit(s, l.size)[0] >= 1)
    edges = lifted(ir, l)
    check(len(edges) == 2 and all(not e.guards and e.domain is None for e in edges))
    operands = (ir.payoff,) if ir.payoff in ir.keys else ir.payoff[1:]
    combine = op(ir.payoff)
    check(combine in (None, "+", "-") and len(operands) in (1, 2))
    bits = (31 if s.kind == "int" else 63) - int(combine == "+")
    columns = []
    for k in operands:
        j = ir.keys.index(k)
        check(j in l.active and invariant(ir.initial[j]))
        values = []
        for e in edges:
            term = e.dest[j]
            if term == k:
                values.append(0)
            else:
                check(op(term) == "^" and k in term[1:])
                values.append(term[1] if term[2] == k else term[2])
        for t in [ir.initial[j], *values]:
            safe_items(t, s, l)
            lo, hi = bounds(t, s, l.n)
            check(0 <= lo <= hi < 1 << bits)
        columns.append((cpp(ir.initial[j]), *map(cpp, values)))
    x, u, v = columns[0]
    y, a, b = columns[-1]
    # x+y = (x^y) + 2*(x & ~(x^y)), x-y = 2*(x & (x^y)) - (x^y).
    # Equal branch differences make x^y independent of every choice.
    check({u, v} == {a, b})
    mask = {None: "LLONG_MAX", "+": "~fixed", "-": "fixed"}[combine]
    result = {None: "z", "+": "fixed+2*z", "-": "z-(fixed-z)"}[combine]
    lo, hi = limit(s, ir.default)
    check(-(1 << (31 if s.kind == "int" else 63)) <= lo <= hi < 1 << (31 if s.kind == "int" else 63))
    exclude = ir.excluded_constant_paths
    forbidden = " + ".join("int(z==" + ("left" if i == 0 else "right") + ")" for i in exclude) or "0"
    body = f"""
    Answer solve(const Input& x){{
        using I=long long;
        int n={cpp(l.size)};
        I left={x},right=left,other={y};
        // 全て同じ枝を選んだ場合を基準にし、枝を切り替えたときの差を求める。
        for(int i=0;i<n;i++){{
            left^={u};right^={v};other^={a};
        }}
        I fixed=left^other,mask={mask};
        left&=mask;right&=mask;
        I basis[63]={{}};
        int rank=0;
        for(int i=0;i<n;i++){{
            I delta=(({u})^({v}))&mask;
            for(int j=62;j>=0&&delta;--j)if(delta>>j&1){{
                if(basis[j])delta^=basis[j];
                else{{basis[j]=delta;++rank;break;}}
            }}
        }}
        // 上位ビットから最適化し、下位の独立な二方向を残す。
        I best=left,p=0,q=0;
        for(int j=62;j>=0;--j)if(basis[j]){{
            best={ir.reduction}(best,best^basis[j]);
            q=p;p=basis[j];
        }}
        // 除外できる経路は高々二本。同じ値に達する経路の個数も調べる。
        int copies=1<<min(2,n-rank);
        I ans={cpp(ir.default)};
        for(I z:{{best,best^p,best^q,best^p^q}}){{
            if(copies>({forbidden}))ans={ir.reduction}(ans,{result});
        }}
        return ans;
    }}"""
    return machine(
        s,
        ir,
        "flow-affine-opt",
        "O(N B)",
        65 * l.n + 256,
        63,
        1024,
        [
            "common XOR translations",
            "objective bit projection",
            "uniform fiber multiplicity",
            "at most two excluded assignments",
        ],
        ["目的値に影響するビットの基底と次元"],
        body,
    )
