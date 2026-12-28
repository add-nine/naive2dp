"""Use the distance of permutation reads to find a history key for assignment reductions."""

from dataclasses import dataclass
from itertools import pairwise, permutations
from math import factorial

from choice_ir import bounds, cpp, op, subst, uses, value, walk
from choice_source import call, ident, nodes, one, part, statements, text, unwrap
from continuations import check
from flow_ir import Domain
from flow_loops import reduction
from flow_plan import Layer, invariant, limit, machine, safe_items
from flow_source import complement, declarations


@dataclass(frozen=True)
class Assignment:
    length: str
    base: int
    fixed: int
    start: int
    test: object
    cost: object
    how: str
    initial: object
    edges: tuple = ()
    accept: tuple = ()

    def evaluate(self, x, mod):
        n = x[self.length]
        seq = tuple(range(self.base, self.base + n))
        result = value(self.initial, x, {})
        graph = set()
        if self.edges:
            key, directions = self.edges
            for row in x[key]:
                for a, b in directions:
                    graph.add((row[a], row[b]))
        for p in permutations(seq[self.fixed :]):
            path = seq[: self.fixed] + p
            score = 0
            for i in range(self.start, n):
                env = {
                    "i": i,
                    "last": path[i - 1],
                    "next_value": path[i],
                    "linked": int((path[i - 1], path[i]) in graph),
                }
                if not value(self.test, x, env):
                    break
                score += value(self.cost, x, env)
            else:
                if not all(value(g, x, {"score": score}) for g in self.accept):
                    continue
                if self.how == "count":
                    result += 1
                else:
                    result = (min if self.how == "min" else max)(result, score)
        return result % mod if mod else result


def matrix(reader, decl, loop):
    check(text(part(decl, "type")) == "bool" and len(nodes(decl)) == 2)
    a = part(decl, "declarator")
    check(text(part(a, "value")).replace(" ", "") == "{}")
    b = part(a, "declarator")
    for _ in range(2):
        check(b.type == "array_declarator" and part(b, "size").type == "number_literal")
        b = part(b, "declarator")
    name = ident(b)
    check(loop.type == "for_range_loop")
    field = reader.field(part(loop, "right"))
    spec = reader.s.fields[field]
    check(spec["type"] == "array" and spec["element"]["type"] == "record")
    cols = spec["element"]["fields"]
    names = list(map(ident, nodes(part(loop, "declarator"))))
    check(len(names) == len(cols) == 2 and len(set(names)) == 2)
    bind = dict(zip(names, cols, strict=True))
    directions = []
    (st,) = statements(part(loop, "body"))
    v = unwrap(st)
    while v.type == "assignment_expression":
        check(text(part(v, "operator")) == "=")
        target = part(v, "left")
        left = part(target, "argument")
        check(ident(part(left, "argument")) == name)
        first, second = (bind[ident(one(part(t, "indices")))] for t in (left, target))
        check(first != second)
        directions.append((first, second))
        v = unwrap(part(v, "right"))
    check(reader.expr(v, {}) == 1 and directions)
    return name, (field, tuple(directions))


def extract(reader):
    reader.stage = "permutation dependencies"
    env = {}
    body = reader.body
    p = None
    adj = ()
    while body[0].type == "declaration":
        decl, *body = body
        ty = text(part(decl, "type")).replace("std::", "").replace(" ", "")
        if ty == "vector<int>":
            check(not p)
            ((_, p, init),) = declarations(decl)
            length = reader.expr(one(init), env)
            check(op(length) == "field")
            fn, args = call(body[0])
            check(
                fn == "iota"
                and len(args) == 3
                and [text(a) for a in args[:2]] == [p + ".begin()", p + ".end()"]
            )
            base = reader.expr(args[2], env)
            check(base in (0, 1))
            body = body[1:]
            reader.arrays[p] = "permutation"
        elif ty == "bool" and part(part(decl, "declarator"), "declarator").type == "array_declarator":
            check(not adj)
            k, adj = matrix(reader, decl, body[0])
            reader.arrays[k] = "graph"
            body = body[1:]
        else:
            reader.add_vars(decl, env)
    check(p and len(body) == 2 and body[0].type == "do_statement")
    fn, args = call(part(body[0], "condition"))
    check(fn == "next_permutation" and len(args) == 2 and text(args[1]) == p + ".end()")
    first = text(args[0]).replace(" ", "")
    check(first in (p + ".begin()", p + ".begin()+1"))
    fixed = int(first.endswith("+1"))
    # Model one permutation as one iteration of an outer loop. Only an
    # associative reduction is allowed to escape.
    from choice_source import returned

    ret = unwrap(returned(body[1]))
    if ret.type == "binary_expression" and text(part(ret, "operator")) == "%":
        check(reader.expr(part(ret, "right"), env) == reader.s.output.get("modulus"))
        ret = unwrap(part(ret, "left"))
    ans = ident(ret)
    initial = env[ans]
    env[ans] = ("acc", ans)
    reader.captured = {ans}
    reader.record(body[0], ans, "init", initial, (), ())
    reader.block(statements(part(body[0], "body")), env, (), ("permutation",))
    reader.record(body[1], "return", "=", ("acc", ans), (), ())
    _, writes, out, how, score = reduction(reader.effects, reader.s)
    init, change = writes
    check(out.loops == init.loops == ("permutation",) and not init.guards)
    check(init.action == "init" and change.target == init.target)
    accept = ()
    if out.guards or score != ("acc", init.target):
        check(how == "count" and init.rhs == 0 and change.action == "+=" and not change.guards)
        accept = tuple(subst(t, {("acc", init.target): "score"}) for t in out.guards)
        if score != 1:
            check(op(score) in ("<", "<=", ">", ">=", "=="))
            accept += (subst(score, {("acc", init.target): "score"}),)
        check(
            accept
            and all(
                op(t) in ("<", "<=", ">", ">=", "==") and t[1] == "score" and invariant(t[2]) for t in accept
            )
        )
    _, dom = change.loops
    check(dom in (Domain(0, length), Domain(1, length)))
    check(1 <= limit(reader.s, length)[0] and reader.s.small_bounds(length[1])[1] <= 9)
    if how == "count" and not accept:
        check(init.rhs == 1 and change.action == "=" and change.rhs == 0 and change.guards)
        test = complement(change.guards)
        cost = 0
    else:
        check(init.rhs == 0 and change.action == "+=" and not change.guards)
        test = 1
        cost = change.rhs
    mapping = {("lookup", "permutation", "u1"): "next_value", "u1": "i"}
    if dom.start:
        mapping[("lookup", "permutation", ("-", "u1", 1))] = "last"

    def lower(e):
        e = subst(e, mapping)
        if adj:
            e = subst(e, {("lookup", ("lookup", "graph", "last"), "next_value"): "linked"})
        check(not any(op(t) in ("lookup", "acc") for t in walk(e)))
        safe_items(e, reader.s, Layer(0, length, 0, "i", ()))
        return e

    return Assignment(
        length[1],
        base,
        fixed,
        dom.start,
        lower(test),
        lower(cost),
        how,
        initial,
        adj,
        accept,
    )


def assignment_table(ir, s):
    n = s.fields[ir.length]["max"]
    check(1 <= n <= 22 and s.kind in ("modular", "int", "int64"))
    mod = s.output.get("modulus")
    check(ir.how == "count" or not mod)
    prev = any(uses(e, k) for e in (ir.cost, ir.test) for k in ("last", "linked"))
    variables = {
        "next_value": (ir.base, n - 1 + ir.base),
        "last": (ir.base, n - 1 + ir.base),
        "linked": (0, 1),
    }
    bounds(ir.test, s, n, variables)
    lo, hi = bounds(ir.cost, s, n, variables)
    bits = 31 if s.kind == "int" else 63
    check(
        (mod or factorial(n) < 1 << bits)
        if ir.how == "count"
        else max(abs(lo), abs(hi)) * n < (1 << bits) - 1
    )
    check(not ir.fixed or ir.start == 1)
    graph = ""
    if ir.edges:
        key, arcs = ir.edges
        graph = f"""bool graph[{n + 1}][{n + 1}]={{}};
        for(const auto& row:x.{key}){{"""
        for a, b in arcs:
            graph += (
                f"""if(0<=row.{a}&&row.{a}<={n}&&0<=row.{b}&&row.{b}<={n})graph[row.{a}][row.{b}]=true;"""
            )
        graph += "}"
    width = n if prev else 1
    cells = width * (1 << n)
    zero = {"min": "LLONG_MAX", "max": "LLONG_MIN", "count": "0"}[ir.how]

    def fold(dest, v):
        if ir.how == "count":
            return f"{dest}+=({v});" + (f"if({dest}>={mod}){dest}-={mod};" if mod else "")
        return f"{dest}={ir.how}<long long>({dest},{v});"

    body = f"""
    Answer solve(const Input& x){{
        int n=x.{ir.length},width={"n" if prev else 1};
        {graph}
        // 使用済み集合と、後続の判定から参照する履歴を添字にする。
        vector<long long> dp((1<<n)*width,{zero});
        dp[{ir.fixed}*width]={int(ir.how == "count")};
        for(int mask={ir.fixed};mask<(1<<n);mask++){{
            int i=__builtin_popcount(mask);
            for(int q=0;q<width;q++){{
                long long cur=dp[mask*width+q],last=q+{ir.base};
                if(cur=={zero})continue;
                for(int j=0;j<n;j++)if(!(mask>>j&1)){{
                    long long next_value=j+{ir.base};
                    {"bool linked=graph[last][next_value];" if ir.edges else ""}
                    if(i>={ir.start}&&!({cpp(ir.test)}))continue;
                    auto& v=dp[(mask|(1<<j))*width+{"j" if prev else "0"}];
                    {fold("v", f"cur+(i>={ir.start}?{cpp(ir.cost)}:0)")}
                }}
            }}
        }}
        long long ans={cpp(ir.initial)};
        for(int q=0;q<width;q++){{
            long long v=dp[((1<<n)-1)*width+q];
            {fold("ans", "v")}
        }}
        return ans;
    }}"""
    return machine(
        s,
        ir,
        "flow-assignment",
        "O(2^N N H)",
        n * cells,
        cells,
        8 * cells,
        ["prefix read distance", "permutation multiplicity"],
        ["使用済み集合", *(["直前の値"] if prev else [])],
        body,
    )


def endpoints(ir, s):
    check(not ir.edges and not ir.fixed and not ir.start and ir.how == "max" and ir.test == 1)
    check(s.kind in ("int", "int64") and op(ir.cost) == "*")
    weight, dist = ir.cost[1:]
    if op(weight) == "abs":
        weight, dist = dist, weight
    check(op(dist) == "abs" and op(dist[1]) == "-" and "next_value" in dist[1][1:])
    center = dist[1][1] if dist[1][2] == "next_value" else dist[1][2]
    n = s.fields[ir.length]["max"]
    check(not any(uses(v, "next_value") or uses(v, "last") for v in (weight, center)))
    a, b = bounds(weight, s, n)
    c, d = bounds(center, s, n)
    check(a >= 0 and max(abs(c), abs(d)) + n + 1 < 2**62)
    check(n * b * (max(abs(c), abs(d)) + n + 1) < 1 << (31 if s.kind == "int" else 63))
    body = f"""
    Answer solve(const Input& x){{
        const int n=x.{ir.length};
        vector<pair<long long,long long>> items;
        for(int i=0;i<n;i++)items.emplace_back({cpp(weight)},{cpp(center)});
        // 最大の重みの割当先を遠い側の端へ交換しても、相手の損失は増分を超えない。
        sort(items.rbegin(),items.rend());
        vector<long long> dp(n+1);
        for(int i=0;i<n;i++){{
            auto [w,p]=items[i];
            // 左側から使った個数が決まれば、右側の残りも決まる。
            for(int j=i;j>=0;j--){{
                long long a=dp[j]+w*abs(p-({ir.base}+j));
                long long b=dp[j]+w*abs(p-({ir.base}+n-1-i+j));
                dp[j+1]=max(dp[j+1],a);dp[j]=b;
            }}
        }}
        return max<long long>({cpp(ir.initial)},*max_element(dp.begin(),dp.end()));
    }}"""
    return machine(
        s,
        ir,
        "flow-ends",
        "O(N²)",
        4 * n * n,
        3 * n,
        48 * n,
        ["nonnegative weights", "Lipschitz exchange", "two interval endpoints"],
        ["左端から使用した個数"],
        body,
    )


def permutation_rows(ir):
    """Use the population of a growing set as the row of a partial bijection."""
    check(ir.initial == (0,) and ir.plain and ir.reduction == "count" and ir.payoff == 1 and ir.default == 0)
    check(not (ir.controller or ir.excluded_constant_paths or ir.preconditions))
    (e,) = ir.edges
    check(e.domain and not e.weight and e.dest == (("|", "r0", ("<<", 1, "u")),))
    n = e.domain.stop
    check(op(n) == "field" and e.domain == Domain(0, n))
    check(ir.boundary == ("==", "r0", ("-", ("<<", 1, n), 1)))
    fresh = ("!", ("&", (">>", "r0", "u"), 1))
    check(fresh in e.guards)
    predicate = 1
    for g in e.guards:
        if g != fresh:
            term = subst(g, {("popcount", "r0"): "i", "u": "next_value"})
            check(not uses(term, "r0"))
            predicate = term if predicate == 1 else ("&&", predicate, term)
    return Assignment(n[1], 0, 0, 0, predicate, 0, "count", 0)


def outside(test, s, radius):
    """Prove a constant truth value when the two indices are far apart."""
    if isinstance(test, int):
        return bool(test)
    kind = op(test)
    if kind == "!":
        child = outside(test[1], s, radius)
        return None if child is None else not child
    if kind in ("&&", "||"):
        left, right = (outside(x, s, radius) for x in test[1:])
        dominant = kind == "||"
        if dominant in (left, right):
            return dominant
        return None if None in (left, right) else not dominant
    if kind not in (">", "<", ">=", "<=", "==", "!="):
        return
    _, a, b = test
    if op(a) == "abs" and a[1] in (("-", "i", "next_value"), ("-", "next_value", "i")) and invariant(b):
        _, hi = limit(s, b)
        if radius >= hi - int(kind in ("<", ">=")):
            return kind in (">", ">=", "!=")


def band_assignment(source, s):
    """Expand the permanent around a constant background. Only changed
    entries have to stay in the frontier. A background of one leaves an
    arbitrary permutation of the unmatched rows and columns.
    """
    ir = source if isinstance(source, Assignment) else permutation_rows(source)
    check(ir.how == "count" and not (ir.accept or ir.start or ir.fixed or ir.edges or ir.initial or ir.cost))
    check(s.kind == "modular" and ir.base == 0 and 1 <= s.fields[ir.length]["min"])
    n = s.fields[ir.length]["max"]
    check(n < 2**29 and s.small_bounds(ir.length)[1] <= 12)
    safe_items(ir.test, s, Layer(0, ("field", ir.length), n, "i", ()))
    bounds(ir.test, s, n, {"next_value": (0, n - 1)})
    check(not any(op(t) in ("<<", ">>", "&", "|", "^", "ones", "popcount") for t in walk(ir.test)))
    for radius in range(12):
        background = outside(ir.test, s, radius)
        if background is not None:
            break
    else:
        raise ValueError("support not bounded")
    width = 1 << (2 * radius)
    rows = n + 1 if background else 1
    cells = width * rows
    check(cells < 2**29)
    if background:
        degree = "i"
        retain = "next[k][mask>>1]+=cur;"
        finish = """
        // 選んだ禁止位置が k 個なら残りは (n-k)! 通り。包除原理で符号を交互に変える。
        Mint ans=0,factorial=1;
        for(int k=n;k>=0;--k){
            Mint ways=accumulate(dp[k].begin(),dp[k].end(),Mint(0));
            ans+=((k&1)?-ways:ways)*factorial;
            factorial*=n-k+1;
        }
        return ans.val();
        """
    else:
        degree = "0"
        retain = ""
        finish = "return accumulate(dp[0].begin(),dp[0].end(),Mint(0)).val();"
    code = f"""
    #include <atcoder/modint>
    Answer solve(const Input& x){{
        using Mint=atcoder::static_modint<{s.output["modulus"]}>;
        const int n=x.{ir.length};
        constexpr int radius={radius},width=1<<(2*radius);
        using Row=array<Mint,width>;
        vector<Row> dp({"n+1" if background else "1"}),next(dp.size());
        dp[0][0]=1;
        for(int i=0;i<n;++i){{
            // 左端を過ぎた列は後の行で参照されない。重なり得る範囲だけを記録する。
            int options=0;
            for(int j=max(0,i-radius);j<=min(n-1,i+radius);++j){{
                long long next_value=j;
                if({"!" if background else ""}({cpp(ir.test)}))options|=1<<(j-i+radius);
            }}
            fill(next.begin(),next.end(),Row{{}});
            for(int k=0;k<={degree};++k)for(int mask=0;mask<width;++mask){{
                Mint cur=dp[k][mask];
                if(!cur.val())continue;
                {retain}
                for(int free=options&~mask;free;free&=free-1){{
                    int bit=free&-free;
                    next[{"k+1" if background else "0"}][(mask|bit)>>1]+=cur;
                }}
            }}
            dp.swap(next);
        }}
        {finish}
    }}
    """
    return machine(
        s,
        source,
        "flow-rooks" if background else "flow-band",
        "O(N² W 2^W)" if background else "O(N W 2^W)",
        n * cells * (2 * radius + 4),
        2 * cells,
        8 * cells + 32 * rows,
        [
            "one unused column per row",
            f"constant background {int(background)} outside radius {radius}",
            "multilinear expansion on distinct rows and columns",
        ],
        ["境界内の使用済み列"] + (["選んだ位置の個数"] if background else []),
        code,
    )


@dataclass(frozen=True)
class Transport:
    """Separable terms do not depend on the matching. A hinge counts crossings of cuts."""

    length: str
    field: str
    bound: str
    mod: int
    slope: int
    linear: int
    step: int
    bend: int
    exact: bool

    def describe(self):
        from dataclasses import asdict

        return {"topology": "assignment", "cost": "slope*v + linear*i + bend*max(step*i-v,0)", **asdict(self)}

    def evaluate(self, x):
        from collections import Counter

        a = x[self.field]
        dp = {0: Counter({0: 1})}
        for i in range(len(a)):
            out = {}
            for mask, row in dp.items():
                for j, v in enumerate(a):
                    if mask >> j & 1:
                        continue
                    cost = self.slope * v + self.linear * i + self.bend * max(self.step * i - v, 0)
                    dest = out.setdefault(mask | 1 << j, Counter())
                    for w, c in row.items():
                        dest[w + cost] += c
            dp = out
        row = dp[(1 << len(a)) - 1]
        k = x[self.bound]
        return (row[k] if self.exact else sum(c for w, c in row.items() if w <= k)) % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        from indexed import Plan

        n = s.fields[self.length]["max"]
        width = 1 + self.step * n * (n - 1) // 2
        cells = 2 * (n + 1) * width
        yield Plan(
            "crossing-counts",
            "O(N² W)",
            5 * n * n * width,
            cells,
            4 * cells + 128 * n + 65536 + s.input_bytes(),
            "modint",
        )

    def cpp(self, plan):
        base = f"1LL*{self.slope}*v"
        sign = 1 if self.bend > 0 else -1
        test = "if(delta<0||delta%rate!=0)return 0;" if self.exact else "if(delta<0)return adjust(0);"
        cap = "if(limit>bound)return 0;" if self.exact else "if(limit>=bound)return adjust(total);"
        result = "dp[K]" if self.exact else "accumulate(dp.begin(),dp.begin()+width,Mint(0))"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length};
            constexpr int step={self.step},rate={abs(self.bend)};
            long long fixed_cost=1LL*({self.linear})*n*(n-1)/2;
            Mint total=1;
            // すべての割当で共通の項を取り出す。残りは、各境界を右向きに横切る辺の総延長。
            vector<pair<int,bool>> events;
            for(int i=0;i<n;++i){{
                int v=x.{self.field}[i];
                fixed_cost+={base};
                events.emplace_back(min(v,step*(n-1)),true);
                events.emplace_back(i*step,false);
                total*=i+1;
            }}
            auto adjust=[&](Mint ans){{return {"(total-ans)" if sign < 0 and not self.exact else "ans"}.val();}};
            long long delta=({sign})*(x.{self.bound}-fixed_cost){"" if sign > 0 or self.exact else "-1"};
            {test}
            long long limit=delta/rate;
            int bound=step*n*(n-1)/2;
            {cap}
            int K=limit,width=K+1;
            vector<Mint> dp((n+1)*width),next(dp.size());
            dp[0]=1;
            sort(events.begin(),events.end());
            int rows=0,cols=0,last=0;
            for(auto [pos,item]:events){{
                fill(next.begin(),next.end(),0);
                // 未確定の要素数 j から未確定の位置数も決まる。同じ座標の点も一つずつ処理する。
                for(int j=max(0,rows-cols);j<=min(rows,n-cols);++j){{
                    int shift=j*(pos-last);
                    int count=item?j+cols-rows:j;
                    int open=j+int(item),close=open-1;
                    for(int t=shift;t<=K;++t){{
                        Mint v=dp[j*width+t-shift];
                        next[open*width+t]+=v;
                        if(count) next[close*width+t]+=v*count;
                    }}
                }}
                dp.swap(next);
                rows+=item;
                cols+=!item;
                last=pos;
            }}
            return adjust({result});
        }}"""


def infer_transport(s, oracle, seed, log):
    from random import Random

    from choices import columns, ref
    from identify import identify

    if (
        s.kind != "modular"
        or len(s.lengths) != 1
        or len(s.fields) != 3
        or s.domain.cases
        or s.shifted
        or s.domain.constraints
    ):
        return []
    (n,) = s.lengths
    cols = columns(s, n)
    if len(cols) != 1 or cols[0].attr or cols[0].minimum != 0 or cols[0].maximum >= 2**31:
        return []
    a = cols[0].array
    (k,) = s.fields.keys() - {n, a}
    if s.fields[k]["type"] != "int" or s.fields[k]["min"] != 0 or s.fields[n]["max"] > 200:
        return []
    if any(s.small_bounds(key)[0] != 0 for key in (ref(cols[0]), k)) or s.small_bounds(n)[0] != 1:
        return []
    amount = min(16, s.small_bounds(k)[1])
    if amount < 8 or s.small_bounds(ref(cols[0]))[1] < 4 or not 4 <= s.small_bounds(n)[1] <= 10:
        return []
    mod = s.output["modulus"]
    if mod <= 24:
        return []

    def point(data, b):
        return {n: len(data), a: data, k: b}

    if oracle.ask(point([0], 0)) != 1:
        return []
    exact = oracle.ask(point([0], 1)) == 0

    # On a constant input every bijection has the same cost. Discrete differences
    # in the row count expose individual assignment costs, including their bends.
    def threshold(size, v):
        def hits(b):
            return oracle.ask(point([v] * size, b)) == factorial(size)

        if exact:
            return next((b for b in range(amount + 1) if hits(b)), None)
        if not hits(amount):
            return None
        lo, hi = -1, amount
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if hits(mid):
                hi = mid
            else:
                lo = mid
        return hi

    slope = threshold(1, 1)
    if slope is None or 4 * slope > amount:
        return []
    score = []
    for v in range(5):
        cost = threshold(2, v)
        if cost is None:
            return []
        score.append(cost - 2 * slope * v)
    if score[-1] != score[-2]:
        return []
    diff = [b - a0 for a0, b in pairwise(score)]
    step = sum(d != 0 for d in diff)
    if not step or diff != [diff[0]] * step + [0] * (4 - step):
        return []
    model = Transport(n, a, k, mod, slope, score[-1], step, -diff[0], exact)
    rng = Random(seed)
    probes = [
        point([rng.randrange(5) for _ in range(rng.randint(2, 4))], rng.randint(0, amount)) for _ in range(42)
    ]
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class ConsecutiveRuns:
    """A nonnegative price for every break lets us forget the previous position."""

    n: str
    left: str
    right: str
    fee: str
    rate: int
    degree: int
    multiplier: int
    offset: int

    def describe(self):
        from dataclasses import asdict

        return {"topology": "assignment", "operator": "run partition", **asdict(self)}

    def evaluate(self, x):
        # Keep the predecessor in the reference interpreter.
        a, b = x[self.left], x[self.right]
        row = {(0, -1): 0}
        fee = self.offset + self.multiplier * x[self.fee]
        for i, y in enumerate(b):
            after = {}
            for (mask, last), v in row.items():
                for j, t in enumerate(a):
                    if mask >> j & 1:
                        continue
                    z = v + self.rate * abs(t - y) ** self.degree + (fee if i and last + 1 != j else 0)
                    key = (mask | 1 << j, j)
                    after[key] = min(z, after.get(key, z))
            row = after
        return min(row.values())

    def bounded_evaluate(self, x):
        if x[self.n] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        from indexed import Plan

        n = s.fields[self.n]["max"]
        u, v = (s.fields[p]["element"] for p in (self.left, self.right))
        distance = max(abs(u["min"] - v["max"]), abs(v["min"] - u["max"]))
        price = s.fields[self.fee]
        if self.multiplier * price["min"] + self.offset < 0 or distance >= 1 << 62:
            return
        peak = self.rate * distance**self.degree + self.multiplier * price["max"] + abs(self.offset)
        if n * peak >= 2**63 - 1:
            return
        # For length l, exactly (n-l+1)*2^(n-l) choices of interval and prior mask.
        transitions = sum((i + 1) << i for i in range(n))
        yield Plan(
            "run-assignment",
            "O(N 2^N)",
            5 * transitions,
            (1 << n) + n * n,
            8 * ((1 << n) + n * n) + s.input_bytes() + 65536,
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n};
            long long fee=1LL*{self.multiplier}*x.{self.fee}{self.offset:+d};
            vector<vector<long long>> cost(n,vector<long long>(n));
            for(int i=0;i<n;++i)for(int j=0;j<n;++j){{
                long long d=abs(1LL*x.{self.left}[j]-x.{self.right}[i]);
                cost[i][j]=d*{self.rate}{"*d" if self.degree == 2 else ""};
            }}
            // 余分に分けても安くならないので、連続する部分を一度に割り当てる。
            unsigned full=(1u<<n)-1;
            vector<long long> best(full+1,LLONG_MAX);
            best[0]=0;
            for(unsigned mask=0;mask<full;++mask){{
                int i=popcount(mask);
                for(unsigned bits=full^mask;bits;bits&=bits-1){{
                    int l=countr_zero(bits);
                    unsigned next=mask;
                    long long v=best[mask]+(mask?fee:0);
                    for(int j=l;j<n&&!(mask>>j&1);++j){{
                        next|=1u<<j;
                        v+=cost[i+j-l][j];
                        best[next]=min(best[next],v);
                    }}
                }}
            }}
            return best.back();
        }}"""


def infer_run_assignment(s, oracle, seed, log):
    from random import Random

    from choices import columns, ref
    from identify import identify

    if (
        s.kind != "int64"
        or s.domain.cases
        or s.shifted
        or s.domain.constraints
        or len(s.lengths) != 1
        or len(s.fields) != 4
    ):
        return []
    (n,) = s.lengths
    if not (
        s.small_bounds(n)[0] == 1
        and 4 <= s.small_bounds(n)[1] <= 10
        and s.fields[n]["min"] == 1
        and s.fields[n]["max"] <= 22
    ):
        return []
    cols = columns(s, n)
    if len(cols) != 2 or any(c.attr for c in cols):
        return []
    a, b = (c.array for c in cols)
    (k,) = s.fields.keys() - {n, a, b}
    if s.fields[k]["type"] not in ("int", "int64"):
        return []
    l, r = s.small_bounds(k)
    low, hi = zip(*(s.small_bounds(ref(c)) for c in cols), strict=True)
    u, z = max(low), min(hi) - max(low)
    if not (0 <= l <= 8 and r >= l + 2 and z >= 12):
        return []

    def point(p, q, t):
        return {n: len(p), a: [u + i for i in p], b: [u + i for i in q], k: t}

    if oracle.ask(point([0], [0], l)):
        return []
    rate = oracle.ask(point([0], [1], l))
    if not 1 <= rate <= 100:
        return []
    two = oracle.ask(point([2], [0], l))
    if two not in (rate * 2, rate * 4):
        return []
    degree = 1 if two == rate * 2 else 2
    # A single transposition isolates the price of one discontinuity if
    # keeping the two positions in place is strictly more expensive.
    gap = min(z, 1000)
    v, w = [oracle.ask(point([0, gap], [gap, 0], t)) for t in (l, l + 1)]
    if not 0 <= v < w < 2 * rate * gap**degree:
        return []
    model = ConsecutiveRuns(n, a, b, k, rate, degree, w - v, v - l * (w - v))
    if not any(model.plans(s)):
        return []
    rng = Random(seed)
    probes = []
    for _ in range(30):
        p = rng.sample(range(min(z, 30) + 1), rng.randint(3, 4))
        q = rng.sample(p, len(p))
        probes.append(point(p, q, rng.randint(l, min(r, l + 8))))
    return identify(s, oracle, [model], probes, log)
