"""Recover a partial order from pair queries and compile its chains by row insertion."""

import random
from dataclasses import asdict, dataclass
from itertools import pairwise, permutations, product
from math import atan2, gcd

from choices import columns, make_rows, ref
from contract import cpp_char
from identify import identify
from indexed import Column, Plan
from linear_fit import fit_integer, linear_cpp


@dataclass(frozen=True)
class Points:
    length: str
    fields: tuple[Column, ...]
    axes: tuple[tuple[int, int], ...]
    strict: tuple[bool, bool]

    def pairs(self, x):
        for i in range(x[self.length]):
            a, b = (
                (c.value(x, i) for c in self.fields)
                if len(self.fields) == 2
                else (i + 1, self.fields[0].value(x, i))
            )
            yield tuple(u * a + v * b for u, v in self.axes)

    def bound(self, n):
        sizes = [max(abs(c.minimum), abs(c.maximum)) for c in self.fields]
        if len(sizes) == 1:
            sizes.insert(0, n)
        if all(abs(u) * sizes[0] + abs(v) * sizes[1] < 2**63 for u, v in self.axes):
            return n

    def cpp(self):
        terms = ["1LL*" + c.cpp() for c in self.fields]
        if len(terms) == 1:
            terms.insert(0, "(i+1LL)")
        a, b = (linear_cpp(axis, terms) for axis in self.axes)
        return f"""points.reserve(n);
        for(int i=0;i<n;++i)points.emplace_back({a},{b});"""


@dataclass(frozen=True)
class Matches:
    """A sparse join. Distinct input values bound the number of matching pairs."""

    length: str
    left: str
    right: str
    multiples: bool
    strict = (True, True)

    def pairs(self, x):
        for i, a in enumerate(x[self.left]):
            for j, b in enumerate(x[self.right]):
                if b == a or (self.multiples and b % a == 0):
                    yield i, j

    def bound(self, n):
        # Group divisors in [2^i, 2^(i+1)). Each group contributes at most n pairs.
        return n * n.bit_length() if self.multiples else n

    def cpp(self):
        add = (
            "for(long long b=a;b<=n;b+=a)points.emplace_back(i,pos[b]);"
            if self.multiples
            else "points.emplace_back(i,pos[a]);"
        )
        return f"""// 対応する値の位置だけを列挙する。
        points.reserve({"size_t(n)*bit_width(unsigned(n))" if self.multiples else "n"});
        vector<int> pos(n+1);
        for(int i=0;i<n;++i)pos[x.{self.right}[i]]=i;
        for(int i=0;i<n;++i){{
            int a=x.{self.left}[i];
            {add}
        }}"""


@dataclass(frozen=True)
class Chains:
    source: Points | Matches
    count: int = 1
    cut: tuple[Column, ...] = ()
    records: bool = False
    output: tuple = (0, 0, 1)

    def describe(self):
        return {
            "topology": "scan",
            "learner": "chains",
            "relation": type(self.source).__name__,
            **asdict(self),
        }

    def evaluate(self, x):
        # Independent of sorting ties and of the insertion tableau. Assign each
        # selected point to a chain, identifying states up to chain permutation.
        sx, sy = self.source.strict
        dp = {(): 0}
        gain, high = 0, None
        for a, b in sorted(self.source.pairs(x)):
            if self.records and (high is None or b >= high + sy):
                gain += 1
                high = b
                continue
            nxt = dp.copy()
            for ends, value in dp.items():
                for i in range(min(len(ends) + 1, self.count)):
                    if i < len(ends):
                        u, v = ends[i]
                        if u + sx > a or v + sy > b:
                            continue
                    key = tuple(sorted((*ends[:i], *ends[i + 1 :], (a, b))))
                    nxt[key] = max(nxt.get(key, 0), value + 1)
            dp = nxt
        if not self.cut:
            a, b, c = self.output
            return a + b * x[self.source.length] + c * (gain + max(dp.values()))
        r, t = self.cut
        return [
            max(
                v for ends, v in dp.items() if all(a <= r.value(x, i) and b <= t.value(x, i) for a, b in ends)
            )
            for i in range(len(x[r.array]))
        ]

    def plans(self, schema):
        n = schema.fields[self.source.length]["max"]
        m = self.source.bound(n)
        q = schema.fields[schema.fields[self.cut[0].array]["length"]]["max"] if self.cut else 0
        if m is None or max(n, m, q) >= 2**31 - 1:
            return
        cells = 2 * m + (self.count + 1) * n + 4 * q
        yield Plan(
            "chain-insertion",
            "O(K (M + Q) log(M + Q + 1))",
            (m + q) * (self.count + 2) * max(1, (m + q).bit_length()),
            cells,
            8 * cells + 64 * self.count,
        )

    def cpp(self, plan):
        sx, sy = self.source.strict
        # With strict x, equal x must be visited in descending y order.
        # If just one axis is strict, discovery puts it second.
        assert not sx or sy
        tie = ">" if sx else "<"
        search = "lower_bound" if sy else "upper_bound"
        ordered = isinstance(self.source, Points) and len(self.source.fields) == 1
        code = f"""Answer solve(const Input& x){{
            const int n=x.{self.source.length};
            vector<pair<long long,long long>> points;
            {self.source.cpp()}
        """
        if not ordered:
            code += f"""// 第一座標が同じ点の順序で、等号を許すかを制御する。
            sort(points.begin(),points.end(),[](auto a,auto b){{
                if(a.first!=b.first)return a.first<b.first;
                return a.second{tie}b.second;
            }});"""
        if self.records:
            code += """// 最大値を更新する要素を取り出し、残った列を処理する。
            long long records=0,high=LLONG_MIN;"""
        peel = f"if(y{'>' if sy else '>='}high){{high=y;++records;return;}}" if self.records else ""
        code += f"""
            // 行挿入で先頭 {self.count} 行を保つ。行の長さの和が選べる点の最大数になる。
            array<vector<long long>,{self.count}> rows;
            for(auto& row:rows)row.reserve(n);
            auto insert_point=[&](long long y){{
                {peel}
                for(auto& row:rows){{
                    auto it={search}(row.begin(),row.end(),y);
                    if(it==row.end()){{row.push_back(y);break;}}
                    swap(*it,y);
                }}
            }};
        """
        if not self.cut:
            return (
                code
                + f"""for(auto [a,b]:points)insert_point(b);
            long long ans={"records" if self.records else "0"};
            for(const auto& row:rows)ans+=row.size();
            return {linear_cpp(self.output, ("1", "1LL*n", "ans"))};}}"""
            )
        r, t = self.cut
        return (
            code
            + f"""// 問い合わせを第一座標の順に処理し、各行で第二座標の上限までを数える。
            vector<tuple<long long,long long,int>> queries;
            queries.reserve(x.{r.array}.size());
            for(int i=0;i<int(x.{r.array}.size());++i)queries.emplace_back({r.cpp()},{t.cpp()},i);
            sort(queries.begin(),queries.end());
            Answer ans(queries.size());
            size_t j=0;
            for(auto [r,t,i]:queries){{
                while(j<points.size() && points[j].first<=r)insert_point(points[j++].second);
                for(const auto& row:rows)ans[i]+=upper_bound(row.begin(),row.end(),t)-row.begin();
            }}
            return ans;}}"""
        )


@dataclass(frozen=True)
class EditedChain:
    """A chain with a bounded number of arbitrary integer substitutions."""

    source: Points
    edits: int

    def describe(self):
        return {"topology": "scan", "learner": "chains", "operator": "substitute", **asdict(self)}

    def evaluate(self, x):
        # Minimum tail for a length and edit count. When editing, use the
        # smallest feasible integer, including an initial run below all keys.
        pairs = list(self.source.pairs(x))
        low = min((y for _, y in pairs), default=0) - len(pairs) - 1
        step = int(self.source.strict[1])
        dp = {(0, 0): low}
        for _, y in pairs:
            nxt = dp.copy()
            for (k, size), v in dp.items():
                if v + step <= y:
                    nxt[k, size + 1] = min(nxt.get((k, size + 1), y), y)
                if k < self.edits:
                    nxt[k + 1, size + 1] = min(nxt.get((k + 1, size + 1), v + step), v + step)
            dp = nxt
        return max(size for _, size in dp)

    def plans(self, schema):
        n = schema.fields[self.source.length]["max"]
        c = self.source.fields[0]
        if n >= 2**31 - 1 or max(abs(c.minimum), abs(c.maximum)) + self.edits >= 2**63:
            return
        layers = self.edits + 1
        cells = (layers + 6) * n + 1
        yield Plan(
            "chain-edits",
            "O((K+1)² N log(N+1))",
            (2 * layers * (layers + 1) + 1) * n * max(n.bit_length(), 1),
            cells,
            8 * cells + 64 * layers,
        )

    def cpp(self, plan):
        test = "lower_bound" if self.source.strict[1] else "upper_bound"
        threshold = "a[i]-d" if self.source.strict[1] else "a[i]"
        return f"""Answer solve(const Input& x){{
            constexpr int k={self.edits};
            int n=x.{self.source.length};
            vector<long long> a(n);
            for(int i=0;i<n;++i)a[i]={self.source.axes[1][1]}LL*{self.source.fields[0].cpp()};
            auto keys=a;
            sort(keys.begin(),keys.end());
            // dp[e][i] は変更を e 回まで使い、元の値 a[i] で終わる列の最長長。
            vector dp(k+1,vector<int>(n));
            int ans=min(k,n);
            for(int e=0;e<=k;++e)for(int d=e;d>=0;--d){{
                // 直前の要素との間に d 個の変更を挟む。位置と値の両方に余裕が必要。
                vector<int> bit(n+1);
                for(int i=d;i<n;++i){{
                    int j=i-d-1;
                    if(j>=0){{
                        int r=lower_bound(keys.begin(),keys.end(),a[j])-keys.begin()+1;
                        for(long long u=r;u<=n;u+=u&-u)bit[u]=max(bit[u],dp[e-d][j]);
                    }}
                    int r={test}(keys.begin(),keys.end(),{threshold})-keys.begin(),best=0;
                    for(;r;r-=r&-r)best=max(best,bit[r]);
                    dp[e][i]=max(dp[e][i],best+d+1);
                    ans=max(ans,dp[e][i]+min(k-e,n-1-i));
                }}
            }}
            return ans;
        }}"""


def recover_axes(schema, oracle, cols, n, rng):
    # The comparability of two points depends on their difference. On a
    # half-circle, it changes exactly at the two kernels of the linear forms.
    bounds = [schema.small_bounds(ref(c)) for c in cols]
    radius = min(3, min((hi - lo + 1) // 2 for lo, hi in bounds))
    if min(hi - lo for lo, hi in bounds) < 2 or schema.small_bounds(n)[0] > 2:
        return
    base = schema.draw(rng, 1, size=2)

    def probe(dx, dy):
        first = [lo + max(0, -d) for (lo, _), d in zip(bounds, (dx, dy), strict=True)]
        rows = (first, [first[0] + dx, first[1] + dy])
        return oracle.ask({**base, **make_rows(cols, rows)})

    # Neighbouring primitive rays have an interior witness given by their sum.
    rays = sorted(
        (
            (a, b)
            for a in range(radius + 1)
            for b in range(-radius, radius + 1)
            if (a or b > 0) and gcd(a, b) == 1
        ),
        key=lambda v: atan2(v[1], v[0]),
    )
    arcs = []
    for (a, b), (c, d) in zip([(0, -1), *rays[:-1]], rays, strict=True):
        y = probe(a + c, b + d)
        if y not in (1, 2):
            return
        arcs.append(y)
    cuts = [v for i, v in enumerate(rays) if arcs[i] != arcs[(i + 1) % len(arcs)]]
    if len(cuts) != 2:
        return
    (a, b), (c, d) = cuts
    strict = (probe(a, b) == 1, probe(c, d) == 1)
    # Between the two boundaries, (-b,a) and (d,-c) have like signs.
    axes = ((-b, a), (d, -c) if arcs[rays.index((c, d))] == 2 else (-d, c))
    if strict == (True, False):
        axes, strict = axes[::-1], strict[::-1]
    return Points(n, cols, axes, strict)


def proposals(schema, oracle, rng):
    if any(f["type"] not in ("int", "int64", "array") for f in schema.fields.values()):
        return
    q = schema.output.get("length")
    if schema.kind not in ("int", "int64", "vector") or "modulus" in schema.output:
        return
    lengths = schema.lengths - {q}
    if len(lengths) != 1 or (q and q not in schema.lengths):
        return
    (n,) = lengths
    if any(schema.small_bounds(key)[1] > 32 for key in schema.lengths):
        return
    lo, hi = schema.small_bounds(n)
    cols = columns(schema, n)
    if not 4 <= hi <= 16 or len(cols) not in (1, 2):
        return
    rules = schema.domain.constraints
    if len(cols) == 2:
        if q:
            return
        if not rules:
            if points := recover_axes(schema, oracle, cols, n, rng):
                yield Chains(points)
        elif len(rules) == 2 and all(r["kind"] == "permutation" and r["base"] == 1 for r in rules):
            a, b = (c.array for c in cols)
            yield Chains(Matches(n, a, b, False))
            # Compare the two orders after sorting one of them. Opposite
            # orders have one common rank, equal orders have n.
            if (
                hi > lo
                and schema.fields[n]["max"] < 2**30
                and schema.kind == "int64"
                and set(schema.fields) == {n, a, b}
            ):
                rows = []
                for size in (max(2, lo), max(2, lo) + 1):
                    up = list(range(1, size + 1))
                    for values, k in ((up, size), (up[::-1], 1)):
                        rows.append(((1, size, k), oracle.ask({n: size, a: up, b: values})))
                w = fit_integer(rows, unique=True)
                if w and w[2] and max(map(abs, w)) <= 2**20:
                    yield Chains(Points(n, cols, ((1, 0), (0, 1)), (True, True)), output=w)
            for left, right in ((a, b), (b, a)):
                yield Chains(Matches(n, left, right, True))
        return
    if any(r["kind"] not in ("permutation", "distinct") for r in rules):
        return
    if q:
        query = columns(schema, q)
        if len(query) == 2 and schema.small_bounds(q)[1] <= 32:
            for strict, cut in product((True, False), permutations(query)):
                yield Chains(Points(n, cols, ((1, 0), (0, 1)), (False, strict)), cut=cut)
        return
    # On an opposing sequence each chain takes exactly one item. A record
    # stream can itself be a mandatory chain, leaving K-1 free chains.
    a, b = schema.small_bounds(ref(cols[0]))
    size = min(hi, 10, b - a + 1)
    if size < max(4, lo):
        return
    obj = schema.draw(rng, 5, size=size)
    for sign in (1, -1):
        values = sorted(range(a, a + size), reverse=sign > 0)
        k = oracle.ask({**obj, **make_rows(cols, ((v,) for v in values))})
        # Leave ordinary one-register scans to the existing control learner.
        if k == 1 and not rules:
            continue
        if not 1 <= k < min(size, 5) or (k > 1 and hi > 10):
            continue
        for strict in (True,) if rules else (True, False):
            points = Points(n, cols, ((1, 0), (0, sign)), (False, strict))
            yield Chains(points, k)
            if k > 1:
                yield Chains(points, k - 1, records=True)
                yield EditedChain(points, k - 1)


def infer_chains(schema, oracle, seed, log):
    if pool := infer_spans(schema, oracle, seed, log):
        return pool
    if pool := infer_hinges(schema, oracle, seed, log):
        return pool
    if pool := infer_gaps(schema, oracle, seed, log):
        return pool
    if schema.kind == "modular":
        from chain_distribution import infer_distribution

        return infer_distribution(schema, oracle, seed, log)
    if not schema.lengths:
        from chain_distribution import digit_chains

        return digit_chains(schema, oracle, log)
    rng = random.Random(seed ^ 0xED65)
    models = list(proposals(schema, oracle, rng))
    if not models:
        return infer_reachability(schema, oracle, seed, log)
    return identify(schema, oracle, models, probes(schema, rng, models), log)


def probes(schema, rng, models):
    source = models[0].source
    # Use disagreement queries to distinguish mandatory records from free
    # chains. Uniform sampling alone rarely triggers the difference.
    for trial in range(64):
        obj = schema.draw(rng, trial, size=trial + 1)
        if (
            isinstance(source, Points)
            and len(source.fields) == 1
            and trial % 2
            and not schema.domain.constraints
        ):
            c = source.fields[0]
            a, b = schema.small_bounds(ref(c))
            obj.update(make_rows((c,), ((rng.randint(a, min(a + 2, b)),) for _ in range(obj[source.length]))))
        if isinstance(models[0], Chains) and models[0].cut and not schema.domain.constraints:
            # Equal thresholds expose the inclusion convention at each boundary.
            r, t = models[trial % len(models)].cut
            if trial % 3 and obj[source.length]:
                updates = []
                for _ in obj[r.array]:
                    a, b = schema.small_bounds(ref(r))
                    i = rng.randint(1, obj[source.length])
                    limit = min(b, max(a, i))
                    a, b = schema.small_bounds(ref(t))
                    value = source.fields[0].value(obj, i - 1)
                    updates.append((limit, min(b, max(a, value))))
                obj.update(make_rows((r, t), updates))
        yield obj


@dataclass(frozen=True)
class Reachability:
    length: str
    matrix: str
    symbol: str
    count: int | str

    def describe(self):
        return dict(topology="chains", relation="reachability", **asdict(self))

    def evaluate(self, x):
        n = x[self.length]
        k = self.count if isinstance(self.count, int) else x[self.count]
        # A set lies on one walk iff every pair is comparable by reachability.
        a = [[i == j or v == self.symbol for j, v in enumerate(row)] for i, row in enumerate(x[self.matrix])]
        for v in range(n):
            for i in range(n):
                if a[i][v]:
                    for j in range(n):
                        a[i][j] |= a[v][j]
        sets = {0}
        for i in range(n):
            allowed = sum(1 << j for j in range(i) if a[i][j] or a[j][i])
            sets |= {m | 1 << i for m in sets if not m & ~allowed}
        live = {0}
        for _ in range(min(n, k)):
            live = {s | t for s in live for t in sets}
            if len(live) == 1 << n:
                return n
        return max(m.bit_count() for m in live)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        k = min(n, self.count if isinstance(self.count, int) else s.fields[self.count]["max"])
        edges = n * n + 4 * n
        yield Plan(
            "chain-flow",
            "O(K N² log N)",
            edges * (1 + k * n.bit_length()),
            edges,
            192 * edges + s.input_bytes() + 65536,
        )

    def cpp(self, plan):
        k = self.count if isinstance(self.count, int) else f"min<long long>(n,x.{self.count})"
        return f"""#include <atcoder/scc>
        #include <atcoder/mincostflow>
        Answer solve(const Input& x){{
            int n=x.{self.length}, k={k};
            atcoder::scc_graph g(n);
            auto edges=[&](auto add){{
                for(int i=0;i<n;++i)for(int j=0;j<n;++j)if(x.{self.matrix}[i][j]=={cpp_char(self.symbol)})add(i,j);
            }};
            edges([&](int i,int j){{g.add_edge(i,j);}});
            // 同じ強連結成分は一度の訪問で全頂点を通れる。
            auto groups=g.scc();
            int m=groups.size(),s=2*m,t=s+1;
            vector<int> id(n),pos(m+1);
            atcoder::mcf_graph<int,long long> flow(t+1);
            for(int i=0;i<m;++i){{
                for(int v:groups[i])id[v]=i;
                pos[i+1]=pos[i]+groups[i].size();
                // 飛ばした頂点数を費用とし、各成分の初回だけ無料で通す。
                flow.add_edge(s,2*i,k,pos[i]);
                flow.add_edge(2*i,2*i+1,1,0);
                flow.add_edge(2*i,2*i+1,k,pos[i+1]-pos[i]);
                flow.add_edge(2*i+1,t,k,n-pos[i+1]);
            }}
            edges([&](int u,int v){{
                int i=id[u],j=id[v];
                if(i!=j)flow.add_edge(2*i+1,2*j,k,pos[j]-pos[i+1]);
            }});
            return 1LL*n*k-flow.flow(s,t,k).second;
        }}"""


def infer_reachability(s, oracle, seed, log):
    from state_summary import samples

    if s.kind not in ("int", "int64") or s.domain.constraints or len(s.fields) not in (2, 3):
        return []
    for name, f in s.fields.items():
        if f["type"] != "array" or f["element"]["type"] != "string":
            continue
        n = f["length"]
        elem = f["element"]
        _, hi = s.small_bounds(n)
        if (
            f.get("offset")
            or elem.get("offset")
            or elem["length"] != n
            or len(set(elem["alphabet"])) != 2
            or len(elem["alphabet"]) != 2
            or not 4 <= hi <= 8
            or s.fields[n]["min"] < 1
        ):
            return []
        params = set(s.fields) - {name, n}
        models = []
        for symbol, off in permutations(elem["alphabet"]):
            if params:
                k = next(iter(params))
                if s.fields[k]["type"] not in ("int", "int64") or s.fields[k]["min"] < 0:
                    return []
            else:
                k = oracle.ask({n: hi, name: [off * hi] * hi})
                if not 1 <= k < hi:
                    continue
            models.append(Reachability(n, name, symbol, k))
        return identify(s, oracle, models, samples(s, seed, 48), log)
    return []


@dataclass(frozen=True)
class GapChain:
    perm: str
    costs: tuple
    inverse: bool
    base: int

    def describe(self):
        return dict(topology="permutation", operator="gaps between anchors", **asdict(self))

    def evaluate(self, x):
        p = x[self.perm]
        seq = sorted(range(len(p)), key=p.__getitem__) if self.inverse else p
        n = len(p)
        fees = [[min(col.value(x, i) for col in group) for i in range(n)] for group in self.costs]
        best = None
        for mask in range(1, 1 << n):
            keep = [i for i in range(n) if mask >> i & 1]
            if any(seq[i] >= seq[j] for i, j in pairwise(keep)):
                continue
            value = sum(
                fees[0 if j < keep[0] else 2 if j > keep[-1] else 1][j] for j in range(n) if not mask >> j & 1
            )
            best = value if best is None else min(best, value)
        return best

    def bounded_evaluate(self, x):
        if len(x[self.perm]) <= 13:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.perm]["length"]]["max"]
        bound = max(min(c.maximum for c in group) for group in self.costs)
        if n >= 1 << 27 or n * bound >= 1 << 58:
            return
        yield Plan(
            "weighted-anchors",
            "O(N log N)",
            (5 * n.bit_length() + 18) * n,
            7 * n,
            65536 + 64 * n + s.input_bytes(),
            "int64",
            ("gap price is additive between anchors",),
        )

    def cpp(self, plan):
        def expr(group):
            terms = ["(long long)" + c.cpp() for c in group]
            return terms[0] if len(terms) == 1 else "min({" + ", ".join(terms) + "})"

        start, middle, end = map(expr, self.costs)
        coord = f"x.{self.perm}[i]-{self.base}"
        return f"""#include <atcoder/segtree>
        Answer solve(const Input& x){{
            int n=x.{self.perm}.size();
            vector<int> pos(n);
            for(int i=0;i<n;++i){"pos[" + coord + "]=i;" if self.inverse else "pos[i]=" + coord + ";"}
            auto op=[](long long x,long long y){{return min(x,y);}};
            auto empty=[](){{return 1LL<<61;}};
            atcoder::segtree<long long,op,empty> best(n);
            // 残す位置の前、間、後ろで費用の式を使い分ける。
            long long prefix=0,inside=0,suffix=0,ans=empty();
            for(int i=0;i<n;++i)suffix+={end};
            for(int i=0;i<n;++i){{
                suffix-={end};
                // 間の費用は累積和の差になる。前の位置の分を引いて木に記録する。
                auto value=min(prefix,inside+best.prod(0,pos[i]));
                ans=min(ans,value+suffix);
                prefix+={start};
                inside+={middle};
                best.set(pos[i],value-inside);
            }}
            return ans;
        }}"""


def infer_gaps(s, oracle, seed, log):
    if (
        s.kind != "int64"
        or s.domain.cases
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 1
        or s.shifted
    ):
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "permutation":
        return []
    (n,) = s.lengths
    p, base = rule["array"], rule["base"]
    prices = tuple(c for c in columns(s) if c.array != p)
    if not 1 <= len(prices) <= 5 or s.fields.keys() != {n, p, *(c.array for c in prices)}:
        return []
    a, b = s.small_bounds(n)
    if a > 4 or s.fields[n]["min"] < 1 or not 4 <= b <= 10:
        return []
    lo = max(s.small_bounds(ref(c))[0] for c in prices)
    hi = min(s.small_bounds(ref(c))[1] for c in prices)
    if min(c.minimum for c in prices) < 0 or hi - lo < 4:
        return []
    mid = lo + 2

    def point(permutation, vals):
        return {n: len(permutation), p: [x + base for x in permutation], **make_rows(prices, vals)}

    groups = []
    # One adjacent inversion. Keeping every other row is cheaper than
    # changing any of them. Measure which columns can pay for this gap.
    for i in (0, 1, 3):
        j = i + 1 if i < 3 else i - 1
        perm = list(range(4))
        perm[i], perm[j] = perm[j], perm[i]
        row = [[mid + 2] * len(prices) for _ in perm]
        row[i] = [mid] * len(prices)
        if oracle.ask(point(perm, row)) != mid:
            return []
        active = []
        for h, c in enumerate(prices):
            row[i][h] -= 1
            y = oracle.ask(point(perm, row))
            if y == mid - 1:
                active.append(c)
            elif y != mid:
                return []
            row[i][h] += 1
        if not active:
            return []
        groups.append(tuple(active))
    models = [GapChain(p, tuple(groups), rev, base) for rev in (False, True)]

    def probes():
        rng = random.Random(seed ^ 0xDA29)
        for i in range(35):
            t = min(4 + i % 3, b)
            yield point(
                rng.sample(range(t), t), [rng.choices([lo, mid, hi], k=len(prices)) for _ in range(t)]
            )

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class HingeChain:
    """A max-plus chain whose edge cost has one change of slope."""

    length: str
    cols: tuple
    direction: int
    slope: int
    bias: int
    penalty: int
    offset: int

    def describe(self):
        return {"topology": "piecewise affine chain", **asdict(self)}

    def evaluate(self, x):
        dp = {}
        for i in range(x[self.length]):
            a, b = (c.value(x, i) for c in self.cols)
            if a > b:
                continue
            l, r = (a, b) if self.direction == 1 else (-b, -a)
            bonus = self.slope * (r - l) + self.bias
            before = max(
                (v - self.penalty * max(0, p - l + self.offset) for p, v in dp.items() if p < r), default=0
            )
            dp[r] = max(dp.get(r, 0), bonus + max(0, before))
        return max(dp.values(), default=0)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        h = max(abs(k) for c in self.cols for k in (c.minimum, c.maximum)) + 2
        if (
            n >= 1 << 27
            or h >= 1 << 60
            or n * (2 * h * self.slope + self.bias) + 4 * h * self.penalty >= 1 << 58
        ):
            return
        yield Plan(
            "hinge-chain",
            "O(N log N)",
            (18 * n.bit_length() + 10) * n,
            12 * n,
            65536 + s.input_bytes() + 96 * n,
            "int64",
            ("strict endpoint order", "nonnegative overlap penalty"),
        )

    def cpp(self, plan):
        a, b = (f"(long long){c.cpp()}" for c in self.cols)
        l, r = (a, b) if self.direction == 1 else ("-" + b, "-" + a)
        return f"""#include <atcoder/segtree>
        Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<long long> end;
            for(int i=0;i<n;++i)end.push_back({r});
            ranges::sort(end);
            end.erase(unique(end.begin(),end.end()),end.end());
            auto op=[](long long a,long long b){{return max(a,b);}};
            auto empty=[](){{return -(1LL<<61);}};
            atcoder::segtree<long long,op,empty> best(end.size()),shifted(end.size());
            long long ans=0;
            for(int i=0;i<n;++i){{
                long long l={l},r={r};
                if(l>r)continue;
                // 前の終点が境界を越えた分だけ得点が減る。境界の両側で最大値を取る。
                long long border=l-{self.offset};
                int j=lower_bound(end.begin(),end.end(),r)-end.begin();
                int k=min(j,(int)(upper_bound(end.begin(),end.end(),border)-end.begin()));
                long long prev=max({{0LL,best.prod(0,k),shifted.prod(k,j)+{self.penalty}LL*border}});
                long long value=prev+{self.slope}LL*(r-l)+{self.bias}LL;
                ans=max(ans,value);
                if(value>best.get(j)){{
                    best.set(j,value);
                    shifted.set(j,value-{self.penalty}LL*r);
                }}
            }}
            return ans;
        }}"""


def infer_hinges(s, oracle, seed, log):
    from route_fold import valid

    if s.kind != "int64" or s.shifted or len(s.lengths) != 1:
        return []
    n = next(iter(s.lengths))
    cols = columns(s)
    if (
        len(cols) != 2
        or s.fields.keys() != {n, *(c.array for c in cols)}
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(n)[1] < 4
    ):
        return []
    lo = max(s.small_bounds(ref(c))[0] for c in cols)
    hi = min(s.small_bounds(ref(c))[1] for c in cols)
    if hi - lo < 5:
        return []

    def obj(rows):
        return {n: len(rows), **make_rows(cols, [(a + lo, b + lo) for a, b in rows])}

    # Single rows identify the intrinsic reward. For a pair the residual
    # (sum of both rewards minus the response) measures the edge cost,
    # but only when neither row on its own could be optimal.
    points = []
    for a, b in ((0, 0), (0, 1), (0, 2), (1, 4), (2, 5)):
        x = obj([(a, b)])
        if not valid(s, x):
            return []
        points.append(((b - a, 1), oracle.ask(x)))
        if not points[-1][1] or len(points) == 2 and points[1][1] <= points[0][1]:
            return []
    reward = fit_integer(points, unique=True)
    if not reward or min(reward) <= 0:
        return []
    slope, bias = reward
    pool = []
    for direction in (1, -1):
        samples = []
        for c in (3, 2, 1, 0):
            rows = [(0, 2), (c, 5)] if direction == 1 else [(3, 5), (0, 5 - c)]
            x = obj(rows)
            if not valid(s, x):
                continue
            y = oracle.ask(x)
            u, v = 2 * slope + bias, (5 - c) * slope + bias
            if y > max(u, v):
                samples.append((2 - c, u + v - y))
        for off in (0, 1):
            weights = fit_integer([((max(0, h + off),), y) for h, y in samples], unique=True)
            if weights and weights[0] > 0:
                pool.append(HingeChain(n, cols, direction, slope, bias, weights[0], off))

    def probes():
        rng = random.Random(seed ^ 0x243A)
        for i in range(48):
            size = rng.randint(3, min(s.small_bounds(n)[1], 9))
            top = min(hi - lo, 10)
            rows = [sorted(rng.choices(range(top + 1), k=2)) for _ in range(size)]
            if i % 3 == 0:
                rows[2] = rows[0]
            x = obj(rows)
            if valid(s, x):
                yield x

    return identify(s, oracle, pool, probes(), log) if pool else []


@dataclass(frozen=True)
class OrderedSpans:
    """Intervals ordered by key, optionally partitioned by an independent label."""

    n: str
    key: str
    backward: bool
    group: str = ""
    reverse_alphabet: bool = False
    gap: int = 0
    price: tuple = (0, 1)
    discarded: bool = False

    def describe(self):
        return {"topology": "chain", "operator": "ordered-spans", **asdict(self)}

    def evaluate(self, x):
        from collections import defaultdict

        n = x[self.n]
        groups = defaultdict(list)
        if self.group:
            for i, (r, c) in enumerate(zip(x[self.key], x[self.group], strict=True)):
                groups[c].append((r, i, i + 1))
        else:
            for i in range(n):
                for j in range(i + 1, n + 1):
                    groups[0].append(
                        (tuple((-1 if self.reverse_alphabet else 1) * ord(c) for c in x[self.key][i:j]), i, j)
                    )
        result = 0
        for label, items in groups.items():
            dp = []
            for rank, l, r in sorted(items):
                if self.backward:
                    l, r = n - r, n - l
                best = max((score for key, end, score in dp if key < rank and end + self.gap <= l), default=0)
                dp.append((rank, r, best + 1))
            size = max(t for _, _, t in dp)
            result += (self.price[0] * label + self.price[1]) * (len(dp) - size if self.discarded else size)
        return result

    def bounded_evaluate(self, x):
        if x[self.n] <= (32 if self.group else 16):
            return self.evaluate(x)

    def plans(self, s):
        from math import isqrt

        n = s.fields[self.n]["max"]
        if n >= 1 << 29:
            return
        if self.group:
            if n * (abs(self.price[0]) * n + abs(self.price[1])) >= 1 << 60:
                return
            yield Plan(
                "grouped-chain",
                "O(N log N)",
                n * (n.bit_length() + 30),
                6 * n,
                s.input_bytes() + 64 * n + 65536,
                "int64",
                ("independent groups", "distinct ranking keys"),
            )
        else:
            k = (isqrt(8 * n + 1) - 1) // 2
            yield Plan(
                "suffix-chain",
                "O(N √N log N)",
                n * k * (16 + 3 * n.bit_length()),
                12 * n,
                s.input_bytes() + 80 * n + 65536,
                "int64",
                ("proper prefixes precede extensions", "each interval has unit weight"),
            )

    def cpp(self, plan):
        scan = f"""
        // 各長さで最も早い終点だけを保持する。同じ順位の区間はまとめて反映する。
        vector<int> tail;
        vector<pair<int,int>> pending;
        auto offer=[&](int l,int r){{
            {"int t=l;l=n-r;r=n-t;" if self.backward else ""}
            int k=upper_bound(tail.begin(),tail.end(),l-{self.gap})-tail.begin();
            pending.emplace_back(k,r);
        }};
        auto apply_batch=[&](){{
            for(auto [k,r]:pending){{
                if(k==(int)tail.size())tail.push_back(r);
                else tail[k]=min(tail[k],r);
            }}
            pending.clear();
        }};"""
        if self.group:
            return f"""
            Answer solve(const Input& x){{
                int n=x.{self.n};
                {scan}
                vector<int> pos(n+1);
                vector<vector<int>> group(n+1);
                for(int i=0;i<n;++i)pos[x.{self.key}[i]]=i;
                for(int i:pos|views::drop(1))group[x.{self.group}[i]].push_back(i);
                long long ans=0;
                for(int c=1;c<=n;++c){{
                    tail.clear();
                    for(int i:group[c]){{offer(i,i+1);apply_batch();}}
                    long long count={"ssize(group[c])-" if self.discarded else ""}ssize(tail);
                    ans+=count*({self.price[0]}LL*c+({self.price[1]}LL));
                }}
                return ans;
            }}"""
        return f"""
        #include <atcoder/string>
        Answer solve(const Input& x){{
            int n=x.{self.n};
            {scan}
            string word=x.{self.key};
            {"for(char &c:word)c=127-c;" if self.reverse_alphabet else ""}
            auto sa=atcoder::suffix_array(word);
            auto lcp=atcoder::lcp_array(word,sa);
            // 直前の長さより 2 以上長い区間は短くできる。長さ d が必要なら合計は d(d+1)/2 以上。
            auto visit=[&](auto&& self,int l,int r,int d)->void{{
                if(1LL*d*(d+1)>2LL*n)return;
                for(int i=l;i<r;){{
                    if(n-sa[i]<d){{++i;continue;}}
                    int j=i+1;
                    while(j<r&&lcp[j-1]>=d)++j;
                    // 接尾辞配列で、先頭 d 文字が同じ開始位置を連続した範囲として取り出す。
                    for(int k=i;k<j;++k)offer(sa[k],sa[k]+d);
                    apply_batch();
                    self(self,i,j,d+1);
                    i=j;
                }}
            }};
            visit(visit,0,n,1);
            return ssize(tail);
        }}"""


def infer_spans(s, oracle, seed, log):
    if (
        s.kind == "int64"
        and (layout := s.integer_sequence())
        and (models := partition_ranks(s, layout, oracle, seed, log))
    ):
        return models
    if (
        s.kind not in ("int", "int64")
        or s.shifted
        or s.missing is not None
        or s.domain.cases
        or len(s.lengths) != 1
        or s.output.get("modulus_field")
    ):
        return []
    (n,) = s.lengths
    lo, hi = s.small_bounds(n)
    rng = random.Random(seed)
    if len(s.fields) == 2 and not s.domain.constraints:
        (key,) = s.fields.keys() - {n}
        f = s.fields[key]
        if (
            f["type"] != "string"
            or f.get("offset")
            or not 2 <= len(f["alphabet"]) <= 26
            or any(ord(t) > 126 for t in f["alphabet"])
            or lo > 3
            or not 6 <= hi <= 16
        ):
            return []
        a, b = f["alphabet"][:2]

        def word(w):
            return {n: len(w), key: w}

        if oracle.ask(word(a * 3)) not in (1, 2):
            return []
        pool = [
            OrderedSpans(n, key, back, reverse_alphabet=rev, gap=g)
            for back, rev, g in product((True, False), (True, False), range(4))
            if (g == 0 or hi >= g + 3)
        ]
        tests = [word(a * i) for i in range(3, min(9, hi) + 1)]
        tests.extend(
            word(w)
            for w in (a + b + a, b + a + b, a * 2 + b * 3, b * 2 + a * 3, b * 3 + a + b, a * 4 + b + a)
        )
        for _ in range(40):
            tests.append(word("".join(rng.choices(f["alphabet"], k=rng.randint(4, min(hi, 8))))))
        return identify(s, oracle, pool, tests, log)
    if (
        s.kind != "int64"
        or len(s.fields) != 3
        or len(s.domain.constraints) != 2
        or lo > 4
        or not 5 <= hi <= 13
    ):
        return []
    rank = next(
        (r["array"] for r in s.domain.constraints if r["kind"] == "permutation" and r["base"] == 1), None
    )
    if not rank:
        return []
    (label,) = s.fields.keys() - {n, rank}
    if (
        not any(r == {"kind": "bound", "left": label + "[*]", "right": n} for r in s.domain.constraints)
        or s.fields[label]["type"] != "array"
        or s.fields[label]["element"].get("min") != 1
        or s.small_bounds(label + "[$i]")[0] != 1
        or s.small_bounds(label + "[$i]")[1] < 4
    ):
        return []

    def point(p, c):
        return {n: len(p), rank: p, label: c}

    samples = []
    for i in (1, 2, 3):
        row = [i] * 4
        samples.append(tuple(oracle.ask(point(p, row)) for p in ([1, 2, 3, 4], [4, 3, 2, 1])))
    pool = []
    for backward, drop in product((True, False), repeat=2):
        # In one group a monotone input selects four, its reversal just one.
        values = []
        for a, b in samples:
            if backward:
                a, b = b, a
            if a != 0 if drop else a != 4 * b:
                break
            if drop and b % 3:
                break
            values.append(b // 3 if drop else b)
        if len(values) == 3 and values[2] - values[1] == values[1] - values[0] and min(values) > 0:
            slope = values[1] - values[0]
            if max(abs(t) for t in values) <= 10**8:
                pool.append(
                    OrderedSpans(n, rank, backward, label, price=(slope, values[0] - slope), discarded=drop)
                )
    tests = []
    for _ in range(22):
        k = rng.randint(4, min(hi, 7))
        tests.append(point(rng.sample(range(1, k + 1), k), [rng.randint(1, 4) for i in range(k)]))
    return identify(s, oracle, pool, tests, log)


@dataclass(frozen=True)
class PartitionRanks:
    n: str
    field: str
    operation: str
    backward: bool
    strict: bool

    def describe(self):
        return {"topology": "ordered spans", "operator": "partition by rank", **asdict(self)}

    def evaluate(self, x):
        from operator import and_, or_

        op = {"|": or_, "&": and_, "gcd": gcd}[self.operation]
        a = x[self.field][::-1] if self.backward else x[self.field]
        dp = [{-1: 0}] + [{} for _ in a]
        for i, t in enumerate(a):
            for j in range(i, len(a)):
                if j > i:
                    t = op(t, a[j])
                for last, best in dp[i].items():
                    if last < t or (not self.strict and last == t):
                        dp[j + 1][t] = max(dp[j + 1].get(t, 0), best + 1)
        return max(dp[-1].values())

    def bounded_evaluate(self, x):
        if x[self.n] <= 60:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        b = s.fields[self.field]["element"]["max"].bit_length() + 1
        m = n * b
        if m >= 1 << 31:
            return
        yield Plan(
            "partition-ranks",
            "O(N B log(N B))",
            m * (m.bit_length() + 2 * n.bit_length() + 12),
            m * 4 + 4 * n,
            24 * m + 32 * n + s.input_bytes() + 65536,
            "int64",
            (
                "positive values",
                "B bounds distinct reductions at a fixed endpoint",
                "sort ties by endpoint direction",
            ),
        )

    def cpp(self, plan):
        expr = "gcd(t,v)" if self.operation == "gcd" else f"t{self.operation}v"
        return f"""
        #include <atcoder/segtree>
        Answer solve(const Input& x){{
            auto a=x.{self.field};
            {"reverse(a.begin(),a.end());" if self.backward else ""}
            int n=a.size();
            struct Span{{int lo,hi,r;}};
            vector<Span> spans;
            vector<unsigned long long> order;
            int limit=n*(1+bit_width(unsigned(*max_element(a.begin(),a.end()))));
            spans.reserve(limit);
            order.reserve(limit);
            vector<pair<int,int>> last,now;
            // 右端を一つ伸ばし、集約値の等しい左端を一つの範囲にまとめる。
            for(int i=0;i<n;++i){{
                int v=a[i];
                now={{{{v,i}}}};
                for(auto [t,l]:last){{
                    int u={expr};
                    if(now.back().first==u)now.back().second=l;
                    else now.emplace_back(u,l);
                }}
                int hi=i+1;
                for(auto [t,l]:now){{
                    unsigned id=spans.size();
                    order.push_back((1ULL*t<<32)|{"~id" if self.strict else "id"});
                    spans.push_back({{l,hi,i+1}});
                    hi=l;
                }}
                last.swap(now);
            }}
            // 同じ値の区間は、{"連結を禁止するため右端の降順" if self.strict else "連結できるよう右端の昇順"}に処理する。
            sort(order.begin(),order.end());
            constexpr auto op=[](int a,int b){{return max(a,b);}};
            constexpr auto e=[](){{return -1;}};
            atcoder::segtree<int,op,e> dp(n+1);
            dp.set(0,0);
            for(auto key:order){{
                auto [l,h,r]=spans[{"~" if self.strict else ""}unsigned(key)];
                int best=dp.prod(l,h);
                if(best>=0&&best+1>dp.get(r))dp.set(r,best+1);
            }}
            return dp.get(n);
        }}"""


def partition_ranks(s, layout, oracle, seed, log):
    n, a, _ = layout
    lo, hi = s.small_bounds(n)
    key = s.fields[a]["element"]
    u, v = s.small_bounds(a + "[$i]")
    if (
        s.missing is not None
        or key["min"] < 1
        or key["max"] >= 1 << 31
        or s.fields[n]["min"] < 1
        or lo > 2
        or not 5 <= hi <= 16
        or u != 1
        or v < 5
        or s.fields[a].get("offset")
    ):
        return []

    def point(seq):
        return {n: len(seq), a: list(seq)}

    y = oracle.ask(point([1, 2]))
    if y not in (1, 2) or oracle.ask(point([2, 1])) != 3 - y:
        return []
    eq = oracle.ask(point([2, 2]))
    if eq not in (1, 2):
        return []
    models = [PartitionRanks(n, a, op, y == 1, eq == 1) for op in ("|", "&", "gcd")]
    rng = random.Random(seed)
    tests = [point(p) for p in product(range(1, 5), repeat=3)]
    tests.extend(point(rng.choices(range(1, min(v, 9) + 1), k=rng.randint(4, min(8, hi)))) for _ in range(40))
    return identify(s, oracle, models, tests, log)
