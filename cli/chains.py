"""Recover a partial order from pair queries and compile its chains by row insertion."""

import random
from dataclasses import asdict, dataclass
from itertools import permutations, product
from math import atan2, gcd

from choices import columns, make_rows, ref
from contract import cpp_char
from identify import identify
from indexed import Column, Plan
from linear_fit import linear_cpp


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
            return gain + max(dp.values())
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
            return ans;}}"""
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
