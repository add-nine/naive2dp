"""Infer the score of a nonempty path from single-edge experiments."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


@dataclass(frozen=True)
class Closure:
    graph: object
    direction: int
    minimize: bool
    coeff: tuple
    missing: int = 0

    def describe(self):
        return dict(topology="path closure", **asdict(self))

    def evaluate(self, x):
        # Explicit Bellman iterations on a small graph. An optimal permitted
        # walk is simple except possibly for a return to its starting vertex.
        g = self.graph
        values = x[g.column]
        n = len(values)
        arcs = []
        for i, j in g.links(x):
            if i >= n or j >= n:
                continue
            if self.direction:
                if self.direction * (values[j] - values[i]) >= 0:
                    arcs.append((i, j))
                if self.direction * (values[i] - values[j]) >= 0:
                    arcs.append((j, i))
            else:
                arcs.append((i, j))
        c, a, b, r = self.coeff
        opt = min if self.minimize else max
        dp = [a * z for z in values]
        if self.direction:
            dp[1:] = [None] * (n - 1)
        visit = [None] * n
        for _ in range(n):
            row = [None] * n
            for i, j in arcs:
                if dp[i] is None:
                    continue
                v = dp[i] + r * (values[i] != values[j])
                if row[j] is None or opt(row[j], v) == v:
                    row[j] = v
                if visit[j] is None or opt(visit[j], v) == v:
                    visit[j] = v
            dp = row
        return opt(
            (
                v + c + b * values[i]
                for i, v in enumerate(visit)
                if v is not None and (not self.direction or i == n - 1)
            ),
            default=self.missing,
        )

    def plans(self, s):
        g = self.graph
        n, m = (s.fields[k]["max"] for k in (g.n, g.m))
        v = s.fields[g.column]["element"]
        c, a, b, r = map(abs, self.coeff)
        top = c + (a + b) * max(abs(v["min"]), abs(v["max"])) + n * r
        if (
            max(top, a, b, abs(self.missing)) >= 2 ** (31 if s.kind == "int" else 61)
            or n >= 2**30
            or m >= 2**30
        ):
            return
        yield Plan(
            "path-closure",
            "O(N log N + M α(N))",
            n * (n.bit_length() * 3 + 8) + 14 * m,
            8 * n + 2 * m,
            s.input_bytes() + 128 * n + 28 * m + 65536,
        )

    def cpp(self, plan):
        g = self.graph
        a, b = g.ends
        opt = "min" if self.minimize else "max"
        sign = "<" if self.minimize else ">"
        c, u, v, r = self.coeff
        if not self.direction:
            body = f"""
            // 始点の得点が良い順に探索し、初めて到達した頂点だけを広げる。
            auto start=[&](int i){{return {u}LL*value[i];}};
            sort(order.begin(),order.end(),[&](int i,int j){{return start(i){sign}start(j);}});
            for(auto e:x.{g.edges})g[e.{a}-1].push_back(e.{b}-1);
            vector<int> queue;
            long long ans=empty;
            for(int root:order){{
                if(dp[root]!=empty)continue;
                queue.clear();
                queue.push_back(root);
                for(int i=0;i<ssize(queue);++i)for(int j:g[queue[i]])if(dp[j]==empty){{
                    dp[j]=start(root);
                    ans={opt}(ans,{linear_cpp((c, 1, v), ("1", "dp[j]", "value[j]"))});
                    queue.push_back(j);
                }}
            }}
            return ans;
            """
        else:
            cmp = "<" if self.direction == 1 else ">"
            body = f"""
            // 同じ値のまま行き来できる頂点を一つにまとめる。
            atcoder::dsu groups(n);
            for(auto e:x.{g.edges}){{
                int i=e.{a}-1,j=e.{b}-1;
                if(i>=n || j>=n)continue;
                if(value[i]==value[j])groups.merge(i,j);
            }}
            for(auto e:x.{g.edges}){{
                int i=e.{a}-1,j=e.{b}-1;
                if(i>=n || j>=n || value[i]==value[j])continue;
                if(value[j]{cmp}value[i])swap(i,j);
                g[groups.leader(i)].push_back(groups.leader(j));
            }}
            // 残った辺は値が変化する向きだけをたどる。
            sort(order.begin(),order.end(),[&](int i,int j){{return value[i]{cmp}value[j];}});
            dp[groups.leader(0)]={u}LL*value[0];
            for(int i:order)if(dp[i]!=empty)
                for(int j:g[i])dp[j]={opt}(dp[j],dp[i]+({r}LL));
            auto best=dp[groups.leader(n-1)];
            if(best==empty)return {self.missing}LL;
            return {linear_cpp((c, 1, v), ("1", "best", "value.back()"))};
            """
        return f"""{"#include <atcoder/dsu>" if self.direction else ""}
        Answer solve(const Input& x){{
            const int n=x.{g.n};
            const auto& value=x.{g.column};
            constexpr long long empty={"" if self.minimize else "-"}(1LL<<62);
            vector<long long> dp(n,empty);
            vector<vector<int>> g(n);
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            {body}
        }}"""


def closure(s, oracle, log, g, bounded):
    from route_fold import valid

    if s.kind not in ("int", "int64") or s.fields[g.n]["min"] != 2:
        return []
    lo, hi = s.small_bounds(g.column + "[$i]")
    if hi - lo < 2 or not 4 <= s.small_bounds(g.n)[1] <= 20:
        return []
    trials = {}
    for i, j in product(range(lo, lo + 3), repeat=2):
        x = g.example(2, [(1, 2)], (i, j))
        if not valid(s, x):
            return []
        trials[i, j] = oracle.ask(x)
    if len(set(trials.values())) <= 1:
        return []
    models = []
    for d in (0, 1, -1):
        if not d and (not bounded or s.fields[g.m]["min"] == 0):
            continue
        unreachable = {y for (u, v), y in trials.items() if d * (v - u) < 0}
        if len(unreachable) > 1:
            continue
        rows = [
            ((1, u, v, int(u != v)) if d else (1, u, v), y)
            for (u, v), y in trials.items()
            if d * (v - u) >= 0
        ]
        c = fit_integer(rows, unique=True)
        if not c:
            continue
        for minimize in (False, True):
            if d and not c[-1] and minimize:
                continue
            models.append(Closure(g, d, minimize, c if d else (*c, 0), next(iter(unreachable), 0)))

    def probes():
        for a in ((0, 1, 2), (2, 1, 0), (0, 2, 1), (1, 0, 1), (0, 0, 1), (1, 1, 1)):
            for e in ([(1, 2), (2, 3)], [(2, 1), (3, 2)], [(1, 2), (2, 3), (1, 3)], [(1, 2)]):
                x = g.example(3, e, [lo + t for t in a])
                if valid(s, x):
                    yield x
        rng = Random(23791)
        for i in range(18):
            yield s.draw(rng, i + 2, size=3 + i % 5)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class PathQuotient:
    graph: object
    top: str
    bottom: str
    minimize: bool
    missing: float
    scale: int

    def describe(self):
        return dict(topology="ordered edges", operator="quotient of path sums", **asdict(self))

    def evaluate(self, x):
        g = self.graph
        n = x[g.n]
        adj = [[] for _ in range(n)]
        for (a, b), e in zip(g.links(x), x[g.edges], strict=True):
            if 0 <= a < b < n:
                adj[a].append((b, e[self.top], e[self.bottom]))
        opt = min if self.minimize else max
        best = None

        def visit(i, p, q):
            nonlocal best
            if i == n - 1:
                best = p / q if best is None else opt(best, p / q)
            for j, u, v in adj[i]:
                visit(j, p + u, q + v)

        visit(0, 0, 0)
        return self.missing if best is None else best

    def bounded_evaluate(self, x):
        if x[self.graph.n] <= 20 and x[self.graph.m] <= 18:
            return self.evaluate(x)

    def plans(self, s):
        g = self.graph
        n, m = (s.fields[t]["max"] for t in (g.n, g.m))
        fields = s.fields[g.edges]["element"]["fields"]
        width = fields[self.top]["max"] * self.scale + 1
        if width >= 2**62 or n * width * fields[self.bottom]["max"] >= 2**118 or n >= 2**30:
            return
        yield Plan(
            "path-quotient",
            "O((N + M) log W)",
            (n + 4 * m) * width.bit_length(),
            n + m,
            65536 + s.input_bytes() + 64 * n + 64 * m,
            "int128",
            (
                "strictly increasing vertex numbers",
                "positive denominator",
                f"absolute grid width 1/{self.scale} before output conversion",
            ),
        )

    def cpp(self, plan):
        g = self.graph
        a, b = g.ends
        gate = "-" if self.minimize else ""
        return f"""Answer solve(const Input& x){{
            using Wide=__int128_t;
            int n=x.{g.n};
            constexpr long long scale={self.scale}LL;
            struct Edge{{int to;long long p,q;}};
            vector<vector<Edge>> adj(n);
            long long hi=1;
            for(auto e:x.{g.edges})if(e.{a}<e.{b}&&e.{b}<=n){{
                adj[e.{a}-1].push_back({{e.{b}-1,e.{self.top},e.{self.bottom}}});
                hi=max(hi,scale*e.{self.top}+1);
            }}
            // 比の大小を整数の差の符号に置き換え、頂点番号順に最適な経路を求める。
            const Wide empty=-(Wide(1)<<122);
            vector<Wide> dp(n);
            auto feasible=[&](long long t){{
                fill(dp.begin(),dp.end(),empty);
                dp[0]=0;
                for(int i=0;i<n;++i)if(dp[i]!=empty)for(auto [j,p,q]:adj[i]){{
                    Wide w=Wide(scale)*p-Wide(t)*q;
                    dp[j]=max(dp[j],dp[i]+({gate}w));
                }}
                return dp.back()>=0;
            }};
            if(!feasible({"hi" if self.minimize else "0"}))return {self.missing!r}L;
            long long lo=0;
            while(hi-lo>1){{
                long long t=(lo+hi)/2;
                if({"!" if self.minimize else ""}feasible(t))lo=t;
                else hi=t;
            }}
            return (long double){"hi" if self.minimize else "lo"}/scale;
        }}"""


def infer_quotient(s, oracle, log):
    from itertools import permutations
    from math import ceil

    from route_fold import Network, valid

    if s.domain.cases or s.shifted or len(s.fields) != 3 or len(s.lengths) != 1:
        return []
    m = next(iter(s.lengths))
    key = next((k for k, v in s.fields.items() if v["type"] == "array"), "")
    if not key:
        return []
    (n,) = s.fields.keys() - {m, key}
    fields = s.fields[key]["element"].get("fields", {})
    if (
        len(fields) != 4
        or s.fields[n]["type"] != "int"
        or s.fields[n]["min"] != 2
        or any(f["type"] != "int" or f["min"] != 1 for f in fields.values())
        or not 3 <= s.small_bounds(n)[1] <= 16
        or not 3 <= s.small_bounds(m)[1] <= 16
        or any(s.small_bounds(key + "[$i]." + t)[1] < 3 for t in fields)
    ):
        return []
    absolute, relative = s.tolerances
    if min(absolute, relative) < 1e-14:
        return []
    unit = 1 << ceil(4 / absolute).bit_length()

    def probes():
        # A single live edge identifies both end columns and isolates
        # the numerator and denominator. Forks distinguish extrema.
        for u, v, p, q in permutations(fields):

            def ex(sz, rows, keys=(u, v, p, q)):
                return {n: sz, m: len(rows), key: [dict(zip(keys, r, strict=True)) for r in rows]}

            for x in (
                ex(2, [(1, 2, 1, 2)]),
                ex(2, [(1, 2, 2, 1)]),
                ex(3, [(1, 2, 3, 1), (2, 3, 1, 2), (1, 3, 2, 3)]),
            ):
                if valid(s, x):
                    yield x

    blank = {n: 3, m: 1, key: [dict.fromkeys(fields, 1)]}
    if not valid(s, blank):
        return []
    missing = oracle.ask(blank)
    models = [
        PathQuotient(Network(n, m, key, (u, v)), p, q, opt, missing, unit)
        for u, v, p, q in permutations(fields)
        for opt in (True, False)
    ]
    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class WeightedClosure:
    """Compose a min-plus closure with pair reduction or a subset ordering."""

    graph: object
    weight: str
    directed: bool
    read: str
    missing: int
    direct: bool = False

    @property
    def path(self):
        return self.read in ("open", "closed")

    def describe(self):
        return dict(topology="weighted closure", **asdict(self))

    def evaluate(self, x):
        from functools import cache

        from route_fold import INF

        g = self.graph
        n = x[g.n]
        w = [[0 if i == j else INF for j in range(n)] for i in range(n)]
        for (i, j), e in zip(g.links(x), x[g.edges], strict=True):
            w[i][j] = min(w[i][j], e[self.weight])
            if not self.directed:
                w[j][i] = w[i][j]
        score = 0
        if not self.direct:
            for k in reversed(range(n)) if self.read == "reverse" else range(n):
                if w[k][k] < 0:
                    return self.missing
                for row in w:
                    if row[k] == INF:
                        continue
                    for j, b in enumerate(w[k]):
                        if b < INF:
                            row[j] = min(row[j], row[k] + b)
                if self.read in ("prefix", "reverse"):
                    score += sum(v for row in w for v in row if v != INF)
        if not self.path:
            return sum(v for row in w for v in row if v != INF) if self.read == "total" else score

        @cache
        def visit(i, rest):
            if not rest:
                return 0 if self.read == "open" else w[i][0]
            return min(
                (w[i][j] + v for j in rest if w[i][j] != INF and (v := visit(j, rest - {j})) != INF),
                default=INF,
            )

        nodes = frozenset(range(n))
        cost = min(visit(i, nodes - {i}) for i in (nodes if self.read == "open" else (0,)))
        return cost if cost < INF else self.missing

    def plans(self, s):
        g = self.graph
        n, m = (s.fields[k]["max"] for k in (g.n, g.m))
        a = s.fields[g.edges]["element"]["fields"][self.weight]
        w = max(abs(a["min"]), abs(a["max"]))
        if (
            n >= 1 << 20
            or m >= 1 << 29
            or n * w >= 1 << 50
            or abs(self.missing) >= 1 << 62
            or self.path
            and n > 20
        ):
            return
        bound = n * w * (n if self.path else n * n * (1 if self.read == "total" else n))
        if bound >= 1 << (30 if s.kind == "int" else 61):
            return
        if s.missing is not None and abs(self.missing) <= bound and (self.missing >= 0 or a["min"] < 0):
            return
        work = 4 * m + (0 if self.direct else 6 * n**3)
        cells = n * n
        if self.path:
            work += (n * (n - 1) + 2 * n) * (1 << n)
            cells += (n + 1) * (1 << n)
        yield Plan(
            "closure-route" if self.path else "closure-sum",
            "O(N^3 + N^2 2^N + M)" if self.path else "O(N^3+M)",
            work,
            cells,
            65536 + s.input_bytes() + 8 * cells + 64 * n,
            "int64",
            ("minimum parallel cost", "no negative cycles") if not self.direct else (),
        )

    def cpp(self, plan):
        from route_fold import INF, subset_routes

        g = self.graph
        src, dst = g.ends
        both = "" if self.directed else "w[v][u]=w[u][v];"
        extra = "if(row[j]!=inf)ans+=row[j];" if self.read in ("prefix", "reverse") else ""
        loop = "for(int h=n-1;h>=0;--h)" if self.read == "reverse" else "for(int h=0;h<n;++h)"
        close = (
            ""
            if self.direct
            else f"""
            // 経由してよい頂点を一つずつ追加し、各点間の最短距離を更新する。
            {loop}{{
                if(w[h][h]<0)return {self.missing}LL;
                for(auto& row:w){{
                    for(int j=0;j<n;++j){{
                        if(row[h]!=inf&&w[h][j]!=inf)
                            row[j]=min(row[j],row[h]+w[h][j]);
                        {extra}
                    }}
                }}
            }}
        """
        )
        if self.path:

            def add(slot, edge):
                return f"if({edge}!=inf){slot}=min({slot},v+{edge});"

            cycle = self.read == "closed"
            seeds = "dp[k]=0;" if cycle else "for(int i=0;i<k;++i)dp[(1<<i)*k+i]=0;"
            finish = "const int k=n;" + subset_routes(
                "inf", seeds, add, add("score[s]", "w[last][root]") if cycle else ""
            )
            best = "score.back()" if cycle else "*min_element(dp.end()-k,dp.end())"
            finish += f"auto best={best}; return best==inf?{self.missing}LL:best;"
        else:
            finish = "return ans;"
            if self.read == "total":
                finish = "for(auto& row:w)for(auto t:row)if(t!=inf)ans+=t;" + finish
        return f"""Answer solve(const Input& x){{
            using V=long long;
            constexpr V inf={INF}LL;
            const int n=x.{g.n};
            {"" if self.path else "V ans=0;"}
            vector w(n,vector<V>(n,inf));
            for(int i=0;i<n;++i)w[i][i]=0;
            for(auto e:x.{g.edges}){{
                int u=e.{src}-1,v=e.{dst}-1;
                w[u][v]=min(w[u][v],(V)e.{self.weight});
                {both}
            }}
            {close}
            {finish}
        }}"""


def infer_weighted_closure(s, oracle, log, g, weight):
    from route_fold import valid

    if (
        s.kind not in ("int", "int64")
        or g.column
        or not 4 <= s.small_bounds(g.n)[1] <= 9
        or not 4 <= s.small_bounds(g.m)[1] <= 40
    ):
        return []
    lo, hi = s.small_bounds(g.edges + "[$i]." + weight)
    if lo > 1 or hi < 3:
        return []
    missing = s.missing if s.missing is not None else -1
    models = []
    for directed in (True, False):
        for read in ("prefix", "reverse", "total", "open", "closed"):
            for raw in (True, False) if read in ("open", "closed") else (False,):
                m = WeightedClosure(g, weight, directed, read, missing, raw)
                if list(m.plans(s)):
                    models.append(m)

    def probes():
        # A tail attached to a cycle forces a vertex revisit. Changing
        # the label of the middle point distinguishes stages of closure.
        for n in (4, 5, 3):
            path = [(i, i + 1) for i in range(1, n)]
            hub = [p for i in range(2, n + 1) for p in ((1, i), (i, 1))]
            for links in (
                path,
                path + [(n, 1)],
                hub,
                [(1, 2), (3, 2)],
                path + [(2, 1), (n, 2)],
                [(2, 1), (1, 3), (2, 3)],
            ):
                x = g.example(n, links)
                for i, e in enumerate(x[g.edges]):
                    e[weight] = 1 + i % 3
                if valid(s, x):
                    yield x
        rng = Random(30212)
        for i in range(15):
            yield s.draw(rng, i + 3, size=i % 4 + 3)

    return identify(s, oracle, models, probes(), log)
