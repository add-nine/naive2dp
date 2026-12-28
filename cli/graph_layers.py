"""Isolate edges and terminal cuts to infer point-to-point and set-to-point responses."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import fit_integer, forward, linear_cpp, term
from route_fold import Network, network, valid


@dataclass(frozen=True)
class Shortest:
    graph: Network
    direction: int
    complement: bool
    mod: int
    absent: int

    def describe(self):
        return {"topology": "graph", "operator": "shortest-count", **asdict(self)}

    def evaluate(self, x):
        n = x[self.graph.n]
        edges = set()
        for u, v in self.graph.links(x):
            if self.direction >= 0:
                edges.add((u, v))
            if self.direction <= 0:
                edges.add((v, u))
        dist = [0] + [-1] * (n - 1)
        ways = [1] + [0] * (n - 1)
        order = [0]
        for v in order:
            for u in range(n):
                if ((v, u) in edges) == self.complement:
                    continue
                if dist[u] == -1:
                    dist[u] = dist[v] + 1
                    order.append(u)
                if dist[u] == dist[v] + 1:
                    ways[u] = (ways[u] + ways[v]) % self.mod
        return self.absent if dist[-1] < 0 else ways[-1]

    def plans(self, s):
        n = s.fields[self.graph.n]["max"]
        m = s.fields[self.graph.m]["max"]
        if max(n, m) >= 1 << 29:
            return
        yield Plan(
            "shortest-layers",
            "O(N + M log M)",
            12 * n + m * (10 + 2 * m.bit_length()),
            8 * n + 4 * m,
            s.input_bytes() + 96 * n + 24 * m + 65536,
            "modint",
        )

    def cpp(self, plan):
        g = self.graph
        a, b = g.ends
        if self.direction < 0:
            a, b = b, a
        if self.complement:
            body = """
            vector<int> remaining(n-1),blocked(n);
            iota(remaining.begin(),remaining.end(),1);
            vector<Mint> lost(n);
            while(!layer.empty()){
                // 層全体の通り数から、使えない辺を通る分を引く。
                Mint total=0;
                for(int v:layer){
                    total+=ways[v];
                    for(int u:g[v]){
                        ++blocked[u];
                        lost[u]+=ways[v];
                    }
                }
                vector<int> next;
                int kept=0;
                for(int u:remaining){
                    if(blocked[u]==int(layer.size()))remaining[kept++]=u;
                    else{
                        ways[u]=total-lost[u];
                        next.push_back(u);
                    }
                    blocked[u]=0;
                    lost[u]=0;
                }
                remaining.resize(kept);
                layer.swap(next);
            }
            bool found=remaining.empty()||remaining.back()!=n-1;
            """
        else:
            body = """
            vector<int> dist(n,-1);
            dist[0]=0;
            // 同じ層から次の層に進む辺だけを数える。
            for(int i=0;i<int(layer.size());++i){
                int v=layer[i];
                for(int u:g[v]){
                    if(dist[u]<0){dist[u]=dist[v]+1;layer.push_back(u);}
                    if(dist[u]==dist[v]+1)ways[u]+=ways[v];
                }
            }
            bool found=dist.back()>=0;
            """
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{g.n};
            vector<vector<int>> g(n);
            for(auto e:x.{g.edges}){{
                int u=e.{a}-1,v=e.{b}-1;
                g[u].push_back(v);
                {"g[v].push_back(u);" if not self.direction else ""}
            }}
            for(auto& row:g){{
                sort(row.begin(),row.end());
                row.erase(unique(row.begin(),row.end()),row.end());
            }}
            vector<int> layer{{0}};
            vector<Mint> ways(n);
            ways[0]=1;
            {body}
            return found?static_cast<long long>(ways.back().val()):{self.absent}LL;
        }}"""


def infer_shortest(s, oracle, seed, log):
    spec = network(s)
    if not spec or spec[1] or spec[0].column or s.missing == -(1 << 63):
        return []
    g = spec[0]
    if not 4 <= s.small_bounds(g.n)[1] <= 48 or s.small_bounds(g.m)[1] > 500:
        return []
    models = [
        Shortest(g, d, c, s.output["modulus"], s.missing) for d, c in product((-1, 0, 1), (False, True))
    ]

    def probes():
        for edges in (
            [],
            [(1, 4)],
            [(4, 1)],
            [(1, 4), (4, 1)],
            [(1, 2), (1, 3), (2, 4), (3, 4)],
            [(1, 4), (4, 2), (3, 1)],
            [(1, 4), (1, 2), (1, 3)],
        ):
            x = g.example(4, edges)
            if valid(s, x):
                yield x
        rng = Random(seed)
        for i in range(24):
            yield s.draw(rng, i + 3, size=4 + i % 5)

    return identify(s, oracle, models, probes(), log)


def spanning_cost(n, pairs, active):
    labels = list(range(n))
    total = 0
    components = active.bit_count()
    for cost, u, v in pairs:
        if active >> u & active >> v & 1 and labels[u] != labels[v]:
            labels = [labels[v] if w == labels[u] else w for w in labels]
            total += cost
            components -= 1
    return total if components == 1 else None


def terminal_table(close):
    """Subsets of the fixed terminals, with a pluggable distance closure."""
    return f"""
            // dp[mask][v] は指定した頂点集合と v をつなぐ最小費用。
            vector dp(1<<t,vector<long long>(n,inf));
            for(int j=0;j<t;++j)dp[1<<j][j]=0;
            for(int mask=1;mask<1<<t;++mask){{
                auto& d=dp[mask];
                for(int a=(mask-1)&mask;a;a=(a-1)&mask){{
                    int b=mask^a;
                    if(a>b)continue;
                    for(int i=0;i<n;++i)d[i]=min(d[i],dp[a][i]+dp[b][i]);
                }}
                {close}
            }}
    """


@dataclass(frozen=True)
class Terminals:
    graph: Network
    start: str
    weight: str
    coefficients: tuple
    reverse: bool

    def describe(self):
        return {"topology": "graph", "operator": "terminal-set", **asdict(self)}

    def evaluate(self, x):
        # Independent interpreter: enumerate vertex supersets and run Kruskal.
        g = self.graph
        n = x[g.n]
        k = x[self.start] - 1
        pairs = []
        a, b = self.coefficients
        for (u, v), e in zip(g.links(x), x[g.edges], strict=True):
            if self.reverse:
                u, v = n - 1 - u, n - 1 - v
            pairs.append((a * e[self.weight] + b, u, v))
        pairs.sort()
        ans = [-1] * (n - k)
        for mask in range(1, 1 << (n - k)):
            active = (mask << k) + (1 << k) - 1
            if (total := spanning_cost(n, pairs, active)) is not None:
                for i in range(n - k):
                    if mask >> i & 1 and (ans[i] < 0 or total < ans[i]):
                        ans[i] = total
        return ans[::-1] if self.reverse else ans

    def plans(self, s):
        g = self.graph
        n, m = s.fields[g.n]["max"], s.fields[g.m]["max"]
        t = s.fields[self.start]["max"] - 1
        if t > 16 or max(n, m) >= 1 << 29:
            return
        weight = s.fields[g.edges]["element"]["fields"][self.weight]
        a, b = self.coefficients
        if (
            min(a * weight[k] + b for k in ("min", "max")) < 0
            or n * (abs(a) * max(abs(weight["min"]), abs(weight["max"])) + abs(b)) >= 1 << 58
        ):
            return
        cells = n << t
        yield Plan(
            "terminal-set",
            "O(3^K N + 2^K (N+M) log(N+M))",
            (3**t) * n + ((n + 2 * m) * (n + m).bit_length() << t),
            cells,
            s.input_bytes() + 8 * cells + 144 * (m + n) + 65536,
        )

    def cpp(self, plan):
        g = self.graph
        u, v = g.ends
        cost = linear_cpp(self.coefficients, ("w", "1"))
        close = """auto close=[&](auto& d){
                // 合流点から辺をたどって、すべての接続先の費用を更新する。
                priority_queue<Edge,vector<Edge>,greater<Edge>> pq;
                for(int i=0;i<n;++i)if(d[i]<inf)pq.emplace(d[i],i);
                while(!pq.empty()){
                    auto [dist,v]=pq.top();pq.pop();
                    if(dist!=d[v])continue;
                    for(auto [w,u]:adj[v])if(d[u]>dist+w){
                        d[u]=dist+w;
                        pq.emplace(d[u],u);
                    }
                }
            };"""
        return f"""
        Answer solve(const Input& x){{
            constexpr long long inf=1LL<<60;
            using Edge=pair<long long,int>;
            int n=x.{g.n},t=x.{self.start}-1;
            vector<vector<Edge>> adj(n);
            for(auto e:x.{g.edges}){{
                int a=e.{u}-1,b=e.{v}-1;
                {"a=n-1-a;b=n-1-b;" if self.reverse else ""}
                long long w=e.{self.weight},cost={cost};
                adj[a].emplace_back(cost,b);
                adj[b].emplace_back(cost,a);
            }}
            {close}
            {terminal_table("close(d);")}
            Answer ans;
            for(int i=t;i<n;++i)ans.push_back(dp.back()[i]==inf?-1:dp.back()[i]);
            {"reverse(ans.begin(),ans.end());" if self.reverse else ""}
            return ans;
        }}"""


def infer_terminals(s, oracle, seed, log):
    start = s.output["start"]
    spec = network(s, extra=(start,))
    if (
        not spec
        or len(spec[1]) != 1
        or spec[0].column
        or s.kind != "vector"
        or s.output.get("modulus")
        or s.output.get("modulus_field")
        or s.labels
    ):
        return []
    g, (w,), _ = spec
    if (
        s.fields[start]["min"] != 2
        or s.output["length"] != g.n
        or s.small_bounds(g.n)[0] != 2
        or not 4 <= s.small_bounds(g.n)[1] <= 10
        or s.small_bounds(start)[0] != 2
        or s.small_bounds(start)[1] < 3
        or s.small_bounds(g.m)[0] > 1
    ):
        return []

    def example(n, k, edges):
        x = g.example(n, [(u, v) for u, v, _ in edges])
        x[start] = k
        for row, (_, _, c) in zip(x[g.edges], edges, strict=True):
            row[w] = c
        return x

    lo, hi = s.small_bounds(f"{g.edges}[$i].{w}")
    if hi - lo < 2:
        return []
    rows = []
    for cost in (lo, lo + 1, hi):
        x = example(2, 2, [(1, 2, cost)])
        if not valid(s, x):
            return []
        rows.append(((cost, 1), oracle.ask(x)[0]))
    coeff = fit_integer(rows, unique=True)
    if not coeff or not any(coeff):
        return []
    candidates = [Terminals(g, start, w, tuple(coeff), last) for last in (False, True)]
    rng = Random(seed)

    def probes():
        # Move the branch point, and add a bypass competing with the shared part.
        for center in range(1, 5):
            star = [(center, j, lo + j % 3) for j in range(1, 5) if center != j]
            for tail in ([], [(1, 2, lo + 1)], [(3, 4, lo + 1)]):
                for k in (2, 3, 4):
                    x = example(4, k, star + tail)
                    if valid(s, x):
                        yield x
        for i in range(20):
            yield s.draw(rng, i + 3, size=4 + i % 5)

    return identify(s, oracle, [m for m in candidates if any(m.plans(s))], probes(), log)


@dataclass(frozen=True)
class Requests:
    graph: Network
    price: str
    nodes: bool
    directed: bool
    start: bool
    finish: bool

    def describe(self):
        return {"topology": "requests", "operator": "visit-set", **asdict(self)}

    def evaluate(self, x):
        from heapq import heappop, heappush

        g = self.graph
        n = x[g.n]
        adj = [[] for _ in range(n)]
        for i, ((a, b), row) in enumerate(zip(g.links(x), x[g.edges], strict=True), 1):
            cost = row[self.price] if self.price else 1
            adj[a].append((b, cost, i))
            if not self.directed:
                adj[b].append((a, cost, i))
        start = n - 1 if self.start else 0
        finish = n - 1 if self.finish else 0

        def one(items):
            ids = {v: 1 << i for i, v in enumerate(sorted(set(items)))}
            ready = ids.get(start + 1, 0) if self.nodes else 0
            full = (1 << len(ids)) - 1
            pq = [(0, start, ready)]
            visited = set()
            while pq:
                d, v, mask = heappop(pq)
                if (v, mask) in visited:
                    continue
                if v == finish and mask == full:
                    return d
                visited.add((v, mask))
                for u, w, j in adj[v]:
                    bit = ids.get(u + 1 if self.nodes else j, 0)
                    heappush(pq, (d + w, u, mask | bit))
            return -1

        return [one(items) for items in x[g.column]]

    @property
    def states(self):
        return 1 if self.nodes or self.directed else 2

    def plans(self, s):
        g = self.graph
        n, m, q = (s.fields[t]["max"] for t in (g.n, g.m, g.length))
        k = s.fields[g.column]["element"]["max_size"]
        if k > 15 or n > 512 or max(m, q) >= 1 << 29:
            return
        cost = s.fields[g.edges]["element"]["fields"][self.price]["max"] if self.price else 1
        if n * (k + 1) * cost >= 1 << 58:
            return
        cells = n * n + (1 << k) * k * self.states + (k * self.states) ** 2
        work = 2 * n**3 + 3 * m + q * (1 << k) * (k * self.states) ** 2
        yield Plan(
            "visit-set", "O(N³ + M + Q K² 2^K)", work, cells, s.input_bytes() + 16 * (q + cells) + 65536
        )

    def cpp(self, plan):
        from route_fold import subset_routes

        g = self.graph
        a, b = g.ends
        width = self.states

        def add(slot, edge):
            return f"{slot}=min({slot},v+{edge});"

        seeds = f"""
            for(int j=0;j<width;++j)
                dp[(1<<(j/{width}))*width+j]=min(inf,d[source][enter[j]]+fee[j]);"""
        result = "if(s+1==unsigned(size))best=min(best,v+d[leave[last]][target]);"
        jobs = f"""
            auto e=x.{g.edges}[id-1];
            push(e.{a}-1,e.{b}-1,{"e." + self.price if self.price else "1"});
            {"push(e." + b + "-1,e." + a + "-1," + ("e." + self.price if self.price else "1") + ");" if width == 2 else ""}
        """
        return f"""
        Answer solve(const Input& x){{
            using V=long long;
            constexpr V inf=1LL<<60;
            int n=x.{g.n},source={"n-1" if self.start else "0"},target={"n-1" if self.finish else "0"};
            vector d(n,vector<V>(n,inf));
            for(int i=0;i<n;++i)d[i][i]=0;
            for(auto e:x.{g.edges}){{
                int u=e.{a}-1,v=e.{b}-1;
                V cost={"e." + self.price if self.price else "1"};
                d[u][v]=min(d[u][v],cost);
                {"d[v][u]=min(d[v][u],cost);" if not self.directed else ""}
            }}
            // 指定箇所の間は自由に移動できるので、全点間の最短距離を共有する。
            for(int t=0;t<n;++t)for(int i=0;i<n;++i)for(int j=0;j<n;++j)
                d[i][j]=min(d[i][j],d[i][t]+d[t][j]);
            Answer ans;
            for(auto row:x.{g.column}){{
                sort(row.begin(),row.end());
                row.erase(unique(row.begin(),row.end()),row.end());
                int k=row.size(),width=k*{width};
                vector<int> enter,leave;
                vector<V> fee;
                auto push=[&](int u,int v,V cost){{
                    enter.push_back(u);leave.push_back(v);fee.push_back(cost);
                }};
                for(auto id:row){{{"push(id-1,id-1,0);" if self.nodes else jobs}}}
                // 前の出口から次の入口までの距離と、その通過費用を足す。
                vector w(width,vector<V>(width));
                for(int i=0;i<width;++i)for(int j=0;j<width;++j)
                    w[i][j]=d[leave[i]][enter[j]]+fee[j];
                V best=k?inf:d[source][target];
                {subset_routes("inf", seeds, add, read=result, states=width)}
                ans.push_back(best==inf?-1:best);
            }}
            return ans;
        }}"""


def infer_requests(s, oracle, seed, log):
    shape = network(s, lists=True)
    if not shape or s.labels or s.output.get("modulus") or s.output.get("modulus_field"):
        return []
    g, attrs, bounds = shape
    if not g.column or g.length != s.output["length"] or len(attrs) > 1 or len({g.n, g.m, g.length}) != 3:
        return []
    price = next(iter(attrs), "")
    if price and s.fields[g.edges]["element"]["fields"][price]["min"] < 0:
        return []
    target = bounds.get(g.column + "[*]")
    row = s.fields[g.column]["element"]
    if (
        target not in (g.n, g.m)
        or row["min"] != 1
        or row["max_size"] > 10
        or s.small_bounds(g.m)[0] < 1
        or s.small_bounds(g.n)[1] > 24
        or s.small_bounds(g.m)[1] > 50
        or s.small_bounds(g.length)[1] > 20
        or s.small_bounds(g.n)[0] > 4
    ):
        return []
    models = [
        Requests(g, price, target == g.n, directed, a, b)
        for directed, a, b in product((False, True), repeat=3)
        if directed or not a or b
    ]
    rng = Random(seed)

    def probes():
        # Opposite orientations and a chord isolate the start, end and
        # direction of required visits, even when random graphs are disconnected.
        for flip in (False, True):
            for j in range(5):
                links = [(1, 2), (2, 4), (4, 3), (3, 1), (1, 4)]
                if flip:
                    links = [(b, a) for a, b in links]
                items = [[1 + (j + i) % (4 if target == g.n else 5)] for i in range(3)]
                x = g.example(4, links, items)
                if price:
                    lo, hi = s.small_bounds(f"{g.edges}[$i].{price}")
                    for i, e in enumerate(x[g.edges]):
                        e[price] = min(hi, lo + 1 + (i + 2 * j) % 7)
                if valid(s, x):
                    yield x
        for i in range(24):
            yield s.draw(rng, i + 3, size=i % 5 + 3)

    return identify(s, oracle, [m for m in models if any(m.plans(s))], probes(), log)


@dataclass(frozen=True)
class VertexUnion:
    graph: Network
    attrs: tuple
    plain: tuple
    loop: tuple
    touched: tuple
    denominator: int

    def describe(self):
        return {"topology": "edge-union", "operator": "vertex-prices", **asdict(self)}

    def evaluate(self, x):
        links = list(self.graph.links(x))
        pairs = [(i, j) for i, j in links if i != j]
        best = None
        for mask in range(1 << len(pairs)):
            active = {v for j, e in enumerate(pairs) if mask >> j & 1 for v in e}
            total = 0
            for i in range(x[self.graph.n]):

                def price(form, i=i):
                    return form[0] + sum(c.value(x, i) * b for c, b in zip(self.attrs, form[1:], strict=True))

                if i in active:
                    total += price(self.touched)
                else:
                    z = price(self.plain)
                    total += max(z, price(self.loop)) if (i, i) in links else z
            best = total if best is None else max(best, total)
        return best / self.denominator

    def bounded_evaluate(self, x):
        if x[self.graph.m] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.graph.n]["max"]
        m = s.fields[self.graph.m]["max"]
        w = 1 << (n // 2)
        if (
            max(sum(map(abs, c)) for c in (self.plain, self.loop, self.touched))
            * max(t.maximum for t in self.attrs)
            * n
            >= 1 << 57
        ):
            return
        yield Plan(
            "vertex-prices",
            "O(M + N 2^(N/2))",
            8 * n * w + 10 * m,
            3 * w + 10 * n,
            s.input_bytes() + 32 * w + 65536,
            "long double",
            ("separable reward on the union of chosen endpoints", "loops can be taken separately"),
        )

    def cpp(self, plan):
        g = self.graph

        def price(form):
            return linear_cpp(form, ["1"] + ["(1LL*" + c.cpp() + ")" for c in self.attrs])

        return f"""
        Answer solve(const Input& x){{
            using Mask=unsigned long long;
            int n=x.{g.n};
            vector<Mask> edge(n);
            vector<int> loop(n);
            for(auto e:x.{g.edges}){{
                int a=e.{g.ends[0]}-1,b=e.{g.ends[1]}-1;
                if(a==b)loop[a]=1;
                else edge[a]|=1ULL<<b,edge[b]|=1ULL<<a;
            }}
            // 各頂点の得点を基準値と辺の端点になったときの差に分ける。
            vector<long long> gain(n);
            long long base=0,extra=0;
            Mask nonnegative=0;
            for(int i=0;i<n;++i){{
                long long v={price(self.plain)};
                if(loop[i])v=max(v,{price(self.loop)});
                base+=v;
                gain[i]=({price(self.touched)})-v;
                if(gain[i]>=0)nonnegative|=1ULL<<i;
            }}
            vector<int> pay,receive;
            for(int i=0;i<n;++i){{
                if(gain[i]<0)pay.push_back(i);
                else if(edge[i]&nonnegative)base+=gain[i];
                else receive.push_back(i);
            }}
            // 残った二部グラフで、頂点数が少ない側を部分集合で表す。
            if(pay.size()<=receive.size()){{
                int m=1<<pay.size();
                vector<Mask> used(m);
                vector<long long> dp(m);
                for(int mask=1;mask<m;++mask){{
                    int u=pay[countr_zero(unsigned(mask))],before=mask&(mask-1);
                    used[mask]=used[before]|edge[u];
                    dp[mask]=dp[before]+gain[u];
                    for(int v:receive)if((edge[u]>>v&1)&&!(used[before]>>v&1))dp[mask]+=gain[v];
                    extra=max(extra,dp[mask]);
                }}
            }}else{{
                int m=1<<receive.size();
                vector<long long> dp(m,-(1LL<<60));
                dp[0]=0;
                for(int i:pay){{
                    int add=0;
                    for(int j=0;j<(int)receive.size();++j)if(edge[i]>>receive[j]&1)add|=1<<j;
                    for(int a=m-1;a>=0;--a)dp[a|add]=max(dp[a|add],dp[a]+gain[i]);
                }}
                vector<long long> value(m);
                for(int a=1;a<m;++a){{
                    value[a]=value[a&(a-1)]+gain[receive[countr_zero(unsigned(a))]];
                    extra=max(extra,dp[a]+value[a]);
                }}
            }}
            return (base+extra)/{self.denominator}.0L;
        }}"""


def infer_vertex_prices(s, oracle, seed, log):
    from fractions import Fraction
    from math import lcm

    from choices import columns, make_rows, ref

    if (
        s.kind != "real"
        or s.domain.cases
        or s.shifted
        or len(s.lengths) != 2
        or len(s.domain.constraints) != 2
    ):
        return []
    r, t = s.domain.constraints
    if any(f["kind"] != "bound" or f.get("coeff") for f in (r, t)) or r["right"] != t["right"]:
        return []
    n = r["right"]
    if n not in s.lengths:
        return []
    (m,) = s.lengths - {n}
    attrs = columns(s, n)
    e = columns(s, m)
    if (
        not 2 <= len(attrs) <= 4
        or len(e) != 2
        or e[0].array != e[1].array
        or not e[0].attr
        or {n, m, e[0].array, *(c.array for c in attrs)} != s.fields.keys()
        or {ref(c).replace("$i", "*") for c in e} != {r["left"], t["left"]}
        or s.fields[n]["max"] > 40
        or not 4 <= s.small_bounds(n)[1] <= 10
        or not 4 <= s.small_bounds(m)[1] <= 9
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(m)[0] != 1
        or any(s.small_bounds(ref(c))[0] != 1 or s.small_bounds(ref(c))[1] < 4 for c in e)
        or any(c.minimum < 0 or s.small_bounds(ref(c))[0] > 1 or s.small_bounds(ref(c))[1] < 8 for c in attrs)
    ):
        return []
    graph = Network(n, m, e[0].array, tuple(c.attr for c in e))

    def point(rows, links):
        return {**graph.example(len(rows), [(u + 1, v + 1) for u, v in links]), **make_rows(attrs, rows)}

    def read(rows, links):
        y = oracle.ask(point(rows, links))
        return Fraction(y).limit_denominator(12)

    dim = len(attrs)
    unit = (1,) * dim
    axes = [tuple(int(i == j) for i in range(dim)) for j in range(dim)]

    def plus(u, v):
        return tuple(a + b for a, b in zip(u, v, strict=True))

    def score(row, form):
        return form[0] + sum(a * b for a, b in zip(row, form[1:], strict=True))

    def tangent(f, x):
        z = f(x)
        price = [f(plus(x, v)) - z for v in axes]
        return (z - sum(a * b for a, b in zip(x, price, strict=True)), *price)

    def loop(v):
        return read([v], [(0, 0)])

    initial = loop(unit)
    base = tangent(lambda v: read([unit, v], [(0, 0)]) - initial, unit)
    # A self edge isolates a single vertex. A profitable anchor forces
    # the shared edge, so a second vertex reveals even negative margins.
    anchors = [tuple(1 + 6 * i for i in a) for a in axes]
    loops = {tangent(loop, v) for v in anchors} - {base}
    if len(loops) > 1:
        return []
    single = next(iter(loops), base)
    joint = set()
    for v in anchors:
        at = read([v, unit], [(0, 1)])
        if at <= score(v, base) + score(unit, base):
            continue
        half = read([v, v], [(0, 1)]) / 2
        joint.add(tangent(lambda w, v=v, half=half: read([v, w], [(0, 1)]) - half, unit))
    if len(joint) != 1:
        return []
    forms = base, single, next(iter(joint))
    den = lcm(*(v.denominator for f in forms for v in f))
    if den > 1024:
        return []
    model = VertexUnion(graph, attrs, *(tuple(int(v * den) for v in f) for f in forms), den)
    rng = Random(seed)
    tests = []
    for j in range(32):
        rows = [[rng.randint(1, 8) for _ in attrs] for _ in range(4)]
        links = [(rng.randrange(4), rng.randrange(4)) for _ in range(1 + j % 4)]
        tests.append(point(rows, links))
    return identify(s, oracle, [model], tests, log)


@dataclass(frozen=True)
class PathCharges:
    graph: Network
    reverse: bool
    slope: tuple
    offset: tuple

    def describe(self):
        return dict(topology="graph", operator="remaining distance", **asdict(self))

    def evaluate(self, x):
        g = self.graph
        n = x[g.n]
        weights = x[g.column]
        source = n - 1 if self.reverse else 0
        # Expose the Pareto frontier by varying how many edges will
        # follow a path. Every removed cycle has nonnegative cost.
        d = [None] * n
        for k in reversed(range(n)):
            prev = d
            d = [None] * n
            d[source] = 0
            for u, v in g.links(x):
                for a, b in ((u, v), (v, u)):
                    if prev[a] is not None and (d[b] is None or d[b] > prev[a]):
                        d[b] = prev[a]
            for i, v in enumerate(d):
                if v is not None:
                    d[i] = v + term(self.slope, k) * weights[i] + term(self.offset, k)
        return d

    def bounded_evaluate(self, x):
        if x[self.graph.n] * len(x[self.graph.edges]) <= 200000:
            return self.evaluate(x)

    def plans(self, s):
        g = self.graph
        n, m = (s.fields[key]["max"] for key in (g.n, g.m))
        weight = s.fields[g.column]["element"]["max"]
        if n > 100000 or n * (term(self.slope, n) * weight + term(self.offset, n)) >= 1 << 60:
            return
        yield Plan(
            "path-charges",
            "O(N(N+M))",
            n * (6 * m + 5 * n),
            2 * n,
            s.input_bytes() + 16 * n + 65536,
            "integer",
            (
                "nonnegative nondecreasing charges in the suffix length",
                "a minimum-cost walk can be chosen simple",
            ),
        )

    def cpp(self, plan):
        g = self.graph
        a, b = g.ends

        def poly(row):
            basis = ["1", "k", "(k*(k-1)/2)", "(k*(k-1)*(k-2)/6)"]
            terms = [f"{c}LL*{basis[i]}" for i, c in enumerate(row) if c]
            return "+".join(terms) or "0"

        return f"""
        Answer solve(const Input& x){{
            constexpr long long inf=1LL<<60;
            int n=x.{g.n};
            vector<long long> dp(n,inf),next(n);
            // k は今後通る辺の本数。費用は k について単調なので閉路を除ける。
            for(long long k=n-1;k>=0;--k){{
                fill(next.begin(),next.end(),inf);
                next[{"n-1" if self.reverse else "0"}]=0;
                for(const auto& e:x.{g.edges}){{
                    int a=e.{a}-1,b=e.{b}-1;
                    next[a]=min(next[a],dp[b]);
                    next[b]=min(next[b],dp[a]);
                }}
                // この頂点の重みが以後の移動費用に与える寄与を加える。
                for(int i=0;i<n;++i)if(next[i]!=inf)
                    next[i]+=({poly(self.slope)})*x.{g.column}[i]+({poly(self.offset)});
                dp.swap(next);
            }}
            return dp;
        }}
        """


def infer_path_charges(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or set(s.output) - {"type", "length", "line"}
        or len(s.fields) != 4
        or s.domain.cases
    ):
        return []
    spec = next(r for r in s.domain.constraints if r["kind"] == "connected")
    e, n = spec["array"], spec["vertices"]
    m = s.fields[e]["length"]
    a = next(iter(s.fields.keys() - {n, m, e}))
    item = s.fields[a].get("element", {})
    if (
        s.fields[a].get("length") != n
        or n != s.output["length"]
        or item.get("type") not in ("int", "int64")
        or item["min"] < 0
        or len(s.fields[e]["element"]["fields"]) != 2
    ):
        return []
    g = Network(n, m, e, tuple(spec["ends"]), a, n)
    low, high = s.small_bounds(a + "[$i]")
    size = min(s.small_bounds(n)[1], s.small_bounds(m)[1] + 1, 10)
    if size < 4 or low == high or s.small_bounds(n)[1] > 64 or s.small_bounds(m)[1] > 100:
        return []
    chain = [(i, i + 1) for i in range(1, size)]

    def probe(vertex):
        return g.example(size, chain, [low + int(j == vertex) for j in range(size)])

    if not all(valid(s, probe(i)) for i in (-1, 0, size - 1)):
        return []
    base = oracle.ask(probe(-1))
    models = []
    for reverse in (False, True):
        # An impulse at the source directly measures the weight charged
        # after each distance. Differencing the baseline gives the bias.
        ys = oracle.ask(probe(size - 1 if reverse else 0))
        diff = [y - z for y, z in zip(ys, base, strict=True)]
        row = base[::-1] if reverse else base
        if reverse:
            diff.reverse()
        slope = forward(diff)
        offset = forward([row[i] - (row[i - 1] if i else 0) - low * w for i, w in enumerate(diff)])
        if slope and offset and min(*slope, *offset) >= 0 and any(slope):
            models.append(PathCharges(g, reverse, slope, offset))

    def probes():
        rng = Random(seed)
        for j in range(1, size - 1):
            x = probe(j)
            if valid(s, x):
                yield x
        for _ in range(5):
            # A costly short path competes with an inexpensive detour.
            links = [(1, 2), (2, 5), (1, 3), (3, 4), (4, 5)]
            v = rng.randint(low, high)
            x = g.example(5, links, [min(low + 1, high), v, low, low, low])
            if valid(s, x):
                yield x
        for i in range(24):
            yield s.draw(rng, i + 2)

    return identify(s, oracle, models, probes(), log) if models else []


@dataclass(frozen=True)
class TerminalPairs:
    size: str
    fixed: str
    matrix: str
    queries: str
    ends: tuple
    last: bool
    extra: bool

    def describe(self):
        return dict(topology="graph", operator="shared terminal subsets", **asdict(self))

    def evaluate(self, x):
        n, k = x[self.size], x[self.fixed]
        costs = x[self.matrix]
        edges = sorted((costs[i][j], i, j) for i in range(n) for j in range(i))
        required = ((1 << k) - 1) << (n - k if self.last else 0)
        memo = {}
        ans = []
        for row in x[self.queries]:
            mask = required
            for col in self.ends:
                mask |= 1 << (row[col] - 1)
            free = ((1 << n) - 1) ^ mask if self.extra else 0
            best = None
            while True:
                active = mask | free
                if active not in memo:
                    memo[active] = spanning_cost(n, edges, active)
                best = memo[active] if best is None else min(best, memo[active])
                if not free:
                    break
                free = (free - 1) & ~mask
            ans.append(best)
        return ans

    def bounded_evaluate(self, x):
        if x[self.size] <= 9 and len(x[self.queries]) < 100:
            return self.evaluate(x)

    def plans(self, s):
        n, t, q = (s.fields[k]["max"] for k in (self.size, self.fixed, s.fields[self.queries]["length"]))
        if n > 2000 or t > 16 or n * s.fields[self.matrix]["element"]["max"] >= 1 << 58:
            return
        if self.extra:
            work = n**3 + (min(n, q) + 1) * n * (3**t + (n << t)) + 3 * q
            cells = 3 * n * n + (2 * n << t)
            complexity = "O(3^K N² + 2^K N³ + Q)"
        else:
            cells = n * 4
            work = 6 * q * (t + 2) ** 2
            complexity = "O(Q K²)"
        yield Plan(
            "terminal-pairs",
            complexity,
            work,
            cells,
            s.input_bytes() + 16 * cells + 32 * q + 65536,
            "integer",
            ("fixed prefix or suffix and two additional terminals", "symmetric nonnegative costs"),
        )

    def cpp(self, plan):
        a, b = self.ends
        intro = f"""
        int n=x.{self.size},t=x.{self.fixed};
        const auto& query=x.{self.queries};
        const auto& cost=x.{self.matrix};
        constexpr long long inf=1LL<<60;
        """
        if not self.extra:
            return f"""
            Answer solve(const Input& x){{
                {intro}
                Answer ans;
                for(const auto& q:query){{
                    // 指定された頂点だけを使って最小全域木を作る。
                    vector<int> v(t);
                    iota(v.begin(),v.end(),{"n-t" if self.last else "0"});
                    v.push_back(q.{a}-1);
                    v.push_back(q.{b}-1);
                    sort(v.begin(),v.end());
                    v.erase(unique(v.begin(),v.end()),v.end());
                    vector<long long> d(v.size(),inf);
                    d[0]=0;
                    long long sum=0;
                    for(int i=0;i<int(v.size());++i){{
                        int j=min_element(d.begin()+i,d.end())-d.begin();
                        swap(d[i],d[j]);swap(v[i],v[j]);
                        sum+=d[i];
                        for(int h=i+1;h<int(v.size());++h)d[h]=min<long long>(d[h],cost[v[i]][v[h]]);
                    }}
                    ans.push_back(sum);
                }}
                return ans;
            }}
            """
        return f"""
        Answer solve(const Input& x){{
            {intro}
            auto index=[&](int i){{return {"n-1-i" if self.last else "i"};}};
            // 途中で任意の頂点を経由する場合の最短距離を前計算する。
            vector dist(n,vector<long long>(n));
            for(int i=0;i<n;++i)for(int j=0;j<n;++j)dist[i][j]=cost[index(i)][index(j)];
            for(int h=0;h<n;++h)for(int i=0;i<n;++i)for(int j=0;j<n;++j)
                dist[i][j]=min(dist[i][j],dist[i][h]+dist[h][j]);
            auto close=[&](auto& d){{
                auto prev=d;
                for(int i=0;i<n;++i)for(int j=0;j<n;++j)d[j]=min(d[j],prev[i]+dist[i][j]);
            }};
            {terminal_table("close(d);")}
            // 問い合わせの一端が共通なら、もう一端ごとの答えを一度に得られる。
            vector<vector<int>> groups(n);
            for(int i=0;i<int(query.size());++i)groups[index(query[i].{a}-1)].push_back(i);
            Answer ans(query.size());
            vector both(1<<t,vector<long long>(n));
            for(int v=0;v<n;++v)if(!groups[v].empty()){{
                both[0]=dist[v];
                for(int mask=1;mask<1<<t;++mask){{
                    auto& d=both[mask];
                    fill(d.begin(),d.end(),inf);
                    // v を含む側と、固定の頂点だけを含む側に分ける。
                    for(int sub=mask;sub;sub=(sub-1)&mask)
                        for(int i=0;i<n;++i)d[i]=min(d[i],both[mask^sub][i]+dp[sub][i]);
                    close(d);
                }}
                for(int i:groups[v])ans[i]=both.back()[index(query[i].{b}-1)];
            }}
            return ans;
        }}
        """


def infer_terminal_pairs(s, oracle, seed, log):
    if (
        len(s.fields) != 5
        or s.domain.cases
        or s.kind != "vector"
        or set(s.output) - {"type", "length", "line"}
    ):
        return []
    mats = [r["array"] for r in s.domain.constraints if r["kind"] == "symmetric" and r["diagonal"] == 0]
    if len(mats) != 1:
        return []
    c = mats[0]
    n = s.fields[c]["length"]
    q = s.output["length"]
    arrays = [k for k, f in s.fields.items() if k != c and f.get("length") == q and f.get("type") == "array"]
    if len(arrays) != 1 or n == q:
        return []
    key = arrays[0]
    cols = s.fields[key]["element"].get("fields", {})
    if len(cols) != 2 or any(col.get("min", 0) < 1 or col.get("type") != "int" for col in cols.values()):
        return []
    caps = s.domain.bounds.parents
    if any(
        not any(z.right == n and (z.a, z.b, z.c, z.d) == (0, 1, 0, 1) for z in caps.get(key + "[*]." + v, ()))
        for v in cols
    ):
        return []
    k = next(iter(s.fields.keys() - {key, c, n, q}))
    if (
        s.fields[k].get("min", 0) < 1
        or s.fields[k]["type"] != "int"
        or not any(e.right == n and e.c <= 0 and (e.a, e.b, e.d) == (0, 1, 1) for e in caps.get(k, ()))
        or s.fields[c]["element"]["min"] < 0
        or not 4 <= s.small_bounds(n)[1] <= 10
        or s.small_bounds(q)[1] > 100
    ):
        return []
    models = [
        TerminalPairs(n, k, c, key, tuple(cols), last, extra)
        for last, extra in product((False, True), repeat=2)
    ]

    def probes():
        rng = Random(seed)
        # A cheap hub distinguishes mandatory vertices from admissible
        # intermediate ones. Move the hub across the terminal boundary.
        for size in range(4, min(s.small_bounds(n)[1], 7) + 1):
            for hub in range(size):
                price = [
                    [0 if i == j else 1 if hub in (i, j) else 10 for j in range(size)] for i in range(size)
                ]
                obj = {n: size, k: 1, c: price, q: 1, key: [dict(zip(cols, (2, 3)))]}
                if valid(s, obj):
                    yield obj
        for i in range(28):
            yield s.draw(rng, i + 2)

    return identify(s, oracle, models, probes(), log)
