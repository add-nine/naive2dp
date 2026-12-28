"""Factor walks into a metric or edge matrix, simple paths, and a set reducer."""

from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import product
from random import Random

from identify import identify
from identify import valid_probe as valid
from indexed import Column, Plan
from linear_fit import fit_integer, linear_cpp
from partitions import anchored

INF = 1 << 55


@dataclass(frozen=True)
class Network:
    n: str
    m: str
    edges: str
    ends: tuple
    column: str = ""
    length: str = ""

    def links(self, x):
        for e in x[self.edges]:
            yield tuple(e[key] - 1 for key in self.ends)

    def matrix(self, x):
        n = x[self.n]
        w = [[0] * n for i in range(n)]
        for a, b in self.links(x):
            w[a][b] += 1
            if a != b:
                w[b][a] += 1
        return w

    def example(self, sz, links, points=()):
        x = {self.n: sz, self.m: len(links), self.edges: [dict(zip(self.ends, e)) for e in links]}
        if self.column:
            x.update({self.column: list(points), self.length: len(points)})
        return x


def network(s, *, extra=(), lists=False):
    if s.domain.cases or (s.shifted and not extra) or any(r["kind"] != "bound" for r in s.domain.constraints):
        return
    bound = {r["left"]: r["right"] for r in s.domain.constraints if not r.get("coeff")}
    arrays = [key for key, v in s.fields.items() if v["type"] == "array"]
    records = [key for key in arrays if s.fields[key]["element"].get("fields")]
    if len(records) != 1 or len(arrays) > 2:
        return
    key = records[0]
    e = s.fields[key]
    m = e["length"]
    attrs = e["element"]["fields"]
    ends = tuple(k for k, v in attrs.items() if v.get("min") == 1 and key + "[*]." + k in bound)
    if not ends and not bound and len(attrs) == 2 and len(arrays) == 2:
        col = next(t for t in arrays if t != key)
        n = s.fields[col]["length"]
        if (
            len(s.fields) == 4
            and m != n
            and s.fields[col]["element"]["type"] in ("int", "int64")
            and s.fields[n]["type"] == "int"
            and all(v.get("type") == "int" and v["min"] == 1 for v in attrs.values())
        ):
            return Network(n, m, key, tuple(attrs), col, n), (), bound
    if len(ends) != 2 or any(v.get("type") not in ("int", "int64") for v in attrs.values()):
        return
    n = bound[key + "[*]." + ends[0]]
    if n == m or n != bound[key + "[*]." + ends[1]] or s.fields[n]["type"] != "int" or s.fields[n]["min"] < 1:
        return
    column = next((a for a in arrays if a != key), "")
    length = ""
    if column:
        a = s.fields[column]
        if a["element"]["type"] not in (("row",) if lists else ("int", "int64")):
            return
        length = a["length"]
    if s.fields.keys() - {n, key, m, column, length, *extra}:
        return
    return Network(n, m, key, ends, column, length), tuple(attrs.keys() - set(ends)), bound


@dataclass(frozen=True)
class Route:
    graph: Network
    read: str
    coefficients: tuple = ()
    missing: int = -1
    mod: int = 0
    parallel: bool = False
    pairs: bool = False

    def describe(self):
        return {"topology": "simple paths", "operator": "subset fold", **asdict(self)}

    def value(self, x):
        g = self.graph
        w = g.matrix(x)
        if g.column:
            # Small interpreter explicitly closes the whole graph.
            d = [[0 if i == j else 1 if v else INF for j, v in enumerate(row)] for i, row in enumerate(w)]
            for p in range(len(d)):
                for a in d:
                    for j, b in enumerate(d[p]):
                        a[j] = min(a[j], a[p] + b)
            ids = [v - 1 for v in x[g.column]]
            w = [[d[i][j] for j in ids] for i in ids]
        elif not self.parallel:
            w = [[int(v > 0) for v in row] for row in w]
        n = len(w)

        @cache
        def path(first, v, rest):
            if not rest:
                return w[v][first] if self.read != "open" else 0
            if self.mod:
                return sum(w[v][u] * path(first, u, rest - {u}) for u in rest if w[v][u]) % self.mod
            op = min if g.column else max
            return op(w[v][u] + path(first, u, rest - {u}) for u in rest)

        all_points = frozenset(range(n))
        if g.column:
            if self.read == "open":
                return min(path(-1, v, all_points - {v}) for v in all_points)
            return path(0, 0, all_points - {0})

        @cache
        def block(t):
            if len(t) < 3:
                if len(t) == 2 and self.pairs:
                    a, b = t
                    return w[a][b] * (w[a][b] - 1) // 2
                return 0 if self.mod else -INF
            first = min(t)
            y = path(first, first, t - {first})
            return y * pow(2, -1, self.mod) % self.mod if self.mod else y

        @cache
        def reduce(t):
            if not t:
                return 0
            if self.read == "closed":
                return block(t)
            y = 0 if self.mod else -INF
            seq = list(t)
            for mask in range(1 if self.mod else (1 << (len(t) - 1)), 1 << len(t)):
                a = frozenset(i for j, i in enumerate(seq) if mask >> j & 1)
                if self.mod:
                    y += block(a)
                else:
                    y = max(y, block(a) + reduce(t - a))
            return y % self.mod if self.mod else y

        return reduce(all_points)

    def features(self, x, y):
        if self.graph.column:
            return (1, y)
        m = len({tuple(sorted(e)) for e in self.graph.links(x)})
        return (1, x[self.graph.n], m, y)

    def evaluate(self, x):
        y = self.value(x)
        if self.mod:
            return y
        if y >= INF:
            return self.missing
        return sum(a * b for a, b in zip(self.features(x, y), self.coefficients, strict=True))

    def plans(self, s):
        g = self.graph
        n, m = (s.fields[k]["max"] for k in (g.n, g.m))
        k = s.fields[g.length]["max"] if g.column else n
        if not 1 <= k <= 20 or max(n, m) >= 2**30 or self.read == "cover" and k > 14:
            return
        if not self.mod:
            bound = (1, k * n) if g.column else (1, k, m, k)
            top = sum(abs(a) * b for a, b in zip(self.coefficients, bound, strict=True))
            if max(top, abs(self.missing)) >= 2 ** (31 if s.kind == "int" else 61):
                return
        # An open path can start anywhere. For a cycle the minimum vertex
        # fixes the start, so every mask has only one possible root.
        size = 1 << k
        visits = k * max(0, k - 1) * size // 4
        setup = k * (n + 2 * m) if g.column else n * n + m
        extra = 3**k if self.read == "cover" else 0
        cells = (k + 1) * size + k * k
        space = 72 * n + 24 * m if g.column else 0
        yield Plan(
            "route-fold",
            "O(K(N+M) + K² 2^K" + (" + 3^K" if extra else "") + ")",
            3 * visits + 4 * setup + extra + 2 * k * size,
            cells,
            s.input_bytes() + 8 * cells + space + 65536,
            "modint" if self.mod else "int64",
        )

    def matrix_cpp(self):
        g = self.graph
        a, b = g.ends
        if not g.column:
            return f"""
            const int k=n;
            vector w(k,vector<long long>(k));
            long long distinct=0;
            for(auto e:x.{g.edges}){{
                int a=e.{a}-1,b=e.{b}-1;
                if(!w[a][b])++distinct;
                ++w[a][b];
                if(a!=b)++w[b][a];
            }}
            {"" if self.parallel else "for(auto& row:w)for(auto& v:row)v=(v!=0);"}
            """
        return f"""
        // 指定された頂点どうしの最短距離だけを残す。
        const int k=x.{g.length};
        vector<vector<int>> g(n);
        for(auto e:x.{g.edges}){{
            int a=e.{a}-1,b=e.{b}-1;
            g[a].push_back(b);
            g[b].push_back(a);
        }}
        vector w(k,vector<long long>(k));
        for(int i=0;i<k;++i){{
            int start=x.{g.column}[i]-1;
            vector<int> queue{{start}},d(n,-1);
            d[start]=0;
            for(int j=0;j<ssize(queue);++j){{
                int v=queue[j];
                for(int u:g[v])if(d[u]<0){{
                    d[u]=d[v]+1;
                    queue.push_back(u);
                }}
            }}
            for(int j=0;j<k;++j){{
                int dist=d[x.{g.column}[j]-1];
                if(dist<0)return {self.missing}LL;
                w[i][j]=dist;
            }}
        }}
        """

    def cpp(self, plan):
        g = self.graph
        start = "0" if g.column else "countr_zero(s)"
        zero = "0" if self.mod else ("(1LL<<55)" if g.column else "-(1LL<<55)")
        typ = f"atcoder::static_modint<{self.mod}>" if self.mod else "long long"
        opt = "min" if g.column else "max"

        def add(lhs, w):
            if self.mod:
                return f"{lhs}+=v*{w};"
            return f"{lhs}={opt}({lhs},v+{w});"

        close = ""
        if self.read == "open":
            finish = "auto best=*min_element(dp.end()-k,dp.end());"
        else:
            close = add("score[s]", "w[last][root]")
            if not g.column:
                close = "if(popcount(s)>=3){" + close + "}"
            finish = "auto best=score.back();"
        if self.mod:
            if self.pairs:
                close += "if(popcount(s)==2 && last!=root)score[s]+=V(w[last][root])*(w[last][root]-1);"
            if self.read == "sum":
                finish = "V best=accumulate(score.begin(),score.end(),V(0));"
            finish += "return (best/2).val();"
        else:
            if self.read == "cover":
                finish = f"""
                // 連結成分ごとの得点を足し、全体を覆う分割の最適値を取る。
                vector<V> cover(size,zero);
                cover[0]=0;
                {anchored("if(score[s^t]!=zero && cover[t]!=zero)cover[s]=max(cover[s],score[s^t]+cover[t]);")}
                auto best=cover.back();
                """
            features = ("1", "best") if g.column else ("1", "k", "distinct", "best")
            finish += f"return {linear_cpp(self.coefficients, features)};"
        seeds = (
            "dp[k]=0;"
            if g.column and self.read == "closed"
            else f"for(int i=0;i<k;++i)dp[(1<<i)*k+i]={int(bool(self.mod))};"
        )
        return f"""{"#include <atcoder/modint>" if self.mod else ""}
        Answer solve(const Input& x){{
            using V={typ};
            const int n=x.{g.n};
            {self.matrix_cpp()}
            {subset_routes(zero, seeds, add, close, start, not g.column)}
            {finish}
        }}"""


def subset_routes(zero, seeds, add, close="", start="0", rooted=False, *, read="", states=1):
    """Lower a weighted ordering of a set, independent of the edge source."""
    width = "k" if states == 1 else f"k*{states}"

    def choices(key, bits):
        if states == 1:
            return f"int {key}=countr_zero({bits});"
        return f"for(int {key}={states}*countr_zero({bits});{key}<{states}*(1+countr_zero({bits}));++{key}){{"

    end = "}" if states > 1 else ""
    slot = "dp[(s|(1U<<j))*k+j]" if states == 1 else f"dp[(s|(b&-b))*{width}+j]"

    return f"""
            const int size=1<<k;
            const V zero={zero};
            vector<V> dp(size*{width},zero);
            {"vector<V> score(size,zero);" if close else ""}
            {seeds}
            // 訪問済みの集合と、最後の頂点を固定して経路を延ばす。
            for(unsigned s=1;s<size;++s){{
                {"const int root=" + start + ";" if close else ""}
                unsigned left=(size-1)^s;
                {"left&=~((1U<<root)-1);" if rooted else ""}
                for(unsigned a=s;a;a&=a-1){{
                    {choices("last", "a")}
                    V v=dp[s*{width}+last];
                    if(v==zero)continue;
                    {close}
                    {read}
                    for(unsigned b=left;b;b&=b-1){{
                        {choices("j", "b")}
                        {add(slot, "w[last][j]")}{end}
                    }}{end}
                }}
            }}
        """


def route_probes(g, s):
    # Path, attached tail, parallel edges, a broken cycle and disjoint cycles.
    cases = []
    for n in range(3, 7):
        path = [(i, i + 1) for i in range(1, n)]
        cases += [(n, path), (n, path + [(n, 1)]), (n, [(1, 2)] * 3), (n, [(2, 2)] + path)]
    triangle = [(1, 2), (2, 3), (3, 1)]
    cases += [
        (4, triangle + [(1, 2)]),
        (4, triangle + [(4, 3), (4, 2)]),
        (6, triangle + [(4, 5), (5, 6), (6, 4)]),
        (5, [(1, j) for j in range(2, 6)]),
    ]
    for n, edges in cases:
        points = [(1, n), (n, 1, 2)] if g.column else [()]
        for seq in points:
            x = g.example(n, edges, seq)
            if valid(s, x):
                yield x
    rng = Random(47161)
    for i in range(20):
        yield s.draw(rng, i + 3, size=3 + i % 5)


def infer_routes(s, oracle, log):
    if s.kind == "real":
        from path_closure import infer_quotient

        return infer_quotient(s, oracle, log)
    if s.kind not in ("int", "int64", "modular"):
        return []
    spec = network(s)
    if not spec:
        return []
    g, other, links = spec
    if g.length == g.n and not other:
        from path_closure import closure

        return closure(s, oracle, log, g, bool(links))
    if len(other) == 1 and not g.column:
        from path_closure import infer_weighted_closure

        return infer_weighted_closure(s, oracle, log, g, other[0])
    if other or not 4 <= s.small_bounds(g.n)[1] <= 10:
        return []
    mod = s.output.get("modulus", 0)
    if g.column:
        if (
            mod
            or g.length in (g.m, g.n)
            or s.fields[g.length]["min"] < 1
            or not 3 <= s.small_bounds(g.length)[1] <= 10
            or s.fields[g.length]["max"] > 20
            or links.get(g.column + "[*]") != g.n
            or s.fields[g.column]["element"]["min"] != 1
        ):
            return []
    elif s.fields[g.n]["max"] > 20 or mod and (mod % 2 == 0 or mod >= 2**31):
        return []
    if mod:
        candidates = [
            Route(g, read, mod=mod, parallel=p, pairs=b)
            for read, p, b in product(("sum", "closed"), (False, True), (False, True))
            if p or not b
        ]
    else:
        if not g.column and s.fields[g.n]["min"] < 3:
            return []
        # Recover the final affine readout independently of how the walk
        # and its partition are computed.
        candidates = []
        probes = list(route_probes(g, s))
        for read in ("open", "closed") if g.column else ("closed", "cover"):
            model = Route(g, read)
            missing = set()
            rows = []
            for x in probes:
                y = model.value(x)
                if y >= INF:
                    missing.add(oracle.ask(x))
                else:
                    rows.append((model.features(x, y), oracle.ask(x)))
                if len(missing) > 1 or not fit_integer(rows) and len(rows) >= 5:
                    break
                if len(rows) >= 9 and (not g.column or missing):
                    break
            coeff = fit_integer(rows, unique=True)
            if coeff and coeff[-1] and len(missing) == int(bool(g.column)):
                candidates.append(replace(model, coefficients=coeff, missing=next(iter(missing), -1)))
    return identify(s, oracle, candidates, route_probes(g, s), log)


@dataclass(frozen=True)
class RegularRoute:
    """Visit a graph subject to an inferred regular language on walks."""

    graph: Network
    label: str
    low: int
    arity: int
    machine: object
    directed: bool
    arrival: bool
    missing: int

    def describe(self):
        return {"topology": "graph product", "operator": "regular shortest path", **asdict(self)}

    def evaluate(self, x):
        g = self.graph
        n = x[g.n]
        marked = set(x[g.column])
        adj = [[] for _ in range(n)]
        for (i, j), e in zip(g.links(x), x[g.edges], strict=True):
            a = e[self.label] - self.low
            adj[i].append((j, a))
            if not self.directed:
                adj[j].append((i, a))
        seen = {(0, 0)}
        queue = [(0, 0, 0)]
        for i, q, d in queue:
            if i == n - 1 and self.machine.final[q] is not None:
                return d
            for j, a in adj[i]:
                symbol = a + self.arity * ((j if self.arrival else i) + 1 in marked)
                edge = self.machine.edges[q][symbol]
                if edge and (j, edge[0]) not in seen:
                    seen.add((j, edge[0]))
                    queue.append((j, edge[0], d + 1))
        return self.missing

    def plans(self, s):
        g = self.graph
        n, m, k = (s.fields[t]["max"] for t in (g.n, g.m, g.length))
        q = len(self.machine.edges)
        if n * q >= 1 << 29 or m >= 1 << 28 or abs(self.missing) >= 1 << 60:
            return
        yield Plan(
            "regular-route",
            "O(Q (N+M) + K)",
            10 * q * (n + 2 * m) + k,
            3 * n * q + 4 * m,
            65536 + s.input_bytes() + n * (40 + 16 * q) + 48 * m,
            "int64",
            ("history depends only on edge label and vertex membership", "unit edges"),
        )

    def cpp(self, plan):
        g = self.graph
        a, b = g.ends
        table = ", ".join(
            "{" + ", ".join(str(e[0]) if e else "-1" for e in row) + "}" for row in self.machine.edges
        )
        accept = ", ".join(str(int(v is not None)) for v in self.machine.final)
        return f"""Answer solve(const Input& x){{
            constexpr int states={len(self.machine.edges)};
            constexpr int go[][2*{self.arity}]={{ {table} }};
            constexpr bool accept[]={{ {accept} }};
            int n=x.{g.n};
            vector<bool> marked(n);
            for(int i:x.{g.column})marked[i-1]=true;
            vector<vector<pair<int,int>>> edges(n);
            for(auto e:x.{g.edges}){{
                int i=e.{a}-1,j=e.{b}-1,a=e.{self.label}-({self.low});
                edges[i].emplace_back(j,a);
                {"" if self.directed else "edges[j].emplace_back(i,a);"}
            }}
            // 頂点と、それまでに通った辺の履歴を表す状態を組にして幅優先探索する。
            vector<int> dist(n*states,-1),queue{{0}};
            dist[0]=0;
            for(int h=0;h<ssize(queue);++h){{
                int v=queue[h],i=v/states,q=v%states;
                if(i==n-1&&accept[q])return dist[v];
                for(auto [j,a]:edges[i]){{
                    int t=go[q][a+{self.arity}*marked[{"j" if self.arrival else "i"}]];
                    if(t<0)continue;
                    int u=j*states+t;
                    if(dist[u]<0){{
                        dist[u]=dist[v]+1;
                        queue.push_back(u);
                    }}
                }}
            }}
            return {self.missing}LL;
        }}"""


def infer_regular_route(s, oracle, log):
    from residual import Unsupported, discover

    spec = network(s)
    if not spec or s.kind not in ("int", "int64"):
        return []
    g, fields, links = spec
    if (
        len(fields) != 1
        or not g.column
        or g.length in (g.n, g.m)
        or links.get(g.column + "[*]") != g.n
        or s.fields[g.column]["element"]["min"] != 1
        or s.fields[g.n]["min"] < 2
        or s.small_bounds(g.n)[0] != 2
        or s.small_bounds(g.m)[0] != 1
        or s.small_bounds(g.length)[0] != 0
    ):
        return []
    label = fields[0]
    col = s.fields[g.edges]["element"]["fields"][label]
    lo = col["min"]
    arity = col["max"] - lo + 1
    limit = min(s.small_bounds(g.n)[1] - 1, s.small_bounds(g.m)[1], s.small_bounds(g.length)[1])
    if not 1 <= arity <= 4 or not 3 <= limit <= 18 or max(abs(lo), abs(col["max"])) >= 1 << 29:
        return []

    def instance(n, edges, marks):
        x = g.example(n, [(a, b) for a, b, _ in edges], marks)
        for item, (_, _, v) in zip(x[g.edges], edges, strict=True):
            item[label] = lo + v
        return x

    disconnected = instance(3, [(1, 2, 0)], [])
    if not valid(s, disconnected):
        return []
    missing = oracle.ask(disconnected)
    if 0 < missing <= limit:
        return []

    def recover(arrival):
        # A path with L edges has a walk of length L iff its exact word
        # is legal. Longer answers may represent real detours: reject
        # only the word, not the entire instance.
        def query(word):
            if not word:
                return 0
            if len(word) > limit:
                raise Unsupported("path too long")
            marks = [i + 1 + arrival for i, a in enumerate(word) if a >= arity]
            edges = [(i + 1, i + 2, a % arity) for i, a in enumerate(word)]
            x = instance(len(word) + 1, edges, marks)
            if not valid(s, x):
                raise Unsupported("invalid path")
            cost = oracle.ask(x)
            if cost != missing and cost < len(word):
                raise Unsupported("nonunit edge")
            return 0 if cost == len(word) else None

        alphabet = range(2 * arity)
        rng = Random(66151)
        challenges = list(product(alphabet, repeat=2))
        challenges.extend(tuple(rng.choices(alphabet, k=rng.randint(3, limit))) for _ in range(12))
        m, evidence = discover(
            query, challenges, lambda m, q: None, arity=2 * arity, max_states=8, max_words=160
        )
        if not any(edge for row in m.edges for edge in row):
            raise Unsupported("no reachable path")
        log("path-language", arrival=arrival, states=len(m.edges), evidence=evidence)
        return [
            RegularRoute(g, label, lo, arity, m, directed, arrival, missing) for directed in (False, True)
        ]

    def probes():
        rng = Random(20326)
        for i in range(64):
            n = rng.randint(3, min(limit + 1, 7))
            edges = []
            for j in range(1, n):
                a, b = (j, j + 1) if rng.randrange(3) else (j + 1, j)
                edges.append((a, b, rng.randrange(arity)))
            for _ in range(i % 4):
                a, b = rng.sample(range(1, n + 1), 2)
                edges.append((a, b, rng.randrange(arity)))
            marks = [j for j in range(1, n + 1) if rng.randrange(2)]
            x = instance(n, edges, marks)
            if valid(s, x):
                yield x

    # A one-edge experiment can rule out a mark on the wrong side
    # before constructing a second observation table.
    sides = {False, True}
    for v in range(arity):
        edge = [(1, 2, v)]
        x = instance(2, edge, [])
        if not valid(s, x):
            continue
        straight = oracle.ask(x) == 1
        for arrival in (False, True):
            y = instance(2, edge, [1 + arrival])
            if valid(s, y) and (oracle.ask(y) == 1) != straight:
                sides.intersection_update([arrival])
        if len(sides) < 2:
            break
    pool = []
    for arrival in sorted(sides):
        try:
            pool.extend(recover(arrival))
        except Unsupported:
            pass
    return identify(s, oracle, pool, probes(), log)


@dataclass(frozen=True)
class ControlledRoute:
    graph: Network
    source: str
    cost: str
    offset: int
    multiplier: int
    terminal: int
    maximize: tuple
    missing: int

    def describe(self):
        return {"topology": "walk", "operator": "controlled-terminal", **asdict(self)}

    def evaluate(self, x):
        g = self.graph
        n, d = x[g.n], len(self.maximize)
        adj = [[] for _ in range(n)]
        for (u, v), e in zip(g.links(x), x[g.edges], strict=True):
            adj[u].append((v, self.offset + self.multiplier * e[self.cost]))
        dp = [[None] * n for _ in range(d)]
        for _ in range(n * d):
            after = []
            for i, large in enumerate(self.maximize):
                prev = dp[(i + 1) % d]
                row = []
                for edges in adj:
                    a = [prev[v] + c for v, c in edges if prev[v] is not None]
                    if not edges:
                        row.append(self.terminal)
                    elif large:
                        row.append(max(a) if len(a) == len(edges) else None)
                    else:
                        row.append(min(a, default=None))
                after.append(row)
            if after == dp:
                break
            dp = after
        v = dp[0][x[self.source] - 1]
        return self.missing if v is None else v

    def bounded_evaluate(self, x):
        if x[self.graph.n] < 40:
            return self.evaluate(x)

    def plans(self, s):
        n, m = (s.fields[t]["max"] for t in (self.graph.n, self.graph.m))
        value = (
            s.fields[self.graph.edges]["element"]["fields"][self.cost]["max"] * self.multiplier + self.offset
        )
        d = len(self.maximize)
        if value * d * n + self.terminal >= 1 << (62 if s.kind == "int64" else 31):
            return
        cells = d * (n * 3 + m * 2) + 4 * n + 2 * m
        yield Plan(
            "controlled-terminal",
            "O(D (N + M) log(D (N + M)))",
            d * (n + m) * max(1, (d * (n + m)).bit_length()) * 3,
            cells,
            s.input_bytes() + 16 * cells + 65536,
            "int64",
            ("nonnegative transition costs", "unresolved means nontermination"),
        )

    def cpp(self, plan):
        g = self.graph
        a, b = g.ends
        cost = linear_cpp((self.offset, self.multiplier), ["1", "1LL*e." + self.cost])
        return f"""
        Answer solve(const Input& x){{
            constexpr int d={len(self.maximize)};
            constexpr bool large[]={{{", ".join("true" if v else "false" for v in self.maximize)}}};
            int n=x.{g.n};
            vector<vector<pair<int,long long>>> back(n);
            vector<int> out(n);
            for(const auto& e:x.{g.edges}){{
                int a=e.{a}-1,b=e.{b}-1;
                back[b].emplace_back(a,{cost});
                ++out[a];
            }}
            // 手番と頂点を組にして、終了が確定した状態から逆向きに進める。
            using Item=pair<long long,int>;
            priority_queue<Item,vector<Item>,greater<Item>> q;
            vector<int> left(n*d);
            vector<long long> best(n*d);
            vector<bool> fixed(n*d);
            for(int i=0;i<n*d;++i){{
                left[i]=out[i/d];
                if(!left[i])q.emplace({self.terminal}LL,i);
            }}
            while(!q.empty()){{
                auto [v,i]=q.top();
                q.pop();
                if(fixed[i])continue;
                fixed[i]=true;
                if(i==(x.{self.source}-1)*d)return v;
                int turn=(i%d+d-1)%d;
                for(auto [u,c]:back[i/d]){{
                    int j=u*d+turn;
                    if(fixed[j])continue;
                    // 最小化では候補を直ちに登録し、最大化では全ての遷移先を待つ。
                    if(!large[turn])q.emplace(v+c,j);
                    else{{
                        best[j]=max(best[j],v+c);
                        if(!--left[j])q.emplace(best[j],j);
                    }}
                }}
            }}
            return {self.missing}LL;
        }}"""


def infer_controlled(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64")
        or s.missing is None
        or len(s.fields) != 4
        or s.domain.cases
        or s.shifted
        or len(s.domain.constraints) != 3
        or s.missing <= -(1 << 62)
    ):
        return []
    solo = [
        r for r in s.domain.constraints if r["kind"] == "bound" and r["left"] in s.fields and "coeff" not in r
    ]
    if len(solo) != 1:
        return []
    source = solo[0]["left"]
    if not (spec := network(s, extra=(source,))):
        return []
    base, extra, bounds = spec
    if (
        len(extra) != 1
        or bounds[source] != base.n
        or s.fields[source]["min"] != 1
        or source in (base.n, base.m)
    ):
        return []
    (w,) = extra
    field = s.fields[base.edges]["element"]["fields"][w]
    if field["min"] < 0 or s.fields[base.m]["type"] != "int":
        return []
    low, high = s.small_bounds(base.edges + "[$i]." + w)
    hi = min(s.small_bounds(base.n)[1], s.small_bounds(base.m)[1] + 1)
    if low > 1 or high < low + 4 or hi < 5 or hi > 30:
        return []
    g = base

    def point(n, edges, v=1):
        a, b = g.ends
        return {g.n: n, g.m: len(edges), source: v, g.edges: [{a: i, b: j, w: c} for i, j, c in edges]}

    if not all(
        valid(s, x)
        for x in (
            point(2, [(1, 2, low)]),
            point(2, [(2, 1, low + 2)]),
            point(hi, [(i, i + 1, low + 4) for i in range(1, hi)]),
        )
    ):
        return []
    models = []
    for g in (base, replace(base, ends=base.ends[::-1])):
        terminal = oracle.ask(point(2, [(2, 1, low + 2)]))
        v = oracle.ask(point(2, [(1, 2, low)]))
        gain = oracle.ask(point(2, [(1, 2, low + 1)])) - v
        bias = v - terminal - gain * low
        if min(terminal, bias) < 0 or not 1 <= gain <= 10**5 or max(terminal, bias) > 10**9:
            continue
        turns = []
        for t in range(hi - 2):
            edges = [(i, i + 1, low) for i in range(1, t + 1)] + [
                (t + 1, t + 2, low + 1),
                (t + 1, t + 3, low + 4),
            ]
            y = oracle.ask(point(t + 3, edges)) - terminal - (bias + low * gain) * (t + 1)
            if y not in (gain, 4 * gain):
                return []
            turns.append(y == 4 * gain)
        period = next((d for d in range(1, len(turns) // 2 + 1) if turns[d:] == turns[:-d]), None)
        if period:
            models.append(
                ControlledRoute(g, source, w, bias, gain, terminal, tuple(turns[:period]), s.missing)
            )
    if not models:
        return []
    rng = Random(seed)

    def probes():
        for i in range(32):
            n = 3 + i % (hi - 2)
            edges = [(1, 2, low), (2, 1, low + 1)]
            edges.extend(
                (rng.randint(1, n), rng.randint(1, n), rng.randint(low, low + 4)) for _ in range(i % (hi - 2))
            )
            x = point(n, edges, rng.randint(1, n))
            if valid(s, x):
                yield x

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class ReturnBudget:
    distance: str
    capacity: str
    fee: Column
    gain: Column
    rate: tuple
    cost: tuple
    reuse: bool
    failure: int

    def describe(self):
        return {"topology": "path", "operator": "return-budget", **asdict(self)}

    def evaluate(self, x):
        # Interpreter keeps the choices, not the compiled two-boundary DP.
        a = x[self.distance]
        h = x[self.capacity]
        best = INF
        for choices in product(range(4 if self.reuse else 3), repeat=len(a) - 1):
            fuel, paid = h, 0
            for step in range(2 * len(a)):
                inbound = step >= len(a)
                j = min(step, 2 * len(a) - step)
                if 0 < j < len(a) and choices[j - 1] >> (int(inbound)) & 1:
                    fuel = min(h, fuel + self.gain.value(x, j - 1))
                    paid += self.cost[0] * self.fee.value(x, j - 1) + self.cost[1]
                i = j - inbound
                fuel -= self.rate[inbound] * (a[i] - (a[i - 1] if i else 0))
                if fuel < 0:
                    break
            else:
                best = min(best, paid)
        return self.failure if best == INF else best

    def bounded_evaluate(self, x):
        if len(x[self.distance]) <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.distance]["length"]]["max"]
        h = s.fields[self.capacity]["max"]
        if (
            (h + 1) ** 2 >= 1 << 30
            or 2 * n * (self.fee.maximum * self.cost[0] + self.cost[1]) >= INF
            or self.failure <= -(1 << 60)
        ):
            return
        yield Plan(
            "return-budget",
            "O(N H²)",
            (12 + 3 * self.reuse) * n * (h + 1) ** 2,
            2 * (h + 1) ** 2,
            s.input_bytes() + 16 * (h + 1) ** 2 + 4096,
            "int64",
            ("monotone resource updates", "outbound and return decisions share a site"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            const auto &position=x.{self.distance};
            const int n=position.size(),h=x.{self.capacity},w=h+1;
            constexpr long long inf=1LL<<60;
            vector<long long> dp(w*w,inf),next(w*w);
            // 行は往路の残量、列はこの地点から帰るために最低限必要な量を表す。
            dp[h*w]=0;
            long long ans=inf;
            for(int i=0;i<n;++i){{
                int d=position[i]-(i?position[i-1]:0);
                if(d>h)break;
                int out={self.rate[0]}*d,back={self.rate[1]}*d;
                fill(next.begin(),next.end(),inf);
                for(int u=0;u+out<=h;++u)for(int v=back;v<=h;++v){{
                    long long z=dp[(u+out)*w+v-back];
                    if(z==inf)continue;
                    if(i+1==n){{
                        if(u>=v)ans=min(ans,z);
                        continue;
                    }}
                    // 行きに使うと残量が増え、帰りに使うと必要量が減る。
                    int gain={self.gain.cpp()};
                    long long fee={self.cost[0]}LL*{self.fee.cpp()}+{self.cost[1]};
                    auto put=[&](int a,int b,long long cost){{
                        next[a*w+b]=min(next[a*w+b],cost);
                    }};
                    put(u,v,z);
                    put(min(h,u+gain),v,z+fee);
                    put(u,max(0,v-gain),z+fee);
                    {"put(min(h,u+gain),max(0,v-gain),z+2*fee);" if self.reuse else ""}
                }}
                dp.swap(next);
            }}
            return ans==inf?{self.failure}LL:ans;
        }}"""


def round_trip(s, oracle, seed, log, rule):
    from choices import columns, make_rows, ref

    a = rule["array"]
    (n,) = s.lengths
    cols = columns(s, n)
    if len(cols) != 3 or rule.get("member") or not s.shifted or s.fields[a].get("offset"):
        return []
    extra = s.fields.keys() - {n, *(c.array for c in cols)}
    if len(extra) != 1:
        return []
    (h,) = extra
    bound = [r for r in s.domain.constraints if r != rule]
    if len(bound) != 1:
        return []
    gain = next(
        (c for c in cols if bound[0] == {"kind": "bound", "left": ref(c).replace("$i", "*"), "right": h}),
        None,
    )
    if not gain or gain.array == a:
        return []
    fee = next(c for c in cols if c.array != a and c != gain)
    if (
        s.fields[h]["type"] != "int"
        or s.fields[a]["element"]["type"] != "int"
        or s.fields[a]["element"]["min"] < 1
        or s.small_bounds(a + "[$i]")[0] != 1
        or s.small_bounds(a + "[$i]")[1] < 10
        or s.fields[n]["min"] != 1
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 7
        or s.small_bounds(h)[0] != 1
        or s.small_bounds(h)[1] < 12
        or s.fields[h]["min"] < 1
        or any(
            s.fields[c.array].get("offset") != -1
            or c.minimum != 1
            or s.small_bounds(ref(c))[0] != 1
            or s.small_bounds(ref(c))[1] < 8
            for c in (fee, gain)
        )
    ):
        return []

    def point(h0, positions, rows):
        return {n: len(positions), h: h0, a: positions, **make_rows((fee, gain), rows)}

    failure = oracle.ask(point(1, [1], []))
    if not -(10**16) <= failure < 0:
        return []
    rate = next((k for k in range(2, 7) if oracle.ask(point(k, [1], [])) == 0), None)
    if not rate:
        return []

    # With capacity one unit short of a two-step round trip, one purchase
    # is forced. Vary its price and measure the affine cost.
    def pay(p):
        return oracle.ask(point(2 * rate - 1, [1, 2], [(p, 1)]))

    y = pay(1)
    slope = pay(2) - y
    if not 1 <= slope <= 10**5 or not 0 <= y - slope <= 10**5:
        return []
    models = [
        ReturnBudget(a, h, fee, gain, (i, rate - i), (slope, y - slope), reuse, failure)
        for i in range(1, rate)
        for reuse in (False, True)
    ]
    rng = Random(seed)
    tests = [point(rate, [1, 2], [(2, rate)])]
    for _ in range(42):
        size = rng.randint(2, 4)
        h0 = rng.randint(3, 12)
        tests.append(
            point(
                h0,
                sorted(rng.sample(range(1, 8), size)),
                [(rng.randint(1, 8), rng.randint(1, min(h0, 8))) for _ in range(size - 1)],
            )
        )
    return identify(s, oracle, models, tests, log)


@dataclass(frozen=True)
class LineParity:
    source: str
    target: str
    toggle: bool
    scale: int
    failure: int

    def describe(self):
        return {"topology": "matching", "operator": "line-parity", **asdict(self)}

    def evaluate(self, x):
        from collections import Counter

        a = x[self.source]
        counts = Counter(x[self.target])
        if self.toggle:
            counts.update(a)
        b = sorted(v for v, c in counts.items() if c % 2)
        # Match each required destination or send two consecutive tokens
        # to a common point. Crossing matches can be uncrossed on the line.
        a = sorted(a)

        @cache
        def f(i, j):
            if j > i or (i - j) % 2:
                return INF
            if i == 0:
                return 0
            y = INF
            if j:
                y = f(i - 1, j - 1) + abs(a[i - 1] - b[j - 1])
            if i >= 2:
                y = min(y, f(i - 2, j) + a[i - 1] - a[i - 2])
            return y

        v = f(len(a), len(b))
        return self.failure if v >= INF else v * self.scale

    def bounded_evaluate(self, x):
        if len(x[self.source]) <= 100:
            return self.evaluate(x)

    def plans(self, s):
        a = s.fields[self.source]
        t = s.fields[self.target]
        n = s.fields[a["length"]]["max"]
        m = s.fields[t["length"]]["max"]
        width = max(abs(f["element"][k]) for f in (a, t) for k in ("min", "max"))
        if width * 2 * n * self.scale >= INF:
            return
        yield Plan(
            "line-parity",
            "O(N² + (N+K) log(N+K))",
            7 * n * n + 3 * (m + n) * (m + n).bit_length(),
            6 * (n + m),
            s.input_bytes() + 64 * (n + m) + 4096,
            "int64",
            ("parity constraints on endpoint multiplicities", "uncrossing of absolute distances"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            vector<long long> a(x.{self.source}.begin(),x.{self.source}.end()),b;
            map<long long,int> odd;
            for(auto p:x.{self.target})odd[p]^=1;
            {"for(auto p:a)odd[p]^=1;" if self.toggle else ""}
            // 最後に奇数個が必要な位置を取り出す。
            for(auto [p,v]:odd)if(v)b.push_back(p);
            sort(a.begin(),a.end());
            int n=a.size(),m=b.size();
            if(n<m||(n-m)%2)return {self.failure}LL;
            constexpr long long inf=1LL<<60;
            vector<long long> last(m+1,inf),prev=last,dp=last;
            prev[0]=0;
            for(int i=1;i<=n;++i){{
                fill(dp.begin(),dp.end(),inf);
                for(int j=i%2;j<=min(i,m);j+=2){{
                    // 必要な位置に一つ置くか、隣り合う二つを同じ位置に置く。
                    if(j)dp[j]=min(dp[j],prev[j-1]+abs(a[i-1]-b[j-1]));
                    if(i>=2)dp[j]=min(dp[j],last[j]+a[i-1]-a[i-2]);
                }}
                last.swap(prev);
                prev.swap(dp);
            }}
            return prev[m]*{self.scale}LL;
        }}"""


def infer_ordered_routes(s, oracle, seed, log):
    if s.kind != "int64" or s.domain.cases or s.missing is not None or s.output.get("modulus_field"):
        return []
    rules = [r for r in s.domain.constraints if r["kind"] == "increasing"]
    if len(rules) != 1:
        return []
    (rule,) = rules
    if len(s.lengths) == 1:
        return round_trip(s, oracle, seed, log, rule)
    if len(s.fields) != 4 or len(s.lengths) != 2 or len(s.domain.constraints) != 1 or s.shifted:
        return []
    t = rule["array"]
    k = s.fields[t]["length"]
    (n,) = s.lengths - {k}
    (a,) = s.fields.keys() - {n, k, t}
    if (
        any(
            s.fields[c]["type"] != "array"
            or s.fields[c]["element"]["type"] not in ("int", "int64")
            or s.small_bounds(c + "[$i]")[0] > -3
            or s.small_bounds(c + "[$i]")[1] < 3
            for c in (a, t)
        )
        or s.fields[a]["length"] != n
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(k)[0] > 2
        or not 3 <= s.small_bounds(n)[1] <= 8
        or not 4 <= s.small_bounds(k)[1] <= 8
    ):
        return []

    def point(u, v):
        return {n: len(u), k: len(v), a: u, t: sorted(v)}

    fail = oracle.ask(point([0], [-1, 1]))
    if not -(10**16) <= fail < 0:
        return []
    models = []
    for toggle in (True, False):
        y = oracle.ask(point([0] if toggle else [-1, 0], [-1, 0] if toggle else [-2, 0]))
        if 0 < y <= 10**6:
            models.append(LineParity(a, t, toggle, y, fail))
    rng = Random(seed)
    tests = [
        point(
            [rng.randint(-3, 3) for _ in range(rng.randint(1, 3))], rng.sample(range(-3, 4), 2 + 2 * (i % 2))
        )
        for i in range(26)
    ]
    return identify(s, oracle, models, tests, log)
