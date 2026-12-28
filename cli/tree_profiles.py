"""Recover tree operations by varying one edge, one attachment, or a path length."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify, valid_probe
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from reroot import Tree


@dataclass(frozen=True)
class MarginalTree:
    n: str
    edges: str
    ends: tuple
    weight: str
    last: bool
    price: tuple
    credit: int

    def describe(self):
        return {"topology": "tree", "operator": "concave-branches", **asdict(self)}

    def evaluate(self, x):
        # Reference: convolve cardinality profiles directly.
        n = x[self.n]
        g = [[] for _ in range(n)]
        for row in x[self.edges]:
            a, b = (row[k] - 1 for k in self.ends)
            cost = self.price[0] * row[self.weight] + self.price[1]
            g[a].append((b, cost))
            g[b].append((a, cost))

        def visit(i, parent):
            value = [0, self.credit]
            for j, cost in g[i]:
                if j == parent:
                    continue
                child = visit(j, i)
                dest = [None] * (len(value) + len(child) - 1)
                for a, y in enumerate(value):
                    for b, z in enumerate(child):
                        v = y + z + (cost if b else 0)
                        if dest[a + b] is None or dest[a + b] < v:
                            dest[a + b] = v
                value = dest
            return value

        return visit(n - 1 if self.last else 0, -1)[1:]

    def plans(self, s):
        n = s.fields[self.n]["max"]
        col = s.fields[self.edges]["element"]["fields"][self.weight]
        a, b = self.price
        if min(a * col[k] + b for k in ("min", "max")) < 0 or n >= 1 << 29:
            return
        if n * (abs(a) * max(abs(col["min"]), abs(col["max"])) + abs(b) + abs(self.credit)) >= 1 << 62:
            return
        yield Plan(
            "concave-branches",
            "O(N log N)",
            n * (14 + n.bit_length()),
            8 * n,
            s.input_bytes() + 160 * n + 65536,
            assumptions=("nonnegative first-use bonus",),
        )

    def cpp(self, plan):
        a, b = self.ends
        price = linear_cpp(self.price, ("w", "1"))
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n},root={"n-1" if self.last else "0"};
            vector<vector<pair<int,long long>>> g(n);
            for(auto e:x.{self.edges}){{
                int a=e.{a}-1,b=e.{b}-1;
                long long w=e.{self.weight},cost={price};
                g[a].emplace_back(b,cost);
                g[b].emplace_back(a,cost);
            }}
            vector<int> parent(n,-1),order{{root}};
            vector<long long> bonus(n);
            for(int i=0;i<n;++i){{
                int v=order[i];
                for(auto [u,w]:g[v])if(u!=parent[v]){{
                    parent[u]=v;
                    bonus[u]=w;
                    order.push_back(u);
                }}
            }}
            // 子の部分木で最初の 1 個を選ぶときだけ、親との辺の寄与が加わる。
            vector<long long> gain(n,{self.credit}LL);
            for(int i=n-1;i>0;--i){{
                int v=order[i],p=parent[v];
                gain[v]+=bonus[v];
                if(gain[v]>gain[p])swap(gain[v],gain[p]);
            }}
            // 各部分木の増分は単調非増加なので、大きい順に併合できる。
            sort(gain.rbegin(),gain.rend());
            partial_sum(gain.begin(),gain.end(),gain.begin());
            return gain;
        }}"""


def infer_margins(s, oracle, seed, log):
    if len(s.domain.trees) != 1 or len(s.fields) != 2 or s.domain.cases or s.output.get("offset"):
        return []
    key, tree = next(iter(s.domain.trees.items()))
    n = tree["vertices"]
    rule = next(t for t in s.domain.constraints if t["kind"] == "edge_tree")
    a, b = rule["left"], rule["right"]
    attrs = s.fields[key]["element"]["fields"]
    lo, hi = s.small_bounds(n)
    if len(attrs) != 3 or lo != 2 or not 4 <= hi <= 32 or s.output["length"] != n:
        return []
    w = next(k for k in attrs if k not in (a, b))
    if attrs[w]["type"] not in ("int", "int64"):
        return []
    lower, upper = s.small_bounds(f"{key}[$i].{w}")
    if upper - lower < 2:
        return []
    rows = []
    credit = None
    for value in sorted({lower, lower + 1, lower + 2, upper}):
        y, z = oracle.ask({n: 2, key: [{a: 1, b: 2, w: value}]})
        if credit is not None and z - y != credit:
            return []
        credit = z - y
        rows.append(((value, 1), y - credit))
    price = fit_integer(rows, unique=True)
    if not price or not any(price):
        return []
    models = [MarginalTree(n, key, (a, b), w, last, tuple(price), credit) for last in (False, True)]
    rng = Random(seed)

    def probes():
        for i in range(24):
            x = s.draw(rng, i, size=min(3 + i % 6, hi))
            if i < 4:
                center = 1 if i % 2 == 0 else x[n]
                for j, row in enumerate(x[key]):
                    row[a], row[b] = (1, j + 2) if center == 1 else (j + 1, x[n])
            yield x

    return identify(s, oracle, [m for m in models if any(m.plans(s))], probes(), log)


@dataclass(frozen=True)
class Jumps:
    tree: Tree
    parameter: str
    rule: tuple

    def describe(self):
        return {"topology": "tree", "operator": "jump-distance", **asdict(self)}

    def evaluate(self, x):
        k = self.rule[0] * x[self.parameter] + self.rule[1]
        g = self.tree.graph(x)
        dist = [0] + [-1] * (len(g) - 1)
        order = [0]
        for v in order:
            layer = [(v, -1, 0)]
            for i, p, d in layer:
                if d < k:
                    layer.extend((j, i, d + 1) for j in g[i] if j != p)
                elif dist[i] < 0:
                    dist[i] = dist[v] + 1
                    order.append(i)
        return dist[1:]

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        lo, hi = sorted(self.rule[0] * s.fields[self.parameter][k] + self.rule[1] for k in ("min", "max"))
        if lo < 1 or n * hi >= 1 << 30 or abs(self.rule[0]) * s.fields[self.parameter]["max"] >= 1 << 60:
            return
        total = s.domain.total.get(self.tree.n, n * (s.domain.cases or {}).get("max", 1))
        yield Plan(
            "tree-jumps", "O(N K)", total * hi * 12, n * hi * 7, s.input_bytes() + n * (112 + 36 * hi) + 65536
        )

    def cpp(self, plan):
        k = linear_cpp(self.rule, (f"1LL*x.{self.parameter}", "1"))
        t = self.tree
        return f"""
        Answer solve(const Input& x){{
            int n=x.{t.n},k={k};
            vector<vector<int>> g(n);
            for(auto [u,v]:x.{t.edges}){{
                u-={t.base};v-={t.base};
                g[u].push_back(v);
                g[v].push_back(u);
            }}
            // 1 回の移動中は、直前に通った辺を引き返せない。
            vector<int> excluded(n*k,-2);
            vector<int> dist(n,-1);
            queue<array<int,3>> q;
            q.push({{0,-1,0}});
            while(!q.empty()){{
                auto [v,from,d]=q.front();q.pop();
                int t=d%k;
                if(t==0){{
                    if(dist[v]!=-1)continue;
                    dist[v]=d/k;
                    from=-1;
                }}
                int& skip=excluded[v*k+t];
                if(skip==-2){{
                    skip=from;
                    for(int u:g[v])if(u!=from)q.push({{u,v,d+1}});
                }}else if(skip>=0 && skip!=from){{
                    // 別の辺から来れば、初回に除いた 1 辺だけを追加できる。
                    q.push({{skip,v,d+1}});
                    skip=-1;
                }}
            }}
            return Answer(dist.begin()+1,dist.end());
        }}"""


def infer_tree_profiles(s, oracle, seed, log):
    if s.kind in ("int", "int64"):
        return (
            thresholds(s, oracle, seed, log)
            or infer_support(s, oracle, seed, log)
            or infer_metric_profile(s, oracle, seed, log)
            or infer_path_limit(s, oracle, seed, log)
        )
    if s.kind != "vector" or s.output.get("modulus") or s.output.get("modulus_field") or s.labels:
        return []
    if s.domain.trees:
        return infer_margins(s, oracle, seed, log)
    if (
        len(s.graphs) != 1
        or len(s.fields) != 3
        or s.output.get("offset") != -1
        or any(t["kind"] != "sum" for t in s.domain.constraints)
    ):
        return []
    e, desc = next(iter(s.graphs.items()))
    if desc["type"] != "tree":
        return []
    n = desc["vertices"]
    key = next(iter(s.fields.keys() - {n, e}))
    if s.output["length"] != n or s.fields[key]["type"] not in ("int", "int64") or s.fields[key]["min"] < 1:
        return []
    size = s.small_bounds(n)[1]
    lo, hi = s.small_bounds(key)
    if not 5 <= size <= 40:
        return []
    tree = Tree(n, e, desc.get("base", 1))
    path = tree.make([(j, j + 1) for j in range(size - 1)])
    rows = []
    for k in range(lo, min(hi + 1, lo + 12)):
        y = oracle.ask({**path, key: k})
        if y.count(1) > 1:
            return []
        if 1 in y:
            rows.append(((k, 1), y.index(1) + 1))
    if len(rows) < 3 or not (coeff := fit_integer(rows, unique=True)):
        return []
    m = Jumps(tree, key, tuple(coeff))
    if not any(m.plans(s)):
        return []
    rng = Random(seed)
    tests = (s.draw(rng, i, size=min(size, 5 + i % 6)) for i in range(24))
    return identify(s, oracle, [m], tests, log)


@dataclass(frozen=True)
class ThresholdTree:
    tree: Tree
    field: str
    last: bool
    root_cap: int
    loss: tuple

    def describe(self):
        return {"topology": "tree", "operator": "threshold-surplus", **asdict(self)}

    def evaluate(self, x):
        g = self.tree.graph(x)
        root = len(g) - 1 if self.last else 0

        def check(bound):
            def visit(i, parent):
                count = sum(visit(j, i) for j in g[i] if j != parent)
                if i == root:
                    return count > self.root_cap
                mark = x[self.field][i - int(not self.last)] >= bound
                return mark + max(0, count - self.loss[mark])

            return visit(root, -1)

        return max((v for v in set(x[self.field]) if check(v)), default=0)

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        yield Plan(
            "tree-surplus",
            "O(N log N)",
            n * (12 + 6 * n.bit_length()),
            10 * n,
            s.input_bytes() + 96 * n + 65536,
        )

    def cpp(self, plan):
        t = self.tree
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{t.n},root={"n-1" if self.last else "0"};
            vector<vector<int>> edges(n);
            for(auto [i,j]:x.{t.edges}){{
                i-={t.base};
                j-={t.base};
                edges[i].push_back(j);
                edges[j].push_back(i);
            }}
            vector<int> parent(n,-1),order{{root}},count(n);
            for(int i=0;i<n;++i){{
                int v=order[i];
                for(int u:edges[v])if(u!=parent[v]){{
                    parent[u]=v;
                    order.push_back(u);
                }}
            }}
            // 基準値以上の頂点を印とし、子から受け取った個数のうち残る分を親へ渡す。
            auto ok=[&](long long bound){{
                fill(count.begin(),count.end(),0);
                for(int i=n-1;i>0;--i){{
                    int v=order[i];
                    bool marked=x.{self.field}[v-{int(not self.last)}]>=bound;
                    count[parent[v]]+=marked+max(0,count[v]-(marked?{self.loss[1]}:{self.loss[0]}));
                }}
                return count[root]>{self.root_cap};
            }};
            auto values=x.{self.field};
            sort(values.begin(),values.end());
            int l=-1,r=n-1;
            while(r-l>1){{
                int m=(l+r)/2;
                if(ok(values[m]))l=m;
                else r=m;
            }}
            return l<0?0:values[l];
        }}"""


def thresholds(s, oracle, seed, log):
    if s.domain.constraints or s.domain.cases or len(s.graphs) != 1 or len(s.fields) != 3:
        return []
    key, f = next(iter(s.graphs.items()))
    n = f["vertices"]
    if f["type"] != "tree" or s.fields[n]["min"] < 2:
        return []
    (name,) = s.fields.keys() - {n, key}
    a = s.fields[name]
    if (
        a.get("length") != n
        or a.get("offset") != -1
        or a.get("element", {}).get("type") not in ("int", "int64")
        or a["element"]["min"] <= 0
    ):
        return []
    tree = Tree(n, key, f.get("base", 1))
    _, size = s.small_bounds(n)
    l, h = s.small_bounds(name + "[$i]")
    if not 5 <= size <= 20 or h == l:
        return []
    rng = Random(seed)

    def probes():
        for last in (False, True):
            root = size - 1 if last else 0
            u = [i for i in range(size) if i != root]
            center, *leaves = u
            for length in range(size):
                # Move a growing subset of a star below one extra node.
                # Toggle only the node. The resulting two response curves
                # reveal separate saturation thresholds at marked and bare nodes.
                links = [(root, center)] + [(center if i < length else root, j) for i, j in enumerate(leaves)]
                for mark in (l, h):
                    x = tree.make(links)
                    for count in (0, 1, 2, len(leaves)):
                        yield {**x, name: [mark] + [h if i < count else l for i in range(len(leaves))]}
        for i in range(30):
            yield s.draw(rng, i)

    choices = []
    for last in (False, True):
        root = size - 1 if last else 0
        star = tree.make([(root, j) for j in range(size) if j != root])
        values = [oracle.ask({**star, name: [h] * t + [l] * (size - 1 - t)}) >= h for t in range(size)]
        if not any(values) or values[0] or values != sorted(values):
            continue
        cap = values.index(True) - 1
        for a, b in product(range(min(4, size - 2)), repeat=2):
            choices.append(ThresholdTree(tree, name, last, cap, (a, b)))
    return identify(s, oracle, choices, probes(), log)


@dataclass(frozen=True)
class Support:
    tree: Tree
    coeff: tuple

    def describe(self):
        return {"topology": "subset product", "operator": "support intervals", **asdict(self)}

    def features(self, x):
        states = {(0, 0)}
        for row in self.tree.graph(x):
            states |= {(i + 1, j + len(row) - 1) for i, j in states}
        return (len(states), len({j for i, j in states}), x[self.tree.n], 1)

    def evaluate(self, x):
        return sum(a * b for a, b in zip(self.coeff, self.features(x)))

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 40:
            return self.evaluate(x)

    def plans(self, s):
        from math import isqrt

        n = s.fields[self.tree.n]["max"]
        if sum(map(abs, self.coeff)) * (n + 1) ** 2 >= 1 << (31 if s.kind == "int" else 63):
            return
        # Sum of all positive weights is N-2, so at most sqrt(2N)
        # different factors need a separate sliding-window pass.
        yield Plan(
            "support-intervals",
            "O(N sqrt(N))",
            n * (isqrt(2 * n) * 3 + 25),
            10 * n,
            s.input_bytes() + 64 * n + 65536,
        )

    def cpp(self, plan):
        t = self.tree
        c = self.coeff
        return f"""
        Answer solve(const Input& x){{
            int n=x.{t.n};
            // 個数も記録するため、重みを一律に 1 減らしても組の総数は変わらない。
            vector<int> weight(n,-1),count(n);
            for(auto [u,v]:x.{t.edges}){{
                ++weight[u-{t.base}];
                ++weight[v-{t.base}];
            }}
            for(int w:weight)++count[w];
            // 同じ重みの要素をまとめ、和ごとの最小・最大個数をスライド最小値で更新する。
            vector<int> lo(n,n+1),hi(n,-n-1),low(n),high(n),after_lo(n),after_hi(n);
            lo[0]=hi[0]=0;
            int end=0;
            for(int w=1;w<n;++w)if(count[w]){{
                int limit=end+w*count[w];
                for(int r=0;r<w;++r){{
                    int a=0,b=0,c=0,d=0;
                    for(int j=r,t=0;j<=limit;j+=w,++t){{
                        if(a<b&&low[a]<t-count[w])++a;
                        if(c<d&&high[c]<t-count[w])++c;
                        if(j<=end&&hi[j]>=0){{
                            while(a<b&&lo[r+w*low[b-1]]-low[b-1]>=lo[j]-t)--b;
                            while(c<d&&hi[r+w*high[d-1]]-high[d-1]<=hi[j]-t)--d;
                            low[b++]=high[d++]=t;
                        }}
                        after_lo[j]=a<b?lo[r+w*low[a]]+t-low[a]:n+1;
                        after_hi[j]=c<d?hi[r+w*high[c]]+t-high[c]:-n-1;
                    }}
                }}
                lo.swap(after_lo);
                hi.swap(after_hi);
                end=limit;
            }}
            // 正の重みの総超過分は葉の数より 2 小さい。葉を加えると個数の隙間がすべて埋まる。
            long long area=0,width=0;
            for(int j=0;j<=end;++j)if(hi[j]>=0){{
                area+=hi[j]-lo[j]+count[0]+1;
                ++width;
            }}
            return {c[0]}*area+{c[1]}*width+{c[2]}LL*n+{c[3]}LL;
        }}"""


def infer_support(s, oracle, seed, log):
    if len(s.graphs) != 1 or len(s.fields) != 2 or s.domain.constraints:
        return []
    e, f = next(iter(s.graphs.items()))
    if f["type"] != "tree":
        return []
    n = f["vertices"]
    low, high = s.small_bounds(n)
    if s.fields[n]["min"] < 2 or not (low <= 5 and 8 <= high <= 40):
        return []
    tree = Tree(n, e, f.get("base", 1))
    base = Support(tree, ())
    rows = []
    for size in range(5, 9):
        for t in range(1, size):
            x = tree.make([(j, 0 if j <= t else j - 1) for j in range(1, size)])
            rows.append((base.features(x), oracle.ask(x)))
        if size >= 6 and not fit_integer(rows):
            return []
    w = fit_integer(rows, unique=True)
    if not w or not w[0] or max(map(abs, w)) > 100000:
        return []
    m = Support(tree, w)
    if not any(m.plans(s)):
        return []
    rng = Random(seed)
    return identify(s, oracle, [m], (s.draw(rng, i, size=min(high, 6 + i % 6)) for i in range(48)), log)


@dataclass(frozen=True)
class EqualPieces:
    graph: str
    base: int
    width: str
    degree: int
    complement: bool

    def describe(self):
        return {"topology": "tree", "operator": "equal-pieces", **asdict(self)}

    def evaluate(self, x):
        e = x[self.graph]
        n = len(e) + 1
        k = x[self.width]
        # Residual size is forced modulo k on every child side.
        g = [[] for _ in range(n)]
        for a, b in e:
            g[a - self.base].append(b - self.base)
            g[b - self.base].append(a - self.base)

        def visit(i, p):
            children = [visit(j, i) for j in g[i] if j != p]
            active = [v for v in children if v]
            row = sum(active) + 1
            if row > k or self.degree and len(active) + (row < k) > self.degree:
                return n + 1
            return row % k

        return (visit(0, -1) == 0) != self.complement

    def bounded_evaluate(self, x):
        if len(x[self.graph]) < 100:
            return self.evaluate(x)

    def plans(self, s):
        spec = s.graphs[self.graph]
        a, b = spec["vertices"], spec["factor"]
        n = s.fields[a]["max"] * s.fields[b]["max"]
        for pair in ((a, b), (b, a)):
            n = min(n, s.domain.bounds.products.get(pair, n))
        yield Plan(
            "equal-pieces",
            "O(N)",
            24 * n,
            n * 6,
            s.input_bytes() + 96 * n + 65536,
            "int32",
            ("equal connected sizes force every cut",),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.graph}.size()+1,k=x.{self.width};
            vector<vector<int>> g(n);
            for(auto [a,b]:x.{self.graph}){{
                a-={self.base};b-={self.base};
                g[a].push_back(b);
                g[b].push_back(a);
            }}
            vector<int> order={{0}},parent(n,-1);
            for(int j=0;j<n;++j){{
                int i=order[j];
                for(int v:g[i])if(v!=parent[i])parent[v]=i,order.push_back(v);
            }}
            // 切った辺の先の頂点数は必ず k の倍数になる。
            vector<int> rem(n,1),degree(n);
            for(int j=n-1;j>=0;--j){{
                int i=order[j];
                if(rem[i]>k {"|| degree[i]+(rem[i]<k)>" + str(self.degree) if self.degree else ""})
                    return {"true" if self.complement else "false"};
                if(rem[i]<k && j){{
                    // 未完成の成分だけ親につなぎ、完成した成分は切り離す。
                    rem[parent[i]]+=rem[i];
                    ++degree[parent[i]];
                }}
            }}
            return {"rem[0]!=k" if self.complement else "rem[0]==k"};
        }}"""


def infer_equal_pieces(s, oracle, seed, log):
    from graphs import make_edges

    if (
        len(s.graphs) != 1
        or s.kind != "bool"
        or len(s.fields) != 3
        or s.domain.cases
        or any(r["kind"] != "product_bound" for r in s.domain.constraints)
    ):
        return []
    ((key, spec),) = s.graphs.items()
    if spec["type"] != "tree" or "factor" not in spec:
        return []
    a, b = spec["vertices"], spec["factor"]
    if any(s.small_bounds(k)[0] != 1 or not 3 <= s.small_bounds(k)[1] <= 12 for k in (a, b)):
        return []
    base = spec.get("base", 1)
    models = []
    for w in (a, b):
        for d in [0, *range(1, min(s.small_bounds(w)[1] - 1, 5))]:
            if d and s.small_bounds(w)[1] < s.fields[w]["max"] and d == s.small_bounds(w)[1] - 1:
                continue
            models.extend(EqualPieces(key, base, w, d, neg) for neg in (False, True))
    rng = Random(seed)

    def probes():
        for i in range(3):
            for n, k in product(range(1, 4), repeat=2):
                x = {a: n, b: k}
                x[key] = make_edges(spec, x, rng, i)
                if s.domain.legal(x):
                    yield x
        for u, v in ((a, b), (b, a)):
            for m in range(4, s.small_bounds(u)[1] + 1):
                for d in range(2, m):
                    edges = [(base + (0 if i <= d else i - 1), i + base) for i in range(1, m)]
                    x = {u: m, v: 1, key: edges}
                    if s.domain.legal(x):
                        yield x

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class CartesianSubsets:
    n: str
    rank: str
    cost: str
    minimum: bool
    maximize: bool
    allowed: tuple

    def describe(self):
        return {"topology": "Cartesian tree", "operator": "child occupancy", **asdict(self)}

    def evaluate(self, x):
        rank = x[self.rank]
        cost = x[self.cost]

        def valid(l, r, mask):
            if l == r:
                return True
            mid = (min if self.minimum else max)(range(l, r), key=rank.__getitem__)
            left = mask & ((1 << mid) - 1)
            right = mask & (-2 << mid)
            code = (mask >> mid & 1) + 2 * bool(left) + 4 * bool(right)
            return self.allowed[code] and valid(l, mid, left) and valid(mid + 1, r, right)

        n = len(cost)
        sign = -1 if self.maximize else 1
        ans = [1 << 62] * n
        for mask in range(1, 1 << n):
            if valid(0, n, mask):
                k = mask.bit_count() - 1
                ans[k] = min(ans[k], sign * sum(v for j, v in enumerate(cost) if mask >> j & 1))
        return [sign * v for v in ans]

    def bounded_evaluate(self, x):
        if x[self.n] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        spec = s.fields[self.cost]["element"]
        if n * max(abs(spec[k]) for k in ("min", "max")) >= 1 << 59:
            return
        total = s.domain.total.get(self.n, n * (s.domain.cases["max"] if s.domain.cases else 1))
        yield Plan(
            "subtree-occupancy",
            "O(sum of N²)",
            12 * n * total,
            8 * n,
            s.input_bytes() + 160 * n + 65536,
            "int64",
            ("extremum of each interval is its root", "local Boolean rule on three occupancy flags"),
        )

    def cpp(self, plan):
        sign = "-" if self.maximize else ""
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n};
            auto& p=x.{self.rank};
            vector<int> l(n,n),r(n,n),st;
            // 区間の極値を根とする木を作り、子から順に処理する。
            for(int i=0;i<n;++i){{
                while(!st.empty()&&p[st.back()]{">" if self.minimum else "<"}p[i]){{
                    l[i]=st.back();
                    st.pop_back();
                }}
                if(!st.empty())r[st.back()]=i;
                st.push_back(i);
            }}
            vector<int> order{{st[0]}};
            for(int k=0;k<n;++k){{
                int u=order[k];
                if(l[u]!=n)order.push_back(l[u]);
                if(r[u]!=n)order.push_back(r[u]);
            }}
            constexpr bool allowed[]={{{", ".join(map(str, map(int, self.allowed)))}}};
            vector<vector<long long>> dp(n+1);
            dp[n]={{0}};
            for(auto it=order.rbegin();it!=order.rend();++it){{
                int u=*it;
                auto& a=dp[l[u]];
                auto& b=dp[r[u]];
                auto& d=dp[u];
                d.assign(a.size()+b.size(),1LL<<61);
                // 左右それぞれの選択数と根を選ぶかどうかで、許される組だけを合成する。
                for(int i=0;i<(int)a.size();++i)for(int j=0;j<(int)b.size();++j){{
                    int t=2*(i!=0)+4*(j!=0);
                    if(allowed[t])d[i+j]=min(d[i+j],a[i]+b[j]);
                    if(allowed[t+1])d[i+j+1]=min(d[i+j+1],a[i]+b[j]+{sign}1LL*x.{self.cost}[u]);
                }}
                if(l[u]!=n)vector<long long>().swap(a);
                if(r[u]!=n)vector<long long>().swap(b);
            }}
            auto& row=dp[order[0]];
            Answer ans;
            for(int i=1;i<=n;++i)ans.push_back({sign}row[i]);
            return ans;
        }}"""


def infer_cartesian(s, oracle, seed, log):
    n = s.output["length"]
    if (
        len(s.fields) != 3
        or n not in s.lengths
        or s.shifted
        or s.output.get("modulus")
        or len([r for r in s.domain.constraints if r["kind"] != "sum"]) != 1
    ):
        return []
    rule = next(r for r in s.domain.constraints if r["kind"] == "permutation")
    rank = rule["array"]
    (cost,) = s.fields.keys() - {n, rank}
    lo, hi = s.small_bounds(n)
    if (
        s.fields[cost].get("element", {}).get("type") not in ("int", "int64")
        or lo > 3
        or not 5 <= hi <= 10
        or s.fields[n]["min"] < 1
    ):
        return []
    low, top = s.small_bounds(cost + "[$i]")
    if low >= top:
        return []

    def point(p, w):
        return {n: len(p), rank: [i + rule["base"] for i in p], cost: w}

    models = []
    for minimum, maximize in product((False, True), repeat=2):
        # Make one subset the unique unconstrained optimum at its size.
        # Equality with that lower/upper bound tests membership in the family.
        allowed = [True]
        for code in range(1, 8):
            w = [low + int(bool(code & bit) == maximize) for bit in (2, 1, 4)]
            y = oracle.ask(point([1, 0 if minimum else 2, 2 if minimum else 0], w))[code.bit_count() - 1]
            allowed.append(y == (low + int(maximize)) * code.bit_count())
        # Every cardinality is attainable by selecting the root and
        # distributing the remaining elements between the two children.
        if all(allowed[i] for i in (1, 3, 5, 7)) and not all(allowed):
            models.append(CartesianSubsets(n, rank, cost, minimum, maximize, tuple(allowed)))
    if not models:
        return []
    rng = Random(seed)
    tests = []
    for i in range(40):
        size = rng.randint(3, min(hi, 7))
        tests.append(point(rng.sample(range(size), size), [rng.randint(low, top) for _ in range(size)]))
    return identify(s, oracle, models, tests, log)


@dataclass(frozen=True)
class MetricProfile:
    """A distance threshold and its inverse share one monotone function.

    Packing vertices at distances > d is dual to covering them with balls
    of radius d/2. Allow edge midpoints for odd d.
    """

    tree: Tree
    key: str
    leaves: bool
    inverse: bool
    factor: int
    shift: int

    def describe(self):
        return dict(topology="tree", operator="distance threshold", **asdict(self))

    def evaluate(self, x):
        g = self.tree.graph(x)
        order = [0]
        parent = [-1] * len(g)
        for v in order:
            for u in g[v]:
                if u != parent[v]:
                    parent[u] = v
                    order.append(u)
        # On a small tree greedily choose a deepest remaining vertex and
        # delete its ball. Its remaining neighbors form a clique.
        distances = []
        for v in reversed(order):
            if self.leaves and len(g[v]) > 1:
                continue
            row = {v: 0}
            q = [v]
            for u in q:
                for w in g[u]:
                    if w not in row:
                        row[w] = row[u] + 1
                        q.append(w)
            distances.append((v, row))

        def packing(d):
            picked = []
            for v, row in distances:
                if all(row[u] > d for u in picked):
                    picked.append(v)
            return len(picked)

        k = x[self.key]
        if not self.inverse:
            return packing(self.factor * k + self.shift)
        for r in range(len(g)):
            if packing(self.factor * r) <= k + self.shift:
                return r

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        if n < 1 << 27:
            levels = n.bit_length() if self.inverse else 1
            yield Plan(
                "tree-distance-profile",
                "O(N log N)" if self.inverse else "O(N)",
                n * (8 + 7 * levels),
                9 * n,
                s.input_bytes() + 128 * n + 65536,
            )

    def cpp(self, plan):
        from tree_factors import TreeFactors

        t = self.tree
        visit = TreeFactors(t.edges, t.n, t.base, "", "").traversal()
        test = "g[v].size() <= 1 ? 0 : -1" if self.leaves else "0"
        if self.inverse:
            query = f"""
            // 必要な個数が上限以下になる最小の距離を求める。
            int lo=-1,hi=n-1;
            while(hi-lo>1){{
                int mid=(lo+hi)/2;
                if(count({self.factor}*mid)<=x.{self.key}{self.shift:+d})hi=mid;
                else lo=mid;
            }}
            return hi;"""
        else:
            query = f"return count({self.factor}*min<long long>(n,x.{self.key}){self.shift:+d});"
        return f"""
        Answer solve(const Input& x){{
            {visit}
            vector<int> near(n),far(n);
            // 距離が互いに d より大きい頂点を最多で何個選べるかを数える。
            auto count=[&](int d){{
                int ans=0;
                for(int i=n-1;i>=0;--i){{
                    int v=order[i];
                    // 選んだ頂点への最小距離と、選択候補への最大距離を子から集める。
                    int a=3*n,b={test};
                    for(int u:g[v])if(parent[u]==v){{
                        a=min(a,near[u]+1);
                        if(far[u]>=0)b=max(b,far[u]+1);
                    }}
                    if(a+b<=d)b=-1;
                    // これ以上親へ延ばせない候補を確定し、近くの候補をまとめて除く。
                    if(b>=0 && (b>=d/2 || v==0)){{
                        ++ans;
                        a=min(a,b);
                        b=-1;
                    }}
                    near[v]=a;
                    far[v]=b;
                }}
                return ans;
            }};
            {query}
        }}"""


def infer_metric_profile(s, oracle, seed, log):
    if len(s.graphs) != 1 or len(s.fields) != 3:
        return []
    e, desc = next(iter(s.graphs.items()))
    if desc["type"] != "tree":
        return []
    n = desc["vertices"]
    (key,) = s.fields.keys() - {n, e}
    field = s.fields[key]
    if field["type"] not in ("int", "int64") or field["min"] < 0 or s.fields[n]["min"] < 1:
        return []
    lo, hi = s.small_bounds(n)
    if not max(lo, 6) <= hi <= 40:
        return []
    tree = Tree(n, e, desc.get("base", 1))
    models = []
    for leaves, inverse, factor, shift in product((False, True), (False, True), (1, 2), (0, -1)):
        if field["min"] + shift >= int(inverse):
            models.append(MetricProfile(tree, key, leaves, inverse, factor, shift))

    def probes():
        # A path measures spacing. A star separates packing leaves from
        # packing all vertices. Mixed branch depths test the inverse.
        a, b = s.small_bounds(key)
        for size in range(hi, max(lo, hi - 3) - 1, -1):
            for parents in (range(size - 1), [0] * (size - 1), [i // 2 for i in range(size - 1)]):
                edges = tree.make(list(zip(parents, range(1, size))))
                for k in range(a, min(b, a + 4) + 1):
                    x = edges | {key: k}
                    if valid_probe(s, x):
                        yield x
        rng = Random(seed)
        for i in range(36):
            yield s.draw(rng, i, size=hi - i % 4)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class PathLimit:
    """Minimize the diameter after contracting a degree-bounded forest."""

    tree: Tree
    capacity: int
    scale: int
    bias: int

    def describe(self):
        return dict(topology="tree", operator="degree constrained diameter", **asdict(self))

    def evaluate(self, x):
        adj = self.tree.graph(x)

        # Exhaust all local capacity allocations in the interpreter.
        # A smaller height dominates at a fixed number of occupied slots.
        def feasible(d):
            def visit(v, parent):
                table = {0: 0}
                for u in adj[v]:
                    if u == parent:
                        continue
                    heights = visit(u, v)
                    next_table = {}
                    for used, h in table.items():
                        for bit, cost in enumerate(heights):
                            if used + bit <= self.capacity and h + cost <= d:
                                j = used + bit
                                next_table[j] = min(next_table.get(j, d + 1), max(h, cost))
                    table = next_table
                return (
                    min(table.values(), default=d + 1) + 1,
                    min((h for used, h in table.items() if used < self.capacity), default=d + 1),
                )

            return visit(0, -1)[0] <= d + 1

        return self.bias + self.scale * next(d for d in range(len(adj)) if feasible(d))

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 100:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        if n >= 1 << 28 or self.scale * n + abs(self.bias) >= 1 << 31:
            return
        yield Plan(
            "path-limit",
            "O(D N log N)",
            n * (14 + (14 + 2 * self.capacity) * n.bit_length()),
            12 * n,
            s.input_bytes() + 112 * n + 65536,
            "integer",
            (
                "the contracted edges have degree at most D",
                "the score is affine in the quotient diameter",
            ),
        )

    def cpp(self, plan):
        from tree_factors import TreeFactors

        walk = TreeFactors(self.tree.edges, self.tree.n, self.tree.base, "", "").traversal()
        return f"""
        Answer solve(const Input& x){{
            {walk}
            constexpr int cap={self.capacity};
            vector<array<int,2>> height(n);
            auto ok=[&](int limit){{
                for(int i=n-1;i>=0;--i){{
                    int v=order[i];
                    // 親への辺を縮めるかどうかで、使える本数が一つ変わる。
                    // 高さが下がる量は 1 なので、高い枝から優先して縮める。
                    array<int,cap+2> best{{}};
                    int p=0,q=0;
                    for(int u:g[v])if(u!=parent[v]){{
                        int h=height[u][0]+1;
                        if(height[u][1]<h){{
                            for(auto& at:best)if(h>at)swap(at,h);
                        }}else{{
                            if(h>p)swap(h,p);
                            q=max(q,h);
                        }}
                    }}
                    for(int used=0;used<=1;++used){{
                        int a=p,b=q;
                        for(int j=0;j<cap+2;++j){{
                            int h=best[j]-(j<cap-used);
                            if(h>a)swap(h,a);
                            b=max(b,h);
                        }}
                        // 最長の二枝をつなぐパスが上限を超える組合せを除く。
                        height[v][used]=a+b<=limit?a:n+1;
                    }}
                    if(height[v][0]>limit)return false;
                }}
                return true;
            }};
            int lo=-1,hi=n-1;
            while(hi-lo>1){{
                int mid=(lo+hi)/2;
                if(ok(mid))hi=mid;
                else lo=mid;
            }}
            return {self.scale}*hi+({self.bias});
        }}
        """


def infer_path_limit(s, oracle, seed, log):
    if len(s.graphs) != 1 or len(s.fields) != 2 or s.domain.cases:
        return []
    key, spec = next(iter(s.graphs.items()))
    if spec["type"] != "tree" or "factor" in spec:
        return []
    n = spec["vertices"]
    tree = Tree(n, key, spec.get("base", 1))
    lo, hi = s.small_bounds(n)
    if lo != 1 or not 5 <= hi <= 48:
        return []

    # On a star the diameter first changes exactly one leaf beyond
    # the degree bound. The second change checks the affine readout.
    def star(j):
        return tree.make([(0, i) for i in range(1, j + 1)])

    vals = []
    for j in range(min(hi, 8)):
        x = star(j)
        if not valid_probe(s, x):
            return []
        vals.append(oracle.ask(x))
    k = next((i - 1 for i, v in enumerate(vals) if v != vals[0]), -1)
    if not 1 <= k <= len(vals) - 3:
        return []
    scale = vals[k + 1] - vals[0]
    if scale <= 0 or vals[k + 2] != vals[0] + 2 * scale:
        return []
    model = PathLimit(tree, k, scale, vals[0])

    def probes():
        for size in range(hi, max(3, hi - 4), -1):
            for branch in (1, 2, 3, k + 1):
                yield tree.make([(i // branch, i + 1) for i in range(size - 1)])
        rng = Random(seed)
        for j in range(16):
            yield s.draw(rng, j + 2)

    return identify(s, oracle, [model], probes(), log)


def surface_step(pair, size, bound, p):
    x = (1, bound, size - 2)
    a, b = (sum(u * v for u, v in zip(row, x)) % p for row in pair)
    if b:
        return a * pow(b, -1, p) % p


@dataclass(frozen=True)
class ComponentSurface:
    tree: Tree
    cutoff: str
    seed: int
    growth: tuple
    perimeter: tuple
    mod: int

    def describe(self):
        return dict(topology="connected subsets", operator="size and boundary", **asdict(self))

    def surface(self, n):
        w = {}
        initial = self.seed
        for size in range(2, n + 1):
            if size > 2:
                factor = surface_step(self.growth, 2, size - 3, self.mod)
                if factor is None:
                    return
                initial = initial * factor % self.mod
            w[size, 0] = initial
            for b in range(n - size):
                factor = surface_step(self.perimeter, size, b, self.mod)
                if factor is None:
                    return
                w[size, b + 1] = w[size, b] * factor % self.mod
        return w

    def evaluate(self, x):
        g = self.tree.graph(x)
        w = self.surface(len(g))
        total = 0

        def visit(v, parent):
            nonlocal total
            a = {(1, 0): 1}
            for u in g[v]:
                if u == parent:
                    continue
                child = visit(u, v)
                child[0, 1] = 1
                new = {}
                for (i, j), b in a.items():
                    for (l, r), c in child.items():
                        key = i + l, j + r
                        new[key] = (new.get(key, 0) + b * c) % self.mod
                a = new
            total += sum(v * w[i, j + (parent >= 0)] for (i, j), v in a.items() if i > x[self.cutoff])
            return a

        visit(0, -1)
        return total % self.mod

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 25:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        cells = 4 * (n + 1) ** 2
        yield Plan(
            "component-surface",
            "O(N⁴)",
            n**4 + 60 * n * n,
            cells,
            4 * cells + 65536,
            "modint",
            (
                "connected contributions depend only on size and boundary",
                "ratios are defined throughout the triangle",
            ),
        )

    def cpp(self, plan):
        def step(pair, terms):
            def expr(row):
                return "+".join(f"Mint({u})*{v}" for u, v in zip(row, terms) if u) or "Mint(0)"

            return f"({expr(pair[0])})/({expr(pair[1])})"

        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.tree.n};
            vector<vector<int>> g(n);
            for(auto [a,b]:x.{self.tree.edges}){{
                a-={self.tree.base}; b-={self.tree.base};
                g[a].push_back(b);g[b].push_back(a);
            }}
            // 頂点数と外に接する辺数を一つずつ増やし、各連結集合の重みを求める。
            using Table=vector<vector<Mint>>;
            Table w(n+1,vector<Mint>(n+1));
            w[2][0]={self.seed};
            for(int i=2;i<=n;++i){{
                if(i>2)w[i][0]=w[i-1][0]*{step(self.growth, ("1", "(i-3)"))};
                for(int j=0;j<n-i;++j)
                    w[i][j+1]=w[i][j]*{step(self.perimeter, ("1", "j", "(i-2)"))};
            }}
            Mint ans=0;
            auto visit=[&](auto&& self,int v,int parent)->Table{{
                Table a(2,vector<Mint>(2));
                a[1][0]=1;
                for(int u:g[v])if(u!=parent){{
                    auto b=self(self,u,v);
                    // 子を含めない場合は境界が一つ増える。
                    b[0][1]=1;
                    int m=a.size()-1,r=b.size()-1;
                    Table c(m+r+1,vector<Mint>(m+r+1));
                    for(int i=1;i<=m;++i)for(int j=0;j<=m-i;++j)if(a[i][j].val())
                        for(int l=0;l<=r;++l)for(int t=0;t<=r-l;++t)
                            c[i+l][j+t]+=a[i][j]*b[l][t];
                    a=move(c);
                }}
                // 根に最も近い頂点が v の集合をここで一度だけ足す。
                for(int i=x.{self.cutoff}+1;i<int(a.size());++i)
                    for(int j=0;i+j<int(a.size());++j)ans+=a[i][j]*w[i][j+(parent>=0)];
                return a;
            }};
            visit(visit,0,-1);
            return ans.val();
        }}"""


def infer_surface(s, oracle, log):
    from math import comb

    from linear_fit import rational_step
    from series_product import prime

    if (
        s.kind != "modular"
        or s.domain.cases
        or len(s.fields) != 3
        or s.missing is not None
        or len(s.domain.constraints) != 1
    ):
        return []
    e = next((k for k, f in s.fields.items() if f["type"] == "tree"), None)
    if not e:
        return []
    f = s.fields[e]
    n = f["vertices"]
    tree = Tree(n, e, f["base"])
    k = next(key for key in s.fields if key not in (e, n))
    c = s.domain.constraints[0]
    p = s.output["modulus"]
    if (
        c != {"kind": "bound", "left": k, "right": n, "coeff": [0, 1, -1, 1]}
        or s.fields[n]["min"] != 2
        or s.fields[k]["min"] != 1
        or s.fields[n]["max"] > 140
        or not prime(p)
        or p <= 7
        or s.small_bounds(n)[0] != 2
        or not 7 <= s.small_bounds(n)[1] <= 20
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 6
    ):
        return []
    w = {}
    for m in range(2, 8):
        star = tree.make([(0, j) for j in range(1, m)])
        prev = 0
        for i in range(m, 1, -1):
            y = oracle.ask({**star, k: i - 1})
            # Every non-singleton connected subset of a star includes its centre.
            w[i, m - i] = (y - prev) * pow(comb(m - 1, i - 1), -1, p) % p
            if not w[i, m - i]:
                return []
            prev = y
    base = rational_step(((w[i, 0], w[i + 1, 0], (1, i - 2)) for i in range(2, 7)), p, width=3, denominator=1)
    edge = rational_step(
        ((a, w[i, j + 1], (1, j, i - 2)) for (i, j), a in w.items() if i + j < 7), p, width=5, denominator=2
    )
    if not base or not edge:
        return []
    model = ComponentSurface(tree, k, w[2, 0], base, edge, p)
    if not model.surface(s.fields[n]["max"]):
        return []
    probes = (
        {**tree.make([(i // d, i + 1) for i in range(m - 1)]), k: t}
        for m in (7, 6, 5)
        for t in range(1, m)
        for d in (1, 2, 3)
    )
    return identify(s, oracle, [model], probes, log)
