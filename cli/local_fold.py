"""Pass scalar responses of smaller graphs into a learned local resource allocation."""

from dataclasses import asdict, dataclass, replace
from itertools import product
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from residual import Unsupported


@dataclass(frozen=True)
class Item:
    capacity: int
    edge: int
    free: int
    reserved: int | None

    def features(self):
        return (self.free, self.reserved or 0, self.edge, self.capacity, 1)


@dataclass(frozen=True)
class Allocation:
    bias: int
    carry: int
    slack: int
    charge: str
    consume: bool
    gain: tuple

    def cost(self, child):
        return child.capacity if self.charge == "capacity" else 1

    def eligible(self, child):
        return not self.consume or child.reserved is not None

    def initial(self, children):
        return self.bias + self.carry * sum(c.free for c in children)

    def evaluate(self, capacity, children):
        # Sparse selection interpreter; generated schedules use sorting or a dense scan.
        dp = {0: self.initial(children)}
        for c in children:
            if not self.eligible(c):
                continue
            score = sum(x * y for x, y in zip(c.features(), self.gain, strict=True))
            if score <= 0:
                continue
            nxt = dp.copy()
            for used, y in dp.items():
                needed = used + self.cost(c)
                if needed <= capacity - self.slack:
                    nxt[needed] = max(nxt.get(needed, y), y + score)
            dp = nxt
        return max(dp.values())

    def infer(self, rows):
        # When just one item can fit and the optimum improves, its entire
        # marginal gain is observable, even when the child has its own DP.
        equations = []
        for limit, items, target in rows:
            delta = target - self.initial(items)
            viable = [c for c in items if self.eligible(c) and self.cost(c) <= limit - self.slack]
            if delta < 0 or (delta and not viable):
                return
            if len(viable) == 1 and delta:
                equations.append((viable[0].features(), delta))
        gain = fit_integer(equations)
        if not gain or not any(gain):
            return
        rule = replace(self, gain=gain)
        if all(rule.evaluate(k, items) == y for k, items, y in rows):
            return rule


def infer_rules(rows, tree):
    bases = {target for _, items, target in rows if not items}
    if len(bases) != 1:
        return
    bias = bases.pop()
    for carry, slack, charge, consume in product((0, 1), (0, 1), ("unit", "capacity"), (False, True)):
        if not tree and consume:
            continue
        if tree and charge != "unit":
            continue
        candidate = Allocation(bias, carry, slack, charge, consume, ())
        if rule := candidate.infer(rows):
            yield rule


@dataclass(frozen=True)
class Network:
    n: str
    edges: str
    src: str
    dst: str
    capacity: str
    marker: str = ""
    weight: str = ""
    base: int = 1

    def edges_of(self, x):
        for edge in x[self.edges]:
            u, v = edge[self.src] - self.base, edge[self.dst] - self.base
            if 0 <= u < x[self.n] and 0 <= v < x[self.n] and u != v:
                yield u, v, edge.get(self.weight, 0)

    def dependencies(self, x, direction):
        caps = x[self.capacity]
        g = [set() for _ in caps]
        for u, v, _ in self.edges_of(x):
            if direction != "reverse" and caps[u] > caps[v]:
                g[u].add(v)
            if direction != "forward" and caps[v] > caps[u]:
                g[v].add(u)
        return g


def layouts(schema):
    fields = schema.fields
    if schema.kind not in ("int", "int64"):
        return
    arrays = {k: v for k, v in fields.items() if v["type"] == "array"}
    cols = [k for k, v in arrays.items() if v["element"]["type"] in ("int", "int64") and not v.get("offset")]
    records = [k for k, v in arrays.items() if v["element"]["type"] == "record"]
    if len(records) != 1:
        return
    e = records[0]
    attrs = arrays[e]["element"]["fields"]
    if any(v["type"] not in ("int", "int64") for v in attrs.values()):
        return
    if len(fields) == 3 and len(cols) == 1 and len(attrs) == 3 and e in schema.domain.trees:
        n = arrays[cols[0]]["length"]
        if schema.domain.trees[e]["vertices"] != n:
            return
        rule = next(r for r in schema.domain.constraints if r["kind"] == "edge_tree" and r["array"] == e)
        a, b = rule["left"], rule["right"]
        (w,) = attrs.keys() - {a, b}
        yield Network(n, e, a, b, cols[0], weight=w, base=schema.domain.trees[e].get("base", 1))
    elif len(fields) == 5 and len(cols) == 2 and len(attrs) == 2 and not schema.domain.constraints:
        a, b = attrs
        m = arrays[e]["length"]
        if arrays[e].get("offset") or attrs[a]["min"] != 1 or attrs[b]["min"] != 1:
            return
        for cap, marker in (cols, cols[::-1]):
            n = arrays[cap]["length"]
            if n == m or arrays[marker]["length"] != n or arrays[cap]["element"]["min"] < 1:
                continue
            if schema.small_bounds(marker + "[$i]")[0] != 0 or schema.small_bounds(marker + "[$i]")[1] < 2:
                continue
            yield Network(n, e, a, b, cap, marker)


def tree_observations(net, schema, oracle, limit):
    # Interface of a rooted branch: ask once at full capacity and once with
    # one unit reserved. Only the responses, not the raw subtrees, enter the fit.
    low, high = schema.small_bounds(net.edges + "[$i]." + net.weight)
    if low > 1 or high < 5:
        raise Unsupported("weight range")
    # Extend an edge objective by zero on an isolated vertex if the input
    # starts at two vertices. Otherwise measure the boundary value directly.
    leaf = 0
    if schema.small_bounds(net.n)[0] == 1:
        leaf = oracle.ask({net.n: 1, net.capacity: [0], net.edges: []})
    rows = [(0, [], leaf)]

    def visit(node):
        cap, branches = node
        children = []
        for w, subtree in branches:
            a, b = visit(subtree)
            children.append(Item(subtree[0], w, a, b))
        if not branches:
            return leaf, leaf if cap else None
        values = []
        edges = []

        def encode(t):
            i = len(values)
            values.append(t[0])
            for w, child in t[1]:
                j = len(values)
                edges.append({net.src: i + net.base, net.dst: j + net.base, net.weight: w})
                encode(child)

        encode(node)

        def ask(c):
            y = oracle.ask({net.n: len(values), net.capacity: [c, *values[1:]], net.edges: edges})
            rows.append((c, children, y))
            return y

        return ask(cap), ask(cap - 1) if cap else None

    for v in (0, 1, 2):
        for w in (1, 3, 5):
            visit((2, [(w, (v, []))]))
            visit((1, [(w, (v, [(2, (1, []))]))]))
    rng = Random(91327)
    for i in range(28):
        size = rng.randint(3, limit)
        nodes = [(rng.randrange(4), []) for _ in range(size)]
        for j in range(1, size):
            parent = 0 if i < 6 else rng.randrange(j)
            nodes[parent][1].append((rng.randint(max(low, -4), min(high, 12)), nodes[j]))
        visit(nodes[0])
    return rows


def graph_observations(net, schema, oracle, limit, low, high):
    # A unit input in the multiplier field exposes a single hidden vertex value.
    m = schema.fields[net.edges]["length"]
    mlo, mhi = schema.small_bounds(m)
    if mlo > 1 or mhi < 4:
        raise Unsupported("edge range")
    limit = min(limit, mhi + 1)
    graphs = []
    rng = Random(773)

    def expose(caps, edges):
        n = len(caps)
        x = {
            net.n: n,
            m: len(edges),
            net.edges: [{net.src: u + 1, net.dst: v + 1} for u, v in edges],
            net.capacity: caps,
        }

        def ask(weights):
            return oracle.ask({**x, net.marker: weights})

        values = [ask([int(i == j) for j in range(n)]) for i in range(n)]
        if ask([2] * n) != 2 * sum(values):
            raise Unsupported("nonlinear graph output")
        graphs.append((x, values))

    for i in range(4):
        expose([low + i, low], [(0, 1)])
        expose([low + i, low + 1, low], [(1, 0), (1, 2)])
    # Force a dependency of depth three and a competition between equal items.
    expose([low + 3, low + 2, low + 1, low], [(0, 1), (1, 2), (2, 3)])
    expose([low + 2, low, low, low], [(0, 1), (0, 2), (0, 3)])
    for i in range(19):
        n = rng.randint(4, limit)
        caps = [rng.randint(low, min(high, low + 9)) for _ in range(n)]
        edges = [(rng.randrange(j) if i >= 5 else 0, j) for j in range(1, n)]
        if i < 5:
            caps[0] = low + 4
            caps[1:] = [rng.randint(low, low + 3) for _ in range(1, n)]
        edges.extend((rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(min(4, mhi - n + 2))))
        expose(caps, edges)

    for direction in ("both", "forward", "reverse"):
        rows = []
        for x, values in graphs:
            g = net.dependencies(x, direction)
            for i, c in enumerate(x[net.capacity]):
                children = [Item(x[net.capacity][j], 0, values[j], None) for j in g[i]]
                rows.append((c, children, values[i]))
        yield direction, rows


@dataclass(frozen=True)
class RecursiveFold:
    net: Network
    direction: str
    rule: Allocation

    def describe(self):
        return {
            "topology": "recursive-allocation",
            "stages": [
                "unit probes" if self.net.marker else "capacity perturbation",
                "affine gain",
                "local allocation",
            ],
            **asdict(self),
        }

    def evaluate(self, x):
        net, rule = self.net, self.rule
        caps = x[net.capacity]
        if net.marker:
            g = net.dependencies(x, self.direction)
            dp = [0] * len(caps)
            for v in sorted(range(len(caps)), key=caps.__getitem__):
                dp[v] = rule.evaluate(caps[v], [Item(caps[u], 0, dp[u], None) for u in g[v]])
            return sum(w * y for w, y in zip(x[net.marker], dp, strict=True))
        adj = [[] for _ in caps]
        for u, v, w in net.edges_of(x):
            adj[u].append((v, w))
            adj[v].append((u, w))

        def visit(v, p):
            items = []
            for u, w in adj[v]:
                if u != p:
                    free, reserved = visit(u, v)
                    items.append(Item(caps[u], w, free, reserved))
            return rule.evaluate(caps[v], items), rule.evaluate(caps[v] - 1, items) if caps[v] else None

        return visit(0, -1)[0]

    def plans(self, schema):
        f = schema.fields
        net, r = self.net, self.rule
        n = f[net.n]["max"]
        cap = f[net.capacity]["element"]["max"]
        a, b, w, c, t = r.gain
        if max(n, cap) >= 2**31 - 1 or any(abs(z) > 10**6 for z in (*r.gain, r.bias)):
            return
        limit = 1 << (31 if schema.kind == "int" else 63)
        if net.marker:
            # Expanding the selected DAG into a tree, children together have
            # mass at most W. With slack each node consumes one unit. Without
            # it, unary nodes still consume one and forks number at most W-1.
            if r.charge != "capacity" or r.carry or abs(a) > 1 or b or w:
                return
            m = f[f[net.edges]["length"]]["max"]
            unit = abs(r.bias) + abs(c) * cap + abs(t)
            bound = unit * (cap if r.slack else 2 * cap - 1)
            marker = f[net.marker]["element"]
            if (
                m >= 2**31
                or 2 * bound >= 2**63
                or n * bound * max(abs(marker["min"]), abs(marker["max"])) >= limit
            ):
                return
            work = (m + n) * (cap + 5 * max(m, n).bit_length())
            yield Plan(
                "ordered-allocation",
                "O((N+M)(W+log(N+M)))",
                work,
                3 * n + m + cap,
                128 * n + 32 * m + 8 * (cap + 1),
            )
        else:
            # Before taking an edge, carry*free was included in the baseline.
            # At most one subtree result can remain after applying the gain.
            if abs(r.carry + a) + abs(b) > 1 or r.charge != "unit":
                return
            spec = f[net.edges]["element"]["fields"][net.weight]
            bound = n * (
                abs(r.bias) + abs(c) * cap + abs(t) + abs(w) * max(abs(spec["min"]), abs(spec["max"]))
            )
            if bound >= limit or 4 * bound >= 2**63:
                return
            yield Plan("branch-allocation", "O(N log N)", n * (20 + 4 * n.bit_length()), 8 * n, 224 * n)

    def cpp(self, plan):
        net, r = self.net, self.rule
        gain = linear_cpp(r.gain, ("dp[u]", "held[u]", "weight", "cap[u]", "1"))
        if net.marker:
            forward = "if(cap[a]>cap[b]) g[a].push_back(b);" if self.direction != "reverse" else ""
            reverse = "if(cap[b]>cap[a]) g[b].push_back(a);" if self.direction != "forward" else ""
            return f"""Answer solve(const Input& x){{
                const int n=x.{net.n};
                const auto& cap=x.{net.capacity};
                vector<vector<int>> g(n);
                for(const auto& e:x.{net.edges}){{
                    long long a=e.{net.src}-1LL,b=e.{net.dst}-1LL;
                    if(a<0||a>=n||b<0||b>=n) continue;
                    {forward}
                    {reverse}
                }}
                // 容量の小さい頂点から、隣接頂点の値を次の品物の価値として使う。
                vector<int> order(n);
                iota(order.begin(),order.end(),0);
                ranges::sort(order,{{}},[&](int v){{return cap[v];}});
                vector<long long> dp(n);
                long long ans=0;
                for(int v:order){{
                    auto& next=g[v];
                    ranges::sort(next);
                    next.erase(unique(next.begin(),next.end()),next.end());
                    const int limit=cap[v]{"-1" if r.slack else ""};
                    vector<long long> best(limit+1);
                    for(int u:next){{
                        long long gain={gain};
                        for(int s=limit;s>=cap[u];--s)
                            best[s]=max(best[s],best[s-cap[u]]+gain);
                    }}
                    dp[v]={r.bias}LL+best[limit];
                    ans+=dp[v]*x.{net.marker}[v];
                }}
                return ans;
            }}"""

        available = "cap[v]-1" if r.slack else "cap[v]"
        return f"""Answer solve(const Input& x){{
            const int n=x.{net.n};
            const auto& cap=x.{net.capacity};
            vector<vector<pair<int,long long>>> g(n);
            for(const auto& e:x.{net.edges}){{
                int a=e.{net.src}-{net.base},b=e.{net.dst}-{net.base};
                g[a].emplace_back(b,e.{net.weight});
                g[b].emplace_back(a,e.{net.weight});
            }}
            vector<int> parent(n,-1),order{{0}};
            for(int i=0;i<n;++i){{
                int v=order[i];
                for(auto [u,w]:g[v]) if(u!=parent[v]){{
                    parent[u]=v;
                    order.push_back(u);
                }}
            }}
            // dp は全容量を使える場合、held は親のために 1 枠残す場合の値。
            vector<long long> dp(n),held(n);
            for(int i=n;i-->0;){{
                int v=order[i];
                vector<long long> gains;
                long long base={r.bias}LL;
                for(auto [u,weight]:g[v]) if(u!=parent[v]){{
                    {"base+=dp[u];" if r.carry else ""}
                    {"if(!cap[u])continue;" if r.consume else ""}
                    long long delta={gain};
                    if(delta>0) gains.push_back(delta);
                }}
                // 1 枠で得られる増分が大きいものから採用する。
                ranges::sort(gains,greater<>());
                int take=min<int>(gains.size(),max<long long>(0,{available}));
                dp[v]=base+accumulate(gains.begin(),gains.begin()+take,0LL);
                held[v]=dp[v];
                if(take>0 && take=={available}) held[v]-=gains[take-1];
            }}
            return dp[0];
        }}"""


def infer_local(schema, oracle, log):
    if any(c["kind"] != "edge_tree" for c in schema.domain.constraints):
        return []
    for net in layouts(schema):
        nlo, nhi = schema.small_bounds(net.n)
        limit = min(nhi, 8)
        for attr in (net.src, net.dst):
            lo, hi = schema.small_bounds(net.edges + "[$i]." + attr)
            if lo > net.base:
                limit = 0
            limit = min(limit, hi - net.base + 1)
        low, high = schema.small_bounds(net.capacity + "[$i]")
        if nlo < 1 or nlo > 2 or limit < 4 or nhi > 32:
            continue
        try:
            if net.marker:
                if high - low < 4:
                    continue
                examples = graph_observations(net, schema, oracle, limit, low, high)
            else:
                if low != 0 or high < 3 or schema.fields[net.capacity]["element"]["min"] < 0:
                    continue
                examples = [("tree", tree_observations(net, schema, oracle, limit))]
            for direction, rows in examples:
                for rule in infer_rules(rows, not net.marker):
                    model = RecursiveFold(net, direction, rule)
                    if matches_observations(schema, model, oracle):
                        log("local-fold", direction=direction, observations=len(rows), rule=asdict(rule))
                        return [model]
        except Unsupported:
            continue
    return []
