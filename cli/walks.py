"""Infer the two reductions of a walk recurrence from edge and path experiments."""

from dataclasses import asdict, dataclass
from itertools import permutations

from history import matches_observations
from indexed import Plan

INF = 1 << 62


@dataclass(frozen=True)
class Walk:
    vertices: str
    steps: str
    edges: str
    src: str
    dst: str
    base: int
    start: int
    undirected: bool
    weight: str
    merge: str
    extend: str
    missing: int
    mod: int

    def describe(self):
        return {"topology": "walk-algebra", **asdict(self)}

    def initial(self):
        return {"max": -INF, "min": INF, "+": 0, "*": 1}[self.extend]

    def evaluate(self, x):
        n = x[self.vertices]
        dp = [None] * n
        dp[self.start] = self.initial()
        edges = []
        for i, e in enumerate(x[self.edges], 1):
            a, b = e[self.src] - self.base, e[self.dst] - self.base
            if not 0 <= a < n or not 0 <= b < n:
                continue
            cost = i if self.weight == "#index" else 1 if self.weight == "#one" else e[self.weight]
            edges.append((a, b, cost))
            if self.undirected and a != b:
                edges.append((b, a, cost))

        def op(code, a, b):
            if code == "min":
                return min(a, b)
            if code == "max":
                return max(a, b)
            if code == "*":
                return a * b % self.mod
            return (a + b) % self.mod if self.mod else a + b

        for _ in range(x[self.steps]):
            nxt = [None] * n
            for u, v, c in edges:
                if dp[u] is None:
                    continue
                w = op(self.extend, dp[u], c)
                nxt[v] = w if nxt[v] is None else op(self.merge, nxt[v], w)
            dp = nxt
        return [self.missing if v is None else v for v in dp]

    def plans(self, schema):
        n = schema.fields[self.vertices]["max"]
        steps = schema.fields[self.steps]["max"]
        records = schema.fields[self.edges]
        size = schema.fields[records["length"]]["max"]
        bound = size if self.weight == "#index" else 1
        if self.weight not in ("#index", "#one"):
            w = records["element"]["fields"][self.weight]
            bound = max(abs(w["min"]), abs(w["max"]))
        if not self.mod and bound * (steps if self.extend == "+" else 1) >= INF:
            return
        if max(n, size) >= 2**31:
            return
        assumptions = ("one edge per step", "stationary path and alternative reductions")
        e = size * (1 + self.undirected)
        memory = schema.input_bytes() + n * 16
        yield Plan("edge-scan", "O(L(N+E))", steps * (n + 5 * e), 2 * n, memory, "int64", assumptions)
        bits = steps.bit_length()
        cells = 2 * n * n + 2 * n
        yield Plan(
            "semiring-power",
            "O(E + N³ log L)",
            5 * (e + (bits - 1) * n**3 + bits * n * n),
            cells,
            memory + 16 * n * n + 64 * n,
            "int64",
            assumptions,
        )

    def cpp(self, plan):
        def op(code):
            if code in ("min", "max"):
                return code + "(a,b)"
            expression = f"a {code} b"
            return f"({expression})%{self.mod}" if self.mod else expression

        missing = "0LL" if self.mod else ("inf" if self.merge == "min" else "-inf")
        seed = {"min": "inf", "max": "-inf", "*": "1", "+": "0"}[self.extend]
        label = {"#index": "i+1", "#one": "1"}.get(self.weight, "edge." + self.weight)
        if self.mod:
            label = f"(({label})%{self.mod}+{self.mod}LL)%{self.mod}"
        run = """
            // 各ステップで全ての辺をたどり、終点ごとにまとめる。
            while(steps--){
                vector<V> next(n,zero);
                edges([&](int a,int b,V w){
                    if(dp[a]!=zero)next[b]=combine(next[b],extend(dp[a],w));
                });
                dp.swap(next);
            }
        """
        if plan.schedule == "semiring-power":
            run = """
            // 同じ始点と終点を持つ辺をまとめて、長さ 1 の遷移を作る。
            using Matrix=vector<vector<V>>;
            Matrix power(n,vector<V>(n,zero));
            edges([&](int a,int b,V w){power[a][b]=combine(power[a][b],w);});
            auto apply_row=[&](const vector<V>& row){
                vector<V> next(n,zero);
                for(int i=0;i<n;++i)if(row[i]!=zero)
                    for(int j=0;j<n;++j)if(power[i][j]!=zero)
                        next[j]=combine(next[j],extend(row[i],power[i][j]));
                return next;
            };
            // 必要な長さのビットだけを使い、遷移の長さを倍にする。
            while(steps){
                if(steps&1)dp=apply_row(dp);
                steps>>=1;
                if(!steps)break;
                Matrix next;
                next.reserve(n);
                for(const auto& row:power)next.push_back(apply_row(row));
                power.swap(next);
            }
            """
        return f"""
        Answer solve(const Input& x){{
            using V=long long;
            const int n=x.{self.vertices};
            long long steps=x.{self.steps};
            constexpr V inf=1LL<<62,zero={missing};
            auto combine=[](V a,V b){{return {op(self.merge)};}};
            auto extend=[](V a,V b){{return {op(self.extend)};}};
            auto edges=[&](auto add){{
                for(int i=0;i<ssize(x.{self.edges});++i){{
                    const auto& edge=x.{self.edges}[i];
                    long long a=edge.{self.src}-{self.base},b=edge.{self.dst}-{self.base};
                    if(a<0||b<0||a>=n||b>=n)continue;
                    V w={label};
                    add(a,b,w);
                    {"if(a!=b)add(b,a,w);" if self.undirected else ""}
                }}
            }};
            Answer dp(n,zero);
            dp[{"0" if self.start == 0 else "n-1"}]={seed};
            {run}
            for(auto& v:dp)if(v==zero)v={self.missing}LL;
            return dp;
        }}
        """


def infer_walks(schema, oracle, log):
    if schema.kind != "vector" or len(schema.fields) != 4 or len(schema.lengths) != 1:
        return []
    n = schema.output["length"]
    count = next(iter(schema.lengths))
    arrays = [k for k, v in schema.fields.items() if v["type"] == "array"]
    if len(arrays) != 1 or n == count or schema.fields[n]["type"] != "int":
        return []
    edge = arrays[0]
    steps = next(k for k in schema.fields if k not in (n, count, edge))
    cols = schema.fields[edge]["element"].get("fields", {})
    if len(cols) not in (2, 3) or any(s["type"] not in ("int", "int64") for s in cols.values()):
        return []
    if (
        schema.fields[steps]["type"] not in ("int", "int64")
        or schema.fields[steps]["min"] < 1
        or schema.fields[n]["min"] < 1
    ):
        return []
    mod = schema.output.get("modulus", 0)
    if mod and not 1 < mod < 2**31:
        return []
    low, high = schema.small_bounds(n)
    a, b = schema.small_bounds(count)
    lo, hi = schema.small_bounds(steps)
    if not (low <= 4 <= high <= 32 and a <= 1 and 5 <= b <= 64 and lo == 1 and 3 <= hi <= 32):
        return []
    bounds = {attr: schema.small_bounds(edge + "[$i]." + attr) for attr in cols}
    algebras = [("+", "*")] if mod else [("min", "+"), ("max", "+"), ("min", "max"), ("max", "min")]
    candidates = []
    probes = {}
    for u, v in permutations(cols, 2):
        base = cols[u]["min"]
        if base not in (0, 1) or base != cols[v]["min"]:
            continue
        if any(bounds[key][0] != base or bounds[key][1] < base + 3 for key in (u, v)):
            continue
        weights = [k for k in cols if k not in (u, v)]

        def example(pairs, length, u=u, v=v, base=base, weights=weights):
            records = []
            for i, (x, y) in enumerate(pairs):
                values = {u: x + base, v: y + base}
                for w in weights:
                    l, r = bounds[w]
                    values[w] = l + (i * 3 + 1) % (r - l + 1)
                records.append(values)
            return {n: 4, count: len(pairs), edge: records, steps: length}

        empty = oracle.ask(example([(1, 1)], 1))
        if len(set(empty)) != 1 or (mod and empty[0] != 0) or abs(empty[0]) >= INF:
            continue
        for arcs in (
            [(0, 1), (3, 2), (1, 2), (0, 1), (2, 0)],
            [(2, 3), (1, 2), (1, 0), (2, 1), (0, 2)],
            [(3, 1), (1, 0), (0, 3), (3, 3), (0, 0)],
        ):
            for k in (1, 2, 3):
                obj = example(arcs, k)
                probes[schema.encode(obj)] = obj
        for start in (0, -1):
            for undirected in (False, True):
                if undirected and u > v:
                    continue
                for weight in (*weights, "#index", "#one"):
                    for merge, extend in algebras:
                        candidates.append(
                            Walk(
                                n,
                                steps,
                                edge,
                                u,
                                v,
                                base,
                                start,
                                undirected,
                                weight,
                                merge,
                                extend,
                                empty[0],
                                mod,
                            )
                        )
    for x in probes.values():
        if not candidates:
            break
        expected = oracle.ask(x)
        candidates = [m for m in candidates if m.evaluate(x) == expected]
    candidates = [m for m in candidates if matches_observations(schema, m, oracle)]
    if candidates:
        log("walks", consistent=len(candidates), probes=len(probes))
    return candidates
