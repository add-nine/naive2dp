"""Infer a local tree constraint or an additive path statistic from observations.

Use independent enumeration for the small interpreter. Production code uses
a boundary table or a generating function over edge contributions.
"""

import itertools
from dataclasses import asdict, dataclass
from math import comb
from random import Random

from indexed import Plan


@dataclass(frozen=True)
class TreeFactors:
    graph: str
    vertices: str
    base: int
    column: str
    parameter: str

    def edges(self, x):
        return [(u - self.base, v - self.base) for u, v in x[self.graph]]

    def traversal(self):
        return f"""
        int n=x.{self.vertices};
        vector<vector<int>> g(n);
        for(auto [a,b]:x.{self.graph}){{
            a-={self.base}; b-={self.base};
            g[a].push_back(b);
            g[b].push_back(a);
        }}
        // 親と訪問順を記録し、葉から順に部分木を併合する。
        vector<int> parent(n,-1),order{{0}};
        for(int i=0;i<n;++i){{
            int v=order[i];
            for(int u:g[v])if(u!=parent[v]){{
                parent[u]=v;
                order.push_back(u);
            }}
        }}
        """


@dataclass(frozen=True)
class Forest(TreeFactors):
    degree: int
    mod: int = 0
    isolated: bool = True
    exact: bool = False

    def describe(self):
        return dict(
            topology="tree",
            aggregation="count" if self.mod else "max-plus",
            axes=["degree", "components"],
            **asdict(self),
        )

    def evaluate(self, x):
        # Fix the edge set; unused vertices can be inserted as isolated components.
        edges = self.edges(x)
        values = x[self.column] if self.column else [0] * x[self.vertices]
        limit = x[self.parameter]
        best = 0
        for bits in range(1 << len(edges)):
            degrees = [0] * len(values)
            for j, (a, b) in enumerate(edges):
                if bits >> j & 1:
                    degrees[a] += 1
                    degrees[b] += 1
            left = limit + bits.bit_count() - sum(bool(v) for v in degrees)
            if left < 0 or max(degrees) > self.degree:
                continue
            if self.mod:
                unused = degrees.count(0) if self.isolated else 0
                start = left if self.exact else 0
                best += sum(comb(unused, i) for i in range(start, min(left, unused) + 1))
                continue
            gain = sum(v for v, d in zip(values, degrees) if d)
            extra = sorted((v for v, d in zip(values, degrees) if not d and v > 0), reverse=True)
            best = max(best, gain + sum(extra[:left]))
        return best % self.mod if self.mod else best

    def plans(self, schema):
        n = schema.fields[self.vertices]["max"]
        k = schema.fields[self.parameter]["max"]
        row = (self.degree + 2) * (k + 1)
        if row <= 2048:
            yield Plan(
                "forest-boundary",
                "O(N (K D)²)",
                n * row**2,
                (n + 2) * row,
                schema.input_bytes() + n * 112 + (n + 2) * row * 8,
            )

    def cpp(self, plan):
        init = f"x.{self.column}[v]" if self.column else "1"
        identity = "1" if self.mod else "0"
        absent = "0" if self.mod else "LLONG_MIN"
        join = f"cur[a]*child[b]%{self.mod}" if self.mod else "cur[a]+child[b]"
        update = f"value=(value+score)%{self.mod};" if self.mod else "value=max(value,score);"
        # An unused vertex and an isolated selected vertex are distinct. A
        # child can still lose its isolation until its parent edge is decided.
        guard = "" if self.isolated else " && q!=1"
        answer = "return *max_element(dp.begin(),dp.begin()+width);"
        if self.mod:
            answer = f"""
            long long ans=0;
            for(int a={"k*limit" if self.exact else "0"};a<width;++a)
                {"if(a%limit!=1)" if not self.isolated else ""}
                ans=(ans+dp[a])%{self.mod};
            return ans;"""
        return f"""
        Answer solve(const Input& x){{
            {self.traversal()}
            constexpr int degree={self.degree},limit={self.degree + 2};
            int k=x.{self.parameter};
            // 状態 0 は頂点を使わず、状態 d+1 は選んだ辺が d 本。
            int width=(k+1)*limit;
            constexpr long long none={absent};
            vector<long long> dp(n*width,none),next(width);
            for(int i=n-1;i>=0;--i){{
                int v=order[i];
                auto cur=dp.data()+v*width;
                cur[0]={identity};
                if(k)cur[limit+1]={init};
                for(int u:g[v])if(parent[u]==v){{
                    fill(next.begin(),next.end(),none);
                    auto child=dp.data()+u*width;
                    for(int a=0;a<width;++a)if(cur[a]!=none){{
                        for(int b=0;b<width;++b)if(child[b]!=none){{
                            int count=a/limit+b/limit;
                            int p=a%limit,q=b%limit;
                            auto score={join};
                            if(count<=k{guard}){{
                                auto& value=next[count*limit+p];
                                {update}
                            }}
                            // 辺を選ぶと、二つの連結成分が一つになる。
                            if(p && q && p<=degree && q<=degree && count<=k+1){{
                                auto& value=next[(count-1)*limit+p+1];
                                {update}
                            }}
                        }}
                    }}
                    copy(next.begin(),next.end(),cur);
                }}
            }}
            {answer}
        }}
        """


@dataclass(frozen=True)
class PathProduct(TreeFactors):
    sequence: str
    mod: int
    lower: int
    upper: int

    def describe(self):
        return dict(
            topology="tree",
            aggregation="path multiplicities × coefficient",
            **asdict(self),
        )

    def evaluate(self, x):
        # Removing an edge divides the tree into the two sides of a cut.
        edges = self.edges(x)
        walk = [v - self.base for v in x[self.column]]
        counts = {0: 1}
        for a, b in edges:
            side = {a}
            for _ in range(len(edges)):
                for u, v in edges:
                    if (u, v) != (a, b) and (u in side or v in side):
                        side.update((u, v))
            w = sum((u in side) != (v in side) for u, v in itertools.pairwise(walk))
            new = {}
            for total, count in counts.items():
                for delta in (self.lower, self.upper):
                    k = total + w * delta
                    new[k] = (count + new.get(k, 0)) % self.mod
            counts = new
        return counts.get(x[self.parameter], 0)

    def plans(self, schema):
        n = schema.fields[self.vertices]["max"]
        m = schema.fields[self.sequence]["max"]
        size = 1 + (n - 1) * max(0, m - 1)
        if size < 2**30:
            yield Plan(
                "path-polynomial",
                "O(N M + N × total path length)",
                n * (size + m),
                size + 4 * n,
                schema.input_bytes() + 112 * n + 8 * size,
            )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            {self.traversal()}
            // 各部分木の境界を横切る回数を、親辺の重みに変換する。
            vector<int> weight(n),side(n);
            for(int j=1;j<x.{self.sequence};++j){{
                fill(side.begin(),side.end(),0);
                side[x.{self.column}[j]-{self.base}]=1;
                side[x.{self.column}[j-1]-{self.base}]^=1;
                for(int i=n-1;i>0;--i){{
                    int v=order[i];
                    weight[v]+=side[v];
                    side[parent[v]]^=side[v];
                }}
            }}
            // 最小の寄与を引き、二つの選択肢の差で指数を正規化する。
            int total=accumulate(weight.begin(),weight.end(),0);
            long long target=x.{self.parameter}-({self.lower}LL)*total;
            if(target<0 || target%{self.upper - self.lower} || target/{self.upper - self.lower}>total)return 0;
            int k=int(target/{self.upper - self.lower});
            k=min(k,total-k);
            vector<long long> dp(k+1);
            dp[0]=1;
            int used=0;
            for(int v=1;v<n;++v){{
                used=min(k,used+weight[v]);
                for(int j=used;j>=weight[v];--j)dp[j]=(dp[j]+dp[j-weight[v]])%{self.mod};
            }}
            return dp[k];
        }}
        """


def factors(s):
    if len(s.graphs) != 1 or s.shifted or s.domain.cases:
        return
    name, spec = next(iter(s.graphs.items()))
    if spec["type"] != "tree":
        return
    n = spec["vertices"]
    base = spec.get("base", 1)
    lo, hi = s.small_bounds(n)
    if lo > 5 or not 5 <= hi <= 12:
        return
    if s.kind == "modular" and len(s.fields) == 3 and not s.domain.constraints:
        (key,) = set(s.fields) - {name, n}
        spec = s.fields[key]
        if spec["type"] == "int" and spec["min"] >= 0:
            for degree, isolated, exact in itertools.product(range(1, 5), (False, True), (True, False)):
                yield Forest(name, n, base, "", key, degree, s.output["modulus"], isolated, exact)
    for col, a in s.fields.items():
        if a["type"] != "array" or a["element"]["type"] not in ("int", "int64"):
            continue
        m = a["length"]
        other = set(s.fields) - {n, m, col, name}
        if len(other) != 1:
            continue
        key = other.pop()
        b = s.fields[key]
        if b["type"] != "int":
            continue
        args = name, n, base, col, key
        values = a["element"]
        if m == n and s.kind == "int64" and 0 <= b["min"] and b["max"] <= 32:
            if s.fields[n]["max"] * max(abs(values["min"]), abs(values["max"])) < 2**62:
                for degree in range(4):
                    yield Forest(*args, degree)
        elif m != n and s.kind == "modular" and s.small_bounds(m)[1] <= 32:
            if base != 1 or values["min"] < base:
                continue
            if not any(
                rule == {"kind": "bound", "left": col + "[*]", "right": n} for rule in s.domain.constraints
            ):
                continue
            for low, high in ((0, 1), (-1, 0), (-1, 1)):
                yield PathProduct(*args, m, s.output["modulus"], low, high)


def infer_factors(schema, oracle, seed, log):
    models = list(factors(schema))
    if not models:
        return
    for text in sorted(oracle.observed):
        obj = schema.parse(text)
        if schema.within_small(obj):
            y = oracle.ask(obj)
            models = [m for m in models if m.evaluate(obj) == y]
            if not models:
                return
    rng = Random(seed ^ 0x7CE)
    pivot = models[0]
    distinct = set()
    for i in range(25):
        # Stars reveal degree bounds. Varying a single coefficient query
        # distinguishes hypotheses that otherwise agree on zero.
        obj = schema.draw(rng, i if i < 2 else i + 1, size=min(8, 5 + i % 4))
        key = pivot.parameter
        a, b = schema.small_bounds(key)
        params = (i % 5 - 2, 0, 1, obj[key]) if isinstance(pivot, PathProduct) else (1, obj[key])
        for v in dict.fromkeys(params):
            if not a <= v <= b:
                continue
            x = {**obj, key: v}
            if not schema.domain.legal(x):
                continue
            oracle.budget.remaining()
            y = oracle.ask(x)
            distinct.add(y)
            models = [m for m in models if m.evaluate(x) == y]
            if not models:
                return
    log("tree-factors", consistent=len(models), outputs=len(distinct))
    if len(models) == 1 and len(distinct) > 1:
        return models
