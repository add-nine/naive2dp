"""Infer a local tree constraint or an additive path statistic from observations.

Use independent enumeration for the small interpreter. Production code uses
a boundary table or a generating function over edge contributions.
"""

import itertools
from dataclasses import asdict, dataclass, replace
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
    if models := infer_edge_orders(schema, oracle, seed, log):
        return models
    if models := infer_incidence(schema, oracle, seed, log):
        return models
    if models := infer_keyed(schema, oracle, seed, log):
        return models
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


@dataclass(frozen=True)
class KeyedBranches(TreeFactors):
    """A connected selection with a common key on its leaves or all its vertices."""

    path: bool
    leaves: bool
    weight: str
    mod: int
    coeff: tuple = ()

    def describe(self):
        return {"topology": "keyed branches", **asdict(self)}

    def features(self, x):
        from math import gcd

        labels = x[self.column]
        n = len(labels)
        adj = [0] * n
        for u, v in self.edges(x):
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        single = count = mass = 0
        for mask in range(1, 1 << n):
            subset = [i for i in range(n) if mask >> i & 1]
            degrees = [(mask & adj[i]).bit_count() for i in subset]
            size = len(subset)
            if sum(degrees) != 2 * size - 2 or self.path and max(degrees) > 2:
                continue
            keys = [labels[i] for i, d in zip(subset, degrees) if not self.leaves or d <= 1]
            if self.weight == "gcd":
                w = gcd(*keys)
            elif len(set(keys)) == 1:
                w = 1 if self.weight == "one" else keys[0]
            else:
                continue
            if size == 1:
                single += w
            else:
                count += w
                mass += w * size
        return single, count, mass

    def evaluate(self, x):
        return sum(u * v for u, v in zip(self.features(x), self.coeff, strict=True)) % self.mod

    def plans(self, s):
        n = s.fields[self.vertices]["max"]
        limit = s.fields[self.column]["element"]["max"]
        if n > 10**6:
            return
        if self.leaves:
            if self.weight == "gcd":
                return
            space = 272 * n
            ops = 4 * n * n.bit_length() ** 2
            cost = "O(N log² N)"
        elif self.weight == "gcd":
            if limit > 200000:
                return
            # Maximum divisor count through 200000. Each vector's capacity
            # may exceed its final size after geometric growth.
            visits = n * (128 if limit <= 100000 else 160)
            space = 96 * n + 8 * visits + 192 * limit
            ops = 24 * visits + 6 * limit * limit.bit_length()
            cost = "O(U log U + sum tau(A[i]))"
        else:
            ops = 48 * n
            space = 112 * n
            cost = "O(N)"
        yield Plan("keyed-branches", cost, ops, space // 8, s.input_bytes() + space + 65536, "modint")

    def cpp(self, plan):
        singleton, base, weight = self.coeff
        if self.leaves:
            body = """
            // 小さい辞書のキーだけを移す。併合しない枝の深さ補正は後でまとめて行う。
            vector<map<int,State>> dp(n);
            for(int v:views::reverse(order)){
                for(int u:g[v])if(parent[u]==v){
                    if(dp[v].size()<dp[u].size())dp[v].swap(dp[u]);
                    for(auto [k,t]:dp[u])join(dp[v][k],t,v,k);
                    dp[u].clear();
                }
                close_branch(dp[v][label[v]],v,label[v]);
            }"""
        elif self.weight == "gcd":
            body = """
            // 最大公約数を、共通の約数ごとのオイラー関数の和に分ける。
            int top=*max_element(label.begin(),label.end());
            vector<int> phi(top+1);
            iota(phi.begin(),phi.end(),0);
            vector<vector<int>> divisors(top+1),bucket(top+1);
            for(int k=1;k<=top;++k){
                bool prime=k>=2 && phi[k]==k;
                for(int j=k;j<=top;j+=k){
                    if(prime)phi[j]-=phi[j]/k;
                    divisors[j].push_back(k);
                }
            }
            for(int v:views::reverse(order))
                for(int k:divisors[label[v]])bucket[k].push_back(v);
            vector<State> dp(n);
            for(int k=1;k<=top;++k){
                for(int v:bucket[k]){
                    close_branch(dp[v],v,phi[k]);
                    int p=parent[v];
                    if(p>=0 && label[p]%k==0)join(dp[p],dp[v],p,phi[k]);
                    dp[v]={};
                }
            }"""
        else:
            body = """
            // 同じキーを持つ親にだけ、部分木の集計を渡す。
            vector<State> dp(n);
            for(int v:views::reverse(order)){
                close_branch(dp[v],v,label[v]);
                int p=parent[v];
                if(p>=0 && label[p]==label[v])join(dp[p],dp[v],p,label[v]);
            }"""
        # At height h, a state stores the sum of sizes plus h per selection.
        # Extending by a parent increases the size but decreases h by one.
        from recurrence import weighted_sum

        terms = [(base, "t.count"), (weight, "(t.mass-depth[v]*t.count)")]
        expr = weighted_sum([(a, t) for a, t in terms if a], self.mod)
        unit = self.weight == "one"
        emit = "emit(both,v,k);" if self.path else "if(k!=label[v])emit(both,v,k);" if self.leaves else ""
        levels = (
            """
            // 頂点数の和に深さ×個数を加えておくと、親へ枝を伸ばしても値が変わらない。
            vector<int> depth(n);
            for(int v:order)if(v)depth[v]=depth[parent[v]]+1;
        """
            if weight
            else ""
        )
        share = (
            """
            a.mass+=b.mass;
        """
            if self.path
            else "a.mass+=b.mass+both.mass;"
        )
        if not weight:
            body = body.replace("併合しない枝の深さ補正は後でまとめて行う。", "")
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            {self.traversal()}
            const auto& label=x.{self.column};
            {levels}
            struct State{{Mint count{",mass" if weight else ""};}};
            Mint ans=0;

            auto emit=[&](State t,int v,int k){{
                ans+={"(" + expr + ")*k" if not unit else expr};
            }};
            auto join=[&](State& a,State b,int v,int k){{
                // 異なる枝の選び方を掛け合わせる。
                Mint count=a.count*b.count;
                State both{{count{",a.mass*b.count+b.mass*a.count-(depth[v]+1)*count" if weight else ""}}};
                {emit}
                a.count+=b.count{"" if self.path else "+both.count"};
                {share if weight else ""}
            }};
            auto close_branch=[&](State& a,int v,int k){{
                // この頂点を端点にできる場合を加え、親に渡す一頂点の枝も作る。
                emit(a,v,k);
                {f"ans+=Mint({singleton})" + (";" if unit else "*k;") if singleton else ""}
                a.count+=1;
                {"a.mass+=depth[v]+1;" if weight else ""}
            }};
            {body}
            return ans.val();
        }}"""


def infer_keyed(s, oracle, seed, log):
    from identify import identify
    from linear_fit import solve_mod

    if s.kind != "modular" or len(s.graphs) != 1 or len(s.fields) != 3 or s.shifted or s.domain.cases:
        return []
    name, g = next(iter(s.graphs.items()))
    if g["type"] != "tree":
        return []
    n = g["vertices"]
    (col,) = s.fields.keys() - {name, n}
    spec = s.fields[col]
    if (
        spec["type"] != "array"
        or spec["length"] != n
        or spec["element"]["type"] != "int"
        or spec["element"]["min"] < 1
    ):
        return []
    if s.domain.constraints and s.domain.constraints != [{"kind": "bound", "left": col + "[*]", "right": n}]:
        return []
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(col + "[$i]")
    mod = s.output["modulus"]
    if not (lo <= 3 and 6 <= hi <= 12 and a == 1 and b >= 4 and mod < 2**31):
        return []
    rng = Random(seed ^ 4234)
    base = g.get("base", 1)

    def obj(e, labels):
        return {name: [(u + base, v + base) for u, v in e], n: len(labels), col: labels}

    eq = []
    # Separately vary degree, internal labels, and endpoint labels.
    for size in (3, 4, 6):
        for star in (False, True):
            edges = [(0 if star else i - 1, i) for i in range(1, size)]
            for labels in ([1] * size, [2] * size, [2] + [1] * (size - 1), [1, 2] + [1] * (size - 2)):
                x = obj(edges, labels)
                eq.append((x, oracle.ask(x)))
    candidates = []
    for path, leaves, weight in itertools.product((True, False), (True, False), ("one", "label", "gcd")):
        model = KeyedBranches(name, n, base, col, "", path, leaves, weight, mod)
        if not any(model.plans(s)):
            continue
        coeff = solve_mod([[*model.features(x), y] for x, y in eq], mod)
        if coeff and any(coeff[1:]):
            candidates.append(replace(model, coeff=coeff))

    def probes():
        for i in range(30):
            size = rng.randint(4, min(hi, 9))
            edges = [(rng.randrange(j), j) for j in range(1, size)]
            labels = rng.choices(range(1, min(b, size) + 1), k=size)
            yield obj(edges, labels)

    return identify(s, oracle, candidates, probes(), log) if candidates else []


@dataclass(frozen=True)
class DegreeProduct(TreeFactors):
    edge: int
    slope: int
    mod: int

    def describe(self):
        return {"aggregation": "incidence product", **asdict(self)}

    def evaluate(self, x):
        from math import prod

        edges = self.edges(x)
        weight = [1]
        for j in range(len(edges)):
            weight.append(weight[-1] * (1 + self.slope * j) % self.mod)
        total = 0
        for mask in range(1 << len(edges)):
            degree = [0] * x[self.vertices]
            for j, (a, b) in enumerate(edges):
                if mask >> j & 1:
                    degree[a] += 1
                    degree[b] += 1
            total += pow(self.edge, mask.bit_count(), self.mod) * prod(weight[d] for d in degree)
        return total % self.mod

    def bounded_evaluate(self, x):
        if x[self.vertices] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        from series_product import convolution_plan

        n = s.fields[self.vertices]["max"]
        if n > 2**24:
            return
        yield Plan(
            "degree-scan",
            "O(N + Σ deg(v)²)",
            3 * n * n + 25 * n,
            7 * n,
            s.input_bytes() + 176 * n + 65536,
            "modint",
        )
        yield from convolution_plan(
            "degree-product", self.mod, n, n, 2 * n, 18 * n, s.input_bytes() + 176 * n + 65536
        )

    def cpp(self, plan):
        from series_product import product_tree

        fast = plan.schedule == "degree-product"
        product = product_tree("int u=child[l];vector<Mint> f{skip[u],take[u]};")
        build = (
            product
            + """
            auto ways=product(product,0,child.size());"""
            if fast
            else """
            vector<Mint> ways{1};
            for(int u:child){
                ways.push_back(0);
                for(int k=int(ways.size())-1;k>0;--k)
                    ways[k]=ways[k]*skip[u]+ways[k-1]*take[u];
                ways[0]*=skip[u];
            }"""
        )
        return f"""#include <atcoder/{"convolution" if fast else "modint"}>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            {self.traversal()}
            vector<Mint> skip(n),take(n),value(n+1,1);
            for(int i=0;i<n;++i)value[i+1]=value[i]*(1+Mint({self.slope})*i);
            for(int v:views::reverse(order)){{
                vector<int> child;
                for(int u:g[v])if(parent[u]==v)child.push_back(u);
                // 選んだ子への辺の本数を次数とする多項式を作る。
                {build}
                // 親への辺を選ぶ場合だけ、次数がさらに 1 増える。
                for(int k=0;k<ssize(ways);++k){{
                    skip[v]+=ways[k]*value[k];
                    take[v]+=ways[k]*value[k+1];
                }}
                take[v]*={self.edge};
            }}
            return skip[0].val();
        }}"""


def infer_incidence(s, oracle, seed, log):
    from identify import identify
    from series_product import prime
    from state_summary import samples

    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or len(s.graphs) != 1
        or s.domain.constraints
        or s.domain.cases
    ):
        return []
    name, spec = next(iter(s.graphs.items()))
    if spec["type"] != "tree":
        return []
    n, base = spec["vertices"], spec.get("base", 1)
    a, b = s.small_bounds(n)
    p = s.output["modulus"]
    if a > 2 or not 6 <= b <= 11 or not 2**8 < p < 2**31 or not prime(p):
        return []
    if found := coupled_degrees(s, oracle, seed, log, name, n, base, b, p):
        return found
    # Normalize vertex weights at degrees 0 and 1 to unity. On a star
    # the number of ways to choose d incident edges is binomial. Its
    # inverse transform isolates the center weight times edge_weight**d.
    terms = [1]
    for k in range(1, min(b, 8)):
        obj = {n: k + 1, name: [[base, base + i] for i in range(1, k + 1)]}
        y = oracle.ask(obj)
        terms.append((y - sum(comb(k, i) * u for i, u in enumerate(terms))) % p)
        if k == 1:
            if not terms[1]:
                return []
        elif k == 2:
            slope = (terms[2] * pow(terms[1], -2, p) - 1) % p
        elif terms[-1] != terms[1] * terms[-2] * (1 + (k - 1) * slope) % p:
            return []
    model = DegreeProduct(name, n, base, "", "", terms[1], slope, p)
    return identify(s, oracle, [model], samples(s, seed, 24), log)


@dataclass(frozen=True)
class EdgeOrders(TreeFactors):
    rule: tuple

    def describe(self):
        return dict(topology="tree", operator="edge contractions", algebra="parity", **asdict(self))

    def evaluate(self, x):
        # Direct interpreter for the recovered gate. A representative identifies
        # the vertices of each current component.
        edges = self.edges(x)
        y = 0
        for order in itertools.permutations(edges):
            labels = x[self.column].copy()
            parent = list(range(len(labels)))
            for u, v in order:
                a, b = parent[u], parent[v]
                labels[a] = self.rule[labels[a] + labels[b]]
                parent = [a if t == b else t for t in parent]
            y ^= labels[parent[0]]
        return y

    def bounded_evaluate(self, x):
        if x[self.vertices] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.vertices]["max"]
        yield Plan(
            "edge-orders",
            "O(N²)",
            15 * n * n,
            n * 12,
            s.input_bytes() + 240 * n + 65536,
            "parity",
            ("each edge order counted once", "one symmetric binary operation at every contraction"),
        )

    def cpp(self, plan):
        from pathlib import Path

        c, h, _ = self.rule
        return (
            Path(__file__)
            .with_name("edge_orders.cpp.in")
            .read_text()
            .replace("@TRAVERSAL", self.traversal())
            .replace("@LABEL", self.column)
            .replace("@SHIFT", str(h ^ c))
            .replace("@CONST", str(c))
        )


def infer_edge_orders(s, oracle, seed, log):
    from identify import identify

    if (
        len(s.fields) != 3
        or s.shifted
        or len(s.graphs) != 1
        or s.domain.constraints
        or s.domain.cases
        or s.missing is not None
        or not (s.kind in ("int", "int64", "bool") or s.output.get("modulus") == 2)
    ):
        return []
    graph, spec = next(iter(s.graphs.items()))
    if spec["type"] != "tree":
        return []
    n = spec["vertices"]
    (column,) = s.fields.keys() - {n, graph}
    field = s.fields[column]
    lo, hi = s.small_bounds(n)
    if not (
        s.fields[n]["min"] == lo == 2
        and 5 <= hi <= 8
        and field["type"] == "array"
        and field["length"] == n
        and field["element"]["type"] in ("int", "int64")
        and field["element"]["min"] == 0
        and field["element"]["max"] == 1
        and s.small_bounds(column + "[$i]") == (0, 1)
    ):
        return []
    base = spec.get("base", 1)

    def pair(u, v):
        return oracle.ask({n: 2, graph: [(base, base + 1)], column: [u, v]})

    rule = (pair(0, 0), pair(0, 1), pair(1, 1))
    # g(u,v)=u*v+b*(u+v)+c over F_2. Translating each bit by b
    # turns the gate into a product plus c. A linear gate loses all
    # information when the number of orders becomes even.
    if any(y not in (0, 1) for y in rule) or rule[1] != pair(1, 0) or rule[0] == rule[2]:
        return []
    model = EdgeOrders(graph, n, base, column, "", rule)
    rng = Random(seed)

    def probes():
        for m in range(3, min(hi, 6) + 1):
            for trial in range(5):
                links = [
                    (base + (0 if trial == 0 else j - 1 if trial == 1 else rng.randrange(j)), base + j)
                    for j in range(1, m)
                ]
                yield {n: m, graph: links, column: rng.choices((0, 1), k=m)}

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class CoupledDegrees(TreeFactors):
    scale: int
    vertex: tuple
    interaction: tuple
    mod: int

    def describe(self):
        return {"aggregation": "edge cover with coupled degrees", **asdict(self)}

    def evaluate(self, x):
        from math import prod

        edges = self.edges(x)
        total = 0
        for mask in range(1 << len(edges)):
            degree = [0] * x[self.vertices]
            for j, (u, v) in enumerate(edges):
                if mask >> j & 1:
                    degree[u] += 1
                    degree[v] += 1
            if not all(1 <= d <= len(self.vertex) for d in degree):
                continue
            val = prod(self.vertex[d - 1] for d in degree)
            for j, (u, v) in enumerate(edges):
                if not mask >> j & 1:
                    val = val * self.interaction[degree[u] - 1][degree[v] - 1] % self.mod
            total += val
        return self.scale * total % self.mod

    def bounded_evaluate(self, x):
        if x[self.vertices] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.vertices]["max"]
        d = len(self.vertex)
        if n < 1 << 29:
            yield Plan(
                "degree-coupling",
                "O(N D²)",
                n * (7 * d * d + 7 * d),
                n * (d + 1),
                s.input_bytes() + (120 + 4 * d) * n + 65536,
                "modint",
                (
                    "edge cover",
                    "zero vertex weights above the observed degree bound",
                    "omitted edges couple the two selected degrees",
                ),
            )

    def cpp(self, plan):
        from reroot import initializer

        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            {self.traversal()}
            constexpr int d={len(self.vertex)};
            constexpr int weight[d]={initializer(self.vertex)};
            constexpr int link[d][d]={initializer(self.interaction)};
            vector<array<Mint,d>> skip(n);
            vector<Mint> take(n);
            for(int v:views::reverse(order)){{
                // 頂点の次数を先に固定し、選んだ子辺の本数を数える。
                for(int t=0;t<d;++t){{
                    array<Mint,d+1> ways{{1}};
                    for(int u:g[v])if(parent[u]==v){{
                        Mint free=0;
                        for(int j=0;j<d;++j)free+=skip[u][j]*link[t][j];
                        for(int i=t+1;i>0;--i)ways[i]=ways[i]*free+ways[i-1]*take[u];
                        ways[0]*=free;
                    }}
                    // 親辺を選ばない場合だけ、親の側でこの頂点の次数が必要になる。
                    skip[v][t]=ways[t+1]*weight[t];
                    take[v]+=ways[t]*weight[t];
                }}
            }}
            return (accumulate(skip[0].begin(),skip[0].end(),Mint(0))*{self.scale}).val();
        }}"""


def coupled_degrees(s, oracle, seed, log, name, n, base, upper, mod):
    from identify import identify
    from state_summary import samples

    def query(pairs):
        obj = {n: len(pairs) + 1, name: [(base + u, base + v) for u, v in pairs]}
        return oracle.ask(obj)

    # Every leaf must use its only edge. A star reveals the weight of
    # its center with no contributions from omitted edges.
    scale = query([(0, 1)])
    if not scale:
        return []
    inv = pow(scale, -1, mod)
    w = [0, 1]
    for i in range(2, min(8, upper)):
        w.append(query([(0, j + 1) for j in range(i)]) * inv % mod)
    degree = max(i for i, v in enumerate(w) if v)
    if not (2 * degree + 2 <= upper and degree + 2 < len(w) and all(w[1 : degree + 1])):
        return []
    # On two joined stars the central edge is the sole undecided edge.
    # Subtract its selected contribution to measure the pair interaction.
    pair = [[0] * degree for _ in range(degree)]
    for i in range(1, degree + 1):
        for j in range(1, i + 1):
            links = [(0, 1)] + [(0, 2 + t) for t in range(i)] + [(1, 2 + i + t) for t in range(j)]
            value = query(links) * inv - w[i + 1] * w[j + 1]
            pair[i - 1][j - 1] = pair[j - 1][i - 1] = value * pow(w[i] * w[j], -1, mod) % mod
    model = CoupledDegrees(
        name, n, base, "", "", scale, tuple(w[1 : degree + 1]), tuple(map(tuple, pair)), mod
    )
    return identify(s, oracle, [model], samples(s, seed, 28), log)


@dataclass(frozen=True)
class TourLoads:
    parent: str
    requests: str
    source: str
    target: str
    bound: str
    base: int
    degree: int
    normal: int
    inverted: int
    unit: int
    mod: int

    def describe(self):
        return dict(operator="ordered tours with residual capacity", **asdict(self))

    def evaluate(self, x):
        n = len(x[self.parent]) + 1
        children = [[] for _ in range(n)]
        for i, v in enumerate(x[self.parent], 1):
            children[v - self.base].append(i)
        total = 0
        for choice in itertools.product(*(itertools.permutations(c) for c in children)):
            visits = [[] for _ in range(n)]
            clock = itertools.count()

            def tour(u, choice=choice, visits=visits, clock=clock):
                visits[u].append(next(clock))
                for v in choice[u]:
                    tour(v)
                    visits[u].append(next(clock))

            tour(0)
            loads = [0] * (2 * n)
            for row in x[self.requests]:
                start = visits[row[self.source] - self.base]
                end = visits[row[self.target] - self.base]
                j = next((j for j in end if j > start[0]), None)
                if j is None:
                    break
                i = max(i for i in start if i < j)
                loads[i] += self.unit
                loads[j] -= self.unit
            else:
                if max(itertools.accumulate(loads)) <= x[self.bound]:
                    weight = 1
                    for c in choice:
                        for a, b in itertools.combinations(c, 2):
                            weight = weight * (self.normal if a < b else self.inverted) % self.mod
                    total += weight
        return total % self.mod

    def bounded_evaluate(self, x):
        if len(x[self.parent]) <= 8 and len(x[self.requests]) <= 100:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.parent]["length"]]["max"]
        m = s.fields[s.fields[self.requests]["length"]]["max"]
        k = min(m, s.fields[self.bound]["max"] // self.unit)
        levels = n.bit_length()
        d = self.degree
        if max(m, n) > 1 << 27 or s.fields[self.bound]["max"] >= 1 << 31:
            return
        yield Plan(
            "tour-loads",
            "O((N+M) log N + N K 2^D)",
            (n + m) * levels * 8 + n * (k + 1) * (9 + (1 << d) * 6) + n * d * d * (1 << d),
            n * (k + levels + d + 6),
            s.input_bytes() + n * (4 * k + levels * 4 + d * 8 + 176) + 65536,
            "modint",
            ("each edge traversed in both directions", "additive loads", "bounded branching"),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        return Template(Path(__file__).with_name("tour_loads.cpp.in").read_text()).substitute(asdict(self))


def infer_tour_loads(s, oracle, seed, log):
    from identify import identify, valid_probe

    if s.kind != "modular" or s.domain.cases or len(s.fields) != 5 or s.conditional:
        return []
    tree = next((r for r in s.domain.structural if r.get("max_children")), None)
    pair = next((r for r in s.domain.structural if r["kind"] == "unequal"), None)
    if not tree or not pair or len(s.domain.constraints) != 4 or not 2 <= tree["max_children"] <= 4:
        return []
    p, e = tree["array"], pair["array"]
    n, m = s.fields[p]["length"], s.fields[e]["length"]
    if n == m:
        return []
    (k,) = s.fields.keys() - {n, m, p, e}
    if s.fields[k]["type"] not in ("int", "int64") or s.fields[k]["min"] < 0:
        return []
    a, b = pair["left"], pair["right"]
    base = tree["base"]
    cols = s.fields[e]["element"]["fields"]
    if set(cols) != {a, b} or set(s.fields[e]) != {"type", "length", "element"}:
        return []
    for label in (a, b):
        ref = e + "[*]." + label
        bound = {"kind": "bound", "left": ref, "right": n}
        if base == 0:
            bound["coeff"] = [0, 1, -1, 1]
        if cols[label]["min"] != base or bound not in s.domain.constraints:
            return []
    lo, hi = s.small_bounds(n)
    x, y = s.small_bounds(k)
    if (
        lo != 2
        or not 5 <= hi <= 9
        or s.small_bounds(m)[0] != 1
        or not 3 <= s.small_bounds(m)[1] <= 14
        or x > 1
        or y < 3
    ):
        return []

    def sample(par, edges, limit):
        return {
            n: len(par) + 1,
            m: len(edges),
            k: limit,
            p: [i + base for i in par],
            e: [{a: i + base, b: j + base} for i, j in edges],
        }

    # A single forced sibling order isolates its multiplicative weight.
    def ask(par, edges, limit):
        obj = sample(par, edges, limit)
        return oracle.ask(obj) if valid_probe(s, obj) else None

    unit = next((j for j in range(1, min(y, 8) + 1) if ask([0], [(0, 1)], j) == 1), None)
    if unit is None or 2 * unit > y:
        return []
    weights = [ask([0, 0], [order], unit) for order in ((1, 2), (2, 1))]
    if None in weights or not any(weights):
        return []
    model = TourLoads(p, e, a, b, k, base, tree["max_children"], *weights, unit, s.output["modulus"])

    def probes():
        for t in (unit, 2 * unit):
            for edges in (
                [(1, 3), (4, 2)],
                [(0, 2), (1, 3)],
                [(3, 4), (4, 3)],
                [(3, 2), (4, 0)],
                [(4, 3), (4, 3)],
            ):
                yield sample([0, 0, 1, 1], edges, t)
                yield sample([0, 0, 1, 1], [(j, i) for i, j in edges], t)
        rng = Random(seed)
        for j in range(22):
            yield s.draw(rng, j)

    return identify(s, oracle, [model], (x for x in probes() if valid_probe(s, x)), log, audit=32)
