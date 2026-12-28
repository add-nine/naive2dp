"""Simple edge lists with a fixed vertex base and checked topology."""

import itertools
from dataclasses import asdict, dataclass
from graphlib import CycleError, TopologicalSorter

from contract import require
from contract import vertices as vertex_count
from indexed import Plan


def graph_ok(spec, obj, edges):
    n, base = vertex_count(spec, obj), spec.get("base", 1)
    if spec["type"] == "tree":
        if len(edges) != n - 1:
            return False
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for u, v in edges:
            if not (base <= u < n + base and base <= v < n + base):
                return False
            a, b = root(u - base), root(v - base)
            if a == b:
                return False
            parent[b] = a
        return True
    if len(edges) != obj[spec["edges"]] or len(set(edges)) != len(edges):
        return False
    order = TopologicalSorter()
    for u, v in edges:
        if not (base <= u < n + base and base <= v < n + base):
            return False
        order.add(v, u)
    try:
        order.prepare()
    except CycleError:
        return False
    return True


def make_edges(spec, obj, rng, trial):
    n, base = vertex_count(spec, obj), spec.get("base", 1)
    order = list(range(base, base + n))
    if trial > 1:
        rng.shuffle(order)
    if spec["type"] == "tree":
        return [
            (order[i - 1 if trial == 0 else 0 if trial == 1 else rng.randrange(i)], order[i])
            for i in range(1, n)
        ]
    m = obj[spec["edges"]]
    require(m <= n * (n - 1) // 2, "infeasible number of DAG edges")
    if trial < 2 or 4 * m > n * (n - 1):
        pairs = ((order[i], order[i + d]) for d in range(1, n) for i in range(n - d))
        return list(itertools.islice(pairs, m))
    edges = set()
    while len(edges) < m:
        a, b = sorted(rng.sample(range(n), 2))
        edges.add((order[a], order[b]))
    return sorted(edges)


@dataclass(frozen=True)
class GraphFold:
    name: str
    vertices: str
    base: int
    operation: str
    modulus: int = 0
    source: int = 0
    target: int = -1

    def describe(self):
        return {"topology": "dag" if self.operation in ("longest", "paths") else "tree", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.vertices]["max"]
        if self.operation in ("longest", "paths"):
            key = schema.fields[self.name]["edges"]
            m = schema.fields[key]["max"]
            count = (schema.domain.cases or {}).get("max", 1)
            size = schema.domain.total.get(self.vertices, n * count) + schema.domain.total.get(key, m * count)
            paths = self.operation == "paths"
            yield Plan(
                "dag-paths" if paths else "topological",
                "O(N+M)",
                size * 5,
                5 * n + 2 * m,
                schema.input_bytes() + 96 * n + 16 * m + 65536,
                "modint" if paths else "int",
            )
        else:
            yield Plan("tree-convolution", "O(N^2)", 4 * n * n, 6 * n, 192 * n, "int64")

    def evaluate(self, obj):
        n = obj[self.vertices]
        edges = [(u - self.base, v - self.base) for u, v in obj[self.name]]
        if self.operation == "paths":
            row = [0] * n
            row[self.source] = 1
            total = row[self.target]
            for _ in range(min(n - 1, len(edges))):
                dest = [0] * n
                for u, v in edges:
                    dest[v] = (dest[v] + row[u]) % self.modulus
                total += dest[self.target]
                row = dest
                if not any(row):
                    break
            return total % self.modulus
        if self.operation == "longest":
            # Bellman relaxation on the small DAG, independent of the generated schedule.
            lengths = [0] * n
            for _ in range(n):
                for u, v in edges:
                    lengths[v] = max(lengths[v], lengths[u] + 1)
            return max(lengths)
        require(n <= 20, "limit the small tree domain to 20 vertices")
        ans = [0] * n
        for mask in range(1, 1 << n):
            links = sum(((mask >> u) & (mask >> v) & 1) for u, v in edges)
            k = mask.bit_count() - links
            ans[k - 1] += 1
        return [v % self.modulus for v in ans]

    def cpp(self, plan):
        head = f"""Answer solve(const Input& x){{
            int n = x.{self.vertices};
            vector<vector<int>> children(n);
            vector<int> degree(n);
            for(auto [u,v]:x.{self.name}){{
                u-={self.base}; v-={self.base};
                children[u].push_back(v);
        """
        if self.operation in ("longest", "paths"):
            include = init = ""
            value = "int"
            relax = "distance[u]=max(distance[u],distance[v]+1);"
            result = "*max_element(distance.begin(),distance.end())"
            if self.operation == "paths":
                include = "#include <atcoder/modint>\n"
                value = f"atcoder::static_modint<{self.modulus}>"
                init = f"distance[{'0' if self.source == 0 else 'n-1'}]=1;"
                relax = "distance[u]+=distance[v];"
                result = f"distance[{'0' if self.target == 0 else 'n-1'}].val()"
            return (
                include
                + head
                + f"""
                ++degree[v];
            }}
            // すべての先行頂点からの更新を終えた頂点を処理する。
            vector<{value}> distance(n);
            {init}
            queue<int> ready;
            for(int v=0;v<n;++v)if(degree[v]==0)ready.push(v);
            while(!ready.empty()){{
                int v=ready.front(); ready.pop();
                for(int u:children[v]){{
                    {relax}
                    if(!--degree[u])ready.push(u);
                }}
            }}
            return {result};
        }}
"""
            )
        return (
            head
            + """
                children[v].push_back(u);
            }
            // 根からの訪問順を反転して、子の表を先に作る。
            vector<int> order{0},parent(n,-1);
            for(int i=0;i<n;++i){
                int v=order[i];
                for(int u:children[v])if(u!=parent[v]){parent[u]=v;order.push_back(u);}
            }
            using Table=vector<array<long long,2>>;
            vector<Table> dp(n);
            constexpr long long mod=MODULUS;
            for(int i=n-1;i>=0;--i){
                int v=order[i];
                Table cur{{1,0},{0,1}};
                for(int u:children[v])if(u!=parent[v]){
                    // 両端を選んだ辺は、二つの成分を一つに結ぶ。
                    Table next(cur.size()+dp[u].size()-1);
                    for(int a=0;a<(int)cur.size();++a)for(int b=0;b<(int)dp[u].size();++b)
                        for(int p=0;p<2;++p)for(int q=0;q<2;++q){
                            if(!cur[a][p] || !dp[u][b][q])continue;
                            auto& dest=next[a+b-p*q][p];
                            dest=(dest+cur[a][p]*dp[u][b][q])%mod;
                        }
                    cur.swap(next);
                    Table().swap(dp[u]);
                }
                dp[v]=move(cur);
            }
            Answer answer;
            for(int k=1;k<=n;++k)answer.push_back((dp[0][k][0]+dp[0][k][1])%mod);
            return answer;
        }
""".replace("MODULUS", str(self.modulus))
        )


def graph_models(schema):
    for key, spec in schema.fields.items():
        if spec["type"] == "dag" and schema.kind == "modular" and schema.output["modulus"] < 2**31:
            for a, b in ((0, -1), (-1, 0)):
                yield GraphFold(
                    key, spec["vertices"], spec.get("base", 1), "paths", schema.output["modulus"], a, b
                )
        if spec["type"] == "dag" and schema.kind in ("int", "int64"):
            yield GraphFold(key, spec["vertices"], spec.get("base", 1), "longest")
        if (
            spec["type"] == "tree"
            and schema.kind == "vector"
            and schema.output["length"] == spec["vertices"]
            and schema.output.get("modulus")
        ):
            yield GraphFold(
                key, spec["vertices"], spec.get("base", 1), "components", schema.output["modulus"]
            )
