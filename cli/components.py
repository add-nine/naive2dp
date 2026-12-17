"""Split weighted edge selections at a distinguished connected component."""

from dataclasses import asdict, dataclass, replace
from math import gcd

from choices import columns, make_rows, ref
from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from recurrence import weighted_sum
from state_summary import samples


@dataclass(frozen=True)
class Components:
    length: str
    field: str
    endpoints: tuple
    mod: int
    choices: int
    last: bool
    coefficients: tuple = ()

    def describe(self):
        return {
            "topology": "set partition",
            "summary": ["1", "size", "member", "size*member"],
            **asdict(self),
        }

    def rows(self, x):
        n = x[self.length]
        source = n - 1 if self.last else 0
        edges = [(e[self.endpoints[0]] - 1, e[self.endpoints[1]] - 1) for e in x[self.field]]
        rows = [[0] * 4 for _ in range(n)]
        # Enumerate edge sets directly in the interpreter, including loops,
        # parallel edges and out-of-graph endpoints on the small domain.
        for s in range(1 << len(edges)):
            ids = list(range(n))
            for i, (a, b) in enumerate(edges):
                if s >> i & 1 and 0 <= a < n and 0 <= b < n:
                    ids = [ids[a] if v == ids[b] else v for v in ids]
            size = ids.count(ids[source])
            ways = pow(self.choices - 1, s.bit_count(), self.mod)
            for v, row in enumerate(rows):
                row[0] += ways
                row[1] += ways * size
                if ids[v] == ids[source]:
                    row[2] += ways
                    row[3] += ways * size
        return rows[:source] + rows[source + 1 :]

    def evaluate(self, x):
        return [
            sum(w * z for w, z in zip(self.coefficients, row, strict=True)) % self.mod for row in self.rows(x)
        ]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        m = schema.fields[schema.fields[self.field]["length"]]["max"]
        if n > 20 or m >= 2**31:
            return
        cells = 3 * (1 << n)
        yield Plan(
            "component-split",
            "O(3^(N-1) + N 2^N + M)",
            5 * 3 ** (n - 1) + cells * (n + 2) + 4 * m,
            cells,
            4 * cells + 32 * n,
            "modint",
        )

    def cpp(self, plan):
        a, b = self.endpoints
        terms = zip(self.coefficients, ("Mint(1)", "size", "member", "size*member"), strict=True)
        score = weighted_sum([(c, t) for c, t in terms if c], self.mod)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length},root={"n-1" if self.last else "0"},full=(1<<n)-1;
            vector<Mint> ways(full+1,1),connected(full+1),ans(n);
            // 両端が集合内にある辺の選び方を、部分集合ごとの積で集計する。
            for(auto e:x.{self.field}){{
                int mask=0;
                if(1<=e.{a} && e.{a}<=n && 1<=e.{b} && e.{b}<=n)
                    mask=(1<<(e.{a}-1))|(1<<(e.{b}-1));
                ways[mask]*={self.choices};
            }}
            Mint outside=ways[0];
            ways[0]=1;
            for(int i=0;i<n;++i)for(int s=0;s<=full;++s)
                if(s>>i&1)ways[s]*=ways[s^(1<<i)];
            // 根を含む成分が真部分集合になる場合を引き、残りの頂点の選択と組み合わせる。
            for(int s=1;s<=full;++s)if(s>>root&1){{
                connected[s]=ways[s];
                int rest=s^(1<<root);
                for(int t=rest;t;t=(t-1)&rest)connected[s]-=connected[s^t]*ways[t];
                Mint weight=connected[s]*ways[full^s]*outside;
                Mint size=popcount(unsigned(s));
                for(int i=0;i<n;++i){{
                    Mint member=(s>>i)&1;
                    ans[i]+=weight*({score});
                }}
            }}
            Answer result;
            for(int i=0;i<n;++i)if(i!=root)result.push_back(ans[i].val());
            return result;
        }}"""


def infer_components(schema, oracle, seed, log):
    if (
        schema.kind != "vector"
        or schema.output.get("offset") != -1
        or "modulus" not in schema.output
        or len(schema.fields) != 3
        or schema.domain.constraints
        or any(f.get("offset") for f in schema.fields.values())
    ):
        return []
    n = schema.output["length"]
    cols = columns(schema)
    if len(cols) != 2 or not all(c.attr and c.minimum >= 1 for c in cols):
        return []
    (m,) = schema.lengths
    if m == n or schema.fields[n]["min"] < 2 or schema.fields[n]["max"] > 20:
        return []
    if (
        not schema.small_bounds(n)[0] <= 4 <= schema.small_bounds(n)[1]
        or schema.small_bounds(m)[0] > 0
        or not 4 <= schema.small_bounds(m)[1] <= 11
    ):
        return []
    if any(schema.small_bounds(ref(c))[0] > 1 or schema.small_bounds(ref(c))[1] < 4 for c in cols):
        return []
    mod = schema.output["modulus"]

    def point(edges):
        return {n: 4, m: len(edges), **make_rows(cols, edges)}

    # Adding a loop leaves every component unchanged. Its response ratio
    # identifies the total weight of the choices for a single edge.
    data = []
    choices = None
    for edges in ([], [(1, 4)], [(1, 2)], [(4, 2)], [(1, 3), (3, 4)], [(1, 2), (2, 3), (3, 4)]):
        x = point(edges)
        y = oracle.ask(x)
        data.append((x, y))
        if choices is None:
            other = oracle.ask(point(edges + [(2, 2)]))
            choices = next(
                (b * pow(a, -1, mod) % mod for a, b in zip(y, other, strict=True) if gcd(a, mod) == 1), None
            )
    if not choices or choices == 1:
        return []
    models = []
    for last in (False, True):
        model = Components(n, cols[0].array, tuple(c.attr for c in cols), mod, choices, last)
        rows = [[*row, v] for x, y in data for row, v in zip(model.rows(x), y, strict=True)]
        w = solve_mod(rows, mod)
        if w and any(w[2:]):
            models.append(replace(model, coefficients=w))
    return identify(schema, oracle, models, samples(schema, seed), log)
