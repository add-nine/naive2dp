"""Linear statistics of labelled trees with a prescribed outdegree sequence."""

from dataclasses import asdict, dataclass
from math import factorial

from identify import consistent, valid_probe
from indexed import Plan
from linear_fit import ObservedSystem, back_substitute
from series_product import prime


def moments(degrees, p):
    # Pruefer multiplicities: d(root)-1, d(other). Pick a vertex,
    # cut out its subtree, and view it as a leaf in the outside tree.
    n = len(degrees)
    if not degrees[0]:
        return (0,) * 7
    norm = degrees[0]
    for d in degrees:
        norm = norm * pow(factorial(d), -1, p) % p
    all_trees = factorial(n - 2) * norm % p
    row = [all_trees, all_trees * degrees.count(0), all_trees * degrees[0]]
    for order in (degrees[:0:-1], degrees[1:]):
        ways = {(0, 0): 1}
        count = total = 0
        for d in order:
            if d:
                for (k, s), v in ways.items():
                    if k - s == d:
                        t = d * v * norm * factorial(k - 1) * factorial(n - k - 2)
                        count += t
                        total += k * t
            for (k, s), v in list(ways.items()):
                key = k + 1, s + d
                ways[key] = ways.get(key, 0) + v
        row.extend([count, total])
    return tuple(v % p for v in row)


@dataclass(frozen=True)
class DegreeMoments:
    size: str
    field: str
    mod: int
    coeff: tuple

    def describe(self):
        return dict(topology="degree sequence", operator="marked rooted subtree", **asdict(self))

    def evaluate(self, x):
        return sum(u * v for u, v in zip(self.coeff, moments(x[self.field], self.mod))) % self.mod

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 24:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        if n >= self.mod:
            return
        scans = sum(any(self.coeff[i : i + 2]) for i in (3, 5))
        cells = n * n + 2 * n + 2 if scans else 2 * n + 2
        yield Plan(
            "degree-moments",
            "O(N^3)" if scans else "O(N)",
            scans * n * n * (n + 12) + 100 * n,
            cells,
            s.input_bytes() + 4 * cells + 65536,
            "modint",
            (
                "the array gives outdegrees of a labelled tree rooted at the first vertex",
                "the output is linear in leaf, root and extremal-subtree statistics",
            ),
        )

    def cpp(self, plan):
        from recurrence import weighted_sum

        a, b, c, *rest = self.coeff
        simple = weighted_sum(
            [(v, t) for v, t in zip((a, b, c), ("Mint(1)", "Mint(leaves)", "Mint(d[0])")) if v], self.mod
        )
        scans = ""
        for j in (0, 2):
            u, v = rest[j : j + 2]
            if not (u or v):
                continue
            term = weighted_sum([(w, t) for w, t in ((u, "Mint(1)"), (v, "Mint(k)")) if w], self.mod)
            loop = "int i=1;i<n;++i" if j else "int i=n-1;i>0;--i"
            scans += f"""
            {{
                // 既に見た頂点から子孫を選び、頂点数と出次数の和を記録する。
                vector dp(n,vector<Mint>(n));
                dp[0][0]=1;
                int seen=0;
                for({loop}){{
                    int degree=d[i];
                    if(degree>0){{
                        // 部分木を一つの葉に縮め、内側と外側の木の個数を掛ける。
                        for(int k=degree;k<=seen;++k)
                            ans+=({term})*degree*dp[k][k-degree]*fact[k-1]*fact[n-k-2];
                    }}
                    for(int k=seen;k>=0;--k)
                        for(int sum=0;sum+degree<n;++sum)dp[k+1][sum+degree]+=dp[k][sum];
                    ++seen;
                }}
            }}
            """
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.size};
            const auto& d=x.{self.field};
            if(d[0]==0)return 0;
            vector<Mint> fact(n,1),inv(n);
            for(int i=1;i<n;++i)fact[i]=fact[i-1]*i;
            inv[n-1]=fact[n-1].inv();
            for(int i=n-1;i>=1;--i)inv[i-1]=inv[i]*i;
            // 根だけは Prüfer 列での出現回数が出次数より 1 少ない。
            Mint scale=d[0];
            int leaves=0;
            for(int t:d){{
                scale*=inv[t];
                leaves+=t==0;
            }}
            Mint ans=({simple})*fact[n-2];
            {scans}
            return (ans*scale).val();
        }}"""


def infer_degrees(s, oracle, log):
    if s.kind != "modular" or s.domain.cases or len(s.domain.constraints) != 1 or len(s.fields) != 2:
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "size_sum" or rule["offset"] != -1:
        return []
    n, key = rule["target"], rule["array"]
    lo, hi = s.small_bounds(n)
    p = s.output["modulus"]
    if not (
        2 <= s.fields[n]["min"] <= lo <= 3
        and 5 <= hi <= 24
        and s.fields[key]["element"]["min"] == 0
        and s.fields[n]["max"] < p
        and prime(p)
    ):
        return []
    system = ObservedSystem(7, p)
    for size in range(lo, min(hi, 8) + 1):

        def compositions(total, slots):
            if slots == 1:
                yield [total]
            else:
                for i in range(total + 1):
                    for tail in compositions(total - i, slots - 1):
                        yield [i] + tail

        for row in compositions(size - 2, size):
            row[0] += 1
            x = {n: size, key: row}
            if not valid_probe(s, x):
                continue
            features = moments(row, p)
            if system.predict(features) is not None:
                continue
            system.add(features, oracle.ask(x), s.encode(x))
            if system.failure:
                return []
            if len(system.pivots) == system.width:
                coeff = back_substitute(system.pivots, p)
                model = DegreeMoments(n, key, p, coeff)
                if not any(coeff) or not consistent(s, oracle, [model]):
                    return []
                log("identify", model=model.describe(), probes=system.width)
                return [model]
    return []
