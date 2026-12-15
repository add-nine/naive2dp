"""Recover polynomial transitions and transfers across equal-value runs."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement, pairwise
from random import Random

from choices import columns, ref
from identify import identify
from indexed import Plan
from recurrence import weighted_sum
from state_summary import samples, solve_mod


@dataclass(frozen=True)
class Insertion:
    length: str
    field: str
    degree: str
    mod: int
    weights: tuple

    def describe(self):
        return {
            "topology": "grouped scan",
            "summary": ["rank", "multiplicity"],
            "features": ["1", "processed", "degree", "equal"],
            **asdict(self),
        }

    def evaluate(self, x):
        dp = [1]
        count = 0
        for _, freq in sorted(Counter(x[self.field]).items()):
            for same in range(freq):
                after = [0] * (len(dp) + 1)
                for j, v in enumerate(dp):
                    for shift in (0, 1):
                        w = self.weights[4 * shift : 4 * shift + 4]
                        factor = sum(a * b for a, b in zip(w, (1, count, j, same), strict=True))
                        after[j + shift] = (after[j + shift] + factor * v) % self.mod
                dp = after
                count += 1
        k = x[self.degree]
        return dp[k] if k < len(dp) else 0

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        k = min(n, schema.fields[self.degree]["max"])
        if n < 2**30 and max(min(w, self.mod - w) for w in self.weights) < 2**20:
            yield Plan(
                "multiplicity-insert",
                "O(N log(N+1) + N(K+1))",
                n * (n.bit_length() + 12 * (k + 1)),
                n + k + 1,
                8 * n + 4 * (k + 1),
                "modint",
            )

    def cpp(self, plan):
        def expr(i):
            return weighted_sum(
                [
                    (w, t)
                    for w, t in zip(
                        self.weights[i : i + 4], ("1LL", "1LL*i", "1LL*j", "1LL*same"), strict=True
                    )
                    if w
                ],
                self.mod,
            )

        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.length};
            if(x.{self.degree}>n)return 0;
            int k=x.{self.degree};
            auto a=x.{self.field};
            sort(a.begin(),a.end());
            vector<Mint> dp(k+1);
            dp[0]=1;
            // 同じ値を何個処理したかと現在の次数から、挿入先の重みを求める。
            for(int i=0,same=0;i<n;++i){{
                if(!i || a[i]!=a[i-1])same=0;
                for(int j=min(k,i);j>=0;--j){{
                    if(j<k)dp[j+1]+=dp[j]*({expr(4)});
                    dp[j]*=({expr(0)});
                }}
                ++same;
            }}
            return dp[k].val();
        }}"""


def insertions(schema, oracle, n, col, k):
    low, high = schema.small_bounds(n)
    first, end = schema.small_bounds(ref(col))
    a, b = schema.small_bounds(k)
    mod = schema.output["modulus"]
    if low > 2 or high < 5 or end - first < 3 or a != 0 or b < 4 or schema.fields[k]["min"] < 0:
        return

    def row(values):
        probes = [{n: len(values), col.array: list(values), k: j} for j in range(len(values))]
        if not all(schema.domain.legal(x) for x in probes):
            return None
        return [oracle.ask(x) for x in probes]

    # Observe changes along covers of the multiset lattice. Reuse a row
    # across all extensions with the same prefix.
    # A point mass on an equal pair is a cheap filter for rank statistics.
    pair = row((first, first))
    if pair is None or sum(bool(v) for v in pair) != 1:
        return
    table = {(first,): [1]}
    equations = []
    for size in range(2, 6):
        for vs in combinations_with_replacement(range(first, first + 4), size):
            if vs[0] != first or any(v > u + 1 for u, v in pairwise(vs)):
                continue
            old = table[vs[:-1]]
            new = table[vs] = row(vs)
            if new is None:
                return
            same = vs.count(vs[-1]) - 1
            for j, y in enumerate(new):
                eq = []
                for t in (j, j - 1):
                    v = old[t] if 0 <= t < len(old) else 0
                    eq.extend((v, v * (size - 1), v * t, v * same))
                equations.append([*eq, y])
    weights = solve_mod(equations, mod)
    if weights and any(weights[4:]) and (weights[3] or weights[7]):
        yield Insertion(n, col.array, k, mod, weights)


@dataclass(frozen=True)
class Carry:
    length: str
    field: str
    mod: int
    radix: int
    sign: int

    def describe(self):
        return {"topology": "grouped scan", "summary": ["multiplicity", "carry"], **asdict(self)}

    def evaluate(self, x):
        freq = Counter(self.sign * v for v in x[self.field])
        dp = [1]

        def step(c):
            row = [0] * ((len(dp) - 1 + c) // self.radix + 1)
            for i, v in enumerate(dp):
                for j in range((i + c) // self.radix + 1):
                    row[j] = (row[j] + v) % self.mod
            return row

        prev = None
        for key, count in sorted(freq.items()):
            while prev is not None and key > prev + 1 and len(dp) > 1:
                dp = step(0)
                prev += 1
            dp = step(count)
            prev = key
        while len(dp) > 1:
            dp = step(0)
        return dp[0]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n < 2**30:
            yield Plan(
                "carry-suffix",
                "O(N log(N+1))",
                n * (n.bit_length() + 18),
                3 * n + 4,
                20 * n + 32,
                "modint",
                ("sum of maximum carries <= N/(radix-1)",),
            )

    def cpp(self, plan):
        compare = "less" if self.sign > 0 else "greater"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.field};
            sort(a.begin(),a.end(),{compare}<>());
            vector<Mint> dp{{1}};
            auto advance_level=[&](int count){{
                // 次の個数 j を作れる直前の状態は、ある下限以上の全て。
                for(int i=int(dp.size())-1;i>0;--i)dp[i-1]+=dp[i];
                int last=(int(dp.size())-1+count)/{self.radix};
                vector<Mint> next(last+1);
                for(int j=0;j<=last;++j)next[j]=dp[max(0,j*{self.radix}-count)];
                dp.swap(next);
            }};
            for(int i=0,j;i<ssize(a);i=j){{
                for(j=i+1;j<ssize(a) && a[j]==a[i];++j){{}}
                advance_level(j-i);
                // 繰り上がりが消えたら、次の値までの空白を飛ばす。
                for(int d=1;dp.size()>1 && (j==ssize(a) || ((__int128)a[j]-a[i])*{self.sign}>d);++d)
                    advance_level(0);
            }}
            return dp[0].val();
        }}"""


def carries(schema, oracle, n, col):
    a, b = schema.small_bounds(ref(col))
    low, hi = schema.small_bounds(n)
    if low > 1 or hi < 5 or b - a < 3:
        return
    # A repeated singleton first changes its answer at the transfer radix.
    for r in range(1, min(hi - 1, 6) + 1):
        x = {n: r, col.array: [a] * r}
        if not schema.domain.legal(x):
            return
        y = oracle.ask(x)
        if y != 1:
            if r >= 2 and y == 2:
                for sign in (1, -1):
                    yield Carry(n, col.array, schema.output["modulus"], r, sign)
            return


def infer_frequencies(schema, oracle, seed, log):
    if schema.kind != "modular" or schema.domain.structural or len(schema.lengths) != 1:
        return []
    cols = columns(schema)
    if len(cols) != 1 or cols[0].attr:
        return []
    c = cols[0]
    (n,) = schema.lengths
    if schema.small_bounds(n)[1] > 16:
        return []
    params = set(schema.fields) - {n, c.array}
    if not params:
        models = carries(schema, oracle, n, c)
    elif len(params) == 1 and schema.fields[k := next(iter(params))]["type"] in ("int", "int64"):
        models = insertions(schema, oracle, n, c, k)
    else:
        return []

    def probes():
        rng = Random(seed ^ 0x43A1)
        a, b = schema.small_bounds(ref(c))
        for x in samples(schema, seed, 48):
            if a < b and len(x[c.array]) >= 2 and not schema.domain.bounds.rows:
                x[c.array] = [rng.randint(a, min(a + 3, b)) for _ in x[c.array]]
                rng.shuffle(x[c.array])
            yield x

    return identify(schema, oracle, models, probes(), log)
