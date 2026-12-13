"""Quotient choice histories by counts of consumed equal symbols."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from math import factorial, prod
from random import Random

from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class Interleave:
    field: str
    limit: str
    alphabet: str
    cost: tuple
    mod: int

    def describe(self):
        return {
            "topology": "interleaving",
            "summary": "consumed counts",
            "operator": "pair costs",
            **asdict(self),
        }

    def evaluate(self, x):
        # Enumerate distinct next symbols in the remaining word. No mixed
        # radix packing or assumption that different histories share an index.
        @cache
        def visit(rest, budget):
            if not rest:
                return 1
            ans = 0
            for i, c in enumerate(rest):
                if c in rest[:i]:
                    continue
                fee = sum(self.cost[t][c] for t in rest[:i])
                if fee <= budget:
                    ans += visit(rest[:i] + rest[i + 1 :], budget - fee)
            return ans % self.mod if self.mod else ans

        return visit(tuple(self.alphabet.index(c) for c in x[self.field]), x[self.limit])

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        d = len(self.alphabet)
        if n > 256:
            return
        # The product of coordinate widths and the multinomial coefficient
        # both reach their maximum when the symbol counts are balanced.
        counts = [(n + i) // d for i in range(d)]
        if not self.mod and factorial(n) // prod(factorial(v) for v in counts) >= 2 ** (
            31 if schema.kind == "int" else 63
        ):
            return
        k = min(schema.fields[self.limit]["max"], n * (n - 1) // 2 * max(map(max, self.cost)))
        states = prod(v + 1 for v in counts)
        cells = states * (k + 1)
        if cells < 2**30:
            yield Plan(
                "count-lattice",
                "O(product(count+1) A (A+K))",
                states * d * (d + k + 2),
                cells,
                8 * cells + 16 * d * (n + 1),
            )

    def cpp(self, plan):
        d = len(self.alphabet)
        costs = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in self.cost)
        ids = "".join(f"id[{ord(c)}]={i};" for i, c in enumerate(self.alphabet))
        reduce = f"%{self.mod}" if self.mod else ""
        return f"""Answer solve(const Input& x){{
            constexpr int d={d},cost[d][d]={{{costs}}};
            const auto& s=x.{self.field};
            int n=s.size(),k=min<long long>(x.{self.limit},n*(n-1)/2*{max(map(max, self.cost))});
            int id[128]{{}};
            {ids}
            array<vector<int>,d> pos;
            vector<array<int,d>> before(n+1);
            for(int i=0;i<n;++i){{
                int c=id[int(s[i])];
                pos[c].push_back(i);
                before[i+1]=before[i];
                ++before[i+1][c];
            }}
            // 文字ごとの使用数を混合基数で一つの添字にする。
            int states=1;
            array<int,d> stride,used;
            for(int c=0;c<d;++c){{stride[c]=states;states*=1+pos[c].size();}}
            vector<long long> dp(states*(k+1));
            dp[0]=1;
            for(int i=0;i<states;++i){{
                for(int c=0;c<d;++c)used[c]=i/stride[c]%(1+pos[c].size());
                for(int c=0;c<d;++c)if(used[c]<ssize(pos[c])){{
                    // 次に使う文字の前に残っている各文字の費用を加える。
                    int p=pos[c][used[c]],fee=0;
                    for(int t=0;t<d;++t)fee+=max(0,before[p][t]-used[t])*cost[t][c];
                    for(int j=0;j+fee<=k;++j){{
                        auto& a=dp[(i+stride[c])*(k+1)+j+fee];
                        a=(a+dp[i*(k+1)+j]){reduce};
                    }}
                }}
            }}
            long long ans=0;
            for(int j=0;j<=k;++j)ans=(ans+dp[(states-1)*(k+1)+j]){reduce};
            return ans;
        }}"""


def infer_interleave(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64", "modular") or len(schema.fields) != 3 or schema.domain.constraints:
        return []
    words = [k for k, s in schema.fields.items() if s["type"] == "string"]
    if len(words) != 1:
        return []
    (field,) = words
    spec = schema.fields[field]
    n = spec["length"]
    low, hi = schema.small_bounds(n)
    alphabet = "".join(dict.fromkeys(spec["alphabet"]))
    if not 2 <= len(alphabet) <= 6 or not low <= 2 < hi <= 10 or spec.get("offset"):
        return []
    (limit,) = set(schema.fields) - {field, n}
    if schema.fields[limit]["type"] not in ("int", "int64") or schema.fields[limit]["min"] < 0:
        return []
    start, end = schema.small_bounds(limit)
    if start != 0 or end < 2 or schema.output.get("modulus", 3) <= 2:
        return []
    cost = [[0] * len(alphabet) for _ in alphabet]
    for i, j in product(range(len(alphabet)), repeat=2):
        s = alphabet[i] + alphabet[j]

        def ask(k, s=s):
            return oracle.ask({n: 2, field: s, limit: k})

        if i == j:
            if ask(end) != 1:
                return []
            continue
        if ask(end) != 2:
            return []
        for k in range(min(8, end) + 1):
            y = ask(k)
            if y == 2:
                cost[i][j] = k
                break
            if y != 1:
                return []
        else:
            return []
    if not any(map(any, cost)):
        return []
    model = Interleave(field, limit, alphabet, tuple(map(tuple, cost)), schema.output.get("modulus", 0))

    def probes():
        rng = Random(seed ^ 0x1331)
        for i in range(24):
            x = schema.draw(rng, i, size=3 + i % hi)
            x[limit] = rng.randint(0, min(end, 2 * x[n]))
            yield x

    return identify(schema, oracle, [model], probes(), log)
