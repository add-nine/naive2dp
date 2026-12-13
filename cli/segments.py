"""Recover hidden segment predicates by taking differences after merging neighbors."""

from dataclasses import asdict, dataclass
from functools import cache

from history import matches_observations
from indexed import Plan
from linear_fit import linear_cpp


@dataclass(frozen=True)
class SegmentSeries:
    field: str
    modulus: int
    rules: tuple
    slope: tuple
    witnesses: tuple

    def describe(self):
        return {"topology": "segment-residual", **asdict(self)}

    def rule(self, i):
        p, r = self.rules[i % len(self.rules)]
        return p + i * self.slope[0], r + i * self.slope[1]

    def evaluate(self, x):
        # Reference IR: extend by every possible final block. The generated
        # programs instead group starts by prefix residue.
        a = x[self.field]
        n = len(a)
        dp = [1] + [0] * n
        answer = 0
        for k in range(n):
            p, r = self.rule(k)
            nxt = [0] * (n + 1)
            for i in range(k, n):
                if not dp[i]:
                    continue
                s = 0
                for j in range(i, n):
                    s += a[j]
                    if s % p == r:
                        nxt[j + 1] = (nxt[j + 1] + dp[i]) % self.modulus
            dp = nxt
            answer += dp[n]
        return answer % self.modulus

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        if n >= 2**31 or not 1 < self.modulus <= 2**31 - 1:
            return
        bounds = (*self.rules, self.rule(n - 1))
        if any(not 0 <= r < p < 2**30 for p, r in bounds):
            return
        if self.slope == (0, 0):
            cells = sum(p for p, _ in self.rules) + len(self.rules) * 4
            ops = 12 * n * len(self.rules)
            yield Plan(
                "periodic-cuts",
                "O(N × phases)",
                ops,
                cells,
                8 * cells + schema.input_bytes(),
                "int64",
                ("repeating segment predicates",),
            )
        else:
            cells = 2 * (n + 1) + max(p for p, _ in bounds)
            yield Plan(
                "layered-cuts",
                "O(N²)",
                12 * n * n,
                cells,
                8 * cells + schema.input_bytes(),
                "int64",
                ("affine modulus and residue by segment index",),
            )

    def cpp(self, plan):
        start = f"""
        Answer solve(const Input& x){{
            constexpr long long mod={self.modulus};
            const auto& a=x.{self.field};
        """
        if plan.schedule == "periodic-cuts":

            def column(j):
                return ", ".join(str(pair[j]) for pair in self.rules)

            return (
                start
                + f"""
            constexpr int phases={len(self.rules)};
            constexpr int p[]={{{column(0)}}},r[]={{{column(1)}}};
            array<vector<long long>,phases> count;
            array<int,phases> sum{{}};
            array<long long,phases> ways{{}};
            for(int i=0;i<phases;++i)count[i].resize(p[i]);
            count[0][0]=1;
            for(long long v:a){{
                // すべての区間を一要素以上にするため、集計してから開始位置を加える。
                for(int i=0;i<phases;++i){{
                    sum[i]=(sum[i]+v%p[i]+p[i])%p[i];
                    ways[(i+1)%phases]=count[i][(sum[i]+p[i]-r[i])%p[i]];
                }}
                for(int i=0;i<phases;++i){{
                    auto& w=count[i][sum[i]];
                    w=(w+ways[i])%mod;
                }}
            }}
            return accumulate(ways.begin(),ways.end(),0LL)%mod;
        }}
        """
            )

        def expression(j):
            return linear_cpp((self.rules[0][j], self.slope[j]), ("1", "k"))

        return (
            start
            + f"""
            const int n=a.size();
            vector<long long> dp(n+1),next(n+1);
            dp[0]=1;
            long long ans=0;
            for(int k=0;k<n;++k){{
                // k 個の区間を作った後、次の区間の開始位置を累積和の余りでまとめる。
                int p={expression(0)}, r={expression(1)};
                vector<long long> count(p);
                int sum=0;
                for(int i=0;i<n;++i){{
                    count[sum]=(count[sum]+dp[i])%mod;
                    sum=(sum+static_cast<long long>(a[i])%p+p)%p;
                    next[i+1]=count[(sum+p-r)%p];
                }}
                next[0]=0;
                dp.swap(next);
                ans=(ans+dp[n])%mod;
            }}
            return ans;
        }}
        """
        )


def infer_segments(schema, oracle, log):
    if (
        schema.kind != "modular"
        or len(schema.fields) != 2
        or len(schema.lengths) != 1
        or schema.shifted
        or schema.domain.constraints
    ):
        return []
    n = next(iter(schema.lengths))
    field = next(k for k in schema.fields if k != n)
    spec = schema.fields[field]
    if spec["type"] != "array" or spec["element"]["type"] not in ("int", "int64"):
        return []
    low, high = schema.small_bounds(n)
    lo, hi = schema.small_bounds(field + "[$i]")
    if low != 1 or not 4 <= high <= 64 or schema.fields[n]["min"] != 1:
        return []
    mod = schema.output["modulus"]
    witnesses = []
    start = max(0, lo)
    if hi < start + 8:
        return []

    @cache
    def residual(k, word):
        if not k:
            return oracle.ask({n: len(word), field: list(word)})
        # Every partition of (v,a,...) either cuts just after v, or corresponds
        # to a partition of (v+a,...). A valid singleton v exposes layer k.
        v = witnesses[k - 1]
        return (residual(k - 1, (v, *word)) - residual(k - 1, (v + word[0], *word[1:]))) % mod

    rules = []
    for k in range(4):
        accepted = []
        for s in range(start, min(hi - sum(witnesses) + 1, start + 24)):
            value = residual(k, (s,))
            if value not in (0, 1):
                return []
            if value:
                accepted.append(s)
                if len(accepted) == 3:
                    break
        if len(accepted) != 3:
            return []
        a, b, c = accepted
        p = b - a
        if c - b != p or a - start >= p:
            return []
        witnesses.append(a)
        rules.append((p, a % p))

    if rules[:2] == rules[2:]:
        pattern = rules[:1] if rules[0] == rules[1] else rules[:2]
        slope = (0, 0)
    else:
        pattern = rules[:1]
        slope = tuple(b - a for a, b in zip(*rules[:2], strict=True))
    model = SegmentSeries(field, mod, tuple(pattern), slope, tuple(witnesses))
    if any(model.rule(k) != rule for k, rule in enumerate(rules)) or not list(model.plans(schema)):
        return []
    # Actively hit accepted and adjacent rejected blocks at greater depth.
    for shift in (0, 1):
        values = []
        for k in range(min(8, high)):
            p, r = model.rule(k)
            v = start + (r - start) % p + (shift and k % 2)
            if v > hi:
                break
            values.append(v)
        if values:
            oracle.ask({n: len(values), field: values})
    if not matches_observations(schema, model, oracle):
        return []
    log("segment-residual", witnesses=witnesses, rules=rules)
    return [model]
