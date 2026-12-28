"""Measure run costs, then distinguish local permutations from nested overwrites."""

from dataclasses import asdict, dataclass
from itertools import pairwise
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import fit_integer
from route_fold import valid


@dataclass(frozen=True)
class Rearrange:
    length: str
    field: str
    base: int
    unit: int
    change: int
    swap: int

    def describe(self):
        return {"topology": "ordered labels", "operator": "permuted-runs", **asdict(self)}

    def evaluate(self, x):
        # Interpret as arbitrary adjacent swaps, charging an inversion
        # whenever a still unused earlier index is skipped.
        w = x[self.field]
        n = len(w)
        dp = [{} for _ in range(1 << n)]
        dp[0][None] = self.base + self.unit * n
        for mask, f in enumerate(dp):
            for i, c in enumerate(w):
                if mask >> i & 1:
                    continue
                skipped = i - (mask & ((1 << i) - 1)).bit_count()
                y = min(v + self.change * (b != c) for b, v in f.items()) + self.swap * skipped
                target = dp[mask | 1 << i]
                target[c] = min(y, target.get(c, y))
        return min(dp[-1].values())

    def bounded_evaluate(self, x):
        if x[self.length] <= 11:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        total = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        if abs(self.base) + n * (abs(self.unit) + self.change + self.swap) >= 1 << 61:
            return
        yield Plan("run-tiles", "O(N)", total * 16, 2 * n + 2, s.input_bytes() + 16 * n + 65536)

    def cpp(self, plan):
        # A connected inversion block of length b costs at least b-1
        # swaps. If the result has 3+ runs, reverting it adds at most b-1
        # boundaries. The only tight 2-run exception longer than a pair is
        # an alternating quartet; one swap there saves just as much.
        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            int n=x.{self.length};
            constexpr long long change={self.change},swap_cost={self.swap},inf=1LL<<62;
            vector<array<long long,2>> best(n+1,{{inf,inf}});
            best[0][0]={self.base}LL+{self.unit}LL*n;
            // 末尾の 2 要素を交換したかで、次の要素の直前にある値が決まる。
            for(int i=0;i<n;++i)for(int t=0;t<2;++t){{
                long long v=best[i][t];
                if(v==inf)continue;
                auto extend=[&](int j){{return v+(i&&a[i-1-t]==a[j]?0:change);}};
                best[i+1][0]=min(best[i+1][0],extend(i));
                if(i+1<n)best[i+2][1]=min(best[i+2][1],extend(i+1)+swap_cost+(a[i]!=a[i+1]?change:0));
            }}
            return min(best[n][0],best[n][1]);
        }}"""


@dataclass(frozen=True)
class Strokes:
    length: str
    field: str
    prices: str
    unit: int
    start: int
    weight: int
    circular: bool

    def describe(self):
        return {"topology": "ordered labels", "operator": "nested-runs", **asdict(self)}

    def evaluate(self, x):
        w = x[self.field]
        n = len(w)
        dp = [None] * (1 << n)
        dp[0] = 0
        for mask, v in enumerate(dp):
            if v is None:
                continue
            for i in range(n):
                label = 0
                key = mask
                for length in range(1, 1 + (n if self.circular else n - i)):
                    j = (i + length - 1) % n
                    if key >> j & 1:
                        continue
                    if label and w[j] != label:
                        break
                    key |= 1 << j
                    label = w[j]
                    score = v + self.start + self.unit * length + self.weight * x[self.prices][label - 1]
                    if dp[key] is None or score < dp[key]:
                        dp[key] = score
        return dp[-1]

    def bounded_evaluate(self, x):
        if x[self.length] <= 11:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if (
            n * (self.start + self.weight * s.fields[self.prices]["element"]["max"] + self.unit * n)
            >= 1 << 61
        ):
            return
        yield Plan(
            "nested-runs",
            "O(N^3)",
            n**3 * 3,
            n * (n + 1),
            s.input_bytes() + 8 * n * (n + 1) + 128 * n + 65536,
        )

    def cpp(self, plan):
        result = "*min_element(dp[n].begin(),dp[n].end())" if self.circular else "dp[n][0]"
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.length};
            const auto& a=x.{self.field};
            vector dp(n+1,vector<long long>(n));
            // 左端を単独で処理するか、同じ値の位置まで操作を延長する。
            for(int len=1;len<=n;++len)for(int i=0;i<{"n" if self.circular else "n-len+1"};++i){{
                auto& best=dp[len][i];
                int next=(i+1)%n;
                best={self.start + self.unit}LL+{self.weight}LL*x.{self.prices}[a[i]-1]+dp[len-1][next];
                for(int d=1;d<len;++d){{
                    int j=(i+d)%n;
                    if(a[i]==a[j])best=min(best,dp[d-1][next]+dp[len-d][j]+{self.unit}LL*d);
                }}
            }}
            return {result};
        }}"""


def infer_runs(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64")
        or len(s.lengths) != 1
        or s.shifted
        or s.exponential
        or len(s.fields) not in (2, 3)
    ):
        return []
    (n,) = s.lengths
    lo, hi = s.small_bounds(n)
    if lo > 2 or not 5 <= hi <= 10:
        return []
    arrays = s.fields.keys() - {n}
    if any(s.fields[k].get("element", {}).get("type") not in ("int", "int64") for k in arrays):
        return []
    fields = [
        r["left"][:-3]
        for r in s.domain.constraints
        if r["kind"] == "bound" and r["right"] == n and r["left"].endswith("[*]") and "coeff" not in r
    ]
    if len(fields) != 1 or any(r["kind"] not in ("sum", "bound") for r in s.domain.constraints):
        return []
    (field,) = fields
    if field not in arrays or s.fields[field]["element"]["min"] != 1:
        return []
    rng = Random(seed ^ 0x1C46)
    if len(arrays) == 1:
        if s.small_bounds(field + "[$i]")[0] != 1:
            return []
        rows = []
        for w in ((1, 1), (1, 2), (1, 1, 1), (2, 1, 1), (1, 2, 1), (2, 1, 2)):
            x = {n: len(w), field: list(w)}
            if not valid(s, x):
                return []
            rows.append(((1, len(w), 1 + sum(i != j for i, j in pairwise(w))), oracle.ask(x)))
        fit = fit_integer(rows, unique=True)
        if not fit or fit[2] <= 0:
            return []
        c, u, d = fit
        x = {n: 4, field: [1, 2, 1, 2]}
        if not valid(s, x):
            return []
        swap = oracle.ask(x) - c - u * 4 - 2 * d
        if not d <= swap < 2 * d:
            return []
        models = [Rearrange(n, field, c, u, d, swap)]
    else:
        if s.domain.cases:
            return []
        (price,) = arrays - {field}
        l, h = s.small_bounds(price + "[$i]")
        if s.fields[price]["element"]["min"] < 0 or h == l:
            return []
        rows = []
        for count in range(lo, min(5, hi) + 1):
            for v in (l, h):
                x = {n: count, field: [1] * count, price: [v] * count}
                if not valid(s, x):
                    return []
                rows.append(((count, 1, v), oracle.ask(x)))
        fit = fit_integer(rows, unique=True)
        if not fit or min(fit) < 0 or fit[-1] == 0:
            return []
        models = [Strokes(n, field, price, *fit, circular) for circular in (False, True)]

    def probes():
        for i in range(32):
            x = s.draw(rng, i + 2, size=3 + i % (hi - 2))
            if i % 3:
                x[field] = [1 + (j % 2) for j in range(x[n])]
            if valid(s, x):
                yield x

    return identify(s, oracle, models, probes(), log)
