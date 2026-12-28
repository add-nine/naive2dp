"""Recover length-dependent segment valuations from constant and marked words."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from random import Random

from identify import identify
from indexed import Plan
from state_summary import samples


@dataclass(frozen=True)
class Duration:
    length: str
    field: str
    slack: int
    repeats: int
    step: int
    maximum: bool

    def describe(self):
        return {"topology": "segment reward", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field]
        op = max if self.maximum else min
        weight = [0]
        for i in range(len(a)):
            marginal = a[(i - self.slack) // self.repeats] if i >= self.slack else 0
            weight.append(weight[-1] + self.step * marginal)
        best = [0]
        for j in range(1, len(a) + 1):
            best.append(op(best[i] + weight[j - i] for i in range(j)))
        return best[-1]

    def bounded_evaluate(self, x):
        if x[self.length] <= 150:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n * abs(self.step) * s.fields[self.field]["element"]["max"] < 2**61:
            yield Plan("length-reward", "O(N²)", 2 * n * n, 2 * n + 2, 16 * n + s.input_bytes() + 65536)

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<long long> price(n+1),dp(n+1);
            // 長さを 1 増やしたときに変化する項だけを足す。
            for(int i={self.slack};i<n;++i)
                price[i+1]=price[i]+{self.step}LL*x.{self.field}[(i-{self.slack})/{self.repeats}];
            for(int r=1;r<=n;++r){{
                dp[r]=price[r];
                for(int l=1;l<r;++l)dp[r]={"max" if self.maximum else "min"}(dp[r],dp[l]+price[r-l]);
            }}
            return dp[n];
        }}"""


def infer_duration(s, oracle, seed, log):
    if s.kind != "int64" or len(s.fields) != 2 or s.domain.constraints or s.domain.cases or s.shifted:
        return []
    keys = [
        k for k, t in s.fields.items() if t["type"] == "array" and t["element"]["type"] in ("int", "int64")
    ]
    if len(keys) != 1:
        return []
    key = keys[0]
    n = s.fields[key]["length"]
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(key + "[$i]")
    if lo != 1 or not 6 <= hi <= 20 or a < 0 or b - a < 256:
        return []
    width = min(hi, 10)

    def ask(row):
        return oracle.ask({n: len(row), key: row})

    if ask([a + 1]) != 0:
        return []
    # Large uniform offset: extra block boundaries cost more than
    # the total perturbation. Encode several coordinate derivatives
    # simultaneously as digits in a base larger than any multiplicity.
    center = a + (b - a) // 2
    y = ask([center] * width)
    if not y or y % center:
        return []
    z = ask([center] * (width - 1))
    step, rest = divmod(y - z, center)
    if rest or not step or y % (step * center):
        return []
    slack = width - y // (step * center)
    if not 1 <= slack <= width - 4:
        return []
    base = width + 1
    batch = 1
    while batch < width and width * base**batch < center:
        batch += 1
    coeff = []
    for begin in range(0, width, batch):
        end = min(width, begin + batch)
        row = [center] * width
        for i in range(begin, end):
            row[i] += base ** (i - begin)
        delta, r = divmod(ask(row) - y, step)
        if r or delta < 0:
            return []
        for _ in range(begin, end):
            delta, t = divmod(delta, base)
            coeff.append(t)
        if delta:
            return []
    if not 0 < coeff[0] < width - slack:
        return []
    count = coeff[0]
    if coeff != [max(0, min(count, width - slack - i * count)) for i in range(width)]:
        return []
    m = Duration(n, key, slack, count, step, step > 0)
    rng = Random(seed ^ 0x7C13)

    def probes():
        for _ in range(24):
            row = [rng.choice([a, b, center]) for _ in range(rng.randint(2, width))]
            yield {n: len(row), key: row}

    return identify(s, oracle, [m], probes(), log)


@dataclass(frozen=True)
class Runs:
    n: str
    field: str
    wildcard: int
    slope: int
    offset: int
    mod: int

    def describe(self):
        return {"topology": "duration constraint", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field]
        n = len(a)

        @cache
        def paths(i, v, d):
            if i == n:
                return 1
            total = 0
            for c in range(1, n + 1):
                if a[i] not in (c, self.wildcard):
                    continue
                h = d + 1 if v == c else 1
                if h <= self.slope * c + self.offset:
                    total += paths(i + 1, c, h)
            return total % self.mod

        return paths(0, 0, 0)

    def bounded_evaluate(self, x):
        if x[self.n] <= 20:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n > 15000 or self.slope * n + self.offset >= 2**30:
            return
        cap = sum(min(n, self.slope * i + self.offset) + 1 for i in range(1, n + 1))
        yield Plan("run-queues", "O(N²)", 14 * n * n, cap + 5 * n, s.input_bytes() + 4 * cap + 96 * n + 65536)

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.n};
            constexpr int mod={self.mod};
            vector<vector<int>> start(n+1);
            vector<int> last(n+1),ways(n+1);
            for(int j=1;j<=n;++j)start[j].resize(min(n,{self.slope}*j+({self.offset}))+1);
            long long total=1;
            for(int i=1;i<=n;++i){{
                int fixed=x.{self.field}[i-1];
                long long next=0;
                for(int j=1;j<=n;++j){{
                    if(fixed!={self.wildcard} && fixed!=j){{
                        last[j]=i;
                        ways[j]=0;
                        continue;
                    }}
                    // 値 j の連続区間の始点ごとに、直前の値が j 以外の通り数を記録する。
                    int width=start[j].size();
                    start[j][i%width]=(total-ways[j]+mod)%mod;
                    long long y=total;
                    if(i-last[j]>=width)y-=start[j][(i+1)%width];
                    ways[j]=(y+mod)%mod;
                    next+=ways[j];
                }}
                total=next%mod;
            }}
            return total;
        }}"""


def infer_runs(s, oracle, seed, log):
    if s.kind != "modular" or s.domain.cases or s.shifted or len(s.fields) != 2 or len(s.lengths) != 1:
        return []
    n = next(iter(s.lengths))
    key = next(iter(set(s.fields) - {n}))
    t = s.fields[key]
    if (
        t["type"] != "array"
        or t["element"]["type"] not in ("int", "int64")
        or s.domain.constraints != [{"kind": "bound", "left": key + "[*]", "right": n}]
        or not 1 < s.output["modulus"] < 2**31
    ):
        return []
    lo, hi = s.small_bounds(n)
    l, h = s.small_bounds(key + "[$i]")
    if not 1 <= lo <= 3 or not 5 <= hi <= 12 or l not in (-1, 0) or h < hi:
        return []

    def ask(row):
        return oracle.ask({n: len(row), key: row})

    # Replacing a single location isolates a wildcard by additivity.
    # With distinct neighbors the path remains feasible for most colors.
    base = list(range(1, hi))
    y = sum(ask(base + [i]) for i in range(1, hi + 1)) % s.output["modulus"]
    if y < 2:
        return []
    pool = []
    for wild in range(l, 1):
        if ask(base + [wild]) != y:
            continue
        live = [(p, q) for p, q in product(range(4), range(-2, hi - 1)) if p + q >= 1]
        for color in (1, 2, 3, hi):
            for size in range(2, hi + 1):
                if len(live) <= 1:
                    break
                allowed = {size <= p * color + q for p, q in live}
                if len(allowed) == 1:
                    continue
                tail = [v for v in range(1, hi + 1) if v != color][: hi - size]
                observed = ask([color] * size + tail)
                live = [(p, q) for p, q in live if int(size <= p * color + q) == observed]
        pool.extend(Runs(n, key, wild, p, q, s.output["modulus"]) for p, q in live)
    return identify(s, oracle, pool, samples(s, seed), log)
