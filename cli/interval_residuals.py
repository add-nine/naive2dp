"""Eliminate whole-segment potentials before recovering a Bellman split cost."""

from dataclasses import asdict, dataclass
from functools import reduce
from itertools import product
from math import gcd
from operator import add, and_, or_, xor
from random import Random

from identify import consistent, discriminate
from indexed import Plan

FOLDS = {"xor": xor, "sum": add, "min": min, "max": max, "or": or_, "and": and_, "gcd": gcd}


@dataclass(frozen=True)
class SplitCost:
    length: str
    field: str
    op: str
    sign: int
    leaf: tuple
    potential: tuple
    price: tuple

    def describe(self):
        return {"topology": "interval split", "operator": "residual-cost", **asdict(self)}

    def evaluate(self, x):
        f = FOLDS[self.op]
        w = x[self.field]
        n = len(w)
        p = len(self.potential)
        a, b = self.leaf
        table = [[0] * n for _ in w]
        for l in reversed(range(n)):
            value = w[l]
            table[l][l] = self.sign * (a * value + b) - self.potential[1 % p] * value
            for r in range(l + 1, n):
                value = f(value, w[r])
                table[l][r] = min(
                    table[l][k] + table[k + 1][r] + value * self.price[(k - l + 1) % p][(r - k) % p]
                    for k in range(l, r)
                )
        return self.sign * (table[0][n - 1] + self.potential[n % p] * value)

    def bounded_evaluate(self, x):
        if x[self.length] <= 60:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        mx = s.fields[self.field]["element"]["max"]
        bound = mx * n if self.op == "sum" else (1 << mx.bit_length()) - 1
        a, b = map(abs, self.leaf)
        c = max(abs(u) for r in self.price for u in r)
        d = max(map(abs, self.potential))
        if (a * mx + b + (c + 2 * d) * bound) * n >= 1 << 61:
            return
        yield Plan("interval-residual", "O(N^3)", n**3, n * n, s.input_bytes() + n * n * 8 + 64 * n + 65536)

    def cpp(self, plan):
        p = len(self.potential)
        a, b = self.leaf
        phi = ", ".join(map(str, self.potential))
        cost = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in self.price)
        infix = {"xor": "^", "sum": "+", "or": "|", "and": "&"}
        fold = f"v {infix[self.op]} item" if self.op in infix else f"{self.op}(v,item)"
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.length};
            constexpr int p={p};
            constexpr long long adjust[]={{{phi}}},cost[p][p]={{{cost}}};
            vector dp(n,vector<long long>(n));
            long long v=0;
            // 区間全体に依存する項を引き、左右の区間を独立に評価する。
            for(int l=n-1;l>=0;--l){{
                v=x.{self.field}[l];
                dp[l][l]={self.sign}*({a}LL*v+{b}LL)-adjust[1%p]*v;
                for(int r=l+1;r<n;++r){{
                    long long item=x.{self.field}[r];
                    v={fold};
                    auto& best=dp[l][r];
                    best=1LL<<62;
                    for(int k=l;k<r;++k){{
                        long long extra=v*cost[(k-l+1)%p][(r-k)%p];
                        best=min(best,dp[l][k]+dp[k+1][r]+extra);
                    }}
                }}
            }}
            return {self.sign}*(dp[0][n-1]+adjust[n%p]*v);
        }}"""


def recover(rows, sign, phi):
    # Every cut gives a lower bound on its price. At least one cut of
    # every word must attain the bound after all constraints are combined.
    p = len(phi)
    price = [[None] * p for _ in range(p)]
    for delta, z, i, a, j, b in rows:
        residual = sign * delta - phi[(i + j) % p] * z + phi[i % p] * a + phi[j % p] * b
        if not z:
            if residual > 0:
                return
            continue
        c = -(-residual // z)
        v = price[i % p][j % p]
        if v is None or c > v:
            price[i % p][j % p] = c
    if any(None in row for row in price):
        return
    return tuple(map(tuple, price))


def infer_residuals(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64")
        or len(s.lengths) != 1
        or len(s.fields) != 2
        or s.domain.constraints
        or s.domain.cases
        or s.exponential
        or s.shifted
    ):
        return []
    (n,) = s.lengths
    (field,) = s.fields.keys() - {n}
    col = s.fields[field].get("element", {})
    if (
        col.get("type") not in ("int", "int64")
        or col["min"] != 0
        or s.fields[n]["min"] != 1
        or s.fields[n]["max"] > 790
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 16
    ):
        return []
    low, hi = s.small_bounds(field + "[$i]")
    if low or hi < 3:
        return []

    def pack(w):
        return {field: list(w), n: len(w)}

    obs = {}

    def ask(w):
        if w not in obs:
            obs[w] = oracle.ask(pack(w))
        return obs[w]

    b = ask((0,))
    a = ask((1,)) - b
    if ask((2,)) != 2 * a + b or ask((0, 0)) != 2 * b:
        return []
    # Closure under taking subwords lets every response constrain all its
    # cuts. A shifted pulse distinguishes idempotent from cancellative folds.
    for m in range(2, 5):
        for w in product((0, 1), repeat=m):
            ask(w)
    for w in ((0, 1, 2, 3), (1, 1, 0, 3), (1, 2, 1, 2), (0, 2, 2, 1)):
        for i in range(len(w)):
            for j in range(i + 1, len(w) + 1):
                ask(w[i:j])
    models = []
    for op, f in FOLDS.items():
        stat = {w: reduce(f, w) for w in obs}
        rows = [
            (v - obs[w[:i]] - obs[w[i:]], stat[w], i, stat[w[:i]], len(w) - i, stat[w[i:]])
            for w, v in obs.items()
            for i in range(1, len(w))
        ]
        for sign in (1, -1):
            for phi in dict.fromkeys(((0,), (0, 0), (0, sign * a), (sign * a, 0))):
                cost = recover(rows, sign, phi)
                if cost is None:
                    continue
                if len(phi) == 2 and phi == (0, 0) and len(set(cost[0] + cost[1])) == 1:
                    continue
                m = SplitCost(n, field, op, sign, (a, b), phi, cost)
                if any(m.plans(s)) and all(m.evaluate(pack(w)) == y for w, y in obs.items()):
                    models.append(m)
    rng = Random(seed ^ 0x4093)

    def probes():
        limit = min(s.small_bounds(n)[1], 8)
        for j in range(36):
            yield pack(rng.choices(range(min(hi + 1, 1 << (2 + j % 5))), k=rng.randint(4, limit)))

    live, _ = discriminate(s, oracle, consistent(s, oracle, models), probes(), audit=8)
    if len(live) != 1:
        return []
    log("split-residual", model=live[0].describe(), cuts=len(rows), observations=len(obs))
    return live


@dataclass(frozen=True)
class Blocks:
    length: str
    field: str
    sign: int
    blank: int
    period: int

    def describe(self):
        return {"topology": "interval split", "operator": "uniform-erasure", **asdict(self)}

    def evaluate(self, x):
        # Independent small interpreter. Push one symbol, reducing the
        # suffix greedily whenever a full power has been formed.
        stack = {(): 0}
        d = self.period
        for weight in x[self.field]:
            nxt = {}
            for w, score in stack.items():
                for b in range(2):
                    word = w + (b,)
                    if word[-d:] == (b,) * d:
                        word = word[:-d]
                    z = score + b * self.sign * weight
                    if word not in nxt or z > nxt[word]:
                        nxt[word] = z
            stack = nxt
        return self.sign * stack[(self.blank,) * (x[self.length] % d)]

    def bounded_evaluate(self, x):
        if x[self.length] <= 16:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        col = s.fields[self.field]["element"]
        if n * max(abs(col["min"]), abs(col["max"])) >= 1 << 61:
            return
        yield Plan(
            "block-erasure",
            "O(N^3 / period)",
            2 * n**3 // self.period + 6 * n * n,
            2 * (n + 1) ** 2,
            s.input_bytes() + 16 * (n + 1) ** 2 + 64 * n + 65536,
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.length};
            constexpr int d={self.period};
            vector dp(n+1,vector<array<long long,2>>(n+1));
            // 区間を消去して同じ記号だけを長さの余り個残すときの最良値を求める。
            for(int l=n-1;l>=0;--l)for(int r=l+1;r<=n;++r){{
                auto& best=dp[l][r];
                best.fill(-(1LL<<62));
                for(int i=l;i<r;i+=d){{
                    long long left=dp[l][i][0];
                    best[0]=max(best[0],left+dp[i+1][r][0]);
                    best[1]=max(best[1],left+{self.sign}LL*x.{self.field}[i]+dp[i+1][r][1]);
                }}
                // どちらの記号も d 個そろえば、残りは同じ空列になる。
                if((r-l)%d==0)best.fill(max(best[0],best[1]));
            }}
            return {self.sign}*dp[0][n][{self.blank}];
        }}"""


def infer_blocks(s, oracle, seed, log):
    if (
        len(s.lengths) != 1
        or len(s.fields) != 2
        or s.domain.constraints
        or s.domain.cases
        or s.exponential
        or s.shifted
    ):
        return []
    (n,) = s.lengths
    (k,) = s.fields.keys() - {n}
    col = s.fields[k].get("element", {})
    if col.get("type") not in ("int", "int64") or s.fields[n]["max"] > 800:
        return []
    low, high = s.small_bounds(k + "[$i]")
    l, h = s.small_bounds(n)
    if not low < 0 < high or not 5 <= h <= 16 or h - l < 2:
        return []

    # Recover membership using the support function of a set of bit
    # vectors. Assigning +/-1 to match the proposed vector makes it the
    # unique optimum among *all* vectors, so equality tests membership.
    def pack(w, sign):
        return {n: len(w), k: [sign * (2 * b - 1) for b in w]}

    def uniform(size, bit, sign):
        value = oracle.ask(pack((bit,) * size, sign))
        return sign * value == bit * size

    models = []
    for sign in (1, -1):
        for blank in range(2):
            if not all(uniform(size, blank, sign) for size in range(l, h + 1)):
                continue
            pattern = [uniform(size, 1 - blank, sign) for size in range(l, h + 1)]
            for d in range(2, h // 2 + 1):
                if pattern == [size % d == 0 for size in range(l, h + 1)]:
                    models.append(Blocks(n, k, sign, blank, d))
    if len(models) != 1:
        return []
    (m,) = models
    d = m.period
    probes = []
    for size in range(max(l, 2 * d), h + 1):
        for i in range(d):
            w = [1 - m.blank] * i + [m.blank] * d + [1 - m.blank] * (d - i) + [m.blank] * (size - 2 * d)
            probes.extend((pack(w, m.sign), pack(w[1:] + w[:1], m.sign)))
    rng = Random(seed ^ 0xBBB)
    probes.extend(s.draw(rng, i + 4) for i in range(10))
    live, count = discriminate(s, oracle, consistent(s, oracle, models), probes, audit=len(probes))
    if live:
        log("block-membership", model=m.describe(), probes=count)
    return live
