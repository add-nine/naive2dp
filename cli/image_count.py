"""Count finite images by disjoint fibers of their output coordinates."""

from dataclasses import asdict, dataclass, replace
from itertools import pairwise, product
from math import comb, isqrt

from continuations import check
from indexed import Plan


def mass(n, r):
    return comb(n + r, n)


class Image:
    def describe(self):
        return {"topology": "image", "operator": type(self).__name__, **asdict(self)}

    def evaluate(self, x):
        size = self.count(x)
        return size % self.mod if self.mod else size


@dataclass(frozen=True)
class Bounded(Image):
    lengths: tuple
    bound: str
    offset: int
    low: int
    mod: int

    def matches(self, x, image):
        # Containment plus exact cardinality proves equality on this query.
        shape = tuple(x[k] for k in self.lengths)
        return self.count(x) == len(image) and all(
            tuple(map(len, row)) == shape and self.contains(x, row) for row in image
        )

    def cpp(self, plan):
        radius = f"x.{self.bound}"
        if self.offset:
            radius = (
                f"(long long){radius} - {self.offset}"
                if self.offset > 0
                else f"(long long){radius} + {-self.offset}"
            )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            long long r={radius};
            {self.body()}
        }}"""


@dataclass(frozen=True)
class Strided(Bounded):
    period: int
    descending: bool

    def contains(self, x, row):
        word = row[0][::-1] if self.descending else row[0]
        steps = [b - a for a, b in pairwise(word)]
        r = x[self.bound] - self.offset
        p = self.period
        return (
            self.low <= word[0]
            and word[-1] <= self.low + p * r
            and all(d >= 0 for d in steps)
            and all(sum(steps[i::p]) <= r for i in range(p))
        )

    def count(self, x):
        n = x[self.lengths[0]]
        r = x[self.bound] - self.offset
        # Merge independent blocks, retaining total mass and first slack moment.
        count, slack = 1, 0
        for i in range(self.period):
            t = (n + self.period - 2 - i) // self.period
            ways = mass(t, r)
            count, slack = count * ways, slack * ways + count * comb(t + r, t + 1)
        return count + slack

    def plans(self, s):
        n = s.fields[self.lengths[0]]["max"]
        r = s.fields[self.bound]["max"] - self.offset
        p = self.period
        if (n + p - 2) // p + 1 >= self.mod or any(self.mod % i == 0 for i in range(2, isqrt(self.mod) + 1)):
            return
        yield Plan(
            "image-moment",
            "O(min(N, P R) + P log mod)",
            12 * (min(n, p * r) + p * self.mod.bit_length()),
            8,
            s.input_bytes() + 65536,
            "modular",
            (
                "independent residue classes of gaps",
                "all initial offsets in the slack interval",
            ),
        )

    def body(self):
        return f"""
        constexpr int p={self.period};
        long long n=x.{self.lengths[0]};
        // 隣接差を添字の剰余ごとに分け、各組で合計が r 以下となる分配を数える。
        Mint ways=1,offsets=1;
        for(int i=0;i<p;i++){{
            long long t=(n+p-2-i)/p;
            Mint a=1,b=1;
            for(long long j=1;j<=min(t,r);j++){{
                a*=t+r+1-j;
                b*=j;
            }}
            ways*=a/b;
            // 未使用分と t 個の差は対称なので、未使用分の平均は r/(t+1)。
            offsets+=Mint(r)/(t+1);
        }}
        return (ways*offsets).val();
        """


@dataclass(frozen=True)
class Cut(Bounded):
    blocks: tuple
    signs: tuple
    relation: str
    singleton: tuple

    def tight(self, x):
        return self.relation != "at-most" or any(x[k] == 1 for k in self.singleton)

    def contains(self, x, row):
        r = x[self.bound] - self.offset
        levels = []
        for word, kind, sign in zip(row, self.blocks, self.signs, strict=True):
            a = [v - self.low if sign > 0 else self.low + r - v for v in word]
            if min(a) < 0 or max(a) > r:
                return False
            if kind == "sorted" and a != sorted(a):
                return False
            levels.append(sum(a) if kind == "sum" else max(a))
        a, b = levels
        if self.relation == "same":
            return a == b and a <= r
        return a + b == r if self.tight(x) else a + b <= r

    def count(self, x):
        r = x[self.bound] - self.offset

        def cdf(i, k):
            if k < 0:
                return 0
            n = x[self.lengths[i]]
            return (k + 1) ** n if self.blocks[i] == "max" else mass(n, k)

        result = 0
        for k in range(r + 1):
            j = k if self.relation == "same" else r - k
            right = cdf(1, j) - (cdf(1, j - 1) if self.tight(x) else 0)
            result += (cdf(0, k) - cdf(0, k - 1)) * right
        return result

    def plans(self, s):
        r = s.fields[self.bound]["max"] - self.offset
        ns = [s.fields[k]["max"] for k in self.lengths]
        tables = sum(b != "max" for b in self.blocks)
        if tables and (r >= self.mod or any(self.mod % i == 0 for i in range(2, isqrt(self.mod) + 1))):
            return
        cells = tables * (r + 2) + 16
        work = (r + 1) * (
            16
            + 4
            * sum(
                n.bit_length() if b == "max" else self.mod.bit_length()
                for n, b in zip(ns, self.blocks, strict=True)
            )
        )
        yield Plan(
            "image-cut",
            "O(R (log N + log M + log mod))",
            work,
            cells,
            s.input_bytes() + 4 * cells + 65536,
            "modular",
            ("complete fibers at each threshold",),
        )

    def body(self):
        setup = ""
        for name, key, kind in zip("ab", self.lengths, self.blocks, strict=True):
            if kind == "max":
                setup += f"auto {name}=[&](long long k){{return Mint(k+1).pow(x.{key});}};"
            else:
                setup += f"""
                vector<Mint> d{name}(r+2);
                d{name}[1]=1;
                for(long long i=1;i<=r;i++) d{name}[i+1]=d{name}[i]*(x.{key}+i)/i;
                auto {name}=[&](long long k){{return d{name}[k+1];}};"""
        condition = " || ".join(f"x.{k}==1" for k in self.singleton)
        right = "b(j)-b(j-1)" if self.relation != "at-most" else "b(j)"
        if condition:
            setup += f"""
            // 長さ 1 の場合は両側の境界が接する組だけを残す。
            bool tight={condition};"""
            right = "tight ? b(j)-b(j-1) : b(j)"
        return f"""
        // 各組について、境界が k 以下になる列の個数を求める。
        {setup}
        // 左の境界を一つに固定し、組み合わせられる右の列を数える。
        Mint ans=0;
        for(long long k=0;k<=r;++k){{
            long long j={"k" if self.relation == "same" else "r-k"};
            Mint left=a(k)-a(k-1),right={right};
            ans+=left*right;
        }}
        return ans.val();"""


def fit(s, lengths, bound, samples):
    # Prefer the longest witnessed sequence and a nontrivial value range.
    x, image = max(samples, key=lambda sample: (sum(sample[0][k] for k in lengths), sample[0][bound]))
    low = min(min(word) for row in image for word in row)
    high = max(max(word) for row in image for word in row)
    mod = s.output["modulus"]
    candidates = []
    if len(lengths) == 1:
        # A single gap can consume the whole budget of its class.
        r = max(abs(b - a) for (w,) in image for a, b in pairwise(w))
        check(r > 0 and (high - low) % r == 0)
        p = (high - low) // r
        check(1 <= p <= x[lengths[0]] - 2 and r <= len(image) and s.fields[bound]["min"] >= x[bound] - r)
        candidates = [Strided(lengths, bound, x[bound] - r, low, mod, p, d) for d in (False, True)]
    else:
        r = high - low
        check(r > 0)
        # A projection can lose its interior when one coordinate is a singleton.
        # Detect that loss from the cardinalities before testing the actual fibers.
        check(r <= len(image) and s.fields[bound]["min"] >= x[bound] - r)
        for blocks in product(("max", "sum", "sorted"), repeat=2):
            for signs in product((1, -1), repeat=2):
                cut = Cut(lengths, bound, x[bound] - r, low, mod, blocks, signs, "at-most", ())
                faces = tuple(
                    k for k in lengths if any(u[k] == 1 and len(rows) < cut.count(u) for u, rows in samples)
                )
                candidates.extend(
                    (
                        replace(cut, singleton=faces),
                        replace(cut, relation="same"),
                        replace(cut, relation="touch"),
                    )
                )
    live = [m for m in candidates if all(m.matches(x, rows) for x, rows in samples)]
    return live if len(live) == 1 else []
