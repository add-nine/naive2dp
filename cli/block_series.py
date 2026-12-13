"""Infer repeated products from the changes of low-degree coefficients."""

import itertools
from dataclasses import asdict, dataclass
from math import gcd, isqrt

from history import matches_observations
from indexed import Plan
from linear_fit import fit_integer


def infer_widths(first, second, mod):
    # P(t,z)=P(s,z)*(1+(t-s)Q(z)) for s < t in one block.
    # Delta [z²]P = [z²]Q + s * ([z]Q)^2. Recover the last completed
    # boundary directly, then fit its sequence of widths.
    unit = first[1]
    if gcd(unit, mod) != 1 or any(w != unit * t % mod for t, w in enumerate(first)):
        return None
    inverse = pow(unit * unit, -1, mod)
    starts = [0]
    for t in range(1, len(first)):
        s = (second[t] - second[t - 1] - second[1]) * inverse % mod
        if s == starts[-1]:
            continue
        if s != t - 1:
            return None
        starts.append(s)
    widths = [b - a for a, b in itertools.pairwise(starts)]
    if len(widths) < 3:
        return None
    if len(set(widths)) == 1:
        step = (0, 1)
    else:
        step = fit_integer([((1, a), b) for a, b in itertools.pairwise(widths)])
    if not step:
        return None
    add, mul = step
    if add < 0 or mul < 1 or add + mul * widths[-1] < len(first) - 1 - starts[-1]:
        return None
    return widths[0], add, mul


@dataclass(frozen=True)
class BlockProduct:
    degree: str
    length: str
    mod: int
    growth: tuple
    coefficients: tuple

    def describe(self):
        return {"topology": "block-product", **asdict(self)}

    def blocks(self, length):
        width, add, mul = self.growth
        while length:
            size = min(length, width)
            yield size
            length -= size
            width = mul * width + add

    def evaluate(self, x):
        k = x[self.degree]
        v = [1]
        for size in self.blocks(x[self.length]):
            w = v + [0] * min(k + 1 - len(v), len(self.coefficients))
            for i, a in enumerate(v):
                for j, c in enumerate(self.coefficients, 1):
                    if i + j < len(w):
                        w[i + j] = (w[i + j] + a * size * c) % self.mod
            v = w
        return v[k] if k < len(v) else 0

    def plans(self, schema):
        count = 0
        for _ in self.blocks(schema.fields[self.length]["max"]):
            count += 1
            if count > 200000:
                return
        degree = min(schema.fields[self.degree]["max"], count * len(self.coefficients))
        ops = count * (6 + degree * len(self.coefficients) * 4)
        yield Plan(
            "block-product",
            "O(blocks × degree × factor degree)",
            ops,
            degree + 1,
            4 * (degree + 1),
            "modint",
            (
                "affine growth of block widths",
                "all blocks have the same per-element factor",
            ),
        )

        # A truncated product cannot require a transform larger than
        # twice its requested degree plus one, rounded up to a power of two.
        width = 1 << (2 * degree).bit_length()
        if (self.mod - 1) % width or any(self.mod % d == 0 for d in range(2, isqrt(self.mod) + 1)):
            return
        terms = count * (len(self.coefficients) + 1)
        cells = 16 * (terms + width)
        yield Plan(
            "block-convolution",
            "O(B P log(B) log(K+1))",
            6 * terms * count.bit_length() * max(1, degree.bit_length()),
            cells,
            4 * cells,
            "modint",
            ("the modulus has a root of unity for the largest product",),
        )

    def cpp(self, plan):
        width, add, mul = self.growth
        p = len(self.coefficients)
        fast = plan.schedule == "block-convolution"
        include = "#include <atcoder/convolution>" if fast else "#include <atcoder/modint>"
        if fast:
            init = "vector<Mint> widths;"
            step = "widths.emplace_back(size);"
            finish = f"""// 積の次数を k で打ち切りながら、近い大きさの多項式同士を掛ける。
            auto product=[&](auto&& self,int l,int r)->vector<Mint>{{
                if(l+1==r){{
                    vector<Mint> f{{1}};
                    for(int i=0;i<min(k,{p});++i)f.push_back(coeff[i]*widths[l]);
                    return f;
                }}
                int m=(l+r)/2;
                auto f=atcoder::convolution(self(self,l,m),self(self,m,r));
                if(ssize(f)>k+1)f.resize(k+1);
                return f;
            }};
            if(widths.empty())return k==0;
            auto f=product(product,0,widths.size());
            return k<ssize(f)?f[k].val():0;"""
        else:
            init = "vector<Mint> dp(k+1);dp[0]=1;"
            step = f"""for(int i=k;i>=1;--i)
                     for(int j=1;j<=min(i,{p});++j)
                         dp[i]+=dp[i-j]*coeff[j-1]*size;"""
            finish = "return dp[k].val();"
        return f"""
        {include}
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            // 全区間を使っても届かない次数の係数は 0 になる。
            if(x.{self.degree}>{plan.live_cells - 1} || x.{self.degree}>(__int128)x.{self.length}*{p})return 0;
            const int k=x.{self.degree};
            const Mint coeff[]={{{", ".join(map(str, self.coefficients))}}};
            {init}
            long long left=x.{self.length},width={width};
            // 同じ増分が続く区間をまとめ、一つの因子にする。
            while(left){{
                long long size=min(left,width);
                {step}
                left-=size;
                width=min<__int128>(left,(__int128)width*{mul}+{add});
            }}
            {finish}
        }}
        """


def infer_blocks(schema, oracle, log):
    if schema.kind != "modular" or len(schema.fields) != 2:
        return []
    if any(s["type"] not in ("int", "int64") or s["min"] != 1 for s in schema.fields.values()):
        return []
    mod = schema.output["modulus"]
    if not 64 < mod < 2**31:
        return []
    for degree, length in (tuple(schema.fields), tuple(reversed(schema.fields))):
        low, k = schema.small_bounds(degree)
        start, n = schema.small_bounds(length)
        if low != 1 or start != 1 or k < 4 or n < 9 or max(n, k) > 128:
            continue

        def ask(i, j, d=degree, l=length):
            return oracle.ask({d: i, l: j})

        first = [0] + [ask(1, t) for t in range(1, min(16, n) + 1)]
        if first[1] == 0 or first[2] != 2 * first[1] % mod:
            continue
        second = [0] + [ask(2, t) for t in range(1, len(first))]
        growth = infer_widths(first, second, mod)
        if not growth:
            continue
        coefficients = [first[1], second[1]] + [ask(i, 1) for i in range(3, min(k, 6) + 1)]
        if any(coefficients[-2:]):
            continue
        while not coefficients[-1]:
            coefficients.pop()
        model = BlockProduct(degree, length, mod, growth, tuple(coefficients))
        for i in (3, 4):
            for t in dict.fromkeys([growth[0] + 1, n // 2, n]):
                ask(i, t)
        if matches_observations(schema, model, oracle):
            log("blocks", growth=growth, coefficients=coefficients)
            return [model]
    return []
