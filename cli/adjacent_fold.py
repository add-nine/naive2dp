"""Infer a repeated two-cell affine update. Choose dense or run-based evaluation."""

from dataclasses import asdict, dataclass
from itertools import groupby, pairwise
from math import isqrt
from pathlib import Path
from string import Template

from identify import identify, valid_probe
from indexed import Plan
from series_product import prime
from state_summary import samples


@dataclass(frozen=True)
class AdjacentFold:
    size: str
    width: str
    array: str
    label: str
    count: str
    mod: int
    bias: int
    left: int
    right: int

    def describe(self):
        return dict(topology="row contraction", operator="adjacent affine", **asdict(self))

    def evaluate(self, x):
        if self.count:
            a = [row[self.label] for row in x[self.array] for _ in range(row[self.count])]
        else:
            a = list(x[self.array])
        while len(a) > x[self.width]:
            a = [(self.bias + self.left * u + self.right * v) % self.mod for u, v in pairwise(a)]
        return [v % self.mod for v in a]

    def bounded_evaluate(self, x):
        if x[self.size] <= 300:
            return self.evaluate(x)

    def stride(self, n):
        block = 1
        while block <= isqrt(n // self.mod):
            block *= self.mod
        return block

    def plans(self, s):
        n = s.fields[self.size]["max"]
        k = s.fields[self.width]["max"]
        if self.count and self.mod <= 31 and n < 1 << 31:
            m = s.fields[s.fields[self.array]["length"]]["max"]
            block = self.stride(n)
            tables = block + n // block + 2
            yield Plan(
                "run-kernel",
                "O(M K + p sqrt(p N))",
                4 * m * k + 10 * k + 6 * self.mod * tables,
                k + 5 * tables,
                s.input_bytes() + 8 * k + 40 * tables + 65536,
                "modint",
                ("the output is a row after N-K simultaneous updates",),
            )
        if (
            n <= 1 << 22
            and (self.mod <= 31 or self.mod == 998244353)
            and (self.mod == 998244353 or n * (self.mod - 1) ** 2 < 998244353)
        ):
            yield Plan(
                "row-kernel",
                "O(N log N)",
                n * (6 * n.bit_length() + 14),
                12 * n,
                s.input_bytes() + 72 * n + 65536,
                "modint",
                ("the convolution is exact before reduction or uses the output modulus",),
            )

    def cpp(self, plan):
        common = f"""using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.size}, k=x.{self.width}, d=n-k;
            Mint a={self.left}, b={self.right}, c={self.bias};
            // 各段で加わる定数項を等比数列の和で求める。
            Mint offset=c*(a+b==1 ? Mint(d) : ((a+b).pow(d)-1)/(a+b-1));"""
        if self.mod <= 31:
            common += f"""
            // 法の累乗ごとに一次式を分解し、各桁に対応する因子を掛ける。
            auto kernel=[&](int e){{
                vector<Mint> f{{1}};
                for(long long step=1;e;step*={self.mod},e/={self.mod}){{
                    for(int j=0;j<e%{self.mod};++j){{
                        int len=f.size();
                        f.resize(len+step);
                        for(int i=len-1;i>=0;--i){{
                            f[i+step]+=b*f[i];
                            f[i]*=a;
                        }}
                    }}
                }}
                return f;
            }};"""
        else:
            common += """
            auto kernel=[&](int e){
                vector<Mint> f(e+1),inv(e+1);
                if(e>=1)inv[1]=1;
                for(int i=2;i<=e;++i)inv[i]=-Mint(Mint::mod()/i)*inv[Mint::mod()%i];
                f[0]=1;
                for(int i=1;i<=e;++i)f[i]=f[i-1]*(e+1-i)*inv[i]*b;
                Mint t=1;
                for(int i=e;i>=0;--i,t*=a)f[i]*=t;
                return f;
            };"""
        if plan.schedule == "run-kernel":
            return Template(Path(__file__).with_name("run_kernel.cpp.in").read_text()).substitute(
                common=common, rows=self.array, count=self.count, label=self.label, mod=self.mod
            )
        read = f"for(auto y:x.{self.array})p.push_back(Mint(y).val());"
        if self.count:
            read = f"for(auto r:x.{self.array})p.insert(p.end(),r.{self.count},Mint(r.{self.label}).val());"
        return f"""#include <atcoder/convolution>
        Answer solve(const Input& x){{
            {common}
            // 係数の向きを反転し、全ての開始位置での内積をまとめて求める。
            vector<atcoder::modint998244353> p,q;
            {read}
            for(auto y:kernel(d))q.push_back(y.val());
            reverse(q.begin(),q.end());
            auto res=atcoder::convolution(move(p),move(q));
            Answer ans;
            for(int i=0;i<k;++i)ans.push_back((offset+res[d+i].val()).val());
            return ans;
        }}"""


def infer_adjacent(s, oracle, seed, log):
    mod = s.output.get("modulus", 0)
    k = s.output.get("length")
    if (
        not (2 <= mod <= 31 or mod == 998244353)
        or not prime(mod)
        or len(s.lengths) != 1
        or k not in s.fields
        or s.output.get("offset")
        or s.fields[k].get("min", 0) < 1
    ):
        return []
    (m,) = s.lengths
    if len(s.fields) == 4:
        total = next((r for r in s.domain.constraints if r["kind"] == "column_sum"), None)
        if not total or len(total["members"]) != 1:
            return []
        n, a, count = total["target"], total["array"], total["members"][0]
        fields = s.fields[a]["element"].get("fields", {})
        if len(fields) != 2 or fields[count].get("min") != 1 or n == k:
            return []
        (label,) = fields.keys() - {count}
        spec = fields[label]
    elif len(s.fields) == 3 and k != m:
        n = m
        (a,) = s.fields.keys() - {n, k}
        spec = s.fields[a].get("element", {})
        label = count = ""
    else:
        return []
    if (
        spec.get("type") not in ("int", "int64")
        or spec["min"] > 0
        or spec["max"] < 1
        or s.fields[a].get("offset")
        or (
            s.fields[k]["max"] > s.fields[n]["min"]
            and {"kind": "bound", "left": k, "right": n} not in s.domain.constraints
        )
        or not 4 <= s.small_bounds(n)[1] <= 120
    ):
        return []

    def point(seq, width):
        if not count:
            return {n: len(seq), a: list(seq), k: width}
        rows = [{label: v, count: len(list(t))} for v, t in groupby(seq)]
        return {n: len(seq), m: len(rows), a: rows, k: width}

    basis = [point(row, 1) for row in ((0, 0), (1, 0), (0, 1))]
    if not all(valid_probe(s, x) for x in basis):
        return []
    c, u, v = (oracle.ask(x)[0] for x in basis)
    if u == v == c:
        return []
    model = AdjacentFold(n, k, a, label, count, mod, c, (u - c) % mod, (v - c) % mod)
    if not any(model.plans(s)):
        return []

    def probes():
        size = min(s.small_bounds(n)[1], mod + 3, 16)
        for width in (size, size - 1, 2, 1):
            for i in (0, 1, size // 2, size - 1):
                x = point([int(j == i) for j in range(size)], width)
                if valid_probe(s, x):
                    yield x
        yield from samples(s, seed)

    return identify(s, oracle, [model], probes(), log)
