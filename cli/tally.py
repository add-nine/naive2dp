"""Recover a joint one-step tensor by inverting the observation on each axis."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import combinations, product
from math import prod
from random import Random

from identify import identify
from indexed import Plan
from series_product import prime


def atoms(axes, values, sample, prior, mod):
    # Unitriangular transforms commute when applied to distinct axes.
    table = {x: sample(x) for x in product(values, repeat=len(axes))}
    for j in range(len(axes)):
        for x, value in table.items():
            table[x] = (value - sum(table[x[:j] + (v,) + x[j + 1 :]] for v in prior(x[j]))) % mod
    return table


def symbol(x):
    return sum((v & 1) << j for j, v in enumerate(x))


@dataclass(frozen=True)
class Power:
    length: str
    axes: tuple
    mod: int
    scale: int
    offset: int
    rates: tuple

    def describe(self):
        return {"topology": "joint polynomial", "operator": "shifted product", **asdict(self)}

    def evaluate(self, x):
        # Direct truncated polynomial multiplication, without binomial inversion.
        cap = tuple(x[k] for k in self.axes)
        d = len(cap)
        terms = []
        for step in product((0, 1), repeat=d):
            val = self.scale * prod(b for b, t in zip(self.rates, step) if t)
            val += 0 if any(step) else self.offset
            if val % self.mod:
                terms.append((step, val % self.mod))
        row = {(0,) * d: 1}
        for _ in range(x[self.length]):
            nxt = {}
            for k, v in row.items():
                for step, w in terms:
                    u = tuple(a + b for a, b in zip(k, step))
                    if all(i <= j for i, j in zip(u, cap)):
                        nxt[u] = (nxt.get(u, 0) + v * w) % self.mod
            row = nxt
        return sum(row.values()) % self.mod

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n >= self.mod:
            return
        yield Plan(
            "shifted-product",
            "O(N D)",
            (n + 1) * (12 + len(self.axes) * 11),
            2 * n + 30,
            8 * (n + 1) + 65536,
            "modint",
            ("invertible factorials through N",),
        )

    def cpp(self, plan):
        d = len(self.axes)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.length};
            constexpr int d={d};
            int cap[d]={{{", ".join("x." + k for k in self.axes)}}};
            Mint rate[d]={{{", ".join(map(str, self.rates))}}};
            vector<Mint> fac(n+1,1),inv(n+1);
            for(int i=1;i<=n;++i)fac[i]=fac[i-1]*i;
            inv[n]=fac[n].inv();
            for(int i=n;i;--i)inv[i-1]=inv[i]*i;
            auto choose=[&](int i,int j){{return j>i?Mint(0):fac[i]*inv[j]*inv[i-j];}};
            // 定数項を分離し、積の部分を t 回使う場合を集計する。
            Mint sum[d],boundary[d];
            for(int j=0;j<d;++j){{
                sum[j]=1;
                boundary[j]=rate[j].pow(cap[j]+1LL);
            }}
            Mint ans=0,power=1;
            for(int t=0;t<=n;++t){{
                Mint term=choose(n,t)*power;
                for(int j=0;j<d;++j){{
                    term*=sum[j];
                    // 二項係数の累積和から、上限を超える項だけを引く。
                    sum[j]=sum[j]*(1+rate[j])-choose(t,cap[j])*boundary[j];
                }}
                ans=ans*{self.offset}+term;
                power*={self.scale};
            }}
            return ans.val();
        }}"""


def shifted_product(s, oracle, n, axes, mod):
    if not prime(mod) or any(s.fields[k]["type"] != "int" for k in (n, *axes)):
        return
    if s.fields[n]["min"] != 1 or s.small_bounds(n)[0] != 1 or not 3 <= s.small_bounds(n)[1] <= 9:
        return
    if not all(
        s.fields[k]["min"] == 0 and s.small_bounds(k)[0] == 0 and s.small_bounds(k)[1] >= 1 for k in axes
    ):
        return
    for rule in s.domain.constraints:
        if rule != {"kind": "bound", "left": rule.get("left"), "right": n} or rule["left"] not in axes:
            return

    def ask(x):
        return oracle.ask({n: 1, **dict(zip(axes, x))})

    table = atoms(axes, (0, 1), ask, lambda y: [0] if y else [], mod)
    w = {symbol(x): v for x, v in table.items()}
    # Recover the scale from any active pair. A zero rate may silence an axis.
    singles = [1 << j for j in range(len(axes)) if w[1 << j]]
    pair = next(((a, b) for a, b in combinations(singles, 2) if w[a | b]), None)
    if not pair:
        return
    a, b = pair
    scale = w[a] * w[b] * pow(w[a | b], -1, mod) % mod
    if not scale:
        return
    rates = tuple(w[1 << j] * pow(scale, -1, mod) % mod for j in range(len(axes)))
    for mask in range(1, len(w)):
        if scale * prod(b for i, b in enumerate(rates) if mask >> i & 1) % mod != w[mask]:
            return
    return Power(n, axes, mod, scale, (w[0] - scale) % mod, rates)


@lru_cache(maxsize=3)
def tuples(d, letters, bits):
    row = [(0,) * d]
    for _ in range(bits):
        row = [tuple(2 * v + ((a >> i) & 1) for i, v in enumerate(x)) for x in row for a in letters]
    return tuple(x for x in row if all(x))


@dataclass(frozen=True)
class Multiples:
    limit: str
    axes: tuple
    mod: int
    letters: tuple

    def describe(self):
        return {"topology": "joint digits", "operator": "divisibility", **asdict(self)}

    def evaluate(self, x):
        n = x[self.limit]
        div = tuple(x[k] for k in self.axes)
        return (
            sum(
                max(row) <= n and all(v % d == 0 for v, d in zip(row, div))
                for row in tuples(len(div), self.letters, n.bit_length())
            )
            % self.mod
        )

    def plans(self, s):
        q = prod(s.fields[k]["max"] for k in self.axes)
        cells = q * 4 ** len(self.axes)
        steps = s.fields[self.limit]["max"].bit_length()
        t = len(self.letters)
        if cells < 2**29:
            yield Plan(
                "digit-remainders",
                "O(log(N) × states × alphabet)",
                steps * cells * (5 * t + 2),
                cells * 2 + q * t,
                8 * cells + 4 * q * t + 65536,
                "modint",
            )

    def cpp(self, plan):
        d = len(self.axes)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int d={d},width=1<<d,full=width-1;
            constexpr int letters[]={{{", ".join(map(str, self.letters))}}};
            const int mod[]={{{", ".join("x." + k for k in self.axes)}}};
            int count=1;
            for(int a:mod)count*=a;
            // 各数の余りを一つの添字にまとめ、許されるビットの組ごとに更新先を作る。
            vector<array<int,size(letters)>> transition(count);
            for(int r=0;r<count;++r)for(int j=0;j<size(letters);++j){{
                int stride=1;
                for(int i=0;i<d;++i){{
                    int v=(r/stride%mod[i]*2+(letters[j]>>i&1))%mod[i];
                    transition[r][j]+=stride*v;
                    stride*=mod[i];
                }}
            }}
            vector<Mint> dp(count*width*width),next(dp.size());
            dp[0]=1;
            // 上限未満になった数と、1 が一度でも現れた数を別々に記録する。
            for(int i=bit_width((unsigned long long)x.{self.limit})-1;i>=0;--i){{
                int top=x.{self.limit}>>i&1?full:0;
                fill(next.begin(),next.end(),0);
                for(int s=0;s<width*width;++s){{
                    int loose=s/width,seen=s%width;
                    for(int j=0;j<size(letters);++j){{
                        int a=letters[j];
                        if(a&~(top|loose))continue;
                        int t=(loose|(top&~a))*width+(seen|a);
                        for(int r=0;r<count;++r)next[t*count+transition[r][j]]+=dp[s*count+r];
                    }}
                }}
                dp.swap(next);
            }}
            Mint ans=0;
            for(int f=0;f<width;++f)ans+=dp[(f*width+full)*count];
            return ans.val();
        }}"""


def multiples(s, oracle, n, axes, mod):
    lo, hi = s.small_bounds(n)
    if s.domain.constraints or s.fields[n]["min"] != 1 or lo != 1 or hi < 7 or hi > 255:
        return
    if any(
        s.fields[k]["type"] != "int"
        or s.fields[k]["min"] != 1
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 3
        for k in axes
    ):
        return

    def ask(x):
        return oracle.ask({n: 3, **dict(zip(axes, x))})

    # Undo "sum over multiples of k" in descending k on every axis.
    table = atoms(axes, (3, 2, 1), ask, lambda d: range(d * 2, 4, d), mod)
    if not any(table.values()) or any(y not in (0, 1) for y in table.values()):
        return
    letters = {0}
    for x, y in table.items():
        if y:
            letters.add(symbol(x))
            letters.add(symbol(v >> 1 for v in x))
    if len(letters) ** hi.bit_length() > 150000:
        return
    if any(y != (symbol(x) in letters and symbol(v >> 1 for v in x) in letters) for x, y in table.items()):
        return
    return Multiples(n, axes, mod, tuple(sorted(letters)))


def infer_tallies(s, oracle, seed, log):
    if s.kind == "vector":
        return infer_common(s, oracle, log)
    if (
        s.kind != "modular"
        or s.domain.cases
        or not 3 <= len(s.fields) <= 5
        or any(v["type"] not in ("int", "int64") for v in s.fields.values())
    ):
        return []
    mod = s.output["modulus"]
    if not 2 < mod < 2**31:
        return []
    limits = [k for k, v in s.fields.items() if v["max"] == max(t["max"] for t in s.fields.values())]
    if s.domain.constraints:
        limits = list(dict.fromkeys(r.get("right") for r in s.domain.constraints if r.get("right") in limits))
    if len(limits) != 1:
        return []
    n = limits[0]
    axes = tuple(k for k in s.fields if k != n)
    m = shifted_product(s, oracle, n, axes, mod) or multiples(s, oracle, n, axes, mod)
    if not m or not any(m.plans(s)):
        return []
    rng = Random(seed ^ 0x414A)
    return identify(s, oracle, [m], (s.draw(rng, i, size=2 + i % 7) for i in range(20)), log)


@dataclass(frozen=True)
class CommonFeature:
    field: str
    rank: str
    meet: str

    def describe(self):
        return dict(topology="subset closure", operator="shared thresholds", **asdict(self))

    def evaluate(self, x):
        from functools import reduce
        from math import gcd
        from operator import and_, or_

        a = x[self.field]
        op = {"and": and_, "or": or_, "divides": gcd}[self.meet]
        opt = min if self.meet == "or" else max
        y = [None] * len(a)
        for indices in combinations(range(len(a)), x[self.rank]):
            v = reduce(op, (a[j] for j in indices))
            for j in indices:
                y[j] = v if y[j] is None else opt(y[j], v)
        return y

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 16:
            return self.evaluate(x)

    def plans(self, s):
        spec = s.fields[self.field]
        n = s.fields[spec["length"]]["max"]
        w = spec["element"]["max"] + 1
        if self.meet != "divides":
            w = 1 << (w - 1).bit_length()
        if max(n, w) >= 2**30:
            return
        yield Plan(
            "shared-threshold",
            "O(N + U log U)",
            n * 3 + 4 * w * w.bit_length(),
            2 * w + n,
            65536 + s.input_bytes() + 8 * (n + w),
            "int64",
            ("score monotone under the inferred partial order",),
        )

    def cpp(self, plan):
        if self.meet == "divides":
            reduction = """
            vector<int> best(hi+1);
            // 倍数の出現数を合計し、条件を満たす約数を小さい順に反映する。
            for(int u=1;u<=hi;++u){
                int count=0;
                for(int v=u;v<=hi;v+=u)count+=freq[v];
                if(count>=k)for(int v=u;v<=hi;v+=u)best[v]=u;
            }"""
            size = "hi+1"
            read = "best[v]"
            index = "v"
        else:
            size = "bit_ceil((unsigned)hi+1)"
            index = "v^(w-1)" if self.meet == "or" else "v"
            read = "best[v^(w-1)]^(w-1)" if self.meet == "or" else "best[v]"
            reduction = """
            // 各上位集合の個数を集め、条件を満たす下位集合の最大値を戻す。
            vector<int> best(w);
            for(int b=1;b<w;b*=2)for(int i=0;i<w;++i)if(!(i&b))freq[i]+=freq[i|b];
            for(int i=0;i<w;++i)if(freq[i]>=k)best[i]=i;
            for(int b=1;b<w;b*=2)for(int i=0;i<w;++i)if(i&b)best[i]=max(best[i],best[i^b]);"""
        return f"""Answer solve(const Input& x){{
            int hi=*max_element(x.{self.field}.begin(),x.{self.field}.end());
            int k=x.{self.rank},w={size};
            vector<int> freq(w);
            for(int v:x.{self.field})++freq[{index}];
            {reduction}
            Answer ans;
            ans.reserve(x.{self.field}.size());
            for(int v:x.{self.field})ans.push_back({read});
            return ans;
        }}"""


def infer_common(s, oracle, log):
    if (
        s.domain.cases
        or s.shifted
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or s.output.get("modulus")
        or "modulus_field" in s.output
        or len(s.domain.constraints) != 1
    ):
        return []
    n = next(iter(s.lengths))
    if s.output.get("length") != n or s.output.get("offset") or s.fields[n]["min"] < 1:
        return []
    f = next((t for t, r in s.fields.items() if r["type"] == "array"), None)
    if f is None or s.fields[f]["element"]["type"] != "int":
        return []
    (k,) = s.fields.keys() - {n, f}
    if (
        s.domain.constraints != [{"kind": "bound", "left": k, "right": n}]
        or s.fields[k]["min"] != 1
        or s.fields[f]["element"]["min"] < 0
        or not 4 <= s.small_bounds(n)[1] <= 16
        or s.small_bounds(n)[0] > 2
    ):
        return []
    lo, hi = s.small_bounds(f + "[$i]")
    if lo > 1 or hi < 6 or s.small_bounds(k)[0] != 1 or s.small_bounds(k)[1] < 3:
        return []

    def case(seq, rank):
        return {n: len(seq), k: rank, f: list(seq)}

    if oracle.ask(case([3, 5], 1)) != [3, 5]:
        return []
    # For two selected items the subset is forced. Its score gives the
    # binary operation before any maximization over alternative subsets.
    models = [
        CommonFeature(f, k, t)
        for t in ("and", "or", "divides")
        if t != "divides" or s.fields[f]["element"]["min"] >= 1
    ]
    probes = (
        case(seq, rank)
        for seq in ((3, 6), (4, 5), (1, 3), (6, 2, 3), (5, 3, 4, 6), (2, 2, 3, 1), (4, 6, 6, 1))
        for rank in range(1, min(len(seq), 3) + 1)
    )
    return identify(s, oracle, models, probes, log)
