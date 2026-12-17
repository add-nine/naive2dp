"""Recover a convolution kernel from prefix counts and synthesize interval sums."""

from dataclasses import asdict, dataclass
from itertools import pairwise
from math import gcd, isqrt
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from recurrence import sparse_laws, weighted_sum


def deconvolve(seq, mod):
    """For F(0)=1, the unique K with F=1+K*F is K=1-1/F."""
    kernel = [0]
    for i in range(1, len(seq)):
        kernel.append((seq[i] - sum(kernel[d] * seq[i - d] for d in range(1, i))) % mod)
    return kernel


def features(records, left, right, lag):
    count = sum(v[left] <= lag <= v[right] for v in records)
    union = int(count > 0)
    return (union, lag * union, count, lag * count)


@dataclass(frozen=True)
class Renewal:
    index: str
    offset: int
    array: str
    left: str
    right: str
    mod: int
    weights: tuple

    def describe(self):
        return {
            "topology": "renewal",
            "features": ["covered", "lag*covered", "multiplicity", "lag*multiplicity"],
            **asdict(self),
        }

    def evaluate(self, x):
        n = x[self.index] - self.offset
        kernel = [0]
        values = [1]
        for i in range(1, n + 1):
            row = features(x[self.array], self.left, self.right, i)
            kernel.append(sum(w * row[j] for j, w in self.weights) % self.mod)
            values.append(sum(kernel[j] * values[i - j] for j in range(1, i + 1)) % self.mod)
        return values[-1]

    def plans(self, schema):
        n = schema.fields[self.index]["max"] - self.offset
        k = schema.fields[schema.fields[self.array]["length"]]["max"]
        if max(n, k) >= 2**31 - 1:
            return
        weighted = any(i % 2 for i, _ in self.weights)
        cells = (1 + weighted) * (n + 1)
        ops = k * (k.bit_length() + n * (4 + 6 * weighted) * len(self.weights))
        yield Plan(
            "interval-convolution",
            "O(K log K + NK)",
            ops,
            cells,
            4 * cells + 32 * k + schema.input_bytes(),
            "modint",
            (
                "unit initial term",
                "first-step weights affine in lag on the interval cover",
            ),
        )

    def cpp(self, plan):
        union = any(i < 2 for i, _ in self.weights)
        weighted = any(i % 2 for i, _ in self.weights)
        prepare = ""
        if union:
            prepare = """
            // 重なった区間をまとめ、各移動幅を一度だけ数える。
            sort(ranges.begin(),ranges.end());
            vector<pair<int,int>> cover;
            for(auto [l,r]:ranges){
                if(cover.empty()||cover.back().second<l)cover.emplace_back(l,r);
                else cover.back().second=max(cover.back().second,r);
            }
            """
        loops = []
        for start, intervals in ((0, "cover"), (2, "ranges")):
            terms = [
                (w, "total" if i % 2 == 0 else "(i*total-moment)")
                for i, w in self.weights
                if start <= i < start + 2
            ]
            if not terms:
                continue
            first = (
                "Mint moment=sum(prefix1,a,b);"
                if weighted and any("moment" in expr for _, expr in terms)
                else ""
            )
            loops.append(f"""
            for(auto [l,r]:{intervals}){{
                if(i<l)continue;
                int a=max(0,i-r),b=i-l;
                Mint total=sum(prefix,a,b);
                {first}
                cur+={weighted_sum(terms, self.mod)};
            }}
            """)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.index}-({self.offset});
            vector<pair<int,int>> ranges;
            for(auto v:x.{self.array}){{
                if(v.{self.left}<=v.{self.right}&&v.{self.left}<=n)
                    ranges.emplace_back(v.{self.left},min<long long>(n,v.{self.right}));
            }}
            {prepare}
            // 過去の値の区間和から、最後の一歩ごとの寄与を求める。
            auto sum=[](const vector<Mint>& p,int l,int r){{ return l?p[r]-p[l-1]:p[r]; }};
            vector<Mint> prefix(n+1);
            {"vector<Mint> prefix1(n+1);" if weighted else ""}
            Mint cur=prefix[0]=1;
            for(int i=1;i<=n;++i){{
                cur=0;
                {"".join(loops)}
                prefix[i]=prefix[i-1]+cur;
                {"prefix1[i]=prefix1[i-1]+i*cur;" if weighted else ""}
            }}
            return cur.val();
        }}
        """


def infer_renewal(schema, oracle, log):
    if schema.kind != "modular" or len(schema.fields) != 3 or len(schema.lengths) != 1:
        return []
    length = next(iter(schema.lengths))
    pair = [k for k, s in schema.fields.items() if s["type"] == "array"]
    if len(pair) != 1:
        return []
    array = pair[0]
    index = next(k for k in schema.fields if k not in (length, array))
    fields = schema.fields[array]["element"].get("fields", {})
    if len(fields) != 2 or schema.fields[index]["type"] not in ("int", "int64"):
        return []
    if any(s["type"] not in ("int", "int64") or s["min"] < 1 for s in fields.values()):
        return []
    mod = schema.output["modulus"]
    a, b = fields
    low, high = schema.small_bounds(index)
    lo, hi = schema.small_bounds(length)
    if not (
        1 < mod < 2**31
        and low == schema.fields[index]["min"]
        and low in (0, 1, 2)
        and 8 <= high <= 64
        and lo == 1
        and 2 <= hi <= 64
    ):
        return []
    for name in (a, b):
        left, right = schema.small_bounds(f"{array}[$i].{name}")
        if left != 1 or right < 5:
            return []
    examples = []
    for pairs in ([(1, 1)], [(2, 5)], [(1, 3), (2, 4)], [(3, 5), (1, 2)], [(5, 2)]):
        records = [{a: l, b: r} for l, r in pairs]
        seq = []
        for n in range(low, min(high, 10) + 1):
            seq.append(oracle.ask({length: len(records), array: records, index: n}))
        examples.append((records, seq))
    # A declared unit value at the first index is the seed itself. Otherwise
    # try a virtual seed just before the first observable index.
    includes_seed = all(seq[0] == 1 for _, seq in examples)
    offset = low if includes_seed else low - 1
    kernels = [(records, deconvolve(seq if includes_seed else [1, *seq], mod)) for records, seq in examples]
    for left, right in ((a, b), (b, a)):
        equations = [
            [*features(records, left, right, d), kernel[d]]
            for records, kernel in kernels
            for d in range(1, len(kernel))
        ]
        for weights in sparse_laws(equations, mod, oracle.budget):
            model = Renewal(index, offset, array, left, right, mod, weights)
            if matches_observations(schema, model, oracle):
                log("deconvolution", observations=len(equations), weights=weights)
                return [model]
    return []


@dataclass(frozen=True)
class Strides:
    key: str
    mod: int
    initial: int
    weight: int
    step: tuple
    reverse: bool

    def describe(self):
        return {"topology": "renewal", "operator": "arithmetic-support", **asdict(self)}

    def evaluate(self, x):
        dp = []
        for v in x[self.key] if self.reverse else reversed(x[self.key]):
            d = self.step[0] + self.step[1] * v
            total = sum(dp[j] for j in range(len(dp) - d, -1, -d))
            dp.append((self.initial + self.weight * total) % self.mod)
        return dp[-1]

    def plans(self, schema):
        f = schema.fields[self.key]
        n = schema.fields[f["length"]]["max"]
        a, b = self.step
        lo, hi = sorted(a + b * f["element"][end] for end in ("min", "max"))
        if lo < 1 or hi + abs(a) >= 2**62 or n >= 2**30:
            return
        # For stride d, pay min(N, total length of all its queries).
        # Split at sqrt(N) only for this bound, not for the implementation.
        direct = n * ((n - 1) // lo + 4)
        yield Plan(
            "stride-direct", "O(N + total jumps)", direct, n, schema.input_bytes() + 4 * n + 65536, "modint"
        )
        root = isqrt(n)
        ops = n * (root + n // (root + 1) + 12)
        yield Plan(
            "stride-buckets",
            "O(N sqrt(N))",
            ops,
            6 * n,
            schema.input_bytes() + 64 * n + 65536,
            "modint",
            ("a cached stride d occurs more than d times",),
        )

    def cpp(self, plan):
        step = linear_cpp(self.step, ("1", "v"))
        cache = plan.schedule == "stride-buckets"
        init = (
            """
            // 各歩幅について全ての移動先を直接たどる回数を求める。
            vector<long long> work(n+1);
            for(int i=0;i<n;++i)work[step(i)]+=(n-1-i)/step(i);
            vector<vector<Mint>> bucket(n+1);
            vector<int> active;
            // 表を更新する方が安い歩幅だけ、位置の余り別に集計する。
            for(int d=1;d<n;++d)if(work[d]>n){
                bucket[d].resize(d);
                active.push_back(d);
            }
        """
            if cache
            else ""
        )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.key}.size();
            auto step=[&](int i){{
                long long v=x.{self.key}[{"n-1-i" if self.reverse else "i"}];
                return int(min<long long>(n,{step}));
            }};
            {init}
            vector<Mint> dp(n);
            // 移動先の値が確定した順に、歩幅の倍数だけ離れた位置を足す。
            for(int i=n-1;i>=0;--i){{
                int d=step(i);
                Mint sum=0;
                {"if(!bucket[d].empty())sum=bucket[d][i%d];else" if cache else ""}
                for(int j=i+d;j<n;j+=d)sum+=dp[j];
                dp[i]={self.initial}+sum{"*" + str(self.weight) if self.weight != 1 else ""};
                {"for(int s:active)bucket[s][i%s]+=dp[i];" if cache else ""}
            }}
            return dp[0].val();
        }}"""


def infer_strides(schema, oracle, seed, log):
    shape = schema.integer_sequence()
    if not shape or schema.kind != "modular":
        return []
    n, key, _ = shape
    low, high = schema.small_bounds(n)
    lo, hi = schema.small_bounds(key + "[$i]")
    if low != 1 or high < 7 or hi - lo < 3 or schema.fields[n]["min"] != 1:
        return []
    mod = schema.output["modulus"]

    def ask(word):
        return oracle.ask({n: len(word), key: word})

    base = ask([lo])
    if gcd(base, mod) != 1 or ask([hi]) != base:
        return []
    inv = pow(base, -1, mod)
    width = min(high, 10)
    rows = []
    weight = None
    for v in range(lo, min(lo + 6, hi + 1)):
        terms = [ask([v] * k) * inv % mod for k in range(1, width + 1)]
        if terms[0] != 1:
            return []
        # Stopping at any position contributes the same constant at each
        # length. First differences turn that source into a unit impulse.
        impulse = [1, *((v - u) % mod for u, v in pairwise(terms))]
        kernel = deconvolve(impulse, mod)
        hits = [i for i, w in enumerate(kernel) if w]
        if not hits:
            continue
        d = hits[0]
        if weight is None:
            weight = kernel[d]
        if hits != list(range(d, width, d)) or any(kernel[j] != weight for j in hits):
            return []
        rows.append(((1, v), d))
    if len(rows) < 3 or min(d for _, d in rows) * 2 >= width:
        return []
    step = fit_integer(rows, unique=True)
    if not step or not step[1] or max(map(abs, step)) >= 2**60:
        return []
    candidates = [Strides(key, mod, base, weight, step, rev) for rev in (False, True)]
    candidates = [m for m in candidates if list(m.plans(schema)) and matches_observations(schema, m, oracle)]
    rng = Random(seed ^ 0x5A36)
    for i in range(20):
        if not candidates:
            return []
        word = rng.choices([u[1] for u, _ in rows] + [hi], k=rng.randint(3, width))
        value = ask(word)
        candidates = [m for m in candidates if m.evaluate({key: word}) == value]
    if len(candidates) != 1:
        return []
    log("stride-recovery", supports=rows, step=step, reverse=candidates[0].reverse)
    return candidates
