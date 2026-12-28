"""Recover a convolution kernel from prefix counts and synthesize interval sums."""

from dataclasses import asdict, dataclass
from itertools import pairwise, permutations
from math import gcd, isqrt
from random import Random

from history import matches_observations
from identify import identify
from indexed import Plan
from linear_fit import ObservedSystem, fit_integer, linear_cpp, recurrence_frontier
from recurrence import sparse_laws, weighted_sum
from series_product import prime
from state_summary import samples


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
class Lags:
    """A reduction over input-supplied positive lags, with optional holes."""

    index: str
    array: str
    blocked: str
    reduction: str
    weights: tuple = ()
    mod: int = 0
    normalize: bool = False

    band: tuple = ()
    interval: tuple = ()
    start: int = 0

    def describe(self):
        return dict(topology="renewal", **asdict(self))

    def evaluate(self, x):
        lags = range(x[self.band[0]], x[self.band[1]] + 1) if self.band else x[self.array]
        if self.interval:
            a, b = self.interval
            holes = {
                i
                for i in range(1, x[self.index] - self.start + 1)
                if any(e[a] <= i + self.start <= e[b] for e in x[self.blocked])
            }
        else:
            holes = set(x[self.blocked]) if self.blocked else set()
        y = []
        for i in range(x[self.index] - self.start + 1):
            if i in holes:
                y.append(0)
            elif self.mod:
                row = lag_row(lags, y)
                v = sum(a * b for a, b in zip(self.weights, row, strict=True))
                y.append(v * pow(len(lags), -1, self.mod) % self.mod if self.normalize else v % self.mod)
            elif self.reduction == "any":
                y.append(i == 0 or any(y[i - d] for d in lags if d <= i))
            else:
                a, b, c, e = self.weights
                merge = max if self.reduction == "max" else min
                y.append(merge((a * y[i - d] + b * i + c * d + e for d in lags if d <= i), default=0))
        return y[-1]

    def plans(self, s):
        t = s.fields[self.index]["max"]
        n = s.fields[s.fields[self.array]["length"]]["max"] if self.array else 0
        m = s.fields[s.fields[self.blocked]["length"]]["max"] if self.blocked else 0
        if self.reduction == "any":
            width = s.fields[self.band[1]]["max"] if self.band else s.fields[self.array]["element"]["max"]
            if 1 <= width <= 63 and t < 2**62 and m < 2**30:
                size = t.bit_length() * width
                yield Plan(
                    "powered-lags",
                    "O(M log M + (M + D) D log T + N)",
                    4 * size * (m + width + 1) + 5 * m * (m + 1).bit_length() + n,
                    2 * m + size,
                    s.input_bytes() + 32 * m + 8 * size + 65536,
                    "bit mask",
                )
        if self.band or self.interval or max(t, n, m) >= 1 << 30:
            return
        if self.weights and not self.mod:
            a, b, c, e = self.weights
            # At most t edges. Each can change the absolute score by
            # at most |b|t+|c|t+|e|, even for alternating sign.
            if abs(a) > 1 or t * ((abs(b) + abs(c)) * t + abs(e)) >= 1 << (31 if s.kind == "int" else 63):
                return
        yield Plan(
            "lag-fold",
            "O(T N + M)",
            (t + 1) * (n * (5 if self.mod else 3) + 2) + m,
            2 * (t + 1),
            s.input_bytes() + 10 * (t + 1) + 1024,
            "modint" if self.mod else "int64",
        )

    def cpp(self, plan):
        if plan.schedule == "powered-lags":
            return powered_lags(self)
        prefix, setup, skip = "", "", ""
        if self.blocked:
            setup = f"""
            vector<char> blocked(t+1);
            for(auto v:x.{self.blocked})if(v<=t)blocked[v]=1;"""
            skip = "if(blocked[i])continue;"
        finish = ""
        if self.mod:
            prefix = "#include <atcoder/modint>"
            setup += f"using Mint=atcoder::static_modint<{self.mod}>;"
            if self.normalize:
                setup += "const Mint inv=Mint(n).inv();"
                finish = "dp[i]*=inv;"
            ty = "Mint"
            a, b, c, h, u, v = self.weights
            init = weighted_sum([(c, "Mint(i==0)")], self.mod) if c else "0"
            gain = weighted_sum([(k, m) for k, m in [(a, "dp[i-d]"), (b, "Mint(d)*dp[i-d]")] if k], self.mod)
            over = weighted_sum(
                [(k, m) for k, m in [(h, "Mint(1)"), (u, "Mint(j==0)"), (v, "Mint(j==n-1)")] if k], self.mod
            )
            body = f"if(d<=i)dp[i]+={gain};else dp[i]+={over};"
        elif self.reduction == "any":
            ty, init, body = "char", "i==0", "if(d<=i&&dp[i-d]){dp[i]=1;break;}"
        else:
            ty, init = "long long", "0;bool found=false"
            gain = linear_cpp(self.weights, ("dp[i-d]", "i", "d", "1"))
            body = f"""if(d>i)continue;
                long long v={gain};
                dp[i]=found?{self.reduction}(dp[i],v):v;
                found=true;"""
        return f"""{prefix}
        Answer solve(const Input& x){{
            const auto& steps=x.{self.array};
            int n=steps.size(),t=x.{self.index};
            {setup}
            // 移動幅は全て正なので、小さい添字から順番に遷移先の値が確定する。
            vector<{ty}> dp(t+1);
            for(long long i=0;i<=t;++i){{
                {skip}
                dp[i]={init};
                for(int j=0;j<n;++j){{
                    long long d=steps[j];
                    {body}
                }}
                {finish}
            }}
            return dp[t]{".val()" if self.mod else ""};
        }}"""


def lag_row(lags, y):
    i = len(y)
    return (
        sum(y[i - d] for d in lags if d <= i),
        sum(d * y[i - d] for d in lags if d <= i),
        int(i == 0),
        sum(d > i for d in lags),
        int(lags[0] > i),
        int(lags[-1] > i),
    )


def lag_laws(s, oracle, t, a, log):
    length = s.fields[a]["length"]
    lo, hi = s.small_bounds(length)
    left, right = s.small_bounds(a + "[$i]")
    low, high = s.small_bounds(t)
    if not (
        1 <= lo <= 3 and 4 <= hi <= 64 and left == 1 and right >= 3 and low in (0, 1) and 7 <= high <= 128
    ):
        return
    if s.kind == "modular":
        p = s.output["modulus"]
        if low != 0 or not prime(p):
            return
        # A normalization is legal only if every possible denominator is a unit.
        systems = {
            avg: ObservedSystem(6, p) for avg in (False, True) if not avg or s.fields[length]["max"] < p
        }
        series = {steps: [] for steps in ((1, 2, 3), (3, 1, 3, 2), (2, 1, 1), (1, 3, 2, 3))}

        def point(steps, i):
            return {length: len(steps), a: list(steps), t: i}

        def features(avg, steps, seq):
            scale = pow(len(steps), -int(avg), p)
            return tuple(v * scale % p for v in lag_row(steps, seq))

        fits = recurrence_frontier(s, oracle, series, 6, systems, point, features, log)
        for avg, w in fits.items():
            if any(w[:2]):
                yield Lags(t, a, "", "sum", w, p, avg)
        return
    # Duplicating one action makes min and max identical. Identify
    # the local affine law first, then separate reductions on mixtures.
    equations = []
    for d in (1, 2, 3):
        y = [0] * d
        for i in range(d, 8):
            x = {length: lo, a: [d] * lo, t: i}
            if not s.domain.legal(x):
                return
            y.append(oracle.ask(x))
            equations.append(((y[i - d], i, d, 1), y[i]))
    w = fit_integer(equations, unique=True)
    if w and abs(w[0]) == 1:
        for reducer in ("min", "max"):
            yield Lags(t, a, "", reducer, w)


def infer_lags(s, oracle, seed, log):
    if model := interval_lags(s, oracle, seed, log):
        return model
    if (
        s.kind not in ("int", "int64", "bool", "modular")
        or s.shifted
        or s.domain.cases
        or s.domain.structural
        or s.graphs
    ):
        return []
    cols = [k for k, f in s.fields.items() if f["type"] == "array"]
    axes = set(s.fields) - s.lengths - set(cols)
    if not 1 <= len(cols) <= 2 or len(axes) != 1 or len(s.lengths) != len(cols):
        return []
    (t,) = axes
    if (
        s.fields[t]["type"] not in ("int", "int64")
        or s.fields[t]["min"] < 0
        or not 7 <= s.small_bounds(t)[1] <= 128
    ):
        return []
    for k in cols:
        item = s.fields[k]["element"]
        length = s.fields[k]["length"]
        if (
            item["type"] not in ("int", "int64")
            or item["min"] < 1
            or s.fields[length]["min"] < 1
            or s.small_bounds(length)[1] > 128
        ):
            return []
    if s.kind == "bool":
        models = [Lags(t, a, next((b for b in cols if b != a), ""), "any") for a in cols]
    elif len(cols) == 1:
        if result := infer_orbit(s, oracle, seed, log, t, cols[0]):
            return result
        models = list(lag_laws(s, oracle, t, cols[0], log))
    else:
        return []
    return identify(s, oracle, models, samples(s, seed), log)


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


@dataclass(frozen=True)
class Orbit:
    steps: str
    data: str
    first: int
    reward: tuple
    advance: tuple

    def describe(self):
        return {"topology": "renewal", "operator": "weighted orbit", **asdict(self)}

    def evaluate(self, x):
        row = x[self.data]
        i = self.first % len(row)
        a, b, c = self.advance
        u, v = self.reward
        value = 0
        for _ in range(x[self.steps]):
            value += u + v * row[i]
            i = (a + b * i + c * row[i]) % len(row)
        return value

    def plans(self, s):
        item = s.fields[self.data]
        n = s.fields[item["length"]]["max"]
        k = s.fields[self.steps]["max"]
        u, v = map(abs, self.reward)
        if (u + v * item["element"]["max"]) * k >= 2 ** (31 if s.kind == "int" else 62):
            return
        yield Plan("weighted-orbit", "O(N)", 30 * n, 3 * n + 1, 24 * (n + 1) + 65536)

    def cpp(self, plan):
        reward = linear_cpp(self.reward, ("1", "a[i]"))
        advance = linear_cpp(self.advance, ("1", "(long long)i", "(long long)a[i]"))
        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.data};
            const int n=a.size();
            const long long k=x.{self.steps};
            vector<int> seen(n,-1);
            vector<long long> total={{0}};
            int i={"n-1" if self.first else "0"};
            // 同じ添字を再び参照するまで、各手の累積値を記録する。
            while(seen[i]<0 && (long long)total.size()<=k){{
                seen[i]=total.size()-1;
                total.push_back(total.back()+({reward}));
                i=(({advance})%n+n)%n;
            }}
            if(k<(long long)total.size())return total[k];
            // 一周ごとの増分と、最後に残る部分の値を合わせる。
            int start=seen[i],period=total.size()-1-start;
            long long loops=(k-start)/period;
            return (total.back()-total[start])*loops+total[start+(k-start)%period];
        }}"""


def infer_orbit(s, oracle, seed, log, t, col):
    from itertools import product

    if (
        s.kind not in ("int", "int64")
        or s.domain.constraints
        or s.fields[col]["element"]["type"] != "int"
        or s.fields[t]["max"] < 100000
        or s.small_bounds(t)[0] > 1
    ):
        return []
    length = s.fields[col]["length"]
    low, high = s.small_bounds(length)
    lo, hi = s.small_bounds(col + "[$i]")
    size = min(high, hi - lo + 1, 13)
    if size < max(low + 1, 5) or s.fields[length]["max"] >= 2**30:
        return []
    rng = Random(seed + 1265)

    def obj(row, k):
        return {t: k, length: len(row), col: row}

    def labels(n):
        return rng.sample(range(lo, min(hi + 1, lo + 4 * n)), n)

    # Determine the emitted amount without knowing the addressing rule.
    eq = []
    for v in (lo, lo + 1, lo + 3):
        eq.append(((1, v), oracle.ask(obj([v] * size, 1))))
    reward = fit_integer(eq, unique=True)
    if not reward or not reward[1]:
        return []
    live = None
    for attempt in range(6):
        row = labels(size - attempt % 2)
        # Give each cell a distinct reward. A time difference reveals
        # exactly which cell was read, without tracing the source.
        indices = {reward[0] + reward[1] * v: i for i, v in enumerate(row)}
        total = 0
        order = []
        for step in range(1, 5):
            y = oracle.ask(obj(row, step))
            if y - total not in indices:
                return []
            order.append(indices[y - total])
            total = y
        if order[0] not in (0, len(row) - 1):
            return []
        first = 0 if order[0] == 0 else -1
        if live is None:
            live = {(first, coeff) for coeff in product(range(-2, 3), repeat=3)}
        live = {
            (p, (a, b, c))
            for p, (a, b, c) in live
            if p == first and all((a + b * i + c * row[i]) % len(row) == j for i, j in pairwise(order))
        }
        if not live:
            return []
        if len(live) == 1:
            break
    if len(live) != 1:
        return []
    p, law = live.pop()
    model = Orbit(t, col, p, reward, law)
    if not any(model.plans(s)):
        return []

    def probes():
        for i in range(24):
            n = rng.randint(low, high)
            values = rng.choices(range(lo, hi + 1), k=n)
            yield obj(values, rng.randint(2, s.small_bounds(t)[1]))

    return identify(s, oracle, [model], probes(), log)


def powered_lags(model):
    if model.band:
        steps = f"for(int d=x.{model.band[0]};d<=x.{model.band[1]};++d)"
    else:
        steps = f"for(int d:x.{model.array})"
    init = ""
    if model.interval:
        a, b = model.interval
        init = f"for(auto e:x.{model.blocked})blocked.emplace_back(e.{a},e.{b});"
    elif model.blocked:
        init = f"for(auto v:x.{model.blocked})blocked.emplace_back(v,v);"
    return f"""
    Answer solve(const Input& x){{
        using Mask=unsigned long long;
        Mask steps=0;
        {steps}steps|=1ULL<<(d-1);
        if(!steps)return false;
        const long long n=x.{model.index};
        const int width=bit_width(steps);
        // 各ビットが参照する直前の位置を持ち、遷移を二回ずつ合成する。
        vector jump(bit_width((Mask)n),vector<Mask>(width));
        if(!n)return {"true" if not model.blocked else "ranges::find(x." + model.blocked + ",0)==x." + model.blocked + ".end()" if not model.interval else "false"};
        jump[0][0]=steps;
        for(int i=1;i<width;++i)jump[0][i]=1ULL<<(i-1);
        for(int j=1;j<int(jump.size());++j)
            for(int i=0;i<width;++i)
                for(Mask r=jump[j-1][i];r;r&=r-1)
                    jump[j][i]|=jump[j-1][countr_zero(r)];
        Mask state=1;
        auto advance=[&](long long len){{
            for(int j=0;len;len>>=1,++j)if(len&1){{
                Mask next=0;
                for(int i=0;i<width;++i)if(state&jump[j][i])next|=1ULL<<i;
                state=next;
            }}
        }};
        vector<pair<long long,long long>> blocked;
        {init}
        sort(blocked.begin(),blocked.end());
        long long p={model.start};
        for(auto [a,b]:blocked){{
            {"if(a==0)return false;" if not model.start else ""}
            a=max(a,p+1);
            b=min(b,n);
            if(b<a)continue;
            // 通れる区間は累乗を使って進め、通れない区間は新しい位置を 0 にする。
            advance(a-p-1);
            if(b-a+1>=width)return false;
            state=(state<<(b-a+1))&((1ULL<<width)-1);
            p=b;
        }}
        advance(n-p);
        return state&1;
    }}"""


@dataclass(frozen=True)
class ActiveBlocks:
    index: str
    array: str
    left: str
    right: str
    width: int
    blank: int
    gain: int
    repeat: int
    mod: int

    def describe(self):
        return {"topology": "renewal", "operator": "active blocks", **asdict(self)}

    def evaluate(self, x):
        total = [1]
        rows = [[0] for _ in x[self.array]]
        for i in range(1, x[self.index] + 1):
            for r, e in zip(rows, x[self.array]):
                r.append(
                    (self.gain * total[i - self.width] + self.repeat * r[i - self.width]) % self.mod
                    if e[self.left] <= i + 1 - self.width and i <= e[self.right]
                    else 0
                )
            total.append((self.blank * total[-1] + sum(r[-1] for r in rows)) % self.mod)
        return total[-1]

    def plans(self, s):
        n = s.fields[self.index]["max"]
        m = s.fields[s.fields[self.array]["length"]]["max"]
        if max(n, m) >= 2**29:
            return
        yield Plan(
            "active-blocks",
            "O(N + M D)",
            28 * n + 18 * self.width * m + 200,
            4 * n + (self.width + 2) * m,
            s.input_bytes() + 32 * n + (self.width * 4 + 40) * m + 65536,
            "modint",
        )

    def cpp(self, plan):
        d = self.width
        # An entering key needs the inverse of the common affine tag exactly once.
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.index},m=x.{self.array}.size();
            constexpr int d={d};
            const Mint factor={self.repeat},inverse=factor.inv();
            vector<int> enter(n+2,-1),leave(n+2,-1),next_in(m),next_out(m);
            for(int j=0;j<m;++j){{
                auto e=x.{self.array}[j];
                int l=e.{self.left}+d-1,r=e.{self.right};
                if(l>r)continue;
                next_in[j]=exchange(enter[l],j);
                next_out[j]=exchange(leave[r+1],j);
            }}
            // 同じ余りの全候補が受ける一次変換をまとめ、区間の両端だけ個別に処理する。
            array<Mint,d> sum{{}},scale,shift{{}},inv;
            scale.fill(1);inv.fill(1);
            vector<array<Mint,d>> origin(m);
            vector<Mint> dp(n+1);
            dp[0]=1;
            int active=0;
            for(int i=1;i<=n;++i){{
                for(int j=leave[i];j!=-1;j=next_out[j]){{
                    --active;
                    for(int t=0;t<d;++t)sum[t]-=scale[t]*origin[j][t]+shift[t];
                }}
                for(int j=enter[i];j!=-1;j=next_in[j]){{
                    ++active;
                    for(int t=0;t<d;++t)origin[j][t]=-shift[t]*inv[t];
                }}
                // 同じ候補を続けて選ぶ場合の補正を、合計にも同じように適用する。
                int t=i%d;
                Mint add=i>=d?dp[i-d]*{self.gain}:Mint(0);
                sum[t]=factor*sum[t]+active*add;
                shift[t]=factor*shift[t]+add;
                scale[t]*=factor;
                inv[t]*=inverse;
                dp[i]=dp[i-1]*{self.blank}+sum[t];
            }}
            return dp[n].val();
        }}"""


def interval_lags(s, oracle, seed, log):
    from choices import columns, ref

    if s.kind not in ("bool", "modular") or s.domain.cases or s.shifted or len(s.fields) not in (3, 5):
        return []
    cols = columns(s)
    if len(cols) != 2 or cols[0].array != cols[1].array or not all(c.attr and c.minimum == 1 for c in cols):
        return []
    ncols = s.lengths
    if len(ncols) != 1:
        return []
    (m,) = ncols
    l, r = cols
    arr = l.array
    names = s.fields.keys() - {arr, m}
    if any(s.fields[k]["type"] not in ("int", "int64") for k in names):
        return []
    bounds = {e["left"]: e["right"] for e in s.domain.constraints if e["kind"] == "bound"}
    if len(bounds) != len(s.domain.constraints) or any(r.get("coeff") for r in s.domain.constraints):
        return []
    u, v = (ref(c).replace("$i", "*") for c in cols)
    if bounds.get(v) not in names:
        return []
    n = bounds[v]
    if s.fields[n]["min"] < 1:
        return []
    lo, hi = s.small_bounds(n)
    if not 6 <= hi <= 128 or not 2 <= s.small_bounds(m)[1] <= 64:
        return []
    if any(s.small_bounds(ref(c))[0] != 1 or s.small_bounds(ref(c))[1] < 6 for c in cols):
        return []

    def obj(t, intervals, **kw):
        return {n: t, m: len(intervals), arr: [{l.attr: i, r.attr: j} for i, j in intervals], **kw}

    models = []
    if s.kind == "bool" and len(names) == 3 and lo == 2 and s.small_bounds(m)[0] == 0 and bounds.get(u) == n:
        for a, b in permutations(sorted(names - {n})):
            if (
                bounds != {a: b, u: n, v: n}
                or s.fields[b]["max"] > 63
                or any(
                    s.fields[q]["min"] < 1 or s.small_bounds(q)[0] != 1 or s.small_bounds(q)[1] < 3
                    for q in (a, b)
                )
            ):
                continue
            # Block every intermediate point. Reachability now tests one possible lag in isolation.
            for p, q in ((1, 1), (1, 3), (2, 3)):
                for d in range(1, 5):
                    x = obj(d + 1, [(2, d)] if d > 1 else [], **{a: p, b: q})
                    if not s.domain.legal(x) or not s.within_small(x) or oracle.ask(x) != (p <= d <= q):
                        return []
            models = [Lags(n, "", arr, "any", band=(a, b), interval=(l.attr, r.attr), start=1)]
    if (
        s.kind == "modular"
        and len(names) == 1
        and lo == 1
        and s.small_bounds(m)[0] <= 1
        and bounds == {u: v, v: n}
    ):
        mod = s.output["modulus"]
        if mod >= 2**31 or not prime(mod):
            return []
        # One interval reveals the first possible block, then the interaction
        # between two consecutive copies of the same block.
        y = [1] + [oracle.ask(obj(t, [(1, t)])) for t in range(1, 7)]
        for d in (2, 3):
            if any(y[t] != pow(y[1], t, mod) for t in range(2, d)):
                continue
            gain = (y[d] - y[1] * y[d - 1]) % mod
            if not gain:
                continue
            q = (y[2 * d] - y[1] * y[2 * d - 1] - gain * y[d]) * pow(gain, -1, mod) % mod
            if q:
                models.append(ActiveBlocks(n, arr, l.attr, r.attr, d, y[1], gain, q, mod))
    if not models:
        return []
    rng = Random(seed + 3467)

    def probes():
        if s.kind == "modular":
            for t in range(4, 7):
                for z in ([(1, t)] * 2, [(1, t - 1), (2, t)], [(1, 2), (3, t)]):
                    yield obj(t, z)
        for i in range(22):
            yield s.draw(rng, i, size=2 + i % 6)

    return identify(s, oracle, models, probes(), log)
