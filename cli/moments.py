"""Observe range actions on short arrays. Lower a closed set of moments to ACL."""

from dataclasses import asdict, dataclass, replace
from itertools import pairwise, permutations
from random import Random

from choices import columns, ref
from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from recurrence import residue_cpp
from state_summary import samples

FEATURES = ("1", "len", "sum", "square", "len*len", "len*sum", "sum*sum")


@dataclass(frozen=True)
class Moments:
    length: str
    queries: str
    field: str
    keys: tuple
    mod: int
    scale: int
    coefficients: tuple = ()

    def describe(self):
        return {
            "topology": "range",
            "summary": ("len", "sum", "square")[: self.order + 1],
            "features": FEATURES,
            "update": "v <- scale*v + input",
            **asdict(self),
        }

    @property
    def order(self):
        return 2 if self.coefficients[3] else 1

    def rows(self, x):
        # Interpret updates on the actual cells, independently of the
        # aggregated action and of the order of segment tree composition.
        a = [0] * x[self.length]
        for q in x[self.field]:
            l, r, w = (q[c] for c in self.keys)
            lo = max(0, l - 1)
            hi = min(max(0, r), len(a))
            for i in range(lo, hi):
                a[i] = (a[i] * self.scale + w) % self.mod
            v = a[lo:hi]
            n, s = len(v), sum(v)
            yield 1, n, s, sum(y * y for y in v), n * n, n * s, s * s

    def evaluate(self, x):
        return [
            sum(a * b for a, b in zip(self.coefficients, row, strict=True)) % self.mod for row in self.rows(x)
        ]

    def plans(self, schema):
        n, q = (schema.fields[k]["max"] for k in (self.length, self.queries))
        if max(n, q) >= 2**29:
            return
        yield Plan("range-scan", "O(N Q)", q * (n * 5 + 8), n + q, 4 * n + 8 * q, "modint")
        size = 1 << max(n - 1, 0).bit_length()
        cells = (2 * size + n) * (self.order + 1) + 2 * size
        yield Plan(
            "range-lazy",
            "O(N + Q log(N+1))",
            12 * size + q * 64 * (size.bit_length() + 1),
            cells + q,
            4 * cells + 8 * q,
            "modint",
            ("affine action on additive power sums",),
        )

    def cpp(self, plan):
        l, r, w = self.keys
        lazy = plan.schedule == "range-lazy"
        square = self.order == 2
        fields = "len,sum,square" if square else "len,sum"
        combine = ",a.square+b.square" if square else ""
        # The binomial formula requires exactly the lower moments. Composition
        # in ACL maps f after g, which matters for a non-translation action.
        second = ",f.a*f.a*s.square+2*f.a*f.b*s.sum+f.b*f.b*s.len" if square else ""
        code = f"""#include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        struct Summary{{Mint {fields};}};
        """
        if lazy:
            code += f"""#include <atcoder/lazysegtree>
            Summary merge_range(Summary a,Summary b){{return {{a.len+b.len,a.sum+b.sum{combine}}};}}
            Summary empty_range(){{return {{}};}}
            struct Change{{Mint a,b;}};
            // 各要素を a 倍して b を足した後の集計値を求める。
            Summary transform_range(Change f,Summary s){{
                return {{s.len,f.a*s.sum+f.b*s.len{second}}};
            }}
            Change compose(Change f,Change g){{return {{f.a*g.a,f.a*g.b+f.b}};}}
            Change identity_change(){{return {{1,0}};}}
            """
            setup = """vector<Summary> init(n);
            for(auto& s:init)s.len=1;
            atcoder::lazy_segtree<Summary,merge_range,empty_range,Change,transform_range,compose,identity_change> seg(init);"""
            update = f"""seg.apply(l,r,Change{{{self.scale},w}});
            auto s=seg.prod(l,r);"""
        else:
            setup = "vector<Mint> a(n);"
            update = f"""Summary s{{}};
            s.len=r-l;
            for(int i=l;i<r;++i){{
                a[i]=a[i]*({self.scale})+w;
                s.sum+=a[i];
                {"s.square+=a[i]*a[i];" if square else ""}
            }}"""
        terms = []
        for w_i, feature in zip(self.coefficients, FEATURES, strict=True):
            if not w_i:
                continue
            term = "*".join("s." + col for col in feature.split("*")) if feature != "1" else "Mint(1)"
            if w_i != 1:
                term = f"({residue_cpp(w_i, self.mod)})*" + term
            terms.append(term)
        return (
            code
            + f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            {setup}
            Answer ans;
            ans.reserve(x.{self.queries});
            for(const auto& q:x.{self.field}){{
                // 1 始まりの閉区間を半開区間に変換して更新する。
                int l=clamp<long long>(q.{l},1,n+1)-1;
                int r=clamp<long long>(q.{r},l,n);
                Mint w=q.{w};
                {update}
                ans.push_back(({"+".join(terms)}).val());
            }}
            return ans;
        }}"""
        )


def infer_moments(schema, oracle, seed, log):
    if len(schema.fields) == 3 and len(schema.domain.constraints) == 1 and not schema.domain.cases:
        (desc,) = schema.domain.constraints
        if desc["kind"] == "permutation":
            p = desc["array"]
            n = schema.fields[p]["length"]
            (k,) = schema.fields.keys() - {n, p}
            if schema.fields[k]["type"] in ("int", "int64"):
                if schema.kind == "modular":
                    return infer_end_moves(
                        schema, oracle, n, p, k, desc.get("base", 1), seed, log
                    ) or infer_swaps(schema, oracle, n, p, k, desc.get("base", 1), seed, log)
                if schema.kind in ("int", "int64"):
                    return infer_gaps(schema, oracle, n, p, k, desc.get("base", 1), seed, log)
    if (
        schema.kind != "vector"
        or "modulus" not in schema.output
        or len(schema.fields) != 3
        or schema.domain.structural
    ):
        return []
    q = schema.output["length"]
    cols = columns(schema)
    if len(cols) != 3 or len({c.array for c in cols}) != 1 or any(not c.attr for c in cols):
        return []
    field = cols[0].array
    if schema.fields[field]["length"] != q:
        return []
    (n,) = set(schema.fields) - {q, field}
    if schema.fields[n]["type"] not in ("int", "int64") or schema.fields[n]["min"] < 1:
        return []
    if any(not 4 <= schema.small_bounds(k)[1] <= 32 for k in (n, q)):
        return []
    mod = schema.output["modulus"]
    rng = Random(seed ^ 0x5EA)
    data = []
    # Alternate overlapping intervals and independently perturbed update sizes.
    # All columns get a chance to be an endpoint, even when their domains coincide.
    for i in range(16):
        x = schema.draw(rng, i + 3, size=32)
        for row in x[field]:
            for c in cols:
                if ref(c).replace("$i", "*") in schema.domain.bounds.limits:
                    continue
                a, b = schema.small_bounds(ref(c))
                row[c.attr] = rng.randint(a, min(b, max(a, x[n]))) if i % 3 else rng.randint(a, b)
        data.append((x, oracle.ask(x)))
    models = []
    for perm in permutations(cols):
        for scale in (1, 0, -1):
            m = Moments(n, q, field, tuple(c.attr for c in perm), mod, scale)
            rows = [
                [*features, y] for x, values in data for features, y in zip(m.rows(x), values, strict=True)
            ]
            w = solve_mod(rows, mod)
            if w and any(w[j] for j in (2, 3, 5, 6)):
                models.append(replace(m, coefficients=w))
    return identify(schema, oracle, models, samples(schema, seed), log)


@dataclass(frozen=True)
class SwapMoments:
    n: str
    array: str
    steps: str
    base: int
    mod: int
    average: bool
    coeff: tuple = ()

    def describe(self):
        return {
            "topology": "permutation",
            "operator": "pair action",
            "features": ["distance", "product", "sum", "sum of squares", "constant"],
            **asdict(self),
        }

    def features(self, x):
        p = x[self.array]
        n = len(p)

        def local(a, b):
            return abs(a - b), a * b, a + b, a * a + b * b, 1

        def add(items):
            return [sum(t) for t in zip(*items)]

        row = [add(local(a, b) for b in p if b != a) for a in p]
        current = add(local(a, b) for a, b in pairwise(p))
        incident = add(row[1:] + row[:-1])
        global_sum = [2 * (n - 1) * v for v in add(row)]
        count = n * (n - 1) // 2
        scale = pow(count, -1, self.mod) if self.average else 1
        for _ in range(x[self.steps]):
            current = [(a * (count - 2 * n + 2) + b) * scale % self.mod for a, b in zip(current, incident)]
            incident = [(a * (count - n) + b) * scale % self.mod for a, b in zip(incident, global_sum)]
            global_sum = [a * count * scale % self.mod for a in global_sum]
        return current

    def evaluate(self, x):
        return sum(a * b for a, b in zip(self.coeff, self.features(x))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 24 and x[self.steps] <= 50:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        k = s.fields[self.steps]["max"]
        if n < min(self.mod, 1 << 29) and k < 2**30:
            yield Plan(
                "swap-moments",
                "O(N+M)",
                n * 38 + k * 12 + 200,
                n + 5,
                s.input_bytes() + 8 * n + 65536,
                "modint",
            )

    def cpp(self, plan):
        def expr(terms):
            tokens = [f"Mint({w})*({t})" for w, t in zip(self.coeff, terms) if w]
            return "+".join(tokens) or "Mint(0)"

        pair = expr(("abs(u-v)", "Mint(u)*v", "u+v", "Mint(u)*u+Mint(v)*v", "1"))
        score = expr(("tri(i)+tri(n-i-1)", "x*(sum-x)", "sum+(n-2)*x", "squares+(n-2)*x*x", "n-1"))
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            const auto& p=x.{self.array};
            auto pair_score=[](int u,int v){{return {pair};}};
            auto tri=[](int v){{return Mint(1LL*v*(v+1)/2);}};
            Mint sum=0,squares=0;
            for(int v:p)sum+=v,squares+=Mint(v)*v;
            // 各値を片端とする全ての組の得点を集計する。
            vector<Mint> row(n);
            Mint all=0;
            for(int i=0;i<n;++i){{
                Mint x=i+{self.base};
                row[i]={score};
                all+=row[i];
            }}
            // 隣接対、片端が共通の対、全ての対の三つの総和を同時に更新する。
            Mint adjacent=0,incident=0,global=all*(2*n-2),ways=tri(n-1);
            for(int i=1;i<n;++i){{
                adjacent+=pair_score(p[i-1],p[i]);
                incident+=row[p[i-1]-{self.base}]+row[p[i]-{self.base}];
            }}
            for(int t=0;t<x.{self.steps};++t){{
                adjacent=adjacent*(ways-2*n+2)+incident;
                incident=incident*(ways-n)+global;
                global*=ways;
            }}
            {"adjacent/=ways.pow(x." + self.steps + ");" if self.average else ""}
            return adjacent.val();
        }}"""


def infer_swaps(s, oracle, n, p, m, base, seed, log):
    from linear_fit import ObservedSystem, back_substitute
    from series_product import prime

    mod = s.output["modulus"]
    left, right = s.small_bounds(n)
    lo, hi = s.small_bounds(m)
    if not (
        s.fields[n]["min"] >= 1
        and left <= 3
        and 5 <= right <= 10
        and s.fields[m]["min"] >= 0
        and lo <= 1
        and 2 <= hi <= 12
        and mod < 2**31
        and prime(mod)
    ):
        return []
    rng = Random(seed)
    models = []
    train = []
    for i in range(40):
        size = left + i % (min(right, 6) - left + 1)
        train.append({n: size, p: rng.sample(range(base, base + size), size), m: 1 if i < 12 else 2})
    # Competing group actions use the same labelled observations. Prioritize
    # rows increasing rank, then verify the recovered statistic on more steps.
    types = [(ReversalMoments, 8)]
    if s.fields[n]["min"] >= 2:
        types.append((SwapMoments, 5))
    for action, width in types:
        for average in (False, True):
            initial = action(n, p, m, base, mod, average)
            if not any(initial.plans(s)):
                continue
            system = ObservedSystem(width, mod)
            confirmed = 0
            for x in train:
                row = initial.features(x)
                if system.predict(row) is None:
                    system.add(row, oracle.ask(x), x)
                elif len(system.pivots) == width and x[m] == 2:
                    system.add(row, oracle.ask(x), x)
                    confirmed += 1
                if system.failure or confirmed >= 5:
                    break
            if system.failure or len(system.pivots) != width:
                continue
            coeff = back_substitute(system.pivots, mod)
            if coeff and any(coeff[:4]):
                models.append(replace(initial, coeff=tuple(coeff)))
    return identify(s, oracle, models, samples(s, seed, 40), log) if models else []


@dataclass(frozen=True)
class GapHistogram:
    n: str
    field: str
    key: str
    slope: int
    multiple: int
    bias: int
    equality: bool
    limit: int

    def describe(self):
        return {"topology": "range", "operator": "extrema histogram", **asdict(self)}

    def evaluate(self, x):
        threshold = self.multiple * x[self.key] + self.bias
        result = 0
        p = x[self.field]
        for l, v in enumerate(p):
            lo = hi = v
            for r in range(l, len(p)):
                lo = min(lo, p[r])
                hi = max(hi, p[r])
                score = hi - lo + self.slope * (r - l)
                result += score == threshold if self.equality else score <= threshold
        return result

    def bounded_evaluate(self, x):
        if x[self.n] <= 150:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n >= 2**26 or s.kind == "int" and n * (n + 1) // 2 >= 2**31:
            return
        size = 1 << (n - 1).bit_length()
        k = self.limit + 1
        cells = size * (2 * k + 3) + 2 * n
        yield Plan(
            "extrema-histogram",
            "O(N (K+1) log N)",
            n * n.bit_length() * (k + 1) * 16,
            cells,
            4 * cells + 16 * n + s.input_bytes() + 65536,
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/lazysegtree>
        constexpr int width={self.limit + 1};
        struct Counts{{
            int low=1<<29;
            array<int,width> freq{{}};
        }};
        // 最小値から一定の幅だけ度数を残す。区間加算では最小値だけが変わる。
        Counts join_counts(Counts a,Counts b){{
            if(a.low>b.low)swap(a,b);
            int offset=b.low-a.low;
            for(int i=offset;i<width;++i)a.freq[i]+=b.freq[i-offset];
            return a;
        }}
        Counts empty_counts(){{return {{}};}}
        Counts add_all(int v,Counts a){{
            if(a.freq[0])a.low+=v;
            return a;
        }}
        int compose_add(int a,int b){{return a+b;}}
        int zero_add(){{return 0;}}
        Answer solve(const Input& x){{
            int n=x.{self.n},target={self.multiple}*x.{self.key}{self.bias:+d};
            const auto& a=x.{self.field};
            atcoder::lazy_segtree<Counts,join_counts,empty_counts,int,add_all,compose_add,zero_add> seg(n);
            vector<int> high,low;
            long long ans=0;
            for(int r=0;r<n;++r){{
                // 右端を追加し、最大値または最小値が変わる左端の範囲に差分を加える。
                auto extend=[&](vector<int>& stack,int sign){{
                    while(!stack.empty()&&sign*a[stack.back()]<sign*a[r]){{
                        int i=stack.back();
                        stack.pop_back();
                        int l=stack.empty()?0:stack.back()+1;
                        seg.apply(l,i+1,sign*(a[r]-a[i]));
                    }}
                    stack.push_back(r);
                }};
                extend(high,1);
                extend(low,-1);
                {"seg.apply(0,r," + str(self.slope) + ");" if self.slope else ""}
                seg.set(r,Counts{{0,{{1}}}});
                auto row=seg.all_prod();
                for(int j=0;j<width;++j)if(row.low+j{"==" if self.equality else "<="}target)ans+=row.freq[j];
            }}
            return ans;
        }}"""


def infer_gaps(s, oracle, n, p, k, base, seed, log):
    from itertools import product

    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(k)
    if not (
        1 <= s.fields[n]["min"] <= lo <= 4
        and 6 <= hi <= 40
        and 0 <= s.fields[k]["min"] <= a <= 1
        and b >= 2
        and s.fields[k]["max"] <= 12
    ):
        return []
    models = []
    # A permutation guarantees max-min >= length-1. Thus every possible
    # score is nonnegative, even for a negative coefficient of length.
    for slope, q, c, eq in product(range(-1, 3), (1, 2), (-1, 0, 1), (True, False)):
        limit = q * s.fields[k]["max"] + c
        if 0 <= limit <= 12:
            models.append(GapHistogram(n, p, k, slope, q, c, eq, limit))
    rng = Random(seed)

    def probes():
        for size in (6, min(hi, 9), 5, 4):
            for j in range(5):
                row = list(range(base, base + size))
                if j:
                    rng.shuffle(row)
                for t in range(a, b + 1):
                    yield {n: size, p: row, k: t}

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class ReversalMoments:
    n: str
    array: str
    steps: str
    base: int
    mod: int
    average: bool
    coeff: tuple = ()

    def describe(self):
        return {
            "topology": "permutation",
            "operator": "reflection",
            "features": ["odd position times value moments", "length polynomial"],
            **asdict(self),
        }

    def features(self, x):
        n, t = x[self.n], x[self.steps]
        count = n * (n + 1) // 2
        scale = pow(count, -1, self.mod) if self.average else 1
        values = [0] * 4
        for i, v in enumerate(x[self.array], 1):
            h = 2 * i - n - 1
            z = v + 1 - self.base
            weight = pow((count - i * (n + 1 - i)) * scale, t, self.mod) * h * z % self.mod
            for j, factor in enumerate((1, z, h * h, h * h * z)):
                values[j] += weight * factor
        return [v % self.mod for v in values] + [
            pow(count * scale, t, self.mod) * n**i % self.mod for i in range(4)
        ]

    def evaluate(self, x):
        return sum(a * b for a, b in zip(self.coeff, self.features(x))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 100:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        t = s.fields[self.steps]["max"]
        if n < min(self.mod - 1, 1 << 29) and t < 2**31:
            yield Plan(
                "reflection-moments",
                "O(N log(M+1))",
                n * (2 * t.bit_length() + 34),
                20,
                s.input_bytes() + 65536,
                "modint",
            )

    def cpp(self, plan):
        def expression(w, terms):
            return (
                "+".join(f"Mint({residue_cpp(c, self.mod)})*{t}" for c, t in zip(w, terms) if c) or "Mint(0)"
            )

        bias = expression(self.coeff[4:], ("1", "n", "n*n", "n*n*n"))
        weight = expression(self.coeff[:4], ("1", "v", "h*h", "h*h*v"))
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},m=x.{self.steps};
            Mint count=1LL*n*(n+1)/2,paths=count.pow(m);
            Mint ans=({bias})*paths;
            // 位置 i を含む区間を反転した後の位置は左右対称に分布し、奇関数の寄与が打ち消し合う。
            for(int i=1;i<=n;++i){{
                Mint h=2*i-n-1,v=x.{self.array}[i-1]+{1 - self.base};
                Mint fixed=count-Mint(i)*(n+1-i);
                ans+=h*v*({weight})*fixed.pow(m);
            }}
            return (ans{"/paths" if self.average else ""}).val();
        }}"""


@dataclass(frozen=True)
class EndMoves:
    n: str
    p: str
    steps: str
    left: int
    right: int
    mod: int

    def describe(self):
        return {"topology": "permutation", "operator": "last occurrences", **asdict(self)}

    def evaluate(self, x):
        from collections import Counter

        p = x[self.p]
        table = {tuple(sorted(p)): 1}
        for _ in range(x[self.steps]):
            dest = Counter()
            for a, w in table.items():
                for i, v in enumerate(a):
                    rest = a[:i] + a[i + 1 :]
                    dest[(v,) + rest] += w * self.left
                    dest[rest + (v,)] += w * self.right
            table = dest
        return table.get(tuple(p), 0) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 6 and x[self.steps] <= 6:
            return self.evaluate(x)

    def plans(self, s):
        n, m = (s.fields[k]["max"] for k in (self.n, self.steps))
        w = min(n, m)
        yield Plan(
            "last-moves",
            "O(N + M min(N,M))",
            n + 12 * (m + 1) * (w + 1),
            2 * w + n + 4,
            s.input_bytes() + 16 * (w + n + 1) + 65536,
            "modint",
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},m=x.{self.steps},w=min(n,m);
            const auto& a=x.{self.p};
            Mint left={self.left},right={self.right};
            // 同じ要素を動かした時刻を一つの組にする。各組の最後の操作だけが並びを決める。
            vector<Mint> ways(w+1);
            ways[0]=1;
            for(int t=1;t<=m;++t){{
                for(int j=min(t,w);j>0;--j)ways[j]=ways[j-1]+ways[j]*j*(left+right);
                ways[0]=0;
            }}
            vector<int> desc(n+1);
            for(int i=1;i<n;++i)desc[i+1]=desc[i]+(a[i]<a[i-1]);
            // 一度も動かない中央区間は昇順。左端と右端に移す最後の操作を混ぜる。
            Mint ans=0;
            vector<Mint> order(w+1);
            order[0]=1;
            for(int j=0;j<=w;++j){{
                for(int l=0;l<=j;++l){{
                    int r=n-j+l;
                    if(r<=l+1||desc[r]==desc[l+1])ans+=ways[j]*order[l];
                }}
                if(j<w){{
                    for(int i=j+1;i;--i)order[i]=order[i]*right+order[i-1]*left;
                    order[0]*=right;
                }}
            }}
            return ans.val();
        }}"""


def infer_end_moves(s, oracle, n, p, k, base, seed, log):
    l, h = s.small_bounds(n)
    a, b = s.small_bounds(k)
    mod = s.output["modulus"]
    if (
        s.shifted
        or s.fields[k]["min"] < 0
        or s.fields[n]["min"] < 1
        or not l <= 3 <= h <= 7
        or a > 1
        or not 2 <= b <= 8
        or not 1024 < mod < 2**31
    ):
        return []

    def point(data, t):
        return {n: len(data), k: t, p: [v + base for v in data]}

    # Moving the far endpoint is the only single move producing a full rotation.
    left = oracle.ask(point((2, 0, 1), 1))
    right = oracle.ask(point((1, 2, 0), 1))
    if not (left or right) or oracle.ask(point((0, 1, 2), 1)) != (left + right) % mod:
        return []
    model = EndMoves(n, p, k, left, right, mod)
    rng = Random(seed)
    probes = [point(v, t) for t in (1, 2) for v in permutations(range(3))]
    for _ in range(12):
        size = rng.randint(3, min(h, 5))
        probes.append(point(rng.sample(range(size), size), rng.randint(1, min(b, 3))))
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class RunMoments:
    length: str
    key: str
    powers: str
    base: int
    same: int
    diff: int
    labelled: bool

    def describe(self):
        return {"topology": "permutation", "operator": "moments of adjacency scores", **asdict(self)}

    def evaluate(self, x):
        from collections import Counter
        from math import factorial, prod

        a = x[self.key]
        mod = 998244353
        counts = Counter(sum(u == v for u, v in pairwise(p)) for p in permutations(a))
        scale = 1 if self.labelled else pow(prod(factorial(v) for v in Counter(a).values()), -1, mod)
        terms = [(self.base + self.same * t + self.diff * (len(a) - 1 - t), c) for t, c in counts.items()]
        return [sum(w * pow(v, k, mod) for v, w in terms) * scale % mod for k in range(1, x[self.powers] + 1)]

    def bounded_evaluate(self, x):
        if x[self.length] <= 7 and x[self.powers] <= 20:
            return self.evaluate(x)

    def plans(self, s):
        from series_product import uniform_product_plan

        n, m = (s.fields[k]["max"] for k in (self.length, self.powers))
        if max(n, m) > 1 << 21:
            return
        size = 1 << (2 * max(n, m)).bit_length()
        work = next(uniform_product_plan("", 998244353, n, 1)).operations
        cells = 64 * (n + m + 1)
        yield Plan(
            "adjacency-moments",
            "O(N log²(N+1) + M log(M+1))",
            4 * work + 14 * size * size.bit_length(),
            cells,
            4 * cells + 65536 + s.input_bytes(),
            "modint",
        )

    def cpp(self, plan):
        from series_product import moment_series, weighted_fold

        return f"""
        #include <atcoder/convolution>
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::modint998244353;
            int n=x.{self.length},m=x.{self.powers};
            map<int,int> freq;
            for(int v:x.{self.key})++freq[v];
            vector<Mint> fact(n+1,1),inv(n+1,1);
            for(int i=1;i<=n;++i)fact[i]=fact[i-1]*i;
            inv[n]=fact[n].inv();
            for(int i=n;i>0;--i)inv[i-1]=inv[i]*i;
            vector<int> sizes;
            Mint scale=1;
            for(auto [v,c]:freq){{
                if(c>1)sizes.push_back(c);
                {"scale*=inv[c];" if not self.labelled else ""}
            }}
            {weighted_fold()}
            // 同じ値が隣り合う場所を t 個選ぶ。選んだ場所をつないで順序付きの列にまとめる。
            auto leaf=[&](int c){{
                vector<Mint> f(c);
                for(int t=0;t<c;++t)f[t]=fact[c-1]*inv[t]*inv[c-1-t]*fact[c]*inv[c-t];
                return f;
            }};
            auto join=[](vector<Mint> a,vector<Mint> b){{return atcoder::convolution(move(a),move(b));}};
            auto f=sizes.empty()?vector<Mint>{{1}}:fold(sizes,[](int c){{return c;}},leaf,join);
            // つないだ列の並べ方を掛け、二項反転で同じ値が隣り合う箇所の総数ごとに分ける。
            int d=f.size();
            vector<Mint> sign(d);
            for(int i=0;i<d;++i){{
                f[i]*=fact[i]*fact[n-i];
                sign[i]=(i%2?-inv[i]:inv[i]);
            }}
            reverse(f.begin(),f.end());
            auto dist=atcoder::convolution(move(f),move(sign));
            vector<pair<Mint,Mint>> terms;
            for(int i=0;i<d;++i){{
                Mint weight=scale*dist[d-1-i]*inv[i];
                Mint score=Mint({self.base})+Mint({self.same})*i+Mint({self.diff})*(n-1-i);
                if(weight!=0&&score!=0)terms.emplace_back(score,weight);
            }}
            {moment_series()}
            return moments(terms,m);
        }}"""


def infer_run_moments(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or s.output.get("modulus") != 998244353
        or s.output.get("offset")
        or s.output.get("start")
        or s.domain.cases
        or s.shifted
        or len(s.fields) != 3
        or len(s.lengths) != 1
    ):
        return []
    (n,) = s.lengths
    m = s.output["length"]
    if n == m or m not in s.fields or s.fields[m]["type"] != "int" or not 1 <= s.fields[m]["min"]:
        return []
    (k,) = s.fields.keys() - {m, n}
    f = s.fields[k]
    if (
        f["type"] != "array"
        or f["element"]["type"] != "int"
        or s.domain.constraints not in ([], [{"kind": "bound", "left": k + "[*]", "right": n}])
    ):
        return []
    lo, hi = s.small_bounds(n)
    l, h = s.small_bounds(m)
    a, b = s.small_bounds(k + "[$i]")
    if not (
        1 <= s.fields[n]["min"]
        and lo <= 2
        and 4 <= hi <= 8
        and l == 1
        and 3 <= h <= 50
        and b - a >= 2
        and (not s.domain.constraints or a <= 1)
    ):
        return []
    mod = 998244353

    def point(data, t=3):
        return {n: len(data), k: [a + i for i in data], m: t}

    # Distinct inputs have n! arrangements with the same score. An all-equal
    # input distinguishes labelled items from distinct words.
    v = oracle.ask(point([0, 1]))
    f2 = v[0] * pow(2, -1, mod) % mod
    if v[1] != 2 * f2**2 % mod:
        return []
    f3 = oracle.ask(point([0, 1, 2]))[0] * pow(6, -1, mod) % mod
    base = (2 * f2 - f3) % mod
    both = oracle.ask(point([0, 0]))[0]
    models = [
        RunMoments(n, k, m, base, (both * pow(rate, -1, mod) - base) % mod, (f3 - f2) % mod, rate == 2)
        for rate in (1, 2)
    ]
    rng = Random(seed)
    probes = [point([0, 0, 1]), point([1, 0, 1, 0])]
    for _ in range(28):
        size = rng.randint(3, min(5, hi))
        probes.append(point(rng.choices(range(3), k=size), rng.randint(1, min(h, 6))))
    return identify(s, oracle, models, probes, log)
