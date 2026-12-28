"""Identify symmetric subset sums with multiplicative decorations on the marked set and its complement."""

from dataclasses import asdict, dataclass
from itertools import product
from math import comb, factorial

from choices import columns, ref
from identify import identify
from indexed import Plan
from series_product import prime
from state_summary import samples


@dataclass(frozen=True)
class Decoration:
    left: str
    right: str
    numerator: int
    denominator: int

    def value(self, n, k):
        return {"none": 1, "order": factorial(k), "cycle": factorial(k - 1)}[self.left] * (
            factorial(n - k) if self.right == "order" else 1
        )

    def cpp(self):
        a = {"none": "Mint(1)", "order": "fact[k]", "cycle": "fact[k-1]"}[self.left]
        b = "*fact[m-k]" if self.right == "order" else ""
        return f"{a}{b}*Mint({self.numerator})/{self.denominator}"


def decorations(rows, mod, symmetric):
    # Each row contains a measured, unnormalised coefficient. Use the two
    # complementary subsets together when the measurement cannot tell them apart.
    from fractions import Fraction

    for left, right in product(("none", "order", "cycle"), ("none", "order")):
        if symmetric and (left == "none" and right == "order"):
            continue
        w = Decoration(left, right, 1, 1)
        scale = None
        for n, k, y in rows:
            a = w.value(n, k) + (w.value(n, n - k) if symmetric else 0)
            r = Fraction(y, a)
            if scale is not None and r != scale:
                break
            scale = r
        else:
            if scale and scale.denominator < min(mod, 256) and abs(scale.numerator) < 256:
                yield Decoration(left, right, scale.numerator, scale.denominator)


@dataclass(frozen=True)
class Marked:
    length: str
    field: str
    mod: int
    weight: Decoration
    # For partial maps, the unmarked roots have independent images.
    # The affine term is measured separately with all images fixed.
    fixed: tuple = ()

    def describe(self):
        return {
            "topology": "subset product",
            "operator": "open components" if self.fixed else "equal mass",
            **asdict(self),
        }

    def evaluate(self, x):
        data = x[self.field]
        n = len(data)
        if self.fixed:
            ids = list(range(n))
            for i, v in enumerate(data):
                if v > 0:
                    a, b = ids[i], ids[v - 1]
                    ids = [a if j == b else j for j in ids]
            factors = [ids.count(ids[i]) for i, v in enumerate(data) if v <= 0]
            m = len(factors)
            alpha, beta = self.fixed
            out = (alpha * (len(set(ids)) - m) + beta) * n**m
            coeff = [1]
            for val in factors:
                coeff.append(0)
                for j in range(len(coeff) - 1, 0, -1):
                    coeff[j] += coeff[j - 1] * val
            mul = n
        else:
            if sum(data) % 2:
                return 0
            m = n
            mul = 1
            out = 0
            coeff = [0] * (m + 1)
            for mask in range(1, 1 << n):
                if sum(a for i, a in enumerate(data) if mask >> i & 1) * 2 == sum(data):
                    coeff[mask.bit_count()] += 1
        for k in range(1, m + 1):
            out += (
                coeff[k]
                * mul ** (m - k)
                * self.weight.value(m, k)
                * self.weight.numerator
                * pow(self.weight.denominator, -1, self.mod)
            )
        return out % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] <= 13:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        cap = 0 if self.fixed else n * s.fields[self.field]["element"]["max"] // 2
        cells = (cap + 1) * (n + 1) + 10 * (n + 1)
        if n < min(2**26, self.mod) and 2 * cap < 2**30:
            yield Plan(
                "marked-components" if self.fixed else "marked-sum",
                "O(N^2)" if self.fixed else "O(N^2 S)",
                n * n * (cap + 1) * 2 + 120 * n,
                cells,
                8 * cells + 16 * n + 65536,
                "modint",
            )

    def cpp(self, plan):
        a = self.field
        if self.fixed:
            include = "#include <atcoder/dsu>"
            start = f"""
            // 確定した辺の連結成分をまとめ、行き先が空欄の頂点を取り出す。
            atcoder::dsu graph(n);
            vector<int> roots;
            int closed=n;
            for(int i=0;i<n;++i){{
                int v=x.{a}[i];
                if(v<=0)roots.push_back(i);
                else if(!graph.same(i,v-1))graph.merge(i,v-1),--closed;
            }}
            int m=roots.size();
            closed-=m;
            // 代表点を選ぶ成分の数を添字にして基本対称式を求める。
            vector<Mint> coeff(m+1);
            coeff[0]=1;
            int used=0;
            for(int i:roots){{
                ++used;
                for(int j=used;j>0;--j)coeff[j]+=coeff[j-1]*graph.size(i);
            }}
            Mint ans=(Mint({self.fixed[0]})*closed+{self.fixed[1]})*Mint(n).pow(m);
            Mint base=n;"""
        else:
            include = ""
            start = f"""
            // 部分集合の大きさと重みの和を同時に数え、総和を二等分する係数を抜き出す。
            int total=accumulate(x.{a}.begin(),x.{a}.end(),0);
            if(total%2)return 0;
            int m=n,half=total/2;
            vector dp(m+1,vector<Mint>(half+1));
            dp[0][0]=1;
            int used=0;
            for(int v:x.{a}){{
                ++used;
                for(int j=used;j>0;--j)for(int i=v;i<=half;++i)dp[j][i]+=dp[j-1][i-v];
            }}
            vector<Mint> coeff(m+1);
            for(int j=1;j<=m;++j)coeff[j]=dp[j][half];
            Mint ans=0,base=1;"""
        return f"""
        #include <atcoder/modint>
        {include}
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length};
            {start}
            // 選んだ集合と残りの集合の大きさに応じて、各係数を重み付けする。
            vector<Mint> fact(m+1,1);
            for(int i=1;i<=m;++i)fact[i]=fact[i-1]*i;
            Mint power=1;
            for(int k=m;k>0;--k){{
                ans+=coeff[k]*power*({self.weight.cpp()});
                power*=base;
            }}
            return ans.val();
        }}"""


def infer_marked(s, oracle, seed, log):
    if s.kind != "modular" or len(s.fields) != 2 or len(s.lengths) != 1:
        return []
    cols = columns(s)
    if len(cols) != 1 or cols[0].attr:
        return []
    (c,) = cols
    (n,) = s.lengths
    mod = s.output["modulus"]
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(ref(c))
    if not (
        1 <= s.fields[n]["min"] <= lo <= 2 and 5 <= hi <= 12 and 100000 < mod <= 2**31 - 1 and prime(mod)
    ):
        return []

    def ask(values):
        return oracle.ask({n: len(values), c.array: values})

    rows = []
    fixed = ()
    if not s.domain.constraints and c.minimum > 0 and a == 1 and b >= 5:
        if ask([1, 2]) or not ask([1, 1]):
            return []
        for size in range(2, min(hi, 6) + 1):
            for k in range(1, size // 2 + 1):
                data = [1] * (size - 1) + [size - 2 * k + 1]
                # Exactly k-1 of the unit weights lie on the side with
                # the distinguished item, including when that item is also 1.
                mult = comb(size - 1, k - 1)
                value = ask(data)
                if value % mult or not value:
                    return []
                rows.append((size, k, value // mult))
    elif (
        s.domain.constraints == [{"kind": "bound", "left": c.array + "[*]", "right": n}]
        and a <= 0
        and b >= min(hi, 5)
        and c.maximum >= s.fields[n]["max"]
    ):
        one = ask([1, 1])
        alpha = ask([1, 2]) - one
        beta = one - alpha
        if abs(alpha) > 256 or abs(beta) > 256:
            return []
        fixed = (alpha, beta)
        known = [0]
        for holes in range(1, 6):
            # Binomial inversion over isolated free roots and fixed loops
            # exposes one new marked-set coefficient per query.
            size = max(2, holes)
            y = (
                ask([a] * holes + list(range(holes + 1, size + 1)))
                - (alpha * (size - holes) + beta) * size**holes
            )
            y -= sum(comb(holes, j) * known[j] * size ** (holes - j) for j in range(1, holes))
            if y <= 0 or y > 256 * factorial(holes):
                return []
            known.append(y)
            rows.append((holes, holes, y))
    else:
        return []
    models = [
        Marked(n, c.array, mod, w, fixed)
        for w in decorations(rows, mod, not fixed)
        if not fixed or w.right == "none"
    ]
    models = [m for m in models if any(m.plans(s))]
    if models:
        log("marked-weights", coefficients=rows)
        return identify(s, oracle, models, samples(s, seed, 64), log)
    return []


def central_value(data, order, reset):
    if sum(data) % 2:
        return 0
    if order:
        data = sorted(data, reverse=order < 0)
    # For each target keep both the multiplicity and the contribution
    # of one distinguished endpoint of the attainable range. The other
    # endpoint follows by complementation.
    f = e = {0: 1}
    total = 0
    for i, w in enumerate(data):
        nf, ne = {}, {}

        def add(y, v, nf=nf):
            nf[y] = nf.get(y, 0) + v

        for y, v in f.items():
            add(y, v)
            add(y + w, v)
        if reset:
            for y in e:
                ne[y] = 1
                if y < w:
                    u = total + w - y
                    ne[u] = 1
                    add(u, reset**i)
                    add(y, reset**i)
        e, f = ne, nf
        total += w
    return f.get(total // 2, 0)


@dataclass(frozen=True)
class Central:
    n: str
    field: str
    mod: int
    order: int
    reset: int
    coeff: tuple

    def describe(self):
        return {
            "topology": "subset product",
            "operator": "central coefficient",
            "boundary": "complement" if self.reset else "zero",
            **asdict(self),
        }

    def evaluate(self, x):
        v = central_value(x[self.field], self.order, self.reset)
        return sum(c * v**i for i, c in enumerate(self.coeff)) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        from indexed import weight_cap

        n = s.fields[self.n]["max"]
        (col,) = columns(s)
        cap = weight_cap(s, self.n, col)
        cells = (cap + 1) * (4 if self.reset else 1)
        if cap < 2**30:
            yield Plan(
                "fold-boundary" if self.reset else "central-polynomial",
                "O(N S)",
                n * cap * (3 if self.reset else 1) + 40 * n,
                cells,
                4 * cells + 16 * n + s.input_bytes() + 65536,
                "modint",
            )

    def cpp(self, plan):
        if self.reset:
            update = f"""
            sort(a.begin(),a.end(){",greater<>()" if self.order < 0 else ""});
            // 各和の重複度と、端から始めた場合にその和を作れるかを同時に更新する。
            vector<Mint> dp(total+1),after(total+1);
            vector<char> edge(total+1);
            dp[0]=edge[0]=1;
            int end=0;
            Mint scale=1;
            for(int w:a){{
                // 直前の範囲を超えた部分は、補集合に対応する端の値で埋める。
                for(int j=end+1;j<=end+w;++j)
                    edge[j]=end+w-j<=end&&edge[end+w-j];
                for(int j=0;j<=end+w;++j){{
                    Mint left=j<=end?dp[j]:scale*edge[j];
                    Mint right=j>=w?dp[j-w]:scale*edge[end+w-j];
                    after[j]=left+right;
                }}
                end+=w;
                dp.swap(after);
                scale*={self.reset};
            }}
            if(total%2==0)center=dp[total/2];"""
        else:
            update = """
            // 部分集合の和を数え、総和を二等分する係数を取り出す。
            if(total%2==0){
                vector<Mint> dp(total/2+1);
                dp[0]=1;
                for(int w:a)for(int j=total/2;j>=w;--j)dp[j]+=dp[j-w];
                center=dp[total/2];
            }"""
        read = f"Mint({self.coeff[-1]})"
        for c in reversed(self.coeff[:-1]):
            read += "*center"
            if c:
                read = f"({read}{c:+d})"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.field};
            int total=accumulate(a.begin(),a.end(),0);
            Mint center=0;
            {update}
            return ({read}).val();
        }}"""


def infer_central(s, oracle, seed, log):
    from random import Random

    from indexed import weight_cap
    from linear_fit import fit_integer

    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or len(s.lengths) != 1
        or s.domain.cases
        or s.shifted
        or s.exponential
    ):
        return []
    cols = columns(s)
    if len(cols) != 1 or cols[0].attr:
        return []
    (c,) = cols
    (n,) = s.lengths
    a, b = s.small_bounds(ref(c))
    lo, hi = s.small_bounds(n)
    mod = s.output["modulus"]
    if not (
        1 <= s.fields[n]["min"] <= lo <= 4
        and 6 <= hi <= 10
        and c.minimum >= 1
        and a == 1
        and b >= 5
        and 65536 < mod < 2**31
    ):
        return []
    if (
        any(r["kind"] != "column_cap" for r in s.domain.constraints)
        or not 32 <= weight_cap(s, n, c) <= 1000000
    ):
        return []
    if weight_cap(s, n, c) * s.fields[n]["max"] > 450_000_000:
        return []
    trials = [
        [1, 1, 1, 2],
        [1] * 4,
        [1, 1, 1, 3],
        [1, 1, 2, 2],
        [2, 2, 2, 3, 3],
        [2, 2, 3, 4, 5],
        [1] * 6,
        [2, 3, 4, 1, 2, 4],
    ]
    rng = Random(seed)
    trials.extend([rng.randint(1, 5) for _ in range(rng.randint(lo, 6))] for i in range(20))
    rows = []
    for data in trials:
        x = {n: len(data), c.array: data}
        if not s.domain.legal(x):
            continue
        y = oracle.ask(x)
        if y > mod // 2:
            y -= mod
        if abs(y) > 100000:
            return []
        rows.append((data, y))
        if len(rows) == 4 and not any(v for _, v in rows):
            return []
    if len(rows) < 12:
        return []
    models = []
    for order, reset in [(0, 0), *product((1, -1), (1, 2, 3))]:
        values = [(central_value(data, order, reset), y) for data, y in rows]
        for degree in (1, 2, 3):
            coeff = fit_integer([([v**i for i in range(degree + 1)], y) for v, y in values], unique=True)
            if coeff and coeff[-1] and max(map(abs, coeff)) < 1000:
                m = Central(n, c.array, mod, order, reset, coeff)
                if any(m.plans(s)):
                    models.append(m)
                break
    return identify(s, oracle, models, samples(s, seed, 72), log) if models else []
