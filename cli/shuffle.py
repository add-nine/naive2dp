"""Recover the contribution of one class to a shuffle, then combine independent classes."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import chain
from math import comb, factorial

from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from recurrence import weighted_sum
from series_product import convolution_plan, prime, product_tree
from state_summary import samples


def merge(factors, mod, limit=None, used=None):
    """Interleave the next class in all positions. Keep the unscaled coefficients here."""
    dp = {(0, 0): 1}
    for row in factors:
        nxt = {}
        for (j, h), a in dp.items():
            for i, b in enumerate(row):
                if limit is not None and i + j > limit:
                    break
                p = h + int(used is not None and i > 0)
                if b and (used is None or p <= used):
                    key = (i + j, p)
                    nxt[key] = (nxt.get(key, 0) + a * b * comb(i + j, i)) % mod
        dp = nxt
    return dp


@dataclass(frozen=True)
class Inventory:
    """F[m,0]=a^m and F[m,j]=b F[m-1,j-1] + c F[m-1,j] for j>0."""

    fields: tuple
    array: str
    histogram: bool = False
    cap: str = ""
    growth: tuple = ()
    bias: int = 0
    weights: tuple = ()

    def items(self, x):
        if self.histogram:
            return Counter(x[self.array]).values()
        return x[self.array] if self.array else [x[k] for k in self.fields]

    def factor(self, m, limit, mod):
        if self.weights:
            return self.weights[m]
        a, b, c = self.growth
        row = [1]
        if c == 0:
            return [pow(a, m - j, mod) * pow(b, j, mod) % mod for j in range(min(m, limit) + 1)]
        for i in range(m):
            if i < limit:
                row.append(0)
            for j in range(len(row) - 1, 0, -1):
                row[j] = (c * row[j] + b * row[j - 1]) % mod
            row[0] = row[0] * a % mod
        return row

    def evaluate(self, x, mod):
        items = self.items(x)
        limit = x[self.cap] if self.cap else sum(items)
        terms = merge((self.factor(m, limit, mod) for m in items), mod, limit)
        return (sum(terms.values()) + self.bias) % mod

    def size(self, s):
        if self.array:
            spec = s.fields[self.array]
            n = s.fields[spec["length"]]["max"]
            mass = n if self.histogram else n * spec["element"]["max"]
            if spec["type"] == "string":
                n = min(n, len(spec["alphabet"]))
        else:
            n = len(self.fields)
            mass = sum(s.fields[k]["max"] for k in self.fields)
        d = min(mass, s.fields[self.cap]["max"]) if self.cap else mass
        return d, 0, n + mass, n

    def emit(self, mod):
        if self.histogram:
            source = f"""// 入力の順番を忘れ、値ごとの個数にまとめる。
            map<long long,int> count;
            for(auto v:x.{self.array})++count[v];
            vector<int> items;
            for(auto [v,m]:count)items.push_back(m);"""
        elif self.array:
            source = f"const auto& items=x.{self.array};"
        else:
            source = "vector<long long> items={" + ",".join("x." + k for k in self.fields) + "};"
        cap = "accumulate(items.begin(),items.end(),0)"
        if self.cap:
            cap = f"min<long long>(x.{self.cap},{cap})"
        if self.weights:
            rows = ",\n".join(
                "{" + ", ".join(str(v if v <= mod // 2 else v - mod) for v in row) + "}"
                for row in self.weights
            )
            source += f"""
            // weight[m][j] は同じ種類の m 個を j ブロックに分けるときの重み。
            const Mint weight[][{len(self.weights)}]={{{rows}}};"""
            factor = "vector<Mint> f(weight[value],weight[value]+value+1);"
        else:
            factor = self.emit_growth(mod)
        finish = f"""Mint ans={self.bias};
        for(int i=0;i<ssize(dp);++i)ans+=dp[i]*fact[i];
        return ans.val();"""
        return source + "\nint k=" + cap + ";", factor, finish

    def emit_growth(self, mod):
        a, b, c = self.growth
        factor = "vector<Mint> f(min<int>(value,k)+1,1);"
        if not c:
            if (a, b) == (1, 1):
                return factor
            return (
                factor
                + f"""
                Mint p=1;
                for(int j=0;j<ssize(f);++j){{f[j]=p;p*={b};}}
                p=Mint({a}).pow(value+1-ssize(f));
                for(int j=int(f.size())-1;j>=0;--j){{f[j]*=p;p*={a};}}"""
            )

        # For G=sum F(m,j) z^j, (c-a+bz)G=(c-a)a^m + bz(c+bz)^m.
        # Generate the binomial coefficients and divide in ascending degree.
        # If c=a the common factor bz cancels instead.
        ratio = b * pow(c, -1, mod) % mod
        step = f"t*=Mint(value-j+1)*{ratio}*fact[j-1]*invfact[j];"
        if a == c:
            update = step + "f[j]=t;"
        else:
            scale = b * pow(c - a, -1, mod) % mod
            update = f"f[j]=(t-f[j-1])*{scale};" + step
        return (
            factor
            + f"""
        // 二項展開の係数を昇順に更新し、各ブロック数の重みを求める。
        f[0]=Mint({a}).pow(value);
        Mint t=Mint({c}).pow(value);
        for(int j=1;j<ssize(f);++j){{{update}}}"""
        )


@dataclass(frozen=True)
class Draws:
    """Each of K independent draws picks one class. Its score depends on its final count."""

    array: str
    count: str
    used: str
    weighted: bool
    differences: tuple

    def evaluate(self, x, mod):
        values, k = x[self.array], x[self.count]

        def factor(v):
            q = [a + b * v + c * v * v for a, b, c in self.differences]
            return [
                1
                if self.used and i == 0
                else sum(a * comb(i, j) for j, a in enumerate(q))
                * pow(v if self.weighted else 1, i, mod)
                % mod
                for i in range(k + 1)
            ]

        used = x[self.used] if self.used else None
        dp = merge(map(factor, values), mod, k, used)
        mass = sum(values) if self.weighted else len(values)
        return dp.get((k, used or 0), 0) * pow(mass, -k, mod) % mod

    def size(self, s):
        n = s.fields[s.fields[self.array]["length"]]["max"]
        t = s.fields[self.count]["max"]
        u = min(t, n, s.fields[self.used]["max"]) if self.used else 0
        width = t if self.used else len(self.differences) - 1
        d = min(n * width, t)
        return d, u, n * (width + 1), n

    def emit(self, mod):
        poly = [
            weighted_sum([(w, t) for w, t in zip(q, ("Mint(1)", "v", "v*v"), strict=True) if w], mod)
            for q in self.differences
        ]
        scale = "accumulate(items.begin(),items.end(),Mint(0))" if self.weighted else "Mint(items.size())"
        source = f"""const auto& items=x.{self.array};
        long long t=x.{self.count};
        Mint inv={scale}.inv();"""
        start = "Mint v=value;"
        if self.used:
            source += f"""
            if(x.{self.used}>min<long long>(t,items.size()))return 0;
            int k=t, m=x.{self.used};"""
            score = "+".join(f"({p})" + w for p, w in zip(poly, ("", "*j", "*j*(j-1)/2")) if p != "Mint(0)")
            score = "p" if score == "(Mint(1))" else f"p*({score})"
            factor = f"""{start}
            vector<Mint> f(k+1,1);
            Mint p=1;
            for(int j=1;j<=k;++j){{
                p*={"v*" if self.weighted else ""}inv;
                f[j]={score};
            }}"""
            finish = "return (dp[m][k]*fact[k]).val();"
        else:
            width = "items.size()" if len(poly) == 2 else f"items.size()*{len(poly) - 1}"
            source += f"int k=min<long long>(t,{width});"
            factor = f"""{start}
            // 選ばれた回数についての前進差分を使い、必要な次数だけ残す。
            vector<Mint> f={{{", ".join(poly)}}};
            if(ssize(f)>k+1)f.resize(k+1);
            Mint p=1;
            for(int j=1;j<ssize(f);++j){{p*={"v*" if self.weighted else ""}inv;f[j]*=p;}}"""
            finish = """// j 個の位置を区別して指定する方法を掛けて、残りは自由に選ぶ。
            Mint ans=0,ways=1;
            for(int j=0;j<ssize(dp);++j){
                ans+=ways*dp[j];
                ways*=t-j;
            }
            return ans.val();"""
        return source, factor, finish


@dataclass(frozen=True)
class Shuffle:
    rule: Inventory | Draws
    mod: int

    def describe(self):
        return {
            "topology": "shuffle",
            "operator": "draws" if isinstance(self.rule, Draws) else "inventory",
            **asdict(self),
        }

    def evaluate(self, x):
        return self.rule.evaluate(x, self.mod)

    def plans(self, s):
        d, u, terms, n = self.rule.size(s)
        if max(terms, n, d) >= 1 << 29:
            return
        work = 4 * terms * (d + 1) * (u + 1)
        storage = 96 * n + s.input_bytes() + 65536
        cells = (u + 5) * (d + 1)
        schedule = "marked-shuffle" if self.marked else "series-shuffle"
        if isinstance(self.rule, Inventory) and self.rule.weights:
            schedule = "block-shuffle"
        if d >= self.mod or not prime(self.mod):
            if schedule == "block-shuffle":
                cells += (d + 1) ** 2
                yield Plan("pascal-shuffle", "O(total²)", work, cells, 4 * cells + storage, "modint")
            return
        yield Plan(
            schedule,
            "O(N M K²)" if self.marked else "O(total × degree)",
            work,
            cells,
            4 * cells + storage,
            "modint",
        )

        if not self.marked:
            yield from convolution_plan("shuffle-convolution", self.mod, n, d, terms, 4 * terms, storage)

    @property
    def marked(self):
        return isinstance(self.rule, Draws) and bool(self.rule.used)

    def cpp(self, plan):
        source, factor, finish = self.rule.emit(self.mod)
        fast = plan.schedule == "shuffle-convolution"
        pascal = plan.schedule == "pascal-shuffle"
        if pascal:
            prepare = """
            // 階乗で割れない場合は挿入位置の選び方を直接数える。
            vector choose(k+1,vector<Mint>(k+1));
            for(int i=0;i<=k;++i){
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
            }"""
            finish = "return accumulate(dp.begin(),dp.end(),Mint(0)).val();"
        else:
            prepare = """
            vector<Mint> fact(k+1,1),invfact(k+1,1);
            for(int i=1;i<=k;++i)fact[i]=i*fact[i-1];
            invfact[k]=fact[k].inv();
            for(int i=k;i>0;--i)invfact[i-1]=i*invfact[i];"""
            factor += """
            // 階乗で割ってから掛け合わせると、位置の選び方をまとめて数えられる。
            for(int j=0;j<ssize(f);++j)f[j]*=invfact[j];"""
        if fast:
            multiply = product_tree("auto value=items[l];" + factor, "k")
            body = f"""// 因子を半分ずつに分け、必要な次数を超えた項を捨てる。
            {multiply}
            auto dp=product(product,0,items.size());"""
        elif self.marked:
            init = "vector dp(m+1,vector<Mint>(k+1));dp[0][0]=1;"
            multiply = """
            // この種類を一度でも選ぶ場合だけ、種類数を一つ増やす。
            for(int h=m;h>0;--h)
                for(int j=1;j<=k;++j)
                    for(int i=0;i+j<=k;++i)dp[h][i+j]+=dp[h-1][i]*f[j];"""
        else:
            init = "vector<Mint> dp(1,1);"
            position = "*choose[i+j][j]" if pascal else ""
            multiply = f"""
            vector<Mint> next(min<long long>(k+1,ssize(dp)+ssize(f)-1));
            for(int i=0;i<ssize(dp);++i)
                for(int j=0;j<ssize(f)&&i+j<=k;++j)next[i+j]+=dp[i]*f[j]{position};
            dp.swap(next);"""
        if not fast:
            body = f"""{init}
            for(auto value:items){{
                {factor}
                {multiply}
            }}"""
        return f"""#include <atcoder/{"convolution" if fast else "modint"}>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            {source}
            {prepare}
            {body}
            {finish}
        }}"""


def bags(s):
    """Different encodings of a list of multiplicities. The degree cap is optional."""
    if s.domain.constraints or s.shifted:
        return
    if not s.lengths:
        if any(v["type"] not in ("int", "int64") for v in s.fields.values()):
            return
        fields = tuple(k for k, v in s.fields.items() if v["min"] == 0)
        rest = [k for k in s.fields if k not in fields]
        if len(fields) >= 3 and len(rest) <= 1:
            yield fields, "", False, next(iter(rest), "")
        return
    if len(s.lengths) != 1:
        return
    (n,) = s.lengths
    low, high = s.small_bounds(n)
    if low > 1 or not 3 <= high <= 32:
        return
    arrays = [k for k in s.fields if k != n and s.fields[k]["type"] in ("string", "array")]
    if len(arrays) != 1 or len(s.fields) > 3:
        return
    key = arrays[0]
    cap = next((k for k in s.fields if k not in (n, key)), "")
    if cap and s.fields[cap]["type"] not in ("int", "int64"):
        return
    if s.fields[key]["type"] == "string" or s.integer_sequence(1):
        yield (), key, True, cap
    if s.integer_sequence(1) and s.fields[key]["element"]["min"] == 0:
        yield (), key, False, cap


def inventories(s, oracle, mod, checks):
    for fields, key, hist, cap in bags(s):
        n, letters = "", ()
        if cap and (s.fields[cap]["min"] < 0 or not s.small_bounds(cap)[0] <= 3 <= s.small_bounds(cap)[1]):
            continue
        if fields:
            fields = tuple(sorted(fields, key=lambda c: -s.small_bounds(c)[1]))
            if any(s.small_bounds(c)[0] for c in fields):
                continue
            if s.small_bounds(fields[0])[1] < 2 or s.small_bounds(fields[2])[1] < 1:
                continue
            extent = sum(s.small_bounds(c)[1] for c in fields)
        else:
            n = s.fields[key]["length"]
            extent = s.small_bounds(n)[1]
            if not hist:
                if s.small_bounds(key + "[$i]")[0] > 1 or s.small_bounds(key + "[$i]")[1] < 2:
                    continue
                extent *= s.small_bounds(key + "[$i]")[1]
            elif s.fields[key]["type"] == "string":
                letters = s.fields[key]["alphabet"][:3]
            else:
                a, b = s.small_bounds(key + "[$i]")
                letters = range(a, min(a + 3, b + 1))
            if hist and len(letters) < 3:
                continue
        # Evaluation of every candidate, including rejected ones, stays small.
        if min(extent, s.small_bounds(cap)[1] if cap else extent) > 256:
            continue

        def point(counts, fields=fields, key=key, n=n, cap=cap, hist=hist, letters=letters):
            if fields:
                x = dict.fromkeys(fields, 0)
                x.update(zip(fields, counts))
            elif hist:
                seq = [v for v, m in zip(letters, counts) for _ in range(m)]
                x = {n: len(seq), key: "".join(seq) if isinstance(letters, str) else seq}
            else:
                x = {n: len(counts), key: list(counts)}
            if cap:
                x[cap] = 3
            return x

        probes = [point(row) for row in ((1,), (1, 1), (1, 1, 1), (2,), (2, 1))]
        if not all(s.within_small(x) for x in probes):
            continue
        answers = [oracle.ask(x) for x in probes]
        for bias in (0, -1):
            u, v, w, t, r = ((y - bias) % mod for y in answers)
            # For one copy per class, the moments are those of a+b*Exp(1).
            # The second and third centered moments isolate b² and 2b³.
            variance = (v - u * u) % mod
            if not variance:
                continue
            b = (w - 3 * u * v + 2 * u**3) * pow(2 * variance, -1, mod) % mod
            if b * b % mod != variance:
                continue
            a = (u - b) % mod
            c = ((t - a * a - b * b) * pow(b, -1, mod) - a) % mod
            if c and extent > 4096 or (r - u * t - b * (t - a * a + b * b)) % mod:
                continue
            # Repeated classes and truncation can distinguish hypotheses that
            # coincide on the moments or on inputs where every supply is large.
            if hist and extent >= 4 or not hist and (not fields or s.small_bounds(fields[1])[1] >= 2):
                checks.append(point((2, 2)))
            if cap:
                x = point((2, 1))
                x[cap] = s.small_bounds(cap)[0]
                checks.append(x)
            yield Shuffle(Inventory(fields, key, hist, cap, (a, b, c), bias), mod)


def draws(s, oracle, mod, checks):
    layout = s.integer_sequence(2, constraints=("bound", "column_cap"))
    if not layout:
        return
    n, key, params = layout
    if not params or s.fields[n]["min"] < 1 or s.small_bounds(n)[0] != 1 or s.small_bounds(n)[1] > 16:
        return
    max_n = s.fields[n]["max"]
    elem = s.fields[key]["element"]
    lo, hi = s.small_bounds(key + "[$i]")
    if hi - lo < 3:
        return
    bound = min([max_n * elem["max"]] + [r["max"] for r in s.domain.constraints if r["kind"] == "column_cap"])
    for k in params:
        used = next((v for v in params if v != k), "")
        if (
            s.fields[k]["min"] < 0
            or used
            and (s.fields[used]["min"] < 0 or not s.small_bounds(used)[0] <= 1 <= s.small_bounds(used)[1])
        ):
            continue
        low, high = s.small_bounds(k)
        if low > 1 or not 4 <= high <= 24:
            continue
        eq = []
        for v in range(lo, lo + 4):
            for j in range(1, 5):
                x = {n: 1, key: [v], k: j}
                if used:
                    x[used] = 1
                if s.within_small(x) and s.domain.legal(x):
                    eq.append([*(comb(j, i) * v**h for i in range(3) for h in range(3)), oracle.ask(x)])
        coeff = solve_mod(eq, mod)
        if not coeff or len(eq) < 12 or not any(coeff):
            continue
        diff = [coeff[i : i + 3] for i in range(0, 9, 3)]
        while not any(diff[-1]):
            diff.pop()
        # A single class cannot distinguish uniform and proportional draws.
        if s.small_bounds(n)[1] >= 2:
            x = {n: 2, key: [lo, lo + 2], k: 3}
            if used:
                x[used] = min(2, s.small_bounds(used)[1])
            if s.domain.legal(x) and s.within_small(x):
                checks.append(x)
        for weighted in (False, True):
            if weighted and (elem["min"] <= 0 or bound >= mod) or not weighted and max_n >= mod:
                continue
            yield Shuffle(Draws(key, k, used, weighted, tuple(diff)), mod)


def infer_shuffle(s, oracle, seed, log):
    if s.kind != "modular" or s.shifted or s.exponential:
        return []
    mod = s.output["modulus"]
    if mod < 5 or not prime(mod):
        return []
    checks = []
    pool = [
        *inventories(s, oracle, mod, checks),
        *draws(s, oracle, mod, checks),
        *nested(s, oracle, mod, checks),
    ]
    return identify(s, oracle, pool, chain(checks, samples(s, seed ^ 0x27314, 40)), log)


@dataclass(frozen=True)
class NestedMatching:
    """A uniform bijection, with one multiplicative weight per threshold hit."""

    length: str
    array: str
    origin: int
    weight: int
    bias: int
    scale: int
    marked: bool
    total: bool
    mod: int

    def describe(self):
        return {"topology": "nested matching", "product": "falling factorial", **asdict(self)}

    def evaluate(self, x):
        # Count k nonattacking hits in nested rows, then complete the
        # permutation. This interpreter never converts polynomial bases.
        f = [1]
        for h in sorted(x[self.array]):
            f.append(0)
            for j in range(len(f) - 1, 0, -1):
                f[j] = (f[j] + f[j - 1] * (h - self.origin - j + 1)) % self.mod
        n = x[self.length]
        p = self.mod
        v = 0
        fact = 1
        for j in range(n, -1, -1):
            v = (v + f[j] * fact * pow(self.weight - 1, j, p)) % p
            if j:
                fact = fact * (n - j + 1) % p
        y = self.bias * fact + self.scale * v
        if not self.total:
            y *= pow(fact, -1, p)
        return y * (n if self.marked else 1) % p

    def plans(self, s):
        n = s.fields[self.length]["max"]
        yield from convolution_plan("falling-product", self.mod, n, n, n + 1, 80 * n, s.input_bytes())

    def cpp(self, plan):
        from series_product import falling_product

        factor = "*n" if self.marked else ""
        denominator = "" if self.total else "*invfact[n]"
        return f"""#include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.length};
            auto offset=x.{self.array};
            sort(offset.begin(),offset.end());
            // 条件を満たす列の集合が入れ子になる順で、既に使われた列を差し引く。
            for(int i=0;i<n;++i)offset[i]-=i+({self.origin});
            {falling_product()}
            // f[n-k] は行と列を重複させずに k 個の位置を選ぶ方法の数。
            auto f=product(product,0,n);
            Mint sum=0;
            for(int j=0;j<=n;++j)sum=sum*Mint({self.weight - 1})+f[j]*fact[j];
            return (({self.bias}*fact[n]+{self.scale}*sum){factor}{denominator}).val();
        }}"""


def nested(s, oracle, mod, checks):
    if mod >= 2**31 or not (layout := s.integer_sequence(constraints=("bound",))):
        return
    n, key, _ = layout
    start = s.fields[key]["element"]["min"]
    lo, hi = s.small_bounds(n)
    maximum = s.fields[n]["max"]
    if not (start in (0, 1) and 1 <= s.fields[n]["min"] and max(5, lo + 1) <= hi <= 64 and maximum < mod):
        return
    if not any(
        r["left"] == key + "[*]"
        and r["right"] == n
        and r.get("coeff", [0, 1, 0, 1]) in ([0, 1, -1, 1], [0, 1, 0, 1])
        for r in s.domain.constraints
    ):
        return

    def point(a):
        return {n: len(a), key: [v + start for v in a]}

    size = max(lo, 4)
    rows = [point([i] * size) for i in range(3)]
    if not all(s.domain.legal(x) and s.within_small(x) for x in rows):
        return
    # A constant threshold fixes the hit count for every assignment.
    # Differences at three heights remove the unknown affine output map.
    a, b, c = map(oracle.ask, rows)
    if a == b:
        return
    w = (c - b) * pow(b - a, -1, mod) % mod
    if w == 1:
        return
    v = (b - a) * pow(w - 1, -1, mod) % mod
    for m in dict.fromkeys((size, size + 1, hi)):
        for seq in (
            [0] * m,
            [1] * m,
            list(range(m)),
            [1, 0] * (m // 2) + [0] * (m % 2),
            [m - 1] + [0] * (m - 1),
        ):
            x = point(seq)
            if s.domain.legal(x) and s.within_small(x):
                checks.append(x)
    for marked in (False, True):
        for total in (False, True):
            mul = (size if marked else 1) * (factorial(size) if total else 1)
            inv = pow(mul, -1, mod)
            yield NestedMatching(n, key, start, w, (a - v) * inv % mod, v * inv % mod, marked, total, mod)
