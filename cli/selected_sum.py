"""Compile projections of the joint polynomial in selection count and sum."""

from dataclasses import asdict, dataclass
from math import isqrt

from indexed import Plan
from linear_fit import linear_cpp
from series_product import convolution_plan, prime, product_tree


@dataclass(frozen=True)
class Diagonal:
    key: str
    mod: int
    vector: bool
    period: tuple
    residue: tuple

    def describe(self):
        return {"topology": "subsequence", "operator": "cardinality-lattice", **asdict(self)}

    def evaluate(self, x):
        # Keep exact sums in the small interpreter. The production code only keeps residues.
        dp = {(0, 0): 1}
        for v in x[self.key]:
            for (k, s), w in list(dp.items()):
                dp[k + 1, s + v] = (dp.get((k + 1, s + v), 0) + w) % self.mod
        result = [0] * len(x[self.key])
        for (k, s), w in dp.items():
            if k and (s - self.residue[0] - k * self.residue[1]) % (self.period[0] + k * self.period[1]) == 0:
                result[k - 1] = (result[k - 1] + w) % self.mod
        return result if self.vector else sum(result) % self.mod

    def plans(self, schema):
        n = schema.fields[schema.fields[self.key]["length"]]["max"]
        b, a = self.period
        if n >= 2**30 or a < 0 or a + b < 1 or a * n + b >= 2**29:
            return
        # All final lengths sharing a period use the same coefficient table.
        cells = (n + 1) * (b + a * n)
        steps = n * b if not a else b * n * (n + 1) // 2 + a * n * (n + 1) * (2 * n + 1) // 6
        yield Plan(
            "selection-lattice",
            "O(N × sum of table sizes)",
            3 * n * steps,
            cells,
            schema.input_bytes() + 4 * cells + 64 * n + 65536,
            "modint",
            ("one affine residue class for each final cardinality",),
        )

    def cpp(self, plan):
        shared = not self.period[1]
        period = linear_cpp(self.period, ("1", "k"))
        residue = linear_cpp(self.residue, ("1", "k"))
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.key}.size();
            {"Answer ans(n);" if self.vector else "Mint ans=0;"}
            // 同じ法を使う長さについて、個数と和の余りごとに選び方を数える。
            {"{" if shared else "for(int k=1;k<=n;++k){"}
                const int p={period},limit={"n" if shared else "k"};
                vector dp(limit+1,vector<Mint>(p));
                dp[0][0]=1;
                int seen=0;
                for(long long v:x.{self.key}){{
                    int shift=(v%p+p)%p;
                    for(int j=min(++seen,limit);j>0;--j)
                        for(int r=0;r<p;++r)
                            dp[j][(r+shift)%p]+=dp[j-1][r];
                }}
                {"for(int k=1;k<=n;++k){" if shared else ""}
                int target=(({residue})%p+p)%p;
                {"ans[k-1]=dp[k][target].val();" if self.vector else "ans+=dp[k][target];"}
                {"}" if shared else ""}
            }}
            return {"ans" if self.vector else "ans.val()"};
        }}"""


def spectrum(weights, mod):
    """Resolve a periodic readout into independent evaluations at roots of unity."""
    q = len(weights)
    if (mod - 1) % q or any(mod % d == 0 for d in range(2, isqrt(mod) + 1)):
        return ()
    for base in range(1, min(mod, 100)):
        root = pow(base, (mod - 1) // q, mod)
        if len({pow(root, j, mod) for j in range(q)}) == q:
            break
    else:
        return ()
    channels = []
    for j in range(q):
        t = pow(root, j, mod)
        c = sum(w * pow(t, -k, mod) for k, w in enumerate(weights)) * pow(q, -1, mod) % mod
        if c:
            channels.append((t, c))
    if any(sum(c * pow(t, k, mod) for t, c in channels) % mod != w for k, w in enumerate(weights)):
        return ()
    return tuple(channels)


@dataclass(frozen=True)
class Section:
    key: str
    target: str
    mod: int
    weights: tuple

    def describe(self):
        return {"topology": "subsequence", "operator": "periodic-section", **asdict(self)}

    def evaluate(self, x):
        dp = {(0, 0): 1}
        for v in x[self.key]:
            for (k, s), count in list(dp.items()):
                if s + v <= x[self.target]:
                    dp[k + 1, s + v] = (dp.get((k + 1, s + v), 0) + count) % self.mod
        return (
            sum(w * self.weights[k % len(self.weights)] for (k, s), w in dp.items() if s == x[self.target])
            % self.mod
        )

    def plans(self, schema):
        f = schema.fields[self.key]
        n = schema.fields[f["length"]]["max"]
        top = f["element"]["max"]
        degree = min(n * top, schema.fields[self.target]["max"])
        if min(f["element"]["min"], schema.fields[self.target]["min"]) < 1 or max(n, degree) >= 2**30:
            return
        q = len(self.weights)
        cells = (degree + 1) * q
        yield Plan(
            "selection-cycle",
            "O(N M q)",
            n * cells,
            cells,
            schema.input_bytes() + 4 * cells + 65536,
            "modint",
        )
        # No internal product has degree greater than either the total sum or 2M.
        width = 1 << min(n * top, 2 * degree).bit_length()
        if n >= self.mod or (self.mod - 1) % width:
            return
        channels = spectrum(self.weights, self.mod)
        if not channels:
            return
        groups = min(top, degree, n)
        volume = min(n * top, groups * degree)
        cells = 8 * width + 3 * volume + 8 * n
        ops = 3 * len(channels) * volume * degree.bit_length() * groups.bit_length() + 12 * n
        yield Plan(
            "selection-product",
            "O(q D log(D) log(groups))",
            ops,
            cells,
            schema.input_bytes() + 4 * cells + 65536,
            "modint",
            ("D bounds the total degree of grouped factors", "invertible factorials and transform lengths"),
        )

    def cpp(self, plan):
        fast = plan.schedule == "selection-product"
        start = f"""
        #include <atcoder/{"convolution" if fast else "modint"}>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const auto& a=x.{self.key};
            if(x.{self.target}>accumulate(a.begin(),a.end(),(__int128)0))return 0;
            const int m=x.{self.target};
            Mint ans=0;
        """
        if not fast:
            return (
                start
                + f"""
            // 和と選んだ個数の余りを組にし、同じ要素を二度選ばない順に更新する。
            constexpr int q={len(self.weights)};
            const Mint weight[]={{{", ".join(map(str, self.weights))}}};
            vector<array<Mint,q>> dp(m+1);
            dp[0][0]=1;
            for(auto v:a)for(int s=m;s>=v;--s)
                for(int k=0;k<q;++k)dp[s][(k+1)%q]+=dp[s-v][k];
            for(int k=0;k<q;++k)ans+=weight[k]*dp[m][k];
            return ans.val();
            }}"""
            )
        terms = ", ".join(f"{{{t}, {c}}}" for t, c in spectrum(self.weights, self.mod))
        return (
            start
            + f"""
            {grouped_factors()}
            // 個数に関する周期的な重みを、t のべきの線形結合に分解する。
            const pair<Mint,Mint> terms[]={{{terms}}};
            for(auto [t,c]:terms){{
                // 値 v を 1 個選ぶ項は t*z^v。積の m 次を超える項は捨てる。
                {selection_product()}
                auto poly=product(product,0,groups.size());
                if(ssize(poly)>m)ans+=c*poly[m];
            }}
            return ans.val();
        }}"""
        )


def grouped_factors(limit="a.size()"):
    return f"""
            // 同じ値をまとめ、そこから j 個選ぶ場合の二項係数を準備する。
            const int n={limit};
            map<int,int> freq;
            for(auto v:a)if(v<=m)++freq[v];
            if(freq.empty())return 0;
            vector<pair<int,int>> groups(freq.begin(),freq.end());
            vector<Mint> fact(n+1,1),inv(n+1);
            for(int i=1;i<=n;++i)fact[i]=fact[i-1]*i;
            inv[n]=fact[n].inv();
            for(int i=n;i>0;--i)inv[i-1]=inv[i]*i;
    """


def selection_product():
    leaf = """auto [v,count]=groups[l];
        int end=min(count,m/v);
        vector<Mint> f(v*end+1);
        Mint power=1;
        for(int j=0;j<=end;++j){
            f[v*j]=fact[count]*inv[j]*inv[count-j]*power;
            power*=t;
        }"""
    return product_tree(leaf, "m")


@dataclass(frozen=True)
class Moment:
    key: str
    modulus: int
    scale: int
    ratio: int
    inner: int
    outer: int

    def describe(self):
        return {"topology": "subsequence", "operator": "sum moment", **asdict(self)}

    def evaluate(self, x):
        a = x[self.key]
        mod = self.modulus
        # Keep separate cardinalities here; only the fast executor
        # contracts the cardinality axis before multiplying factors.
        dp = {(0, 0): 1}
        for v in a:
            for (j, k), c in list(dp.items()):
                dp[j + 1, k + v] = (dp.get((j + 1, k + v), 0) + c) % mod
        return (
            self.scale
            * pow(sum(a), self.outer, mod)
            * sum(c * pow(self.ratio, j - 1, mod) * pow(k, self.inner, mod) for (j, k), c in dp.items() if j)
            % mod
        )

    def plans(self, s):
        n = s.fields[s.fields[self.key]["length"]]["max"]
        rule = s.domain.constraints[0]
        degree = s.fields[rule["target"]]["max"] if "target" in rule else rule["max"]
        # Distinct positive values have sum at least 1+...+groups.
        groups = min(n, (isqrt(8 * degree + 1) - 1) // 2)
        if n >= self.modulus or degree >= self.modulus:
            return
        yield from convolution_plan(
            "selection-moment",
            self.modulus,
            groups,
            degree,
            degree + groups,
            18 * degree + n * (groups.bit_length() + 8),
            s.input_bytes(),
        )

    def cpp(self, plan):
        def power(var, exponent):
            term = f"Mint({var})" if exponent >= 0 else f"Mint({var}).inv()"
            return (
                "Mint(1)"
                if exponent == 0
                else term
                if abs(exponent) == 1
                else term + f".pow({abs(exponent)})"
            )

        factor = self.scale * pow(self.ratio, -1, self.modulus) % self.modulus
        # Batch inverses via (i-1)! / i!, with a table long enough
        # for the sum rather than merely the number of items.
        inner = power("j", self.inner)
        if self.inner < 0:
            inner = inner.replace("Mint(j).inv()", "(fact[j-1]*inv[j])")
        return f"""#include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.modulus}>;
            const auto& a=x.{self.key};
            const int m=accumulate(a.begin(),a.end(),0);
            {grouped_factors("m" if self.inner < 0 else "a.size()")}
            // 選んだ個数を t の指数に、和を多項式の次数に対応させる。
            const Mint t={self.ratio};
            {selection_product()}
            auto poly=product(product,0,groups.size());
            Mint ans=0;
            for(int j=1;j<=m;++j)ans+=poly[j]*{inner};
            return (ans*{factor}*{power("m", self.outer)}).val();
        }}"""


def infer_moments(s, oracle, seed, log):
    from identify import identify
    from state_summary import samples

    shape = s.integer_sequence(1, constraints=("column_sum", "column_cap"))
    if not shape or len(s.domain.constraints) != 1:
        return []
    n, key, params = shape
    rule = s.domain.constraints[0]
    target = rule.get("target")
    if (
        params != ((target,) if target else ())
        or rule["members"] != [""]
        or s.fields[n]["min"] != 1
        or s.fields[key]["element"]["min"] != 1
    ):
        return []
    mod = s.output["modulus"]
    cap = s.fields[target]["max"] if target else rule["max"]
    if not (7 <= cap < mod and prime(mod) and 3 <= s.small_bounds(n)[1] <= 32 and cap <= 2**22):
        return []

    def point(values):
        return {key: list(values), n: len(values), **({target: sum(values)} if target else {})}

    inputs = [point([k]) for k in range(1, 7)] + [point([1, 1]), point([1, 2]), point([2, 2])]
    if not all(s.within_small(x) and s.domain.legal(x) for x in inputs):
        return []
    first = [0] + [oracle.ask(x) for x in inputs[:6]]
    if not first[1]:
        return []
    # Normalize by total mass. Subtract the two singleton effects to
    # expose a second-order interaction, then compare equal sums.
    models = []
    for outer in range(-2, 3):
        single = [0] + [first[k] * pow(k, -outer, mod) % mod for k in range(1, 7)]
        for inner in range(-2, 3):
            if any(single[k] != single[1] * pow(k, inner, mod) % mod for k in range(2, 7)):
                continue
            ratios = set()
            for x in inputs[6:]:
                a, b = x[key]
                mixed = oracle.ask(x) * pow(a + b, -outer, mod) - single[a] - single[b]
                ratios.add(mixed * pow(single[a + b], -1, mod) % mod)
            if len(ratios) == 1 and 0 not in ratios:
                models.append(Moment(key, mod, single[1], ratios.pop(), inner, outer))
    return identify(s, oracle, models, samples(s, seed), log)
