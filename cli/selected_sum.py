"""Compile two projections of the joint polynomial in selection count and sum."""

from dataclasses import asdict, dataclass
from math import isqrt

from indexed import Plan
from linear_fit import linear_cpp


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
            // 同じ値をまとめ、そこから j 個選ぶ場合の二項係数を準備する。
            const int n=a.size();
            map<int,int> freq;
            for(auto v:a)if(v<=m)++freq[v];
            if(freq.empty())return 0;
            vector<pair<int,int>> groups(freq.begin(),freq.end());
            vector<Mint> fact(n+1,1),inv(n+1);
            for(int i=1;i<=n;++i)fact[i]=fact[i-1]*i;
            inv[n]=fact[n].inv();
            for(int i=n;i>0;--i)inv[i-1]=inv[i]*i;
            // 個数に関する周期的な重みを、t のべきの線形結合に分解する。
            const pair<Mint,Mint> terms[]={{{terms}}};
            for(auto [t,c]:terms){{
                // 値 v を 1 個選ぶ項は t*z^v。積の m 次を超える項は捨てる。
                auto product=[&](auto&& self,int l,int r)->vector<Mint>{{
                    if(l+1==r){{
                        auto [v,count]=groups[l];
                        int end=min(count,m/v);
                        vector<Mint> poly(v*end+1);
                        Mint power=1;
                        for(int j=0;j<=end;++j){{
                            poly[v*j]=fact[count]*inv[j]*inv[count-j]*power;
                            power*=t;
                        }}
                        return poly;
                    }}
                    int mid=(l+r)/2;
                    auto poly=atcoder::convolution(self(self,l,mid),self(self,mid,r));
                    if(ssize(poly)>m+1)poly.resize(m+1);
                    return poly;
                }};
                auto poly=product(product,0,groups.size());
                if(ssize(poly)>m)ans+=c*poly[m];
            }}
            return ans.val();
        }}"""
        )
