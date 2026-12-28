"""Additional finite grammars for sequence composition and stochastic processes."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

from indexed import Plan
from tiles import Move, PrefixTiles


@dataclass(frozen=True)
class Distribution:
    field: str
    length: str
    strict: bool

    def describe(self):
        return {"topology": "scan", "algebra": "probability", "operator": "chance", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        yield Plan("distribution", "O(N^2)", (n + 1) ** 2, n + 1, (n + 1) * 16, "long double")

    def evaluate(self, obj):
        mass = [Fraction(1)]
        for value in obj[self.field]:
            p = Fraction(str(value))
            new = [Fraction(0)] * (len(mass) + 1)
            for j, v in enumerate(mass):
                new[j] += (1 - p) * v
                new[j + 1] += p * v
            mass = new
        return float(sum(v for j, v in enumerate(mass) if 2 * j >= obj[self.length] + self.strict))

    def cpp(self, plan):
        return (
            """
Answer solve(const Input& x) {
    // 表が出た回数ごとに確率を集計する。
    int n = x.LENGTH;
    vector<long double> mass(n+1);
    mass[0]=1;
    int used=0;
    for (long double p : x.FIELD) {
        for (int j=++used; j>0; --j)
            mass[j] = mass[j]*(1-p)+mass[j-1]*p;
        mass[0] *= 1-p;
    }
    return accumulate(mass.begin()+(n+STRICT+1)/2, mass.end(), 0.L);
}
""".replace("LENGTH", self.length)
            .replace("FIELD", self.field)
            .replace("STRICT", str(int(self.strict)))
        )


@dataclass(frozen=True)
class Depletion:
    field: str
    length: str
    maximum: int

    def describe(self):
        return {"topology": "dag+self-loop", "summary": "histogram", "operator": "chance", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        # A tetrahedral layout for counts of 1, 2 and 3; the zero bucket is implicit.
        cells = comb(n + 3, 3)
        yield Plan("histogram", "O(N^3)", 4 * cells, cells, 16 * cells, "long double")

    def evaluate(self, obj):
        @lru_cache(None)
        def expectation(counts):
            total = sum(counts)
            if not total:
                return Fraction()
            value = Fraction(obj[self.length])
            for k, count in enumerate(counts):
                if count:
                    nxt = list(counts)
                    nxt[k] -= 1
                    if k:
                        nxt[k - 1] += 1
                    value += count * expectation(tuple(nxt))
            return value / total

        return float(expectation(tuple(obj[self.field].count(k) for k in (1, 2, 3))))

    def cpp(self, plan):
        return """
Answer solve(const Input& x) {
    // 同じ残量の要素をまとめ、何も変化しない分岐を消去する。
    int n=x.LENGTH;
    auto tetra=[](long long s) {return s*(s+1)*(s+2)/6;};
    vector<long double> dp(tetra(n+1));
    auto at=[&](long long a, long long b, long long c)->long double& {
        return dp[tetra(a+b+c)+(b+c)*(b+c+1)/2+c];
    };
    for(int c=0;c<=n;++c)for(int b=0;b+c<=n;++b)for(int a=0;a+b+c<=n;++a){
        if(!a&&!b&&!c)continue;
        long double sum=n;
        if(a)sum+=a*at(a-1,b,c);
        if(b)sum+=b*at(a+1,b-1,c);
        if(c)sum+=c*at(a,b+1,c-1);
        at(a,b,c)=sum/(a+b+c);
    }
    int count[4]={};
    for(int v:x.FIELD)++count[v];
    return at(count[1],count[2],count[3]);
}
""".replace("LENGTH", self.length).replace("FIELD", self.field)


@dataclass(frozen=True)
class CommonWitness:
    first: str
    second: str

    def describe(self):
        return {"topology": "alignment", "operator": "common-subsequence", "witness": True, **asdict(self)}

    def plans(self, schema):
        n, m = [schema.fields[schema.fields[k]["length"]]["max"] for k in (self.first, self.second)]
        cells = (n + 1) * (m + 1)
        yield Plan("backtrack", "O(N M)", cells, cells, 4 * cells + min(n, m), "int")

    def evaluate(self, obj):
        a, b = obj[self.first], obj[self.second]

        @lru_cache(None)
        def f(i, j):
            if not i or not j:
                return 0
            if a[i - 1] == b[j - 1]:
                return 1 + f(i - 1, j - 1)
            return max(f(i - 1, j), f(i, j - 1))

        return f(len(a), len(b))

    def cpp(self, plan):
        return """
Answer solve(const Input& x){
    // 接頭辞の最適値を求め、一致した文字を末尾から復元する。
    const auto& a=x.FIRST;
    const auto& b=x.SECOND;
    size_t n=a.size(),m=b.size();
    vector<int> dp((n+1)*(m+1));
    auto at=[&dp, stride=m+1](size_t i,size_t j)->int&{return dp[i*stride+j];};
    for(size_t i=1;i<=n;++i)for(size_t j=1;j<=m;++j)
        at(i,j)=a[i-1]==b[j-1]?1+at(i-1,j-1):max(at(i-1,j),at(i,j-1));
    string result;
    while(n&&m){
        if(a[n-1]==b[m-1]){
            result+=a[n-1];
            --n;
            --m;
        }else if(at(n-1,m)>=at(n,m-1))--n;
        else --m;
    }
    reverse(result.begin(),result.end());
    return result;
}
""".replace("FIRST", self.first).replace("SECOND", self.second)


def structural_models(schema):
    strings = [k for k, spec in schema.fields.items() if spec["type"] == "string"]
    if schema.witness:
        yield CommonWitness(*strings)
    if len(strings) == 2 and schema.kind in ("int", "int64"):
        # Retain the two original string hypotheses for layouts where
        # independent length probes are impossible, e.g. one shared axis.
        for sign, gap in ((-1, 0), (1, 1)):
            moves = (Move(1, 0, (), gap), Move(0, 1, (), gap), Move(1, 1, (0, 0), gap - 1))
            if gap:
                moves += (Move(1, 1, (0, 1), 1),)
            yield PrefixTiles(*strings, "", sign, 0, moves)
    if schema.kind == "real":
        for key, spec in schema.fields.items():
            if spec["type"] != "array":
                continue
            item = spec["element"]
            if item["type"] == "real" and 0 <= item["min"] <= item["max"] <= 1:
                for strict in (True, False):
                    yield Distribution(key, spec["length"], strict)
            if item["type"] == "int" and 0 <= item["min"] <= item["max"] <= 3:
                yield Depletion(key, spec["length"], item["max"])


@dataclass(frozen=True)
class PairReduction:
    """Reduce independent groups by probabilistically keeping one representative."""

    field: str
    balanced: bool
    logarithmic: bool
    slope: float
    bias: float

    def describe(self):
        return dict(topology="pair reduction", operator="log odds", **asdict(self))

    def evaluate(self, x):
        from math import exp, log

        values = x[self.field]
        score = list(map(log, values)) if self.logarithmic else values

        def visit(l, r):
            if r - l == 1:
                return {l: 1.0}
            m = l + (1 << ((r - l - 1).bit_length() - 1)) if self.balanced else r - 1
            a, b = visit(l, m), visit(m, r)
            out = dict.fromkeys(a.keys() | b.keys(), 0.0)
            for i, u in a.items():
                for j, v in b.items():
                    t = self.bias + self.slope * (score[j] - score[i])
                    p = 0 if t > 700 else 1 / (1 + exp(t))
                    out[i] += u * v * p
                    out[j] += u * v * (1 - p)
            return out

        dist = visit(0, len(values))
        return [dist[i] for i in range(len(values))]

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        if s.exponential:
            n = 1 << n
        yield Plan("pair-reduction", "O(N²)", 6 * n * n, 3 * n, 48 * n + s.input_bytes(), "long double")

    def cpp(self, plan):
        score = f"x.{self.field}[i]"
        if self.logarithmic:
            score = f"logl({score})"
        order = (
            "for(int d=1;d<n;d*=2)for(int l=0;l+d<n;l+=2*d)" if self.balanced else "for(int l=0,d=1;d<n;++d)"
        )
        end = "min(n,l+2*d)" if self.balanced else "d+1"
        return f"""Answer solve(const Input& x){{
            int n=x.{self.field}.size();
            Answer mass(n,1),next(n),score(n);
            for(int i=0;i<n;++i)score[i]={score};
            // 左右の代表が選ばれる確率の積を、二者の選択確率で配分する。
            {order}{{
                int m=l+d,r={end};
                fill(next.begin()+l,next.begin()+r,0);
                for(int i=l;i<m;++i)for(int j=m;j<r;++j){{
                    long double t={self.bias}L+({self.slope}L)*(score[j]-score[i]);
                    long double q=expl(-abs(t)), w=mass[i]*mass[j]/(1+q);
                    next[i]+=t>0?w*q:w;
                    next[j]+=t>0?w:w*q;
                }}
                copy(next.begin()+l,next.begin()+r,mass.begin()+l);
            }}
            return mass;
        }}"""


def infer_reduction(s, oracle, seed, log_event):
    from math import log

    from identify import identify
    from state_summary import samples

    if len(s.fields) != 2 or s.domain.constraints or s.output.get("offset"):
        return []
    n = s.output["length"]
    if n == 2:
        from participation import infer_thresholds

        return infer_thresholds(s, oracle, log_event)
    if n not in s.lengths or s.exponential != s.output.get("power_of_two", False):
        return []
    (key,) = set(s.fields) - {n}
    f = s.fields[key]
    if f["type"] != "array" or f.get("offset") or f["element"]["type"] not in ("int", "int64", "real"):
        return []
    lo, hi = s.small_bounds(n)
    pair = 1 if s.exponential else 2
    if not (
        lo <= pair
        and 4 <= (1 << hi if s.exponential else hi) <= 128
        and (s.exponential or s.fields[n]["min"] >= 1)
    ):
        return []
    a, b = s.small_bounds(key + "[$i]")
    if b <= a:
        return []

    def odds(u, v):
        left, right = oracle.ask({n: pair, key: [u, v]})
        if min(left, right) > 0:
            return log(right) - log(left)

    bias = odds(a, a)
    if bias is None:
        return []
    for v in (b, a + (b - a) // 2, a + 1):
        if not a < v <= b:
            continue
        y = odds(a, v)
        if y is not None and abs(y) < 40:
            break
    else:
        return []
    models = []
    for logarithmic in (False, True):
        if logarithmic and f["element"]["min"] <= 0:
            continue
        delta = log(v) - log(a) if logarithmic else v - a
        if not delta or y == bias:
            continue
        for balanced in (True, False):
            models.append(PairReduction(key, balanced, logarithmic, (y - bias) / delta, bias))
    return identify(s, oracle, models, samples(s, seed, 36), log_event)


@dataclass(frozen=True)
class Excursions:
    length: str
    field: str
    price: tuple

    def describe(self):
        return {
            "topology": "walk",
            "operator": "cancel immediate returns",
            "objective": "min",
            **asdict(self),
        }

    def evaluate(self, x):
        from itertools import groupby

        @lru_cache(None)
        def solve(t):
            return min(
                (
                    self.price[0] * w
                    + self.price[1]
                    + solve(t[: i - 1] + ((t[i - 1][0], t[i - 1][1] + w + t[i + 1][1]),) + t[i + 2 :])
                    for i, (_, w) in enumerate(t)
                    if i and i + 1 < len(t) and t[i - 1][0] == t[i + 1][0]
                ),
                default=0,
            )

        return solve(tuple((v, len(list(g))) for v, g in groupby(x[self.field])))

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n >= 1 << 29 or self.price[0] * n * n + abs(self.price[1]) * n >= 1 << 59:
            return
        yield Plan(
            "excursions",
            "O(N)",
            42 * n,
            5 * n,
            s.input_bytes() + 40 * n + 65536,
            "int64",
            (
                "only immediate returns can be cancelled",
                "nonnegative cost per displaced element",
                "every cancellation removes two edges",
            ),
        )

    def cpp(self, plan):
        unit, fee = self.price
        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            int n=a.size(),runs=0;
            if(!n)return 0;
            // 同じ値をまとめ、往復を除いた経路を求める。
            vector<long long> path,st;
            auto step=[](auto& s,long long c){{
                if(s.size()>=2&&s[s.size()-2]==c)s.pop_back();
                else s.push_back(c);
            }};
            for(int i=0;i<n;++i)if(!i||a[i]!=a[i-1]){{
                ++runs;
                step(path,a[i]);
            }}
            int m=path.size();
            vector<long long> count(m),dp(m,1LL<<60);
            dp[0]=0;
            long long left=0,cost=0;
            int k=0;
            // k は現在の経路と最終経路の共通部分の末尾。
            // dp から各点までの距離の累積和を引き、境界を動かす差分だけを加える。
            for(int i=0;i<n;++i){{
                if(!i||a[i]!=a[i-1]){{
                    step(st,a[i]);
                    if((int)st.size()<=k)left-=count[--k];
                    else if((int)st.size()==k+2&&k+1<m&&a[i]==path[k+1]){{
                        left+=count[k++];
                        dp[k]=min(dp[k],dp[k-1]+i-2*left);
                    }}
                }}
                ++count[k];
                cost+=(long long)st.size()+m-2-2*k;
            }}
            return {unit}LL*(dp.back()+cost)+{fee}LL*((runs-m)/2);
        }}"""


def infer_excursions(s, oracle, seed, log):
    from itertools import product

    from identify import identify

    if (
        s.kind != "int64"
        or s.shifted
        or s.missing is not None
        or s.domain.cases
        or len(s.fields) != 2
        or len(s.lengths) != 1
    ):
        return []
    (n,) = s.lengths
    (a,) = s.fields.keys() - {n}
    lo, hi = s.small_bounds(n)
    f = s.fields[a]
    if f.get("offset") or lo > 3 or not 6 <= hi <= 12:
        return []
    if f["type"] == "array" and f["element"]["type"] in ("int", "int64"):
        lower, upper = s.small_bounds(a + "[$i]")
        if upper - lower < 2 or any(
            r != {"kind": "bound", "left": a + "[*]", "right": n} or lower > 1 for r in s.domain.constraints
        ):
            return []

        def raw(p):
            return [lower + v for v in p]
    elif f["type"] == "string" and len(f["alphabet"]) >= 3 and not s.domain.constraints:

        def raw(p):
            return "".join(f["alphabet"][v] for v in p)
    else:
        return []

    def x(p):
        return {n: len(p), a: raw(p)}

    if oracle.ask(x([0, 1, 2])) != 0:
        return []
    one = oracle.ask(x([0, 1, 0]))
    if not one:
        return []
    unit = oracle.ask(x([0, 1, 1, 0])) - one
    if unit < 0:
        return []
    model = Excursions(n, a, (unit, one - unit))
    tests = [
        x(p)
        for p in ((2, 1, 0, 1, 2), (1, 2, 0, 2, 0, 1), (0, 1, 0, 1, 2), (2, 0, 2, 1, 2), (1, 0, 1, 0, 1, 0))
    ]
    tests.extend(x(p) for p in product(range(3), repeat=4))
    return identify(s, oracle, [model], tests, log)
