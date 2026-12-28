"""Observe exchangeable rewards before aggregating random choices by multiplicity."""

from dataclasses import asdict, dataclass
from functools import cache, lru_cache
from itertools import product
from math import comb
from random import Random

from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class PairReveal:
    prizes: str
    limit: str
    reward: tuple
    deferred: bool

    def describe(self):
        return {"topology": "sampling", "operator": "exchangeable-pairs", **asdict(self)}

    def evaluate(self, x):
        @cache
        def f(u, p, t):
            if t == 0:
                return 0
            if not u:
                return p
            m = 2 * u + p
            prob = 1 / (m * (m - 1))
            total = p / m * (1 + f(u, p - 1, t)) if p else 0
            total += 2 * u * prob * (1 + f(u - 1, p, t))
            if p:
                total += 2 * u * p * prob * (int(t > 1 or not self.deferred) + f(u - 1, p, t - 1))
            if u > 1:
                total += 2 * u * (2 * u - 2) * prob * f(u - 2, p + 2, t - 1)
            return total

        a = x[self.prizes]
        r, b = self.reward
        return (sum(a) * r / len(a) + b) * f(len(a), 0, x[self.limit])

    def bounded_evaluate(self, x):
        if len(x[self.prizes]) <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.prizes]["length"]]["max"]
        t = min(n, s.fields[self.limit]["max"])
        if (
            n > 10000
            or n * (self.reward[0] * s.fields[self.prizes]["element"]["max"] + abs(self.reward[1])) > 1 << 53
        ):
            return
        yield Plan(
            "exchangeable-pairs",
            "O(N² min(L,N))",
            22 * (n + 1) ** 2 * t,
            2 * (n + 1) ** 2,
            s.input_bytes() + 40 * (n + 1) ** 2 + 65536,
            "long double",
            ("exchangeable sampling without replacement", "known pairs are collected first"),
        )

    def cpp(self, plan):
        r, b = self.reward
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.prizes}.size();
            long double mean=0;
            for(auto a:x.{self.prizes})mean+={r}LL*a+({b});
            mean/=n;
            vector prev(n+1,vector<long double>(n+1)),dp=prev;
            // u は未確認の組数、p は片方だけを確認した組数。
            for(int t=1;t<=min(n,int(x.{self.limit}));++t){{
                for(int p=0;p<=n;++p)dp[0][p]=p;
                for(int u=1;u<=n;++u)for(int p=0;u+p<=n;++p){{
                    int m=2*u+p;
                    // 次の一枚で組がそろう場合と、もう一枚調べる場合を分ける。
                    auto z=1+dp[u-1][p];
                    z+=p*({"(t>1)" if self.deferred else "1"}+prev[u-1][p]);
                    if(u>1)z+=(2*u-2)*prev[u-2][p+2];
                    dp[u][p]=(2*u*z/(m-1)+(p?p*(1+dp[u][p-1]):0))/m;
                }}
                prev.swap(dp);
            }}
            // どの組も獲得確率は等しいので、平均得点を掛ける。
            return prev[n][0]*mean;
        }}"""


def infer_reveal(s, oracle, seed, log):
    if (
        s.kind != "real"
        or s.domain.cases
        or s.shifted
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 1
    ):
        return []
    (rule,) = s.domain.constraints
    if rule["kind"] != "increasing" or rule.get("member"):
        return []
    (n,) = s.lengths
    a = rule["array"]
    (k,) = s.fields.keys() - {n, a}
    if (
        s.fields[k]["type"] != "int"
        or s.fields[k]["min"] != 1
        or s.fields[n]["min"] != 1
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 8
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 3
        or s.fields[a]["element"]["min"] != 1
        or s.small_bounds(a + "[$i]")[0] != 1
        or s.small_bounds(a + "[$i]")[1] < 7
    ):
        return []

    def point(v, t):
        return {n: len(v), a: v, k: t}

    x = oracle.ask(point([1], 1))
    y = oracle.ask(point([2], 1))
    r = round(y - x)
    bias = round(x - r)
    if x < 0 or not 1 <= r <= 10000 or abs(bias) > 10000:
        return []
    # Displacing one prize measures the per-item success probability.
    # Reject a rank-dependent strategy before fitting a process on counts.
    values = [oracle.ask(point(v, 2)) for v in ([1, 3, 5], [2, 3, 5], [1, 4, 5], [1, 3, 6])]
    if not all(s.same(v, values[1]) for v in values[2:]) or values[1] <= values[0]:
        return []
    models = [PairReveal(a, k, (r, bias), late) for late in (True, False)]
    rng = Random(seed)
    tests = [point(sorted(rng.sample(range(1, 8), 2 + i % 3)), 1 + i // 3 % 3) for i in range(25)]
    return identify(s, oracle, models, tests, log)


@lru_cache(maxsize=128)
def rolls(faces, n):
    if faces == 1:
        return (((n,), 1),)
    return tuple(
        ((j, *rest), ways * comb(n, j)) for j in range(n + 1) for rest, ways in rolls(faces - 1, n - j)
    )


@lru_cache(maxsize=512)
def draw_value(model, values):
    from collections import Counter

    freq = Counter(values)
    alphabet = tuple(freq)
    m = len(freq)
    outcomes = []
    for n in range(model.size + 1):
        layer = []
        for row, count in rolls(m, n):
            for v, k in zip(alphabet, row, strict=True):
                count *= freq[v] ** k
            layer.append((row, count / len(values) ** n))
        outcomes.append(layer)

    @cache
    def choose(t, fixed, free):
        if t == 1:
            return (max if model.aggregate == "max" else sum)(
                v * (a + b) for v, a, b in zip(alphabet, fixed, free, strict=True)
            )
        return max(
            before(t - 1, tuple(a + b for a, b in zip(fixed, sel, strict=True)))
            for sel in product(*(range(i + 1) for i in free))
        )

    @cache
    def before(t, held):
        z = 0
        for row, p in outcomes[model.size - sum(held)]:
            if model.persistent:
                z += p * choose(t, held, row)
            else:
                z += p * choose(t, (0,) * m, tuple(a + b for a, b in zip(row, held, strict=True)))
        return z

    return before(model.turns, (0,) * m)


@dataclass(frozen=True)
class KeepDraws:
    fields: tuple
    size: int
    turns: int
    persistent: bool
    aggregate: str

    def describe(self):
        return {"topology": "sampling", "operator": "kept-multisets", **asdict(self)}

    def evaluate(self, x):
        return draw_value(self, tuple(sorted(x[k] for k in self.fields)))

    def plans(self, s):
        n = self.size
        k = len(self.fields)
        states = comb(k + n, n)
        work = self.turns * comb(2 * k + n, n) * (1 << n) * k
        yield Plan(
            "kept-multisets",
            "O(T C(2F+N,N) 2^N F)",
            work,
            states * self.turns,
            s.input_bytes() + 256 * self.turns * states + 65536,
            "long double",
            ("independent uniform draws", "exchangeable outcomes", "observed before choosing"),
        )

    def cpp(self, plan):
        a = ", ".join("x." + k for k in self.fields)
        m = len(self.fields)
        n = self.size
        action = "max(value,face[i]*count[i])" if self.aggregate == "max" else "value+face[i]*count[i]"
        return f"""
        Answer solve(const Input& x){{
            constexpr int n={n},m={m};
            int face[]={{{a}}};
            sort(face,face+m);
            int group[m]={{}};
            for(int i=1;i<m;++i)group[i]=face[i]==face[i-1]?group[i-1]:i;
            using Counts=array<int,m>;
            map<Counts,long double> memo[{self.turns}+1];
            auto solve=[&](auto&& self,int turns,Counts keep)->long double{{
                if(auto it=memo[turns].find(keep);it!=memo[turns].end())return it->second;
                int free=n-accumulate(keep.begin(),keep.end(),0);
                // 出目の順序を除いて列挙し、並べ替えの個数を重みとする。
                Counts count=keep;
                auto draw=[&](auto&& visit,int left,int lo,long double prob)->long double{{
                    if(left){{
                        long double z=0;
                        for(int i=lo;i<m;++i){{
                            int u=group[i],v=i+1;
                            while(v<m&&group[v]==u)++v;
                            int copies=v-u;
                            int used=++count[u]-keep[u];
                            z+=visit(visit,left-1,i,prob*left*copies/(m*used));
                            --count[u];
                            i=v-1;
                        }}
                        return z;
                    }}
                    if(turns==1){{
                        int value=0;
                        for(int i=0;i<m;++i)value={action};
                        return prob*value;
                    }}
                    // 各出目を何個残すかを決めてから、次の試行の期待値を比較する。
                    Counts take={{}};
                    auto select=[&](auto&& step,int i)->long double{{
                        if(i==m)return self(self,turns-1,take);
                        long double best=0;
                        for(take[i]={"keep[i]" if self.persistent else "0"};take[i]<=count[i];++take[i])
                            best=max(best,step(step,i+1));
                        return best;
                    }};
                    return prob*select(select,0);
                }};
                return memo[turns][keep]=draw(draw,free,0,1);
            }};
            return solve(solve,{self.turns},Counts{{}});
        }}"""


def infer_draws(s, oracle, seed, log):
    if (
        s.kind != "real"
        or s.domain.constraints
        or s.domain.cases
        or not 3 <= len(s.fields) <= 7
        or any(
            f["type"] != "int"
            or f["min"] != 1
            or f["max"] > 10**7
            or s.small_bounds(k)[0] != 1
            or s.small_bounds(k)[1] < 6
            for k, f in s.fields.items()
        )
    ):
        return []
    keys = tuple(s.fields)
    m = len(keys)

    def point(a):
        return dict(zip(keys, a, strict=True))

    y = oracle.ask(point([1] * m))
    n = round(y)
    if not 2 <= n <= 6 or not s.same(y, n) or not s.same(oracle.ask(point([2] * m)), 2 * n):
        return []
    models = [
        KeepDraws(keys, n, t, p, op)
        for t in range(1, 5)
        for p in (True, False)
        for op in ("sum", "max")
        if p or (op == "max" and t >= 3)
    ]
    rng = Random(seed)
    probes = [point([6] + [1] * (m - 1)), point([1] + [6] * (m - 1)), point([1, 2, 3] + [2] * (m - 3))]
    probes.extend(point(rng.choices(range(1, 7), k=m)) for j in range(20))
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class ThresholdOrders:
    size: str
    parameter: str
    edge: tuple
    reward: tuple
    average: bool
    mod: int

    def describe(self):
        return {"topology": "insertion", "operator": "connected orders with suffix maxima", **asdict(self)}

    def evaluate(self, x):
        from math import factorial

        n = x[self.size]
        a, b, c = self.edge
        left, right = self.reward
        full = (1 << n) - 1
        # Construct connected prefixes. A vertex can contribute only
        # when all the later vertices are its neighbors.
        neighbors = [
            sum(
                1 << j
                for j in range(n)
                if i != j and a * (min(i, j) + 1) + b * (max(i, j) + 1) + c <= x[self.parameter]
            )
            for i in range(n)
        ]

        @cache
        def visit(mask, best):
            if not mask:
                return left * best + right
            total = 0
            for j, g in enumerate(neighbors):
                if mask >> j & 1 and (mask == full or g & ~mask):
                    next_mask = mask ^ (1 << j)
                    total += visit(next_mask, best if next_mask & ~g else max(best, j + 1))
            return total

        z = visit(full, 0)
        if self.average:
            z *= pow(factorial(n), -1, self.mod)
        return z % self.mod

    def bounded_evaluate(self, x):
        if x[self.size] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        yield Plan(
            "threshold-orders",
            "O(N²)",
            22 * n * n,
            n * 8 + 16,
            48 * (n + 2) + 65536,
            "modint",
            (
                "monotone threshold graph",
                "each prefix connected",
                "highest rank adjacent to its entire suffix",
            ),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        a, b, c = self.edge
        score = linear_cpp(self.reward, ("Mint(v)", "1"))
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.size};
            struct State{{Mint count,sum,second,part;}};
            vector<State> dp(n+2),next(n+2);
            dp[0].count=1;
            int l=1,r=n;
            Mint fact=1;
            for(int m=1;m<=n;m++){{
                // 残り全てと隣接する最小値か、残りのどれとも隣接しない最大値を選ぶ。
                bool high={a}LL*l+{b}LL*r+({c}LL)>x.{self.parameter};
                int v=high?r--:l++;
                Mint reward={score};
                ranges::fill(next,State{{}});
                Mint prefix=0,second=0;
                for(int j=0;j<=m;j++){{
                    // j は大きい側から挿入した頂点のうち、最後に現れる位置。
                    // その後に置くと得点が切り替わる。
                    if(high&&j>=2){{
                        Mint flag=j==2?prefix:second;
                        next[j].count+=prefix;
                        next[j].sum+=prefix*reward;
                        next[j].second+=flag;
                        next[j].part+=flag*reward;
                    }}
                    if(j==m)break;
                    auto [cnt,sum,tag,part]=dp[j];
                    prefix+=cnt;
                    second+=tag;
                    if(!high){{
                        next[j].count+=cnt*(m-j);
                        next[j].sum+=cnt*(m-j)*reward;
                        next[j].second+=tag*(m-j);
                        next[j].part+=tag*(m-j)*reward;
                    }}
                    if(j<2)continue;
                    // 手前に挿入すると最後の位置が一つ進む。大きい側は先頭に置かない。
                    auto& z=next[j+1];
                    z.count+=cnt*(j-high);
                    z.sum+=sum*(j-high);
                    z.second+=tag*(j-2)+(high?cnt:Mint(0));
                    z.part+=part*(j-2)+(high?sum:Mint(0));
                }}
                dp.swap(next);
                fact*=m;
            }}
            // 二番目が大きい側なら、先頭の二つを入れ替えた順序も同じ得点になる。
            Mint ans=0;
            for(auto t:dp)ans+=t.sum+t.part;
            return {"(ans/fact)" if self.average else "ans"}.val();
        }}"""


def infer_threshold_orders(s, oracle, seed, log):
    from math import factorial

    from identify import identify
    from series_product import prime

    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or s.domain.cases
        or s.missing is not None
        or len(s.domain.constraints) != 1
        or any(f["type"] not in ("int", "int64") for f in s.fields.values())
    ):
        return []
    rel = s.domain.constraints[0]
    if rel["kind"] != "bound":
        return []
    n, k = rel["right"], rel["left"]
    mod = s.output["modulus"]
    lo, hi = s.small_bounds(n)
    low, high = s.small_bounds(k)
    if (
        s.fields[n]["min"] != lo
        or lo != 2
        or not 5 <= hi <= 11
        or not 0 <= low <= 2
        or not 5 <= high <= 128
        or not s.fields[n]["max"] <= 10000
        or not 10000 < mod < 2**31
        or not prime(mod)
    ):
        return []

    def cap(i):
        return s.domain.bounds.upper(k, {n: i}, high)

    def ask(i, j):
        return oracle.ask({n: i, k: j})

    def frontier(i):
        if cap(i) < low + 2 or ask(i, low) != 0:
            return
        ys = [ask(i, j) for j in range(low, cap(i) + 1)]
        if not ys[-1]:
            return
        start = next(j for j, v in enumerate(ys, low) if v)
        end = cap(i)
        while end > start and ys[end - 1 - low] == ys[-1]:
            end -= 1
        return start, end, ys[-1]

    two = frontier(2)
    if not two or two[0] != two[1]:
        return []
    three = frontier(3)
    if not three:
        return []
    # A connected order first exists when the two extremes can meet.
    # The graph is complete when the largest two can meet. Read both
    # boundary slopes before fitting a terminal reward.
    b = three[0] - two[0]
    a = three[1] - three[0]
    c = two[0] - a - 2 * b
    if min(a, b) < 1 or cap(4) < 3 * a + 4 * b + c:
        return []
    models = []
    for average in (False, True):

        def full(i, avg=average):
            y = ask(i, cap(i))
            return y if avg else y * pow(factorial(i), -1, mod) % mod

        u, v, w = map(full, (2, 3, 4))
        if (u - 2 * v + w) % mod:
            continue
        models.append(ThresholdOrders(n, k, (a, b, c), ((v - u) % mod, (3 * u - 2 * v) % mod), average, mod))

    def probes():
        for i in range(4, min(hi, 7) + 1):
            for j in range(low, cap(i) + 1):
                yield {n: i, k: j}

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class NestedDraws:
    length: str
    thresholds: str
    upper: str
    mod: int
    offset: int
    distribution: tuple
    power: int
    descending: bool

    def describe(self):
        return dict(topology="nested choices", operator="distribution of matches", **asdict(self))

    def evaluate(self, x):
        n, c = x[self.length], x[self.upper]
        p = self.mod
        mass = pow(c, self.power, p)
        last = 0
        dp = {(0, 0): 1}
        for a in sorted(x[self.thresholds], reverse=self.descending):
            z = (a - self.offset) * pow(c, -1, p) % p
            u = sum(w * pow(z, i, p) for i, w in enumerate(self.distribution)) * mass % p
            out = {}
            for (seen, done), v in dp.items():
                for j in range(n - seen + 1):
                    add = v * comb(n - seen, j) * pow(u - last, j, p)
                    key = seen + j, done + int(seen + j > done)
                    out[key] = (out.get(key, 0) + add) % p
            dp, last = out, u
        ans = [0] * (n + 1)
        for (seen, done), v in dp.items():
            ans[done] = (ans[done] + v * pow(mass - last, n - seen, p)) % p
        return ans

    def bounded_evaluate(self, x):
        if x[self.length] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        size = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        cells = 3 * (n + 1) ** 2 + 4 * n
        yield Plan(
            "nested-draws",
            "O(N⁴)",
            size * (5 * comb(n + 3, 3) + 10 * (n + 1) ** 2),
            cells,
            4 * cells + 65536,
            "modint",
            ("independent draws", "nested eligibility sets", "one match per threshold"),
        )

    def cpp(self, plan):
        polynomial = "0"
        for v in reversed(self.distribution):
            polynomial = f"(({polynomial})*z+{v})"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length};
            auto a=x.{self.thresholds};
            ranges::sort(a,{"greater" if self.descending else "less"}{{}});
            Mint mass=Mint(x.{self.upper}).pow({self.power}),inv=Mint(x.{self.upper}).inv();
            using Table=vector<vector<Mint>>;
            Table choose(n+1,vector<Mint>(n+1)),dp=choose;
            dp[0][0]=1;
            for(int i=0;i<=n;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j]+choose[i-1][j-1];
            }}
            Mint prev=0;
            // 対象の集合が小さい順に、条件を満たす抽選の数と使用済みの数を更新する。
            for(auto v:a){{
                Mint z=(v-{self.offset})*inv,u=mass*{polynomial};
                Table next(n+1,vector<Mint>(n+1));
                vector<Mint> step(n+1,1);
                for(int i=1;i<=n;++i)step[i]=step[i-1]*(u-prev);
                for(int i=0;i<=n;++i)for(int j=0;j<=i;++j)if(dp[i][j].val()){{
                    // 未分類の n-i 個から今回初めて条件を満たす k 個を選ぶ。
                    for(int k=0;k<=n-i;++k)
                        next[i+k][j+(i+k>j)]+=dp[i][j]*choose[n-i][k]*step[k];
                }}
                dp.swap(next);
                prev=u;
            }}
            vector<Mint> ans(n+1);
            for(int i=0;i<=n;++i){{
                Mint w=(mass-prev).pow(n-i);
                for(int j=0;j<=i;++j)ans[j]+=dp[i][j]*w;
            }}
            Answer out;
            for(auto v:ans)out.push_back(v.val());
            return out;
        }}"""


def infer_nested(s, oracle, seed, log):
    from linear_fit import solve_mod
    from series_product import prime

    if (
        s.kind != "vector"
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or s.output.get("offset") != 1
        or "modulus" not in s.output
        or set(s.output) - {"length", "offset", "line", "type", "modulus"}
    ):
        return []
    n = s.output["length"]
    a = next((k for k, f in s.fields.items() if f["type"] == "array"), None)
    if not a or n not in s.lengths:
        return []
    c = next(k for k in s.fields if k not in (n, a))
    p = s.output["modulus"]
    bound = [r for r in s.domain.constraints if r["kind"] != "sum"]
    if (
        bound != [{"kind": "bound", "left": a + "[*]", "right": c}]
        or s.fields[c]["type"] not in ("int", "int64")
        or s.fields[a]["length"] != n
        or s.fields[a]["element"]["type"] not in ("int", "int64")
        or not prime(p)
        or p <= 7
        or s.fields[c]["max"] >= p
        or s.fields[n]["max"] > 200
        or s.fields[n]["min"] != 1
        or s.fields[c]["min"] != 1
        or s.fields[a]["element"]["min"] != 1
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 15
        or any(lo != 1 or hi < 5 for lo, hi in (s.small_bounds(k) for k in (a + "[$i]", c)))
    ):
        return []
    # For a single threshold the two entries directly give its mass and
    # complement. Learn the dependence on a/C or (a-1)/C before the order.
    rows = []
    for m in range(1, 6):
        for i in range(1, m + 1):
            x, y = oracle.ask({n: 1, c: m, a: [i]})
            rows.append((m, i, (x + y) % p, y))
    powers = [d for d in range(5) if all(pow(m, d, p) == mass for m, i, mass, y in rows)]
    if len(powers) != 1:
        return []
    models = []
    for offset in (0, 1):
        eq = []
        for m, i, mass, y in rows:
            z = (i - offset) * pow(m, -1, p) % p
            eq.append([*(pow(z, j, p) for j in range(5)), y * pow(mass, -1, p) % p])
        if coef := solve_mod(eq, p):
            for desc in (False, True):
                models.append(NestedDraws(n, a, c, p, offset, coef, powers[0], desc))
    rng = Random(seed)

    def probes():
        for _ in range(18):
            yield {n: 4, c: 5, a: [rng.randint(1, 5) for _ in range(4)]}

    return identify(s, oracle, models, probes(), log)
