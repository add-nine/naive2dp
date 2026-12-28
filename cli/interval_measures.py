"""Recover a scalar functional on counts by isolating its values on elementary intervals."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import pairwise, permutations
from random import Random

from choices import columns, make_rows, ref
from identify import identify
from indexed import Column, Plan
from interval_queries import Window, windows
from linear_fit import solve_mod
from series_product import prime


@dataclass(frozen=True)
class Incidence:
    axis: str
    ranges: Window
    mod: int
    numerator: tuple
    offset: int

    def describe(self):
        return {"topology": "intervals", "operator": "hit-transform", **asdict(self)}

    def evaluate(self, x):
        n = x[self.axis]
        rows = list(self.ranges.read(x))
        m = len(rows)
        if not all(any(l <= i <= r for l, r in rows) for i in range(1, n + 1)):
            return 0
        # Track the signed histogram of distinct intervals hit by a set of points.
        dp = [(0, {0: -1})]
        hist = [0] * (m + 1)
        for i in range(1, n + 1):
            out = {}
            for h, row in dp:
                shift = sum(h < l <= i <= r for l, r in rows)
                for j, c in row.items():
                    key = j + shift
                    out[key] = (out.get(key, 0) - c) % self.mod
            dp.append((i, out))
            for j, c in out.items():
                hist[j] += c
        a, b, c = self.numerator
        return (
            sum(hist[j] * (a * m + b * j + c) * pow(j + self.offset, -1, self.mod) for j in range(1, m + 1))
            % self.mod
        )

    def plans(self, s):
        n, m = (s.fields[t]["max"] for t in (self.axis, self.ranges.size))
        cells = (n + 1) * (m + 1) + 2 * n + 2
        yield Plan(
            "hit-transform",
            "O(N² M)",
            n * n * (m + 1) + n * m + 50 * m,
            cells,
            s.input_bytes() + 4 * cells + 32 * (n + 1) + 65536,
            "modint",
            ("last point determines new incidences", "nonzero denominator on every positive count"),
        )

    def cpp(self, plan):
        w = self.ranges
        a, b, c = self.numerator
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.axis},m=x.{w.size};
            vector<vector<mint>> dp(n+1,vector<mint>(m+1));
            vector<mint> hist(m+1);
            dp[0][0]=-1;
            for(int t=1;t<=n;++t){{
                // 今の点を覆う区間を左端ごとに集計する。
                vector<int> starts(t+1);
                for(int i=0;i<m;++i){{
                    int l={w.left.cpp()},r={w.right.cpp()};
                    if(l<=t && t<=r)++starts[l];
                }}
                // 直前の点より右から始まる区間だけが新たに数えられる。
                int shift=0;
                for(int h=t-1;h>=0;--h){{
                    shift+=starts[h+1];
                    for(int j=shift;j<=m;++j)dp[t][j]-=dp[h][j-shift];
                }}
                if(!shift)return 0;
                for(int j=1;j<=m;++j)hist[j]+=dp[t][j];
            }}
            // 包除原理で得た個数別の重みに係数を掛ける。
            mint ans=0;
            for(int j=1;j<=m;++j)
                ans+=hist[j]*(mint({a})*m+mint({b})*j+{c})/(j+{self.offset});
            return ans.val();
        }}"""


@dataclass(frozen=True)
class OrderIntegral:
    rank: str
    ranges: Window
    mod: int
    reward: tuple
    ascending: bool
    cumulative: bool

    def describe(self):
        return {"topology": "intervals", "operator": "order-integral", **asdict(self)}

    def evaluate(self, x):
        rows = list(self.ranges.read(x))
        n, k, p = len(rows), x[self.rank], self.mod
        # Exact integration by interpolating the scalar tail at n+deg(f) points.
        d = n + len(self.reward) - 1
        weights = integration_weights(d, p)
        z = self.reward[0] * (k if self.cumulative else 1)
        for u, v in pairwise(sorted({0} | {a for ab in rows for a in ab})):
            for t, weight in enumerate(weights):
                y = t * (v - u) + u
                weight *= v - u
                law = [1]
                for l, r in rows:
                    q = 1 if u < l else 0 if u >= r else (r - y) * pow(r - l, -1, p) % p
                    law.append(0)
                    for j in range(len(law) - 1, 0, -1):
                        law[j] = (law[j] + q * (law[j - 1] - law[j])) % p
                    law[0] = law[0] * (1 - q) % p
                if self.cumulative:
                    mass = sum(
                        prob * (max(0, j + k - n) if self.ascending else min(j, k))
                        for j, prob in enumerate(law)
                    )
                else:
                    mass = sum(law[n - k + 1 if self.ascending else k :])
                z += mass * weight * sum(i * c * pow(y, i - 1, p) for i, c in enumerate(self.reward) if i)
        return z % p

    def plans(self, s):
        n = s.fields[self.ranges.size]["max"]
        # Only the at most 2N distinct endpoints can change the polynomial.
        cells = (n + 1) * (n + len(self.reward)) + 4 * n + 16
        yield Plan(
            "order-integral",
            "O(N⁴)",
            4 * n * n * cells,
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "modint",
            ("independent uniform intervals", "exact polynomial integration between endpoints"),
        )

    def cpp(self, plan):
        w = self.ranges
        degree = len(self.reward) - 1
        mass = (
            ("max(0,j+k-n)" if self.ascending else "min(j,k)")
            if self.cumulative
            else ("(j>n-k)" if self.ascending else "(j>=k)")
        )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using mint=atcoder::static_modint<{self.mod}>;
            int n=x.{w.size},k=x.{self.rank};
            vector<int> cut={{0}};
            vector<mint> inv(n);
            for(int i=0;i<n;++i){{
                int l={w.left.cpp()},r={w.right.cpp()};
                cut.push_back(l);
                cut.push_back(r);
                inv[i]=mint(r-l).inv();
            }}
            sort(cut.begin(),cut.end());
            cut.erase(unique(cut.begin(),cut.end()),cut.end());
            const mint f[]={{{", ".join(map(str, self.reward))}}};
            mint ans=f[0]*{"k" if self.cumulative else "1"};
            for(int h=1;h<int(cut.size());++h){{
                int u=cut[h-1],width=cut[h]-u;
                // u+t を超える個数ごとに、確率を t の多項式で保持する。
                vector dp(n+1,vector<mint>(n+1));
                dp[0][0]=1;
                for(int i=0;i<n;++i){{
                    int l={w.left.cpp()},r={w.right.cpp()};
                    mint a=clamp(r-u,0,r-l)*inv[i], b=l<=u && u<r ? -inv[i] : mint(0);
                    for(int j=i;j>=0;--j)for(int d=i;d>=0;--d){{
                        mint v=dp[j][d];
                        dp[j+1][d]+=a*v;
                        dp[j+1][d+1]+=b*v;
                        dp[j][d]-=a*v;
                        dp[j][d+1]-=b*v;
                    }}
                }}
                // 順位に応じて合算し、重みの導関数を掛けて区間内で積分する。
                vector<mint> tail(n+1),area(n+{degree}+1);
                for(int j=0;j<=n;++j)for(int d=0;d<=n;++d)tail[d]+=dp[j][d]*{mass};
                mint power=1;
                for(int i=1;i<=n+{degree};++i)area[i]=(power*=width)/i;
                for(int a=1;a<={degree};++a){{
                    mint choose=1;
                    for(int b=0;b<a;++b){{
                        mint factor=f[a]*a*choose*mint(u).pow(a-1-b);
                        for(int d=0;d<=n;++d)ans+=tail[d]*factor*area[d+b+1];
                        choose=choose*(a-1-b)/(b+1);
                    }}
                }}
            }}
            return ans.val();
        }}"""


@lru_cache(maxsize=64)
def integration_weights(n, mod):
    return solve_mod([[*(pow(i, j, mod) for i in range(n)), pow(j + 1, -1, mod)] for j in range(n)], mod)


def infer_measures(s, oracle, seed, log):
    if (
        s.kind != "modular"
        or s.domain.cases
        or s.shifted
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 2
        or s.missing is not None
    ):
        return []
    cols = columns(s)
    if len(cols) != 2 or len(s.fields.keys() - {c.array for c in cols}) != 2:
        return []
    (n,) = s.lengths
    (k,) = s.fields.keys() - {c.array for c in cols} - {n}
    p = s.output["modulus"]
    if (
        any(
            s.fields[t]["type"] != "int" or s.fields[t]["min"] != 1 or s.small_bounds(t)[0] != 1
            for t in (n, k)
        )
        or not 1000 < p < 2**31
        or not prime(p)
    ):
        return []
    if any(s.small_bounds(ref(c))[0] != c.minimum for c in cols):
        return []
    hi, limit = (s.small_bounds(t)[1] for t in (n, k))
    if not (4 <= hi <= 18 and limit >= 4):
        return []
    rng = Random(seed)
    candidates = []
    probes = []
    for w in windows(s, n, k):
        if (
            min(s.small_bounds(ref(c))[1] for c in cols) < 4
            or w.right.minimum != 1
            or s.fields[n]["max"] + 4 >= p
            or s.fields[k]["max"] > 2000
            or limit > 30
        ):
            continue

        def hit(j, rows, w=w):
            return {k: j, n: len(rows), **make_rows((w.left, w.right), rows)}

        # A common point plus a second point covered by exactly j of m rows
        # isolates the kernel at (m,j) without solving for the full histogram.
        eq = []
        for m in range(1, 5):
            for j in range(1, m + 1):
                y = oracle.ask(hit(2, [(1, 2)] * j + [(2, 2)] * (m - j)))
                eq.append([m, j, 1, -y, y * j])
        if sol := solve_mod(eq, p):
            a, b, c, h = sol
            if (p - h) > s.fields[n]["max"]:
                candidates.append(Incidence(k, w, p, (a, b, c), h))
        for _ in range(20):
            m = rng.randint(2, hi)
            j = rng.randint(2, min(limit, 4))
            probes.append(hit(j, [tuple(sorted((rng.randint(1, j), rng.randint(1, j)))) for _ in range(m)]))

    if (
        {"kind": "bound", "left": k, "right": n} in s.domain.constraints
        and s.fields[n]["max"] + 4 < p
        and hi <= 12
    ):
        for l, r in permutations(cols):
            link = {
                "kind": "bound",
                "left": ref(l).replace("$i", "*"),
                "right": ref(r).replace("$i", "*"),
                "coeff": [0, 1, -1, 1],
            }
            if (
                link not in s.domain.constraints
                or l.minimum != 0
                or r.minimum != 1
                or r.maximum >= min(p, 2**31)
                or s.small_bounds(ref(l))[1] < 4
                or s.small_bounds(ref(r))[1] < 5
            ):
                continue
            w = Window(n, l, r)

            def order(rank, rows, w=w):
                return {k: rank, n: len(rows), **make_rows((w.left, w.right), rows)}

            # Integrals over unit intervals determine the polynomial reward.
            eq = []
            for u in range(5):
                y = oracle.ask(order(1, [(u, u + 1)]))
                eq.append(
                    [*((pow(u + 1, d + 1, p) - pow(u, d + 1, p)) * pow(d + 1, -1, p) for d in range(4)), y]
                )
            if not (sol := solve_mod(eq, p)) or not any(sol[1:]):
                continue
            reward = sol[: max(i for i, v in enumerate(sol) if v) + 1]
            candidates.extend(
                OrderIntegral(k, w, p, reward, asc, agg) for asc in (True, False) for agg in (True, False)
            )
            for _ in range(20):
                m = rng.randint(2, min(hi, 6))
                rows = [(a := rng.randrange(5), rng.randint(a + 1, 5)) for _ in range(m)]
                probes.append(order(rng.randint(1, min(m, limit)), rows))
    return identify(s, oracle, candidates, probes, log)


@dataclass(frozen=True)
class Thresholds:
    axis: str
    scale: str
    window: Window
    level: Column
    free: tuple
    cap: tuple
    hit: int
    mod: int

    def describe(self):
        return {"topology": "intervals", "operator": "nested sets", **asdict(self)}

    def evaluate(self, x):
        # Independent small evaluator: inclusion-exclusion on missing witnesses.
        from math import prod

        rows = list(self.window.read(x))
        m = x[self.scale]
        values = [
            self.cap[0] + self.cap[1] * m + self.cap[2] * self.level.value(x, i) for i in range(len(rows))
        ]
        ans = 0
        for mask in range(1 << len(rows)):
            counts = [self.free[0] + self.free[1] * m] * x[self.axis]
            for i, (l, r) in enumerate(rows):
                y = values[i] - ((mask >> i) & 1) * self.hit
                for t in range(l - 1, r):
                    counts[t] = min(counts[t], y)
            ans += (1 - 2 * (mask.bit_count() & 1)) * prod(counts)
        return ans % self.mod

    def bounded_evaluate(self, x):
        if x[self.window.size] <= 12 and x[self.axis] <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.axis]["max"]
        q = s.fields[self.window.size]["max"]
        if max(n, q) >= 1 << 28:
            return
        yield Plan(
            "nested-intervals",
            "O((N+Q) log (N+Q))",
            (n + q) * (6 * (n + q).bit_length() + 12),
            8 * n + 10 * q,
            s.input_bytes() + 80 * n + 224 * q + 65536,
            "modint",
            (
                "nested alphabets",
                "each exact level requires an occurrence",
            ),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.axis};
            long long m=x.{self.scale};
            struct Range{{int l,r;long long cap;}};
            struct Level{{vector<int> sites;vector<pair<int,int>> intervals;}};
            vector<Range> input;
            map<long long,Level> levels;
            for(int i=0;i<x.{self.window.size};i++){{
                int l={self.window.left.cpp()},r={self.window.right.cpp()};
                long long z={self.level.cpp()};
                long long cap={linear_cpp(self.cap, ("1", "m", "z"))};
                levels[cap].intervals.emplace_back(l,r);
                input.push_back({{l,r,cap}});
            }}
            // 各位置を最も厳しい条件のグループに分ける。条件のない位置は自由に選べる。
            ranges::sort(input,{{}},&Range::l);
            using Event=pair<long long,int>;
            priority_queue<Event,vector<Event>,greater<Event>> active;
            int next=0;
            Mint ans=1;
            for(int i=1;i<=n;i++){{
                while(next<(int)input.size()&&input[next].l==i){{
                    auto [l,r,c]=input[next++];
                    active.emplace(c,r);
                }}
                while(!active.empty()&&active.top().second<i)active.pop();
                if(active.empty())ans*={linear_cpp(self.free, ("1", "m"))};
                else levels[active.top().first].sites.push_back(i);
            }}
            for(auto& [cap,g]:levels){{
                // この段階で初めて使える値が、各区間内に少なくとも一度必要。
                int len=g.sites.size();
                vector<int> need(len+1);
                for(auto [l,r]:g.intervals){{
                    int a=lower_bound(g.sites.begin(),g.sites.end(),l)-g.sites.begin()+1;
                    int b=upper_bound(g.sites.begin(),g.sites.end(),r)-g.sites.begin();
                    if(a>b)return 0;
                    need[b]=max(need[b],a);
                }}
                // 最後の出現位置ごとに数える。左端を越えて古くなった候補を一度ずつ引く。
                vector<Mint> born(len+1),power(len+1);
                Mint total=1;
                born[0]=power[0]=1;
                int left=0;
                for(int i=1;i<=len;i++){{
                    power[i]=power[i-1]*(cap-{self.hit}LL);
                    born[i]=total*{self.hit};
                    total*=cap;
                    while(left<need[i]){{
                        total-=born[left]*power[i-left];
                        left++;
                    }}
                }}
                ans*=total;
            }}
            return ans.val();
        }}
        """


def infer_thresholds(s, oracle, seed, log):
    from linear_fit import fit_integer

    if (
        s.kind != "modular"
        or s.domain.cases
        or s.shifted
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 3
        or any(r["kind"] != "bound" or "coeff" in r for r in s.domain.constraints)
    ):
        return []
    (q,) = s.lengths
    cols = columns(s)
    names = s.fields.keys() - {q, *(c.array for c in cols)}
    if (
        len(cols) != 3
        or len(names) != 2
        or any(s.fields[k]["type"] != "int" or s.small_bounds(k)[0] != 1 for k in (*names, q))
    ):
        return []
    if not 3 <= s.small_bounds(q)[1] <= 10 or any(
        c.minimum != 1 or s.small_bounds(ref(c))[0] != 1 for c in cols
    ):
        return []
    for n, m in permutations(sorted(names)):
        if not (3 <= s.small_bounds(n)[1] <= 32 and s.small_bounds(m)[1] >= 3):
            continue
        for w in windows(s, q, n):
            z = next(c for c in cols if c not in (w.left, w.right))
            if not any(
                r["left"] == ref(z).replace("$i", "*") and r["right"] == m for r in s.domain.constraints
            ):
                continue
            if min(s.small_bounds(ref(c))[1] for c in cols) < 3:
                continue

            def point(size, v, rows, n=n, m=m, w=w, z=z):
                return {q: len(rows), n: size, m: v, **make_rows((w.left, w.right, z), rows)}

            # If a level contains h new symbols and b symbols in total,
            # one site has h choices and two sites have b^2-(b-h)^2.
            # An unconstrained extra site separately reveals the free alphabet.
            h = oracle.ask(point(1, 1, [(1, 1, 1)]))
            if not 0 < h < 100:
                return []
            totals, levels = [], []
            for v in range(1, 4):
                free = oracle.ask(point(2, v, [(1, 1, 1)]))
                if free % h:
                    return []
                totals.append(((1, v), free // h))
                for t in range(1, v + 1):
                    both = oracle.ask(point(2, v, [(1, 2, t)]))
                    b, rem = divmod(both + h * h, 2 * h)
                    if rem:
                        return []
                    levels.append(((1, v, t), b))
            total = fit_integer(totals, unique=True)
            cap = fit_integer(levels, unique=True)
            if not cap or not total or abs(cap[2]) < h:
                return []
            for u in (1, s.fields[m]["max"]):
                for t in (1, u):
                    if not h <= cap[0] + cap[1] * u + cap[2] * t <= total[0] + total[1] * u < 2**60:
                        return []
            model = Thresholds(n, m, w, z, total, cap, h, s.output["modulus"])
            rng = Random(seed)
            probes = []
            for _ in range(64):
                v = rng.randint(1, 3)
                rows = [
                    (*sorted(rng.choices(range(1, 4), k=2)), rng.randint(1, v))
                    for _ in range(rng.randint(1, 3))
                ]
                probes.append(point(3, v, rows))
            return identify(s, oracle, [model], probes, log)
    return []


@dataclass(frozen=True)
class ExactCover:
    axis: str
    window: Window
    quota: int

    def describe(self):
        return {"topology": "intervals", "operator": "constant coverage", **asdict(self)}

    def evaluate(self, x):
        # Prefix differences have to be in [0,1]. A positive cycle is a
        # contradiction, otherwise the integral longest distances suffice.
        r = list(self.window.read(x))
        points = sorted({t for l, h in r for t in (l - 1, h)})
        ids = {v: i for i, v in enumerate(points)}
        edges = []
        for i, (a, b) in enumerate(pairwise(points)):
            edges.extend([(i, i + 1, 0), (i + 1, i, a - b)])
        for l, h in r:
            a, b = ids[l - 1], ids[h]
            edges.extend([(a, b, self.quota), (b, a, -self.quota)])
        d = [0] * len(points)
        for _ in points:
            changed = False
            for i, j, w in edges:
                if d[j] < d[i] + w:
                    d[j] = d[i] + w
                    changed = True
            if not changed:
                return True
        return not points

    def bounded_evaluate(self, x):
        if x[self.window.size] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        m = s.fields[self.window.size]["max"]
        total = s.domain.total.get(self.window.size, m * (s.domain.cases or {}).get("max", 1))
        if m >= 1 << 26:
            return
        yield Plan(
            "coverage-flow",
            "O(M log M + K M)",
            total * (4 * m.bit_length() + 12 * self.quota + 25),
            25 * m,
            s.input_bytes() + 160 * m + 65536,
            "int64",
            (
                "equal required coverage",
                "unit slots",
            ),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            constexpr int k={self.quota};
            int m=x.{self.window.size};
            if(!m)return true;
            vector<pair<long long,long long>> ranges;
            for(int i=0;i<m;i++)ranges.emplace_back({self.window.left.cpp()},{self.window.right.cpp()});
            sort(ranges.begin(),ranges.end());
            vector<pair<long long,int>> events;
            for(int i=0;i<m;i++){{
                events.emplace_back(ranges[i].first,i+1);
                events.emplace_back(ranges[i].second+1,-i-1);
            }}
            sort(events.begin(),events.end());
            struct Edge{{int to,next,cap;}};
            vector<int> head(m+1,-1);
            vector<Edge> edges;
            edges.reserve(4*m);
            auto add=[&](int i,int j,int c){{
                edges.push_back({{j,head[i],c}});
                head[i]=int(edges.size())-1;
            }};
            int begun=0,ended=0,last=0;
            long long prev=events[0].first;
            for(auto [t,v]:events){{
                // 先の区間がまだ続いているのに後の区間が終われば、包含関係によりこの位置は 0。
                // それ以外は連続する区間だけを覆うので、両端をつなぐ辺にまとめる。
                if(t>prev&&ended==last&&ended<begun){{
                    add(ended,begun,min<long long>(k,t-prev));
                    add(begun,ended,0);
                }}
                if(v>0)++begun;
                else ++ended,last=max(last,-v);
                prev=t;
            }}
            // 各区間を横切る流量が選択数に等しい。長い経路でも再帰を使わずに増加路を探す。
            vector<int> via(m+1),q(m+1);
            for(int flow=0;flow<k;flow++){{
                fill(via.begin(),via.end(),-1);
                via[0]=-2;
                q[0]=0;
                int size=1;
                for(int l=0;l<size&&via[m]==-1;l++){{
                    for(int i=head[q[l]];i!=-1;i=edges[i].next){{
                        auto [to,next,cap]=edges[i];
                        if(cap&&via[to]==-1){{
                            via[to]=i;
                            q[size++]=to;
                        }}
                    }}
                }}
                if(via[m]==-1)return false;
                for(int v=m;v;){{
                    int i=via[v];
                    --edges[i].cap;
                    ++edges[i^1].cap;
                    v=edges[i^1].to;
                }}
            }}
            return true;
        }}
        """


def infer_cover(s, oracle, seed, log):
    if (
        s.kind != "bool"
        or s.shifted
        or len(s.lengths) != 1
        or any(r["kind"] not in ("sum", "bound") for r in s.domain.constraints)
    ):
        return []
    (m,) = s.lengths
    cols = columns(s)
    axes = s.fields.keys() - {m, *(c.array for c in cols)}
    if len(axes) != 1 or len(cols) != 2 or any(s.small_bounds(ref(c))[0] != 1 for c in cols):
        return []
    (n,) = axes
    if s.fields[n]["type"] not in ("int", "int64") or s.fields[n]["max"] >= 2**62:
        return []
    if s.small_bounds(m)[0] != 1 or not 3 <= s.small_bounds(m)[1] <= 30:
        return []
    if len([r for r in s.domain.constraints if r["kind"] == "bound"]) != 2:
        return []
    for w in windows(s, m, n):
        cap = min(s.small_bounds(n)[1], *(s.small_bounds(ref(c))[1] for c in cols), 12)
        if cap < 4 or cap < s.small_bounds(n)[0]:
            continue

        def obj(rows, w=w, cap=cap):
            return {n: cap, m: len(rows), **make_rows((w.left, w.right), rows)}

        found = [i for i in range(1, cap + 1) if oracle.ask(obj([(1, i)]))]
        if not found or found != list(range(found[0], cap + 1)):
            continue
        k = found[0]
        if 2 * k > cap:
            continue
        # The lower threshold alone also fits an at-least constraint. Two
        # disjoint tight intervals inside one larger one separate the rules.
        if oracle.ask(obj([(1, k), (k + 1, 2 * k), (1, 2 * k)])):
            continue
        rng = Random(seed)
        pool = [
            obj([sorted(rng.choices(range(1, cap + 1), k=2)) for _ in range(rng.randint(1, 3))])
            for _ in range(40)
        ]
        return identify(s, oracle, [ExactCover(n, w, k)], pool, log)
    return []


@dataclass(frozen=True)
class GapIntegral:
    n: str
    cuts: str
    mod: int
    reward: tuple
    maximum: bool
    limit: int

    def describe(self):
        return dict(topology="intervals", operator="gap integral", **asdict(self))

    def evaluate(self, x):
        from fractions import Fraction
        from itertools import combinations
        from math import prod

        coords = x[self.cuts]
        n, p = x[self.n], self.mod
        # Translate the i-th point by -it so that adjacent gaps become
        # order constraints. Negate the axis for the reverse order.
        sign = -1 if self.maximum else 1
        lines = [
            (sign * a, sign * i)
            for i, (l, r) in enumerate(pairwise(coords))
            for a in ((r, l) if self.maximum else (l, r))
        ]
        span = coords[-1] - coords[0]
        corners = {Fraction(0), Fraction(span)}
        for (u, i), (v, j) in combinations(lines, 2):
            if i != j and 0 < (t := Fraction(u - v, i - j)) < span:
                corners.add(t)
        factorial = [1]
        for i in range(1, n + 1):
            factorial.append(factorial[-1] * pow(i, -1, p) % p)
        total = prod(b - a for a, b in pairwise(coords)) % p
        ans = 0
        for l, r in pairwise(sorted(corners)):
            mid = (l + r) / 2
            points = sorted(range(2 * n), key=lambda j: lines[j][0] - mid * lines[j][1])
            rank = [points.index(i) for i in range(2 * n)]
            # A slab between two endpoints can hold any consecutive block
            # of points, with an ordering factor of 1/k!.
            for h, weight in enumerate(integration_weights(n + len(self.reward) - 1, p)):
                step = (r - l).numerator * pow((r - l).denominator, -1, p) % p
                t = (l.numerator * pow(l.denominator, -1, p) + h * step) % p
                ends = [(u - i * t) % p for u, i in lines]
                dp = [1] + [0] * n
                for a, (lo, hi) in enumerate(pairwise(points)):
                    width = ends[hi] - ends[lo]
                    for j in range(n - 1, -1, -1):
                        v = dp[j]
                        for k in range(j, n):
                            if not rank[2 * k] <= a < rank[2 * k + 1]:
                                break
                            v = v * width % p
                            dp[k + 1] = (dp[k + 1] + v * factorial[k + 1 - j]) % p
                mass = total - dp[n] if self.maximum else dp[n]
                ans += (
                    weight
                    * mass
                    * step
                    * sum(i * v * pow(t, i - 1, p) for i, v in enumerate(self.reward) if i)
                )
        return (self.reward[0] + ans * pow(total, -1, p)) % p

    def bounded_evaluate(self, x):
        if x[self.n] <= 6:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        d = n + len(self.reward) - 1
        intervals = 2 * n * (n - 1) + 1
        cells = 2 * intervals + 24 * n + 2 * d
        yield Plan(
            "gap-integral",
            "O(N⁵ log N)",
            intervals * d * n * n * (6 + n.bit_length()),
            cells,
            16 * cells + 65536,
            "modint",
            (
                "independent uniform variables on consecutive intervals",
                "polynomial reward on an extremal adjacent gap",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        from linear_fit import linear_cpp

        # The interpolation degree depends on the input length. Emit the
        # weights for the largest legal degree, also exact on smaller slabs.
        derivative = linear_cpp(
            [i * v for i, v in enumerate(self.reward) if i], ["1", "t", "(t*t)"][: len(self.reward) - 1]
        )
        return Template(Path(__file__).with_name("gap_integral.cpp.in").read_text()).substitute(
            MOD=self.mod,
            N=self.n,
            X=self.cuts,
            SIGN=-1 if self.maximum else 1,
            BASE=self.reward[0],
            DERIVATIVE=derivative,
            MASS="total-dp[n]" if self.maximum else "dp[n]",
            WEIGHTS=", ".join(map(str, integration_weights(self.limit + len(self.reward) - 1, self.mod))),
        )


def infer_gap(s, oracle, seed, log):
    if (
        s.kind != "modular"
        or s.domain.cases
        or s.missing is not None
        or len(s.fields) != 2
        or len(s.domain.constraints) != 1
        or s.domain.constraints[0]["kind"] != "increasing"
    ):
        return []
    rule = s.domain.constraints[0]
    key = rule["array"]
    f = s.fields[key]
    n = f["length"]
    p = s.output["modulus"]
    if (
        rule.get("member")
        or f.get("offset") != 1
        or f["element"]["type"] not in ("int", "int64")
        or s.fields[n]["min"] != 2
        or s.small_bounds(n)[0] != 2
        or not 3 <= s.small_bounds(n)[1] <= 6
        or s.fields[n]["max"] > 28
        or p <= 32
        or not prime(p)
        or f["element"]["min"] < 0
        or f["element"]["max"] >= p
    ):
        return []
    a, b = s.small_bounds(key + "[$i]")
    if b - a < 6:
        return []
    # With two equal intervals of width h, moment k is a known multiple
    # of h^k. Varying the common scale recovers the payoff polynomial.
    rows = []
    for l, r in ((1, 1), (1, 2), (2, 2), (1, 3), (3, 3), (2, 3)):
        y = oracle.ask({n: 2, key: [a, a + l, a + l + r]})
        rows.append(
            [
                *(
                    (pow(l + r, k + 2, p) - pow(l, k + 2, p) - pow(r, k + 2, p))
                    * pow(l * r * (k + 1) * (k + 2), -1, p)
                    for k in range(4)
                ),
                y,
            ]
        )
    pay = solve_mod(rows, p)
    if not pay or not any(pay[1:]):
        return []
    while not pay[-1]:
        pay = pay[:-1]
    models = [GapIntegral(n, key, p, pay, maximum, s.fields[n]["max"]) for maximum in (False, True)]
    rng = Random(seed)

    def probes():
        for i in range(16):
            m = rng.randint(3, s.small_bounds(n)[1])
            yield {n: m, key: sorted(rng.sample(range(a, b + 1), m + 1))}

    return identify(s, oracle, models, probes(), log)
