"""Lift first visits on a line to expansions of an interval containing the origin."""

from dataclasses import asdict, dataclass
from functools import cache
from random import Random

from choices import columns, make_rows, ref
from identify import identify
from indexed import Column, Plan


@dataclass(frozen=True)
class FirstVisits:
    n: str
    site: Column
    payload: Column
    rates: tuple
    reward: tuple = ()
    destination: str = ""
    failure: int = 0

    def describe(self):
        return {"topology": "interval", "operator": "first-visits", **asdict(self)}

    def evaluate(self, x):
        points = [(self.site.value(x, i), self.payload.value(x, i)) for i in range(x[self.n])]
        l, r = self.rates

        def travel(a, b):
            return l * max(0, a - b) + r * max(0, b - a)

        if self.reward:
            slope, bias = self.reward

            @cache
            def collect(p, t, left):
                best = 0
                for i in left:
                    a, b = points[i]
                    time = t + travel(p, a)
                    best = max(best, slope * b + bias - time + collect(a, time, left - {i}))
                return best

            return collect(0, 0, frozenset(range(len(points))))

        target = x[self.destination]
        positions = sorted({0, target, *(v for pair in points for v in pair)})
        gates = dict(points)

        @cache
        def distance(i, j, k):
            p = positions[k]
            if p == target:
                return 0
            best = None
            for a in (i - 1, j + 1):
                if 0 <= a < len(positions):
                    q = positions[a]
                    if q in gates and not positions[i] <= gates[q] <= positions[j]:
                        continue
                    y = distance(min(i, a), max(j, a), a)
                    if y is not None and (best is None or y + travel(p, q) < best):
                        best = y + travel(p, q)
            return best

        start = positions.index(0)
        ans = distance(start, start, start)
        return self.failure if ans is None else ans

    def bounded_evaluate(self, x):
        if x[self.n] <= (7 if self.reward else 50):
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        k = n + 1 if self.reward else 1
        m = n + 1 if self.reward else 2 * n + 2
        span = max(abs(z) for c in (self.site, self.payload) for z in (c.minimum, c.maximum))
        if self.destination:
            f = s.fields[self.destination]
            span = max(span, abs(f["min"]), abs(f["max"]))
        gain = abs(self.reward[0]) * span + abs(self.reward[1]) if self.reward else 0
        if m * k * (gain + 2 * span * max(self.rates)) >= 1 << 59:
            return
        yield Plan(
            "interval-visits",
            "O(N³)" if self.reward else "O(N²)",
            6 * m * m * k,
            4 * m * k + 5 * m,
            s.input_bytes() + 64 * m * (k + 1) + 65536,
            "int64",
            ("first contact suffices", "cost linear in the number of unpaid arrivals"),
        )

    def cpp(self, plan):
        a, b = self.site.cpp(), self.payload.cpp()
        if self.reward:
            c, d = self.reward
            emit = f"points.push_back({{{a},0,{c}LL*{b}+({d}),false}});"
        else:
            emit = f"""points.push_back({{{a},{b},0,false}});
            points.push_back({{{b},0,0,false}});"""
        return f"""
        Answer solve(const Input& x){{
            struct Point{{long long p,need,gain;bool origin;}};
            vector<Point> points={{{{0,0,0,true}}}};
            {"points.push_back({x." + self.destination + ",0,0,false});" if self.destination else ""}
            for(int i=0;i<x.{self.n};++i){{
                {emit}
            }}
            sort(points.begin(),points.end(),[](Point a,Point b){{return a.p<b.p;}});
            int n=points.size(),start=0,w={"n" if self.reward else "1"};
            while(!points[start].origin)++start;
            constexpr long long none=-(1LL<<61);
            vector<long long> dp(2*n*w,none),next(dp);
            auto at=[&](int l,int side,int k){{return (2*l+side)*w+k;}};
            // 通過済みの区間と現在いる端だけを残し、次に訪れる点を左右から選ぶ。
            for(int k=0;k<w;++k)dp[at(start,0,k)]=0;
            long long ans=none;
            for(int len=1;len<=n;++len){{
                fill(next.begin(),next.end(),none);
                for(int l=max(0,start-len+1);l<=start&&l+len<=n;++l){{
                    int r=l+len-1;
                    for(int side=0;side<2;++side){{
                        long long p=points[side?r:l].p;
                        {"if(p==x." + self.destination + ")" if self.destination else ""}ans=max(ans,dp[at(l,side,0)]);
                        for(int dir=0;dir<2;++dir){{
                            int i=dir?r+1:l-1;
                            if(i<0||i>=n)continue;
                            auto v=points[i];
                            if(v.need<points[l].p||points[r].p<v.need)continue;
                            long long dist=abs(v.p-p)*(dir?{self.rates[1]}:{self.rates[0]});
                            {"// 移動の費用は、これから受け取る k 個の報酬に一度ずつ掛かる。" if self.reward else ""}
                            for(int k=0;k<w;++k){{
                                auto z=dp[at(l,side,k)];
                                if(z==none)continue;
                                z-=dist*{"k" if self.reward else "1"};
                                int j=at(min(l,i),dir,k);
                                next[j]=max(next[j],z);
                                {"if(k)next[j-1]=max(next[j-1],z+v.gain);" if self.reward else ""}
                            }}
                        }}
                    }}
                }}
                dp.swap(next);
            }}
            return {"ans" if self.reward else "ans==none?" + str(self.failure) + "LL:-ans"};
        }}"""


def infer_visits_on_line(s, oracle, seed, log):
    if (
        s.kind != "int64"
        or s.domain.cases
        or s.output.get("modulus_field")
        or s.shifted
        or len(s.lengths) != 1
        or s.missing is not None
    ):
        return []
    (n,) = s.lengths
    cols = columns(s, n)
    if len(cols) != 2 or s.small_bounds(n)[0] != 1 or not 4 <= s.small_bounds(n)[1] <= 8:
        return []
    rng = Random(seed)
    extra = s.fields.keys() - {n, *(c.array for c in cols)}
    if not extra and not s.domain.constraints:
        for a, b in (cols, cols[::-1]):
            l, h = s.small_bounds(ref(a))
            y, z = s.small_bounds(ref(b))
            if not (l <= -4 and h >= 4 and y >= 0 and y <= 2 and z >= 5):
                continue

            def point(rows, a=a, b=b):
                return {n: len(rows), **make_rows((a, b), rows)}

            def ask(p, v, point=point):
                return oracle.ask(point([(p, v)]))

            # At the origin measure the prize. The two unit displacements
            # recover the marginal cost of waiting in either direction.
            top = min(z, 10)
            price = ask(0, top)
            slope = price - ask(0, top - 1)
            bias = price - top * slope
            rates = (price - ask(-1, top), price - ask(1, top))
            if not (0 < slope <= 10**4 and abs(bias) <= 10000 and 0 < min(rates) <= max(rates) < price):
                return []
            model = FirstVisits(n, a, b, rates, (slope, bias))
            probes = [point([(d, top), (-d, top - 1)]) for d in (1, 2, 3)]
            for _ in range(22):
                probes.append(
                    point([(rng.randint(-4, 4), rng.randint(y, top)) for i in range(rng.randint(2, 4))])
                )
            return identify(s, oracle, [model], probes, log)
        return []
    if len(extra) != 1 or len(s.domain.constraints) != 1:
        return []
    (rule,) = s.domain.constraints
    (t,) = extra
    if (
        rule["kind"] != "disjoint"
        or set(rule["fields"]) != {t, *(c.array for c in cols)}
        or rule["exclude"] != [0]
        or any(c.attr for c in cols)
        or s.fields[t]["type"] not in ("int", "int64")
        or s.small_bounds(t)[0] > -5
        or s.small_bounds(t)[1] < 5
        or any(s.small_bounds(ref(c)) != s.small_bounds(t) for c in cols)
    ):
        return []

    def point(goal, rows):
        return {n: len(rows), t: goal, **make_rows(cols, rows)}

    rates = tuple(oracle.ask(point(d, [(2, 3)])) for d in (-1, 1))
    if not 0 < min(rates) <= max(rates) <= 10**6:
        return []
    pool = []
    for j in (0, 1):
        failure = oracle.ask(point(2, [(3, 1) if j else (1, 3)]))
        if -(10**16) <= failure < 0:
            pool.append(FirstVisits(n, cols[j], cols[1 - j], rates, (), t, failure))
    probes = []
    for i in range(30):
        a = rng.sample([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5], 3 + 2 * (i % 4))
        probes.append(point(a[0], list(zip(a[1::2], a[2::2], strict=True))))
    return identify(s, oracle, pool, probes, log)
