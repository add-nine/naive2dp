"""Identify separable pair capacities and eliminate a complete bipartite layer."""

from dataclasses import asdict, dataclass
from math import gcd
from random import Random

from choices import columns, make_rows, ref
from identify import identify
from indexed import Column, Plan
from linear_fit import linear_cpp


def affine(seq):
    a, b, *tail = seq
    d = b - a
    if a > 0 and d >= 0 and all(v == a + i * d for i, v in enumerate(tail, 2)):
        return a, d


def factor(table):
    """Normalize a positive integer rank-one matrix by its first row."""
    k = gcd(*table[0])
    if not k:
        return None
    v = [t // k for t in table[0]]
    if v[0] <= 0:
        return None
    u = [row[0] // v[0] for row in table]
    if table != [[a * b for b in v] for a in u]:
        return None
    left, right = affine(u), affine(v)
    if left and right:
        return left, right


@dataclass(frozen=True)
class CapacityProfile:
    n: str
    m: str
    supply: Column
    demand: Column
    reward: Column | None
    left: tuple
    right: tuple

    def describe(self):
        return {"topology": "bipartite", "operator": "separable capacities", **asdict(self)}

    def evaluate(self, x):
        # Check every cut on small inputs. A job can be taken as a whole
        # precisely when all the inequalities on subsets of the jobs hold.
        u = [(self.supply.value(x, i), self.left[0] + self.left[1] * i) for i in range(x[self.n])]
        m = x[self.m]
        b = [self.demand.value(x, j) for j in range(m)]
        ok = [True] * (1 << m)
        best = 0
        for s in range(1 << m):
            ids = [j for j in range(m) if s >> j & 1]
            r = sum(self.right[0] + j * self.right[1] for j in ids)
            gap = sum(b[j] for j in ids) - sum(min(a, r * v) for a, v in u)
            if self.reward:
                ok[s] = gap <= 0 and all(ok[s ^ (1 << i)] for i in ids)
                if ok[s]:
                    best = max(best, sum(self.reward.value(x, i) for i in ids))
            else:
                best = max(best, gap)
        return best if self.reward else sum(b) - best

    def bounded_evaluate(self, x):
        if x[self.m] <= 12 and x[self.n] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        n, m = s.fields[self.n]["max"], s.fields[self.m]["max"]
        supply = n * self.supply.maximum
        demand = m * self.demand.maximum
        score = m * self.reward.maximum if self.reward else demand
        if max(supply, demand, score) >= 1 << 60 or max(n, m) > 2**27:
            return

        def mass(cnt, coef):
            return cnt * coef[0] + cnt * (cnt - 1) // 2 * coef[1]

        a, b = mass(n, self.left), mass(m, self.right)
        if a * b >= 1 << 61:
            return
        cells = 0
        operations = 5 * (n + m) * (n + m).bit_length()
        if self.reward:
            cells = (b + 1) * (min(supply, demand) + 1)
            operations += (m + 1) * cells
            if cells >= 1 << 30:
                return
        yield Plan(
            "profile-selection" if self.reward else "profile-cut",
            "O((N+M) log (N+M) + M U B)" if self.reward else "O((N+M) log (N+M))",
            operations,
            cells + 5 * (n + m),
            s.input_bytes() + 16 * cells + 48 * (n + m) + 65536,
            "int64 + int128",
            (
                "positive multiplicative edge capacities",
                "concave cut bound",
                "jobs ordered by demand per unit of exposure",
            ),
        )

    def cpp(self, plan):
        if self.reward:
            solve = """
            // 要求量と重みの比が大きい順に選ぶ。この順の各接頭辞だけ調べれば十分。
            int b=min(available,required),u=weight;
            vector<int> cap(u+1);
            for(int t=0;t<=u;t++)cap[t]=min<long long>(b,limit(t));
            vector dp(u+1,vector<long long>(b+1,-1));
            dp[0][0]=0;
            long long best=0;
            int end=0;
            for(auto [v,w,c]:jobs){
                for(int t=end;t>=0;t--)for(int j=0;j<=cap[t]&&j+v<=cap[t+w];j++){
                    if(dp[t][j]<0)continue;
                    auto& a=dp[t+w][j+v];
                    a=max(a,dp[t][j]+c);
                    best=max(best,a);
                }
                end+=w;
            }
            return best;
            """
        else:
            solve = """
            // 最小カットに含める相手を、容量と重みの比の大きい順に増やす。
            long long t=0,best=required;
            for(auto [v,w,c]:jobs){
                required-=v;
                t+=w;
                best=min(best,required+limit(t));
            }
            return best;
            """
        return f"""
        Answer solve(const Input& x){{
            struct Item{{long long amount,weight,score;}};
            vector<Item> stock,jobs;
            long long available=0,required=0,weight=0,remaining=0;
            for(int i=0;i<x.{self.n};i++){{
                stock.push_back({{{self.supply.cpp()},{linear_cpp(self.left, ("1", "i"))},0}});
                available+=stock.back().amount;
                remaining+=stock.back().weight;
            }}
            for(int i=0;i<x.{self.m};i++){{
                jobs.push_back({{{self.demand.cpp()},{linear_cpp(self.right, ("1", "i"))},{self.reward.cpp() if self.reward else "0"}}});
                required+=jobs.back().amount;
                weight+=jobs.back().weight;
            }}
            auto less=[](Item a,Item b){{
                return (__int128)a.amount*b.weight<(__int128)b.amount*a.weight;
            }};
            sort(stock.begin(),stock.end(),less);
            sort(jobs.rbegin(),jobs.rend(),less);
            // t が増える順に、各供給元の容量と t 倍の重みの小さい方を合計する。
            long long fixed=0;
            int at=0;
            auto limit=[&](long long t){{
                while(at<(int)stock.size()&&stock[at].amount<=t*stock[at].weight){{
                    fixed+=stock[at].amount;
                    remaining-=stock[at++].weight;
                }}
                return fixed+t*remaining;
            }};
            {solve}
        }}
        """


def infer_capacity(s, oracle, seed, log):
    if (
        s.kind != "int64"
        or s.shifted
        or s.domain.cases
        or s.missing is not None
        or len(s.fields) != 4
        or len(s.lengths) != 2
        or any(t["kind"] != "bound" or t.get("coeff") for t in s.domain.constraints)
    ):
        return []
    n, m = sorted(s.lengths, key=lambda k: (len(columns(s, k)), s.fields[k]["max"], k))
    left, right = columns(s, n), columns(s, m)
    if (
        len(left) != 1
        or not 1 <= len(right) <= 2
        or any(s.small_bounds(k)[0] != 1 or not 3 <= s.small_bounds(k)[1] <= 12 for k in (n, m))
    ):
        return []
    if any(c.minimum != 0 or s.small_bounds(ref(c))[0] != 0 for c in left + right):
        return []
    if any(r["right"] not in (n, m) or "[*]" not in r["left"] for r in s.domain.constraints):
        return []

    def cap(c, h, k):
        return s.domain.bounds.upper(ref(c).replace("$i", "*"), {n: h, m: k}, s.small_bounds(ref(c))[1])

    a = left[0]
    for b in right[:1] if len(right) == 1 else right:
        c = next((t for t in right if t != b), None)

        def point(u, v, b=b, c=c):
            return {
                n: len(u),
                m: len(v),
                **make_rows(left, [(z,) for z in u]),
                **make_rows((b, c) if c else (b,), v),
            }

        # One live pair isolates the unknown edge capacity. For an all-or-nothing
        # item, vary the demand and locate the last accepted level.
        h = min(s.small_bounds(n)[1], 4)
        k = min(s.small_bounds(m)[1], 4)
        hi, top = cap(a, h, k), cap(b, h, k)
        if min(hi, top) < 3 or c and cap(c, h, k) < 2:
            continue

        def ask(i, j, need, c=c, point=point, h=h, k=k, hi=hi):
            vals = [(0, 0) if c else (0,)] * k
            vals[j] = (need, 2) if c else (need,)
            return oracle.ask(point([hi * int(z == i) for z in range(h)], vals))

        if c and (ask(0, 0, 0) != 2 or ask(0, 0, 1) != 2):
            continue
        if not c and (ask(0, 0, 0) != 0 or ask(0, 0, 1) != 1):
            continue

        def edge(i, j, c=c, ask=ask, top=top):
            if not c:
                return ask(i, j, top)
            lo, high = 0, min(top, 64) + 1
            while high - lo > 1:
                mid = (lo + high) // 2
                if ask(i, j, mid) == 2:
                    lo = mid
                else:
                    high = mid
            return lo

        table = [[edge(i, j) for j in range(3)] for i in range(3)]
        if not (axes := factor(table)):
            continue
        model = CapacityProfile(n, m, a, b, c, *axes)
        if not list(model.plans(s)):
            continue
        rng = Random(seed)
        probes = []
        for _ in range(45):
            size = rng.randint(1, h)
            length = rng.randint(1, k)
            u = [rng.randint(0, min(20, cap(a, size, length))) for _ in range(size)]
            v = [
                tuple(rng.randint(0, min(20, cap(t, size, length))) for t in ((b, c) if c else (b,)))
                for _ in range(length)
            ]
            probes.append(point(u, v))
        if found := identify(s, oracle, [model], probes, log):
            return found
    return []
