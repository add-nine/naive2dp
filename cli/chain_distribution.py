"""Infer a linear readout of row lengths under a whole family of upper bounds."""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import permutations, product
from math import comb, prod

from identify import consistent, discriminate
from indexed import Plan
from linear_fit import ObservedSystem, back_substitute
from series_product import prime
from state_summary import samples
from transducers import table_cpp


def insert(row, v, strict):
    j = (bisect_left if strict else bisect_right)(row, v)
    return row[:j] + (v,) + row[j + 1 :]


@lru_cache(maxsize=512)
def counts(caps, strict):
    dp = {(): 1}
    for b in caps:
        nxt = Counter()
        for row, mass in dp.items():
            for v in range(b):
                nxt[insert(row, v, strict)] += mass
        dp = nxt
    out = [0] * len(caps)
    for row, mass in dp.items():
        out[len(row) - 1] += mass
    return tuple(out)


def automaton(m, strict, limit):
    # Once the length has reached the constant part of the readout,
    # the contents of the row cannot affect the result any more.
    states = [()]
    ids = {(): 0}
    edges = []
    for row in states:
        step = []
        for v in range(m):
            nxt = insert(row, v, strict) if row is not None else None
            if nxt is not None and len(nxt) >= limit:
                nxt = None
            if nxt not in ids:
                ids[nxt] = len(states)
                states.append(nxt)
            step.append(ids[nxt])
        edges.append(tuple(step))
    return states, edges


@dataclass(frozen=True)
class Distribution:
    length: str
    field: str
    alphabet: int
    strict: bool
    mean: bool
    weights: tuple
    mod: int

    def describe(self):
        return {"topology": "chain distribution", **asdict(self)}

    def caps(self, x):
        return (x[self.field],) * x[self.length] if self.alphabet else tuple(x[self.field])

    def evaluate(self, x):
        a = self.caps(x)
        z = sum(c * self.weights[min(j, len(self.weights) - 1)] for j, c in enumerate(counts(a, self.strict)))
        return z * (pow(prod(a), -1, self.mod) if self.mean else 1) % self.mod

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if self.alphabet:
            m = self.alphabet
            r = 1 + sum(comb(m if self.strict else m + j - 1, j) for j in range(len(self.weights)))
            size = r * (m + 2)
            if r * m > 25000:
                return
            yield Plan(
                "row-distribution",
                "O(N M R)",
                3 * n * m * r + 10 * r,
                size,
                8 * size + 65536,
                "modint",
                ("length readout constant above the last breakpoint",),
            )
        else:
            # Ordered set partitions: choose the first block and recurse.
            ways = [1]
            for i in range(1, n + 1):
                ways.append(sum(comb(i, j) * ways[i - j] for j in range(1, i + 1)))
            yield Plan(
                "rank-distribution",
                "O(F(N) N³)",
                10 * ways[n] * n**3,
                10 * n * n,
                512 * n * n + 65536,
                "modint",
                ("rank relabeling preserves the score",),
            )

    def cpp(self, plan):
        avg = ""
        if self.mean:
            avg = "ans/=Mint(m).pow(n);" if self.alphabet else "for(int v:cap)ans/=v;"
        if self.alphabet:
            states, edges = automaton(self.alphabet, self.strict, len(self.weights))
            label = [self.weights[-1] if r is None else self.weights[len(r) - 1] if r else 0 for r in states]
            return f"""#include <atcoder/modint>
            Answer solve(const Input& x){{
                using Mint=atcoder::static_modint<{self.mod}>;
                const int n=x.{self.length},m=x.{self.field};
                // 部分列の長さごとに末尾の最小値を持ち、次の値を挿入した結果を引く。
                constexpr int to[][{self.alphabet}]={{
                    {table_cpp(edges)}
                }};
                constexpr int score[]={{{", ".join(map(str, label))}}};
                vector<Mint> dp(size(to));
                dp[0]=1;
                for(int i=0;i<n;++i){{
                    vector<Mint> next(dp.size());
                    for(int j=0;j<ssize(dp);++j)
                        for(int a=0;a<m;++a)next[to[j][a]]+=dp[j];
                    dp.swap(next);
                }}
                Mint ans=0;
                for(int j=0;j<ssize(dp);++j)ans+=score[j]*dp[j];
                {avg}
                return ans.val();
            }}"""
        search = "lower_bound" if self.strict else "upper_bound"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const auto& cap=x.{self.field};
            const int n=cap.size();
            const Mint score[]={{{", ".join(map(str, self.weights))}}};
            auto bounds=cap;
            sort(bounds.begin(),bounds.end());
            vector choose(n,vector<Mint>(n+1,1));
            // 上限と上限の間から、異なる値を j 個選ぶ方法の数。
            for(int i=0;i<n;++i){{
                int width=bounds[i]-(i?bounds[i-1]:0);
                for(int j=1;j<=n;++j)choose[i][j]=choose[i][j-1]*(width-j+1)/j;
            }}
            Mint ans=0;
            vector<int> rank(n);
            auto visit=[&](auto&& self,int rest,int r)->void{{
                // 同じ値を取る位置の集合を、値の小さい順に決める。
                if(rest){{
                    for(int part=rest;part;part=(part-1)&rest){{
                        for(int i=0;i<n;++i)if(part>>i&1)rank[i]=r;
                        self(self,rest^part,r+1);
                    }}
                    return;
                }}
                vector<int> high(r,INT_MAX),row;
                for(int i=0;i<n;++i){{
                    int j=rank[i];
                    high[j]=min<long long>(high[j],cap[i]);
                    auto it={search}(row.begin(),row.end(),j);
                    if(it==row.end())row.push_back(j);
                    else *it=j;
                }}
                // 順位ごとの上限を守る値の割り当てを区間ごとに数える。
                vector<Mint> dp(r+1);
                dp[0]=1;
                for(int i=0;i<n;++i)for(int j=r-1;j>=0;--j)
                    for(int k=j;k<r&&high[k]>=bounds[i];++k)
                        dp[k+1]+=dp[j]*choose[i][k-j+1];
                ans+=dp[r]*score[min(row.size(),size(score))-1];
            }};
            visit(visit,(1<<n)-1,0);
            {avg}
            return ans.val();
        }}"""


def fit_rows(s, oracle, n, key, m, training, checks, log):
    p = s.output["modulus"]
    live = {}
    for strict in (True, False):
        width = max(min(len(v), max(v)) if strict else len(v) for _, v in training)
        if width <= 1:
            continue
        for mean in (False, True):
            if mean and (m or s.fields[key]["element"]["max"]) >= p:
                continue
            live[strict, mean] = ObservedSystem(width, p)
    asked = 0
    for x, caps in training:
        if not live:
            break
        rows = {}
        for (strict, mean), a in live.items():
            v = counts(caps, strict)
            f = pow(prod(caps), -1, p) if mean else 1
            rows[strict, mean] = [f * w % p for w in (v + (0,) * a.width)[: a.width]]
        predicted = {a.predict(rows[k]) for k, a in live.items()}
        if len(predicted) == 1 and None not in predicted:
            continue
        y = oracle.ask(x)
        asked += 1
        for k, a in live.items():
            a.add(rows[k], y, s.encode(x))
        live = {k: a for k, a in live.items() if not a.failure}
    pool = []
    for (strict, mean), a in live.items():
        if len(a.pivots) != a.width:
            continue
        w = back_substitute(a.pivots, p)
        if len(set(w)) < 2:
            continue
        if m and (w[-1] != w[-2] or a.width < 4):
            continue
        while len(w) > 1 and w[-1] == w[-2]:
            w = w[:-1]
        pool.append(Distribution(n, key, m, strict, mean, w, p))
    pool = consistent(s, oracle, pool)
    pool, _ = discriminate(s, oracle, pool, checks, audit=0 if m else 8)
    if len(pool) == 1:
        log("chain-distribution", equations=asked, model=pool[0].describe())
        return pool
    return []


def infer_distribution(s, oracle, seed, log):
    if s.kind != "modular" or s.domain.constraints or s.domain.cases or len(s.fields) != 2:
        return []
    if not prime(s.output["modulus"]):
        return []
    if layout := s.integer_sequence():
        n, key, _ = layout
        size = s.fields[n]["max"]
        elem = s.fields[key]["element"]
        if not (
            s.fields[n]["min"] == 1
            and s.small_bounds(n) == (1, size)
            and 3 <= size <= 6
            and elem["min"] == 1
            and elem["max"] > 32
            and 2 <= s.small_bounds(key + "[$i]")[1] <= 8
            and s.small_bounds(key + "[$i]")[0] == 1
        ):
            return []
        training = []
        for i in range(1, size + 1):
            for caps in [
                (1,) * i,
                tuple(min(j + 1, s.small_bounds(key + "[$i]")[1]) for j in range(i)),
                (2,) * i,
            ]:
                training.append(({n: i, key: list(caps)}, caps))
        return fit_rows(s, oracle, n, key, 0, training, samples(s, seed), log)
    if any(f["type"] not in ("int", "int64") or f["min"] < 1 for f in s.fields.values()):
        return []
    for n, key in permutations(s.fields):
        m = s.fields[key]["max"]
        lo, hi = s.small_bounds(n)
        a, b = s.small_bounds(key)
        if not (
            4 <= m <= 24 and 5 <= hi <= 10 and 4 <= b <= 8 and hi > lo and b > a and s.fields[n]["max"] > 24
        ):
            continue
        training = [({n: i, key: j}, (j,) * i) for i, j in product(range(lo, hi), range(a, b + 1))]
        if len(training) < 6:
            continue
        if out := fit_rows(s, oracle, n, key, m, training, ({n: hi, key: j} for j in range(a, b)), log):
            return out
    return []


@dataclass(frozen=True)
class DigitChain:
    left: str
    right: str
    base: int

    def describe(self):
        return {"topology": "chain distribution", "operator": "opposing digit ranks", **asdict(self)}

    def evaluate(self, x):
        row = ()
        for i in range(x[self.left], x[self.right] + 1):
            rank = 0
            while i:
                i, v = divmod(i, self.base)
                rank += v
            row = insert(row, -rank, False)
        return len(row)

    def bounded_evaluate(self, x):
        if x[self.right] - x[self.left] <= 4096:
            return self.evaluate(x)

    def size(self, s):
        digits = 0
        span = s.fields[self.right]["max"]
        while span:
            span //= self.base
            digits += 1
        return digits, digits * (self.base - 1) + 1

    def plans(self, s):
        d, width = self.size(s)
        trials = (s.domain.cases or {}).get("max", 1)
        work = 2 * width * (3 * width + 3 * d + 3)
        levels = 1
        span = 2**63 - 1
        while span:
            levels += 1
            span //= self.base
        cells = levels * (1 + levels * (self.base - 1))
        yield Plan(
            "digit-chain",
            "O(T (B log_B R)²)",
            work * trials + cells * self.base,
            cells,
            8 * cells + 65536,
            "int64",
            ("unweighted nonincreasing chain of digit sums",),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            constexpr int base={self.base};
            constexpr int levels=[](){{long long v=LLONG_MAX; int d=0;
                while(v){{v/=base;++d;}}return d;}}();
            constexpr int width=levels*(base-1)+1;
            using Row=array<long long,width>;
            // 下位 d 桁を自由に選んだとき、桁和ごとに何通りあるか数える。
            static const auto counts=[](){{
                array<Row,levels> a{{}};
                a[0][0]=1;
                for(int d=1;d<levels;++d)
                    for(int j=0;j<=(d-1)*(base-1);++j)
                        for(int k=0;k<base;++k)a[d][j+k]+=a[d-1][j];
                return a;
            }}();
            long long l=x.{self.left},r=x.{self.right};
            Row dp{{}};
            while(l<=r){{
                long long step=1;
                int d=0;
                while(step<=(r-l+1)/base&&l%(step*base)==0){{step*=base;++d;}}
                int shift=0;
                for(long long p=l/step;p;p/=base)shift+=p%base;
                // 同じ上位桁の区間では、桁和が同じ要素をまとめて選べる。
                // dp[j] は末尾の桁和が j 以上の列の最大長。
                long long best=0;
                for(int j=width-1;j>=0;--j){{
                    long long gain=j<shift?0:counts[d][j-shift];
                    dp[j]=best=max(best,dp[j]+gain);
                }}
                l+=step;
            }}
            return dp[0];
        }}"""


def digit_chains(s, oracle, log):
    from identify import identify

    rules = s.domain.constraints
    if (
        s.kind != "int64"
        or len(s.fields) != 2
        or len(rules) != 1
        or rules[0]["kind"] != "bound"
        or rules[0].get("coeff")
        or any(
            f["type"] not in ("int", "int64") or f["min"] < 0 or f["max"] >= 2**63 - 1
            for f in s.fields.values()
        )
    ):
        return []
    l, r = rules[0]["left"], rules[0]["right"]
    lo, a = s.small_bounds(l)
    b, hi = s.small_bounds(r)
    if not 16 <= hi - lo <= 512:
        return []
    # Short intervals crossing successive radix boundaries are particularly
    # effective at distinguishing the candidate digit sums.
    probes = (
        {l: i, r: j} for j in range(max(lo, b), hi + 1) for i in range(min(a, j), max(lo, j - 12) - 1, -1)
    )
    models = [DigitChain(l, r, base) for base in range(2, 11)]
    return identify(s, oracle, models, probes, log)
