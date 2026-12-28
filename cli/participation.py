"""Infer the readout of all optimal traces, including ties and mandatory choices."""

from dataclasses import asdict, dataclass, replace
from itertools import permutations, product

from choices import columns, make_rows, ref
from contract import cpp_char
from identify import identify
from indexed import Column, Plan
from residual import Control


@dataclass(frozen=True)
class Participation:
    length: str
    cols: tuple[Column, ...]
    output: str
    bound: str = ""
    increasing: bool = True
    strict: bool = True
    labels: tuple = ()

    def describe(self):
        return dict(topology="optimal choices", operator="union and intersection", **asdict(self))

    def roles(self, x):
        n = x[self.length]
        best = -1
        union = inter = 0

        # Separate enumerative interpreter for short inputs.
        def visit(i, mask, score, remaining, prev):
            nonlocal best, union, inter
            if i == n:
                if score > best:
                    best, union, inter = score, mask, mask
                elif score == best:
                    union |= mask
                    inter &= mask
                return
            visit(i + 1, mask, score, remaining, prev)
            v = self.cols[0].value(x, i)
            if self.bound:
                if v <= remaining:
                    visit(i + 1, mask | (1 << i), score + self.cols[1].value(x, i), remaining - v, None)
            else:
                u = v if self.increasing else -v
                if prev is None or u >= prev + self.strict:
                    visit(i + 1, mask | (1 << i), score + 1, 0, u)

        visit(0, 0, 0, x.get(self.bound, 0), None)
        return [((union >> i) & 1) + ((inter >> i) & 1) for i in range(n)]

    def evaluate(self, x):
        values = [self.labels[r] for r in self.roles(x)]
        if self.output == "indices":
            return [i + 1 for i, y in enumerate(values) if y]
        return "".join(values) if self.output == "string" else values

    def bounded_evaluate(self, x):
        if x[self.length] <= 14:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        total = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        if n >= 2**29:
            return
        if self.bound:
            width = s.fields[self.bound]["max"] + 1
            if width >= 2**29 or self.cols[1].maximum * n >= 2**62:
                return
            yield Plan(
                "optimal-edges",
                "O(N M)",
                total * width * 8,
                n * width + 3 * width,
                65536 + s.input_bytes() + 16 * width + (width + 20) * n,
                "int64",
                ("nonnegative additive gains", "positive weights", "retain both choices on ties"),
            )
        else:
            yield Plan(
                "optimal-ranks",
                "O(N log N)",
                total * (2 * n.bit_length() + 15),
                5 * n,
                65536 + s.input_bytes() + 40 * n,
                "int64",
                ("one selected element at each rank of an optimal chain",),
            )

    def cpp(self, plan):
        labels = ", ".join(cpp_char(x) if self.output == "string" else str(x) + "LL" for x in self.labels)
        body = self.reverse_flow() if self.bound else self.chain()
        write = (
            "if(label[role[i]])ans.push_back(i+1);"
            if self.output == "indices"
            else "ans.push_back(label[role[i]]);"
        )
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<int> role(n);
            {body}
            // どの最適解にも含まれない、一部に含まれる、必ず含まれる、の順。
            constexpr {"char" if self.output == "string" else "long long"} label[]={{{labels}}};
            Answer ans;
            for(int i=0;i<n;++i){{{write}}}
            return ans;
        }}"""

    def reverse_flow(self):
        w, v = (c.cpp() for c in self.cols)
        return f"""
            int m=x.{self.bound};
            vector<long long> dp(m+1);
            vector edge(n,vector<unsigned char>(m+1,1));
            // 各状態で最適値を与えた遷移を記録する。同点では両方を残す。
            for(int i=0;i<n;++i){{
                int w={w};
                for(int j=m;j>=w;--j){{
                    long long take=dp[j-w]+{v};
                    if(take>=dp[j]){{
                        edge[i][j]=take==dp[j]?3:2;
                        dp[j]=take;
                    }}
                }}
            }}
            // 終点から全ての最適な遷移を逆にたどる。
            vector<char> live(m+1),next(m+1);
            live[m]=1;
            for(int i=n-1;i>=0;--i){{
                fill(next.begin(),next.end(),0);
                int seen=0,w={w};
                for(int j=0;j<=m;++j)if(live[j]){{
                    int t=edge[i][j];
                    seen|=t;
                    if(t&1)next[j]=1;
                    if(t&2)next[j-w]=1;
                }}
                role[i]=seen==2?2:seen==3?1:0;
                live.swap(next);
            }}
        """

    def ranks(self):
        return f"""
            // 各位置で終わる列と各位置から始まる列の最大長を求める。
            auto ranks=[&](bool rev){{
                vector<int> rank(n);
                vector<long long> tails;
                for(int t=0;t<n;++t){{
                    int i=rev?n-1-t:t;
                    long long v={self.cols[0].cpp()};
                    if({"rev" if self.increasing else "!rev"})v=-v;
                    auto it={"lower_bound" if self.strict else "upper_bound"}(tails.begin(),tails.end(),v);
                    rank[i]=it-tails.begin()+1;
                    if(it==tails.end())tails.push_back(v);
                    else *it=v;
                }}
                return rank;
            }};
            auto l=ranks(false),r=ranks(true);
            int len=*max_element(l.begin(),l.end());
        """

    def chain(self):
        return (
            self.ranks()
            + """
            vector<int> count(len+1);
            for(int i=0;i<n;++i)if(l[i]+r[i]-1==len)++count[l[i]];
            // 最長列で同じ順位を取れる候補が一つなら、その位置は必須。
            for(int i=0;i<n;++i)if(l[i]+r[i]-1==len)role[i]=1+(count[l[i]]==1);
        """
        )


def infer_participation(s, oracle, seed, log):
    if (
        s.kind not in ("indices", "vector", "string")
        or s.shifted
        or s.witness
        or len(s.lengths) != 1
        or "modulus" in s.output
        or "modulus_field" in s.output
    ):
        return []
    n = next(iter(s.lengths))
    cols = columns(s)
    if (
        not 1 <= len(cols) <= 2
        or s.fields[n]["min"] < 1
        or s.small_bounds(n)[0] > 2
        or not 5 <= s.small_bounds(n)[1] <= 14
        or (s.vector and s.output["length"] != n)
    ):
        return []
    base = Participation(n, cols, s.kind)
    params = s.fields.keys() - {n, *(c.array for c in cols)}
    if len(cols) == 1 and not params:
        if any(r["kind"] != "sum" for r in s.domain.constraints):
            return []
        col = cols[0]
        a, b = s.small_bounds(ref(col))
        if b - a < 3 or col.minimum <= -(2**63):
            return []
        shapes = [replace(base, increasing=u, strict=v) for u, v in product((False, True), repeat=2)]

        def experiments():
            for seq in (
                (0, 2, 1, 3),
                (3, 1, 2, 0),
                (0, 1, 1, 2),
                (2, 1, 1, 0),
                (2, 0, 1),
                (1, 0, 2),
                (3, 2, 0, 1),
                (2, 3, 1, 0),
            ):
                yield {n: len(seq), **make_rows(cols, [(a + j,) for j in seq])}
            for t in product(range(3), repeat=4):
                yield {n: 4, **make_rows(cols, [(a + j,) for j in t])}
    elif len(cols) == 2 and len(params) == 1:
        (k,) = params
        if (
            s.fields[k]["type"] != "int"
            or s.fields[k]["min"] != 1
            or s.small_bounds(k)[1] < 4
            or any(c.minimum < 1 or c.maximum >= 2**31 for c in cols)
            or any(rule["kind"] not in ("sum", "bound") for rule in s.domain.constraints)
        ):
            return []
        shapes = [replace(base, bound=k, cols=order) for order in permutations(cols)]

        def experiments():
            for cap in (2, 3, 4, 1):
                for rows in (
                    ((1, 2), (1, 2), (2, 1)),
                    ((2, 1), (1, 2), (1, 2)),
                    ((1, 1), (1, 1)),
                    ((1, 2), (2, 2)),
                    ((1, 1), (1, 2), (1, 2)),
                    ((1, 1), (1, 3), (2, 4)),
                    ((1, 1), (2, 1), (3, 4)),
                ):
                    yield {n: len(rows), **make_rows(cols, rows), k: cap}
    else:
        return []

    def probes():
        from route_fold import valid

        for x in experiments():
            if valid(s, x):
                yield x

    # Learn the readout as a map of the three possible roles. It may
    # merge multiple roles (e.g. membership in at least one optimum).
    live = [(model, {}) for model in shapes]
    for trial, x in enumerate(probes()):
        y = oracle.ask(x)
        if s.kind == "indices":
            y = [int(i + 1 in y) for i in range(x[n])]
        if len(y) != x[n] or (s.kind == "string" and not y.isascii()):
            return []
        nxt = []
        for model, labels in live:
            if all(labels.setdefault(r, t) == t for r, t in zip(model.roles(x), y, strict=True)):
                nxt.append((model, labels))
        live = nxt
        if not live:
            return []
        if all(len(labels) == 3 for model, labels in live) or trial >= 8:
            break
    models = [
        replace(m, labels=tuple(labels[i] for i in range(3)))
        for m, labels in live
        if len(labels) == 3 and len(set(labels.values())) > 1
    ]
    return identify(s, oracle, models, probes(), log) if models else []


@dataclass(frozen=True)
class Thresholds:
    field: str
    machine: Control
    objectives: tuple
    scale: int

    def describe(self):
        return dict(topology="selection", operator="threshold tests", **asdict(self))

    def evaluate(self, x):
        a = x[self.field]
        values = [[] for _ in self.objectives]
        for selected in range(1, 1 << len(a)):
            if self.machine.predict([selected >> j & 1 for j in range(len(a))]) is None:
                continue
            seq = sorted(v for i, v in enumerate(a) if selected >> i & 1)
            m = len(seq)
            for c, obj in zip(values, self.objectives, strict=True):
                c.append(sum(seq) / m if obj == "mean" else seq[(m - int(obj == "lower")) // 2])
        return [max(c, default=-1) for c in values]

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 14:
            return self.evaluate(x)

    def plans(self, s):
        array = s.fields[self.field]
        n = s.fields[array["length"]]["max"]
        high = array["element"]["max"]
        if high * self.scale >= 2**61 or n >= 2**29:
            return
        w = len(self.machine.edges)
        steps = sum((high * (self.scale if f == "mean" else 1)).bit_length() + 1 for f in self.objectives)
        yield Plan(
            "selection-thresholds",
            "O(N S log U)",
            steps * n * w * 5,
            2 * w,
            65536 + s.input_bytes() + 64 * w,
            "int128",
            (
                "upward-closed selection constraints",
                "upward closure checked by a synchronized product",
                "every legal length admits a nonempty selection",
            ),
        )

    def cpp(self, plan):
        w = plan.live_cells // 2
        arcs = []
        terminal = []
        for i, row in enumerate(self.machine.edges):
            for j, edge in enumerate(row):
                if edge:
                    dest = edge[0]
                    delta = "+gain" if j else ""
                    arcs.append(f"if(dp[{i}]!=empty)next[{dest}]=max(next[{dest}],dp[{i}]{delta});")
            if self.machine.final[i] is not None:
                terminal.append(f"dp[{i}]")
        queries = []
        for f in self.objectives:
            if f == "mean":
                queries.append(f"query({self.scale}LL,true,false)")
            else:
                queries.append(f"query(1,false,{'true' if f == 'lower' else 'false'})")
        return f"""Answer solve(const Input& x){{
            using Wide=__int128_t;
            constexpr int states={w};
            auto query=[&](long long scale,bool mean,bool strict)->long double{{
                // 平均値は基準値との差の和、中央値は基準値以上と未満の個数の差で判定する。
                auto feasible=[&](long long t){{
                    const Wide empty=-(Wide(1)<<115);
                    array<Wide,states> dp,next;
                    dp.fill(empty);dp[0]=0;
                    for(long long v:x.{self.field}){{
                        Wide gain=mean?Wide(scale)*v-t:(v>=t?1:-1);
                        next.fill(empty);
                        {"".join(arcs)}
                        dp=next;
                    }}
                    return max({{{", ".join(terminal)}}})>=int(strict);
                }};
                long long lo=0,hi=scale*(*max_element(x.{self.field}.begin(),x.{self.field}.end()))+1;
                while(hi-lo>1){{
                    long long t=(lo+hi)/2;
                    if(feasible(t))lo=t;
                    else hi=t;
                }}
                return (long double)lo/scale;
            }};
            return {{{", ".join(queries)}}};
        }}"""


def infer_thresholds(s, oracle, log):
    from math import ceil

    if (
        s.output.get("length") != 2
        or s.domain.cases
        or s.domain.constraints
        or s.exponential
        or len(s.lengths) != 1
        or len(s.fields) != 2
        or s.output.get("offset")
    ):
        return []
    n = next(iter(s.lengths))
    (f,) = s.fields.keys() - {n}
    t = s.fields[f]
    if t["type"] != "array" or t.get("offset") or t["element"]["type"] != "int" or t["element"]["min"] < 0:
        return []
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(f + "[$i]")
    tol = s.tolerances[0]
    if not (1 <= lo <= 4 and 5 <= hi <= 14 and b - a >= 5 and 1e-10 <= tol <= 1e-3):
        return []

    def case(row):
        row = list(row)
        return {n: len(row), f: row}

    from history import challenges
    from residual import Unsupported, membership, upward

    models = []
    scale = ceil(2 / tol)
    words = tuple(challenges(hi, 239))
    # A mask is feasible iff the best mean on a two-valued input reaches
    # the high value. The median alone cannot certify this equivalence.
    sample = oracle.ask(case([a + 5, a, a + 3, a, a + 1]))
    for index in (0, 1):
        if abs(round(sample[1 - index]) - sample[1 - index]) > tol:
            continue

        def high(word, index=index):
            if len(word) < lo:
                return True
            y = oracle.ask(case(a + 4 * int(v) for v in word))
            return abs(y[index] - a - 4) < 0.1 / len(word)

        try:
            machine, evidence = membership(high, hi, words, monotone=True)
        except Unsupported:
            continue
        if not upward(machine, s.fields[n]["min"]):
            continue
        log(
            "history",
            mode="mean",
            states=len(machine.edges),
            histories=evidence["tested_histories"],
            implied=evidence["implied_histories"],
        )
        for mode in ("lower", "upper"):
            obj = ("mean", mode) if not index else (mode, "mean")
            models.append(Thresholds(f, machine, obj, scale))

    def probes():
        for seq in ((4, 1, 0, 3, 5), (2, 0, 4, 1, 3), (3, 3, 2, 2, 1), (0, 4, 3, 5, 4)):
            for i in range(5):
                yield case(a + v for v in seq[i:] + seq[:i])

    return identify(s, oracle, models, probes(), log) if models else []


@dataclass(frozen=True)
class Occupancy:
    size: str
    capacity: str
    mod: int
    rounds: str
    reverse: bool
    prefix: bool
    offset: int
    scale: int

    def describe(self):
        return {"topology": "exchangeable", "operator": "prefix-occupancy", **asdict(self)}

    def evaluate(self, x):
        from collections import defaultdict

        n, k, p = x[self.size], x[self.capacity], self.mod
        totals = [0] * (n + 1)
        for split in range(1, n + 1):
            dp = {(0, 0): 1}
            for r in range(1 if self.rounds == "single" else k):
                inv = pow(k - (r if self.rounds == "distinct" else 0), -1, p)
                for m in (split, n - split):
                    out = defaultdict(int)
                    for (a, b), value in dp.items():
                        ways = {a: value}
                        for _ in range(m - a):
                            tmp = defaultdict(int)
                            for j, w in ways.items():
                                take = w * (k - j - b) * inv % p
                                if take:
                                    tmp[j + 1] += take
                                if (w - take) % p:
                                    tmp[j] += (w - take) % p
                            ways = tmp
                        for j, w in ways.items():
                            out[b, j] = (out[b, j] + w) % p
                    dp = out
            totals[split] = sum(a * v for (a, b), v in dp.items()) % p
        ans = [
            (
                self.offset * (i if self.prefix else 1)
                + self.scale * (totals[i] - (0 if self.prefix else totals[i - 1]))
            )
            % p
            for i in range(1, n + 1)
        ]
        return ans[::-1] if self.reverse else ans

    def plans(self, s):
        n, k = (s.fields[t]["max"] for t in (self.size, self.capacity))
        layers = 1 if self.rounds == "single" else k
        cells = (2 * n + 4) * (k + 1) ** 2 + n + 1
        yield Plan(
            "prefix-occupancy",
            "O(N² K³)",
            3 * layers * n * n * (k + 1) ** 2,
            cells,
            8 * cells + 65536,
            "modint",
            ("exchangeable active trials on each side",),
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.size},k=x.{self.capacity};
            vector<mint> total(n+1);
            using Table=vector<vector<mint>>;
            vector state(n+1,Table(k+1,vector<mint>(k+1)));
            for(auto& dp:state)dp[0][0]=1;
            for(int r=0;r<{"1" if self.rounds == "single" else "k"};++r){{
                // m 回の試行で個数が s から t になる確率を全ての区切りで共有する。
                vector step(n+1,Table(k+1,vector<mint>(k+1)));
                mint inv=mint({"k-r" if self.rounds == "distinct" else "k"}).inv();
                for(int s={"r" if self.rounds == "distinct" else "0"};s<=k;++s){{
                    step[0][s][s]=1;
                    for(int m=0;m<n;++m)for(int t=s;t<=k;++t){{
                        mint v=step[m][s][t],take=v*(k-t)*inv;
                        step[m+1][s][t]+=v-take;
                        if(t<k)step[m+1][s][t+1]+=take;
                    }}
                }}
                // 区切りの左右で既に成功した個数だけを持ち、未成功の分だけ進める。
                for(int i=1;i<=n;++i){{
                    auto& dp=state[i];
                    for(int len:{{i,n-i}}){{
                        Table next(k+1,vector<mint>(k+1));
                        for(int a=0;a<=min(len,k);++a)for(int b=0;a+b<=k;++b){{
                            if(!dp[a][b].val())continue;
                            for(int t=a+b;t<=k;++t)next[b][t-b]+=dp[a][b]*step[len-a][a+b][t];
                        }}
                        dp.swap(next);
                    }}
                }}
            }}
            Answer ans(n);
            // 左側の成功数の期待値{"を順に求める。" if self.prefix else "の差を取って一つずつの寄与を取り出す。"}
            for(int i=1;i<=n;++i){{
                for(int a=1;a<=k;++a)for(int b=0;a+b<=k;++b)total[i]+=state[i][a][b]*a;
                mint v={"total[i]" if self.prefix else "total[i]-total[i-1]"};
                ans[{"n-i" if self.reverse else "i-1"}]=(mint({self.offset})*{"i" if self.prefix else "1"}+v*{self.scale}).val();
            }}
            return ans;
        }}"""


def infer_occupancy(s, oracle, log):
    from identify import identify
    from series_product import prime

    if (
        s.domain.cases
        or s.output.get("offset")
        or s.kind != "vector"
        or len(s.fields) != 2
        or s.lengths
        or not (p := s.output.get("modulus"))
        or not 1000 < p < 2**31
        or not prime(p)
    ):
        return []
    n = s.output["length"]
    if n not in s.fields or any(t["type"] != "int" or t["min"] != 1 for t in s.fields.values()):
        return []
    (k,) = s.fields.keys() - {n}
    if any(s.small_bounds(t)[0] != 1 for t in (n, k)):
        return []
    h, b = s.small_bounds(n)[1], s.small_bounds(k)[1]
    if (
        s.domain.constraints != [{"kind": "bound", "left": k, "right": n}]
        or not 5 <= h <= 12
        or not 3 <= b <= 12
        or s.fields[n]["max"] >= p
    ):
        return []
    one = oracle.ask({n: 1, k: 1})[0]
    pair = oracle.ask({n: 2, k: 1})
    models = []
    for rev in (False, True):
        first, last = pair[::-1] if rev else pair
        if first != one:
            continue
        for prefix in (False, True):
            zero = (last - first if prefix else last) % p
            if zero == first:
                continue
            for method in ("single", "distinct", "repeat"):
                models.append(Occupancy(n, k, p, method, rev, prefix, zero, (first - zero) % p))
    probes = [{n: i, k: j} for i in range(1, h + 1) for j in range(1, min(b, i) + 1)]
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class ChainBoundary:
    """Thresholds on the best length through an extra point."""

    n: str
    column: Column
    increasing: bool
    rules: tuple

    def describe(self):
        return dict(topology="optimal choices", operator="spare height", **asdict(self))

    def evaluate(self, x):
        a = x[self.column.array]
        heights = [0] * len(a)
        for i, z in enumerate(a):
            heights[i] = 1 + max((heights[j] for j in range(i) if (a[j] < z) == self.increasing), default=0)
        length = max(heights)
        suffix = [1] * len(a)
        for i in reversed(range(len(a))):
            suffix[i] += max(
                (suffix[j] for j in range(i + 1, len(a)) if (a[i] < a[j]) == self.increasing), default=0
            )
        spans = sorted((l + r - 1 for l, r in zip(heights, suffix)), reverse=True)
        spare = spans[length] if length < len(a) else 0
        q, r = divmod(length, len(self.rules))
        value, b, slope = self.rules[r]
        return value if b is None else value != (spare >= b + q * slope)

    def bounded_evaluate(self, x):
        if x[self.n] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        total = s.domain.total.get(self.n, n * (s.domain.cases or {}).get("max", 1))
        if n < 1 << 28:
            yield Plan(
                "chain-boundary",
                "O(N log N)",
                total * (2 * n.bit_length() + 18),
                5 * n,
                65536 + s.input_bytes() + 40 * n,
            )

    def cpp(self, plan):
        p = len(self.rules)
        ranks = Participation(self.n, (self.column,), "", increasing=self.increasing).ranks()
        read = []
        for i, (v, b, slope) in enumerate(self.rules):
            if b is None:
                expr = str(bool(v)).lower()
            else:
                expr = f"spare {'<' if v else '>='} {b} + {slope}LL * (len/{p})"
            read.append(f"case {i}: return {expr};")
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n};
            {ranks}
            // 最長列の要素を一組除いたときに残る、各位置を通る列の最大長を調べる。
            int spare=0,peaks=0;
            for(int i=0;i<n;++i){{
                int h=l[i]+r[i]-1;
                if(h==len)++peaks;
                else spare=max(spare,h);
            }}
            if(peaks>len)spare=len;
            switch(len%{p}){{{" ".join(read)}}}
            return false;
        }}"""


def infer_chain_boundary(s, oracle, seed, log):
    from state_summary import samples

    rule = next((r for r in s.domain.constraints if r["kind"] == "permutation"), None)
    if s.kind != "bool" or not rule or len(s.fields) != 2 or len(s.lengths) != 1:
        return []
    (n,) = s.lengths
    low, high = s.small_bounds(n)
    if low != 1 or high < 7 or s.fields[rule["array"]].get("offset"):
        return []
    high = min(14, high)
    (col,) = columns(s)
    modelfamily = []
    for increasing in (True, False):

        def ask(length, t, increasing=increasing):
            # Insert a new minimum so that exactly t-1 positions follow it.
            a = list(range(1, length + 1))
            if t:
                a.insert(length - t + 1, 0)
            else:
                a = [z - 1 for z in a]
            if not increasing:
                a.reverse()
            return bool(oracle.ask({n: len(a), col.array: [v + rule["base"] for v in a]}))

        rows = {}
        for length in range(1, high):
            base = ask(length, 0)
            if ask(length, length) == base:
                rows[length] = (base, None)
                continue
            l, r = 0, length
            while r - l > 1:
                m = (l + r) // 2
                if ask(length, m) == base:
                    l = m
                else:
                    r = m
            rows[length] = (base, r)
        if all(t is None for _, t in rows.values()):
            continue
        for period in range(1, (high - 1) // 2 + 1):
            rules = []
            for i in range(period):
                group = [(j // period, b, t) for j, (b, t) in rows.items() if j % period == i]
                q, v, w = group[0]
                if any(b != v or (t is None) != (w is None) for _, b, t in group):
                    break
                if w is None:
                    rules.append((v, None, 0))
                    continue
                slope = group[1][2] - w
                intercept = w - slope * q
                if not 0 <= slope <= period or any(t != intercept + slope * d for d, _, t in group):
                    break
                rules.append((v, intercept, slope))
            if len(rules) == period:
                modelfamily.append(ChainBoundary(n, col, increasing, tuple(rules)))
                break
    return identify(s, oracle, modelfamily, samples(s, seed), log)
