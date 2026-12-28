"""Project a lattice computation onto words, then check the lift on arbitrary cells."""

import json
from dataclasses import asdict, dataclass
from itertools import pairwise, product
from math import comb, gcd
from random import Random

from identify import consistent, discriminate, identify
from indexed import Plan
from residual import Unsupported
from vector_series import Letters, VectorSeries, reconstruct
from weighted_history import multiply


@dataclass(frozen=True)
class Board:
    field: str
    h: str
    w: str
    alphabet: str

    def pack(self, grid):
        return {self.field: grid, self.h: len(grid), self.w: len(grid[0])}

    def diagonal(self, word, h, w):
        text = "".join(self.alphabet[c] for c in word)
        return self.pack([text[i : i + w] for i in range(h)])

    def shapes(self, s):
        l, h = s.small_bounds(self.h)
        r, w = s.small_bounds(self.w)
        return [(i, j) for i in range(l, h + 1) for j in range(r, w + 1) if self.h != self.w or i == j]

    def probes(self, s, seed):
        # Perturb one of two cells on the same diagonal. These tests are
        # never used as responses for a single word.
        rng = Random(seed ^ 0x691)
        h, w = self.shapes(s)[-1]
        a, b = self.alphabet[:2]
        for c, d in ((a, b), (b, a)):
            yield self.pack([c * w] * h)
            for i, j in ((1, 0), (h - 2, w - 1), (h // 2, w // 2), (0, w - 1)):
                grid = [c * w] * h
                grid[i] = c * j + d + c * (w - j - 1)
                yield self.pack(grid)
        # A single defect cannot distinguish an ordered boundary from a
        # shared transformation of every row or column. Probe both orbits.
        yield self.pack([(a + b) * (w // 2) + a * (w % 2)] * h)
        yield self.pack([(a, b)[i % 2] * w for i in range(h)])
        yield self.pack(["".join((a, b)[(i + j) % 2] for j in range(w)) for i in range(h)])
        for _ in range(24):
            h, w = rng.choice(self.shapes(s))
            yield self.pack(["".join(rng.choices(self.alphabet, k=w)) for _ in range(h)])


class GridModel:
    def bounded_evaluate(self, x):
        # A counterexample beyond the inference window can still refute
        # the model if an independent interpretation agrees with the binary.
        if max(x[self.board.h], x[self.board.w]) <= 32:
            return self.evaluate(x)
        return None


@dataclass(frozen=True)
class PathSum(GridModel):
    board: Board
    series: VectorSeries

    def describe(self):
        return {
            "topology": "grid",
            "operator": "path-sum",
            "board": asdict(self.board),
            "series": self.series.describe(),
        }

    def evaluate(self, x):
        # Add incoming path vectors before applying the letter map.
        m = self.series
        q = len(m.output)
        dp = [(0,) * q for _ in range(x[self.board.w])]
        for i, row in enumerate(x[self.board.field]):
            for j, c in enumerate(row):
                a = self.board.alphabet.index(c)
                if not i and not j:
                    if m.depth:
                        dp[0] = m.initial[a]
                        continue
                    state = m.initial[0]
                else:
                    state = dp[j]
                    if j:
                        state = tuple(x + y for x, y in zip(state, dp[j - 1], strict=True))
                dp[j] = multiply(state, m.matrices[a], m.mod)
        return multiply(dp[-1], m.output, m.mod)[0]

    def plans(self, s):
        h, w = (s.fields[k]["max"] for k in (self.board.h, self.board.w))
        q = len(self.series.output)
        for shared in (False, True):
            work, extra = self.series.maps.cost(shared)
            cells = (w + 3 + len(self.series.initial)) * q + extra
            yield Plan(
                "path-shared" if shared else "path-series",
                "O(H W (rank + nonzeros))",
                h * w * (work + q + 1),
                cells,
                s.input_bytes() + 8 * cells + 65536,
                "modint",
            )

    def cpp(self, plan):
        b = self.board
        m = self.series
        tables, body = m.maps.cpp(plan.schedule == "path-shared")
        initial = ",\n".join("{" + ", ".join(map(str, row)) + "}" for row in m.initial)
        final = ", ".join(str(row[0]) for row in m.output)
        if m.depth:
            start = "if(!i && !k){for(int j=0;j<d;++j)col[0][j]=initial[a][j];continue;}"
        else:
            start = "if(!i && !k)for(int j=0;j<d;++j)col[0][j]=initial[0][j];"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{m.mod}>;
            constexpr int d={len(m.output)};
            using Row=array<Mint,d>;
            constexpr string_view letters={json.dumps(b.alphabet)};
            constexpr int initial[][d]={{{initial}}},finish[]={{{final}}};
            {tables}
            vector<Row> col(x.{b.w});
            // 右と下に進む経路を、直前の行と左隣の状態から集計する。
            for(int i=0;i<x.{b.h};++i)for(int k=0;k<x.{b.w};++k){{
                int a=letters.find(x.{b.field}[i][k]);
                {start}
                Row dp=col[k],next={{}};
                if(k)for(int j=0;j<d;++j)dp[j]+=col[k-1][j];
                {body}
                col[k]=next;
            }}
            Mint ans=0;
            for(int j=0;j<d;++j)ans+=finish[j]*col.back()[j];
            return ans.val();
        }}"""


def paths(s, b, oracle, seed, log):
    if s.kind != "modular" or b.h == b.w:
        return []
    mod = s.output["modulus"]
    shapes = {}
    for h, w in sorted(b.shapes(s), key=lambda p: p[0] * p[1]):
        count = comb(h + w - 2, h - 1)
        if gcd(count, mod) == 1:
            shapes.setdefault(h + w - 1, (h, w, pow(count, -1, mod)))
    end = 0
    while end + 1 in shapes:
        end += 1
    if end < 5:
        return []

    def query(word):
        h, w, inv = shapes[len(word)]
        obj = b.diagonal(word, h, w)
        return (oracle.ask(obj) * inv % mod,)

    def evidence():
        for n in range(1, end + 1):
            for a in range(len(b.alphabet)):
                yield (a,) * n

    try:
        machines = reconstruct(Letters("", (), "", b.alphabet), seed, 1, end, mod, 1, query, evidence)
    except Unsupported as e:
        log("path-series", declined=str(e))
        return []
    return [PathSum(b, m) for m in machines if m.depth <= 1]


@dataclass(frozen=True)
class Height(GridModel):
    """Weight each split in a line, then compose lines by a one-sided bound."""

    board: Board
    column: bool
    reverse: bool
    slack: int
    head: str
    tail: str
    mod: int

    def describe(self):
        return {"topology": "grid", "operator": "bounded-profile", **asdict(self)}

    def plans(self, s):
        n, m = (s.fields[k]["max"] for k in (self.board.h, self.board.w))
        if self.column:
            n, m = m, n
        if n * m >= 2**30 or not self.mod and self.slack < 0:
            return
        yield Plan(
            "height-scan",
            "O(H W)",
            n * (m + 1) * 13,
            2 * (m + 2),
            s.input_bytes() + 16 * (m + 2) + 65536,
            "modint" if self.mod else "int64",
        )

    def evaluate(self, x):
        lines = x[self.board.field]
        if self.column:
            lines = list(zip(*lines, strict=True))
        m = len(lines[0])
        dp = None
        for line in reversed(lines) if self.reverse else lines:
            # Explicitly enumerate cuts, independent of the cumulative scan.
            row = []
            for j in range(m + 1):
                cost = sum(c != self.head for c in line[:j]) if self.head else 0
                if self.tail:
                    cost += sum(c != self.tail for c in line[j:])
                pred = dp[max(0, j - self.slack) :] if dp else [1 if self.mod else 0]
                if self.mod:
                    row.append(0 if cost else sum(pred) % self.mod)
                else:
                    row.append(cost + min(pred))
            dp = row
        return sum(dp) % self.mod if self.mod else min(dp)

    def cpp(self, plan):
        b = self.board
        n, m = (b.w, b.h) if self.column else (b.h, b.w)
        i = "n-1-t" if self.reverse else "t"
        coord = f"[j][{i}]" if self.column else f"[{i}][j]"

        def mismatch(c):
            return f"(cell(j)!={ord(c)})" if c else "0"

        include = "#include <atcoder/modint>" if self.mod else ""
        typ = f"atcoder::static_modint<{self.mod}>" if self.mod else "long long"
        suffix = "dp[j]+dp[j+1]" if self.mod else "min(dp[j],dp[j+1])"
        step = "cost?Value(0):dp[from]" if self.mod else "dp[from]+cost"
        answer = (
            "accumulate(dp.begin(),dp.end(),Value(0)).val()"
            if self.mod
            else "*min_element(dp.begin(),dp.end())"
        )
        return f"""{include}
        Answer solve(const Input& x){{
            using Value={typ};
            const int n=x.{n},m=x.{m};
            vector<Value> dp(m+1,{int(bool(self.mod))}),next(m+1);
            for(int t=0;t<n;++t){{
                auto cell=[&](int j){{return x.{b.field}{coord};}};
                // 直前の境界の位置を、後ろからまとめて集計する。
                if(t)for(int j=m-1;j>=0;--j)dp[j]={suffix};
                int cost=0;
                {"for(int j=0;j<m;++j)cost+=" + mismatch(self.tail) + ";" if self.tail else ""}
                // 境界を一つずつ動かし、左右の条件に合わないマスの数を更新する。
                for(int j=0;j<=m;++j){{
                    int from=t?max(0,j-({self.slack})):0;
                    next[j]=from>m?Value(0):({step});
                    if(j<m)cost+={mismatch(self.head)}-{mismatch(self.tail)};
                }}
                dp.swap(next);
            }}
            return {answer};
        }}"""


def profiles(s, b, oracle, seed):
    if len(b.alphabet) != 2:
        return []
    mod = s.output.get("modulus", 0)
    models = []
    for col in (False, True):
        for slack in (0, 1, 2, -1) if mod else (0, 1, 2):
            # A diagram with nonincreasing lengths is closed under transposition.
            if col and not slack:
                continue
            for rev in (False, True):
                for left in (*b.alphabet, ""):
                    for right in (*b.alphabet, ""):
                        if left != right:
                            models.append(Height(b, col, rev, slack, left, right, mod))
    live = consistent(s, oracle, models)
    live, _ = discriminate(s, oracle, live, b.probes(s, seed), audit=20)
    return live if len(live) == 1 else []


@dataclass(frozen=True)
class PathCost(GridModel):
    """Compose binary row/column actions with a path's local language."""

    board: Board
    rows: str
    cols: str
    flips: tuple
    pairs: tuple

    def describe(self):
        return {"topology": "grid", "operator": "line-actions", **asdict(self)}

    def plans(self, s):
        h, w = (s.fields[k]["max"] for k in (self.board.h, self.board.w))
        limit = sum(n * s.fields[k]["element"]["max"] for n, k in ((h, self.rows), (w, self.cols)))
        if limit >= min(2**60, 2**31 if s.kind == "int" else 2**63):
            return
        yield Plan(
            "path-actions", "O(H W |actions|³)", h * w * 52, 4 * (w + 1), s.input_bytes() + 32 * w + 65536
        )

    def evaluate(self, x):
        grid = x[self.board.field]
        dp = [{} for _ in x[self.cols]]
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                out = {}
                for r, t in product(range(2), repeat=2):
                    label = self.board.alphabet.index(c) ^ self.flips[2 * r + t]
                    row_cost = x[self.rows][i] * r
                    col_cost = x[self.cols][j] * t
                    scores = []
                    if i:
                        scores.extend(
                            v + row_cost
                            for (_, p, u), v in dp[j].items()
                            if p == t and self.pairs[2 * u + label]
                        )
                    if j:
                        scores.extend(
                            v + col_cost
                            for (p, _, u), v in dp[j - 1].items()
                            if p == r and self.pairs[2 * u + label]
                        )
                    if i == j == 0:
                        scores.append(row_cost + col_cost)
                    if scores:
                        out[r, t, label] = min(scores)
                dp[j] = out
        return min(dp[-1].values(), default=-1)

    def cpp(self, plan):
        b = self.board
        return f"""
        Answer solve(const Input& x){{
            constexpr int flip[]={{{", ".join(map(str, self.flips))}}};
            constexpr int allowed[]={{{", ".join(str(int(v)) for v in self.pairs)}}};
            constexpr long long inf=1LL<<61;
            using Cell=array<long long,4>;
            vector<Cell> dp(x.{b.w});
            auto label=[&](int i,int j,int state){{return (x.{b.field}[i][j]=={ord(b.alphabet[1])})^flip[state];}};
            // 行と列の選択を 1 ビットずつ持ち、経路が初めて通るときだけ費用を加える。
            for(int i=0;i<x.{b.h};++i)for(int j=0;j<x.{b.w};++j){{
                Cell next;
                next.fill(inf);
                for(int s=0;s<4;++s){{
                    long long a=(s>>1)?x.{self.rows}[i]:0,b=(s&1)?x.{self.cols}[j]:0;
                    if(!i && !j)next[s]=a+b;
                    int c=label(i,j,s);
                    for(int p=0;p<2;++p){{
                        // 上から来るときは列、左から来るときは行の選択を引き継ぐ。
                        int up=2*p+(s&1),left=(s&2)+p;
                        if(i && allowed[2*label(i-1,j,up)+c])next[s]=min(next[s],dp[j][up]+a);
                        if(j && allowed[2*label(i,j-1,left)+c])next[s]=min(next[s],dp[j-1][left]+b);
                    }}
                }}
                dp[j]=next;
            }}
            auto ans=ranges::min(dp.back());
            return ans==inf?-1:ans;
        }}"""


def actions(s, b, keys, oracle, seed, log):
    if s.kind not in ("int", "int64") or b.h == b.w or len(keys) != 2 or len(b.alphabet) != 2:
        return []
    cost = {}
    for name in sorted(keys):
        a = s.fields[name]
        if (
            a["type"] != "array"
            or a.get("offset")
            or a.get("power_of_two")
            or a["element"]["type"] not in ("int", "int64")
            or a["element"]["min"] <= 0
        ):
            return []
        cost[a["length"]] = name
    if set(cost) != {b.h, b.w}:
        return []
    h, w = b.shapes(s)[0]
    if h + w > 7 or max(s.small_bounds(b.h)[1], s.small_bounds(b.w)[1]) > 8:
        return []
    rng = Random(seed ^ 0x280)

    def attach(x, randomize):
        for length, key in cost.items():
            lo, hi = s.small_bounds(key + "[$i]")
            x[key] = [rng.randint(lo, hi) if randomize else lo for _ in range(x[length])]
        return x

    # Strictly positive costs give a membership oracle for the unmodified
    # language. Retain exactly the adjacent pairs witnessed on accepted words.
    support = set()
    words = {}
    for length in range(max(2, h + w - 1), min(6, sum(max(b.shapes(s))))):
        shape = next(((i, j) for i, j in b.shapes(s) if i + j == length + 1), None)
        if not shape:
            continue
        for word in product(range(2), repeat=length):
            x = b.diagonal(word, *shape)
            pairs = tuple(2 * u + v for u, v in pairwise(word))
            ok = oracle.ask(attach(x, False)) == 0
            if ok:
                support.update(pairs)
            words[word] = pairs, ok
        if support and len(support) < 4:
            break
    if (
        not support
        or len(support) == 4
        or any(all(k in support for k in p) != ok for p, ok in words.values())
    ):
        return []
    pairs = tuple(d in support for d in range(4))
    models = [
        PathCost(b, cost[b.h], cost[b.w], (0, *flags), pairs)
        for flags in product(range(2), repeat=3)
        if any(flags)
    ]
    tests = (attach(obj, True) for obj in b.probes(s, seed))
    return identify(s, oracle, models, tests, log)


def infer_lattice(s, oracle, seed, log):
    if s.domain.counts:
        return infer_marked_route(s, oracle, seed, log)
    if s.kind == "vector" and s.output.get("offset", 0) < -1:
        return infer_bypasses(s, oracle, seed, log)
    if s.domain.constraints:
        from rectangles import infer_clear

        return infer_clear(s, oracle, seed, log)
    if s.shifted or s.domain.cases or s.kind not in ("int", "int64", "modular"):
        return []
    for k, a in s.fields.items():
        if a["type"] != "array" or a.get("offset") or a["element"]["type"] != "string":
            continue
        e = a["element"]
        b = Board(k, a["length"], e["length"], e["alphabet"])
        if (
            e.get("offset")
            or not b.alphabet.isascii()
            or not 2 <= len(b.alphabet) <= 6
            or any(
                s.fields[n]["min"] < 1 or not 2 <= s.small_bounds(n)[1] <= 16 or s.fields[n]["max"] >= 2**30
                for n in (b.h, b.w)
            )
        ):
            continue
        if keys := set(s.fields) - {k, b.h, b.w}:
            return actions(s, b, keys, oracle, seed, log)
        from rectangles import infer_cover

        if models := infer_cover(s, b, oracle, seed, log):
            return models
        if models := profiles(s, b, oracle, seed):
            return models
        models = paths(s, b, oracle, seed, log)
        models = consistent(s, oracle, models)
        models, _ = discriminate(s, oracle, models, b.probes(s, seed), audit=16)
        if models:
            log("grid", operator="path-sum", rank=len(models[0].series.output))
            return models
    return []


@dataclass(frozen=True)
class AvoidRanges(GridModel):
    """The jth answer deletes the jth window of the same ordered graph."""

    board: Board
    width: int
    prices: tuple
    bias: int
    missing: int
    arrival: bool
    maximum: bool

    def describe(self):
        return {"topology": "ordered graph", "operator": "all forbidden intervals", **asdict(self)}

    def evaluate(self, x):
        b = self.board
        n = x[b.h]
        answer = []
        better = max if self.maximum else min
        for start in range(1, n - self.width):
            d = [None] * n
            d[0] = self.bias
            for j in range(1, n):
                if start <= j < start + self.width:
                    continue
                for i in range(max(0, j - x[b.w]), j):
                    letter = x[b.field][j if self.arrival else i][j - i - 1]
                    cost = self.prices[b.alphabet.index(letter)]
                    if d[i] is not None and cost is not None:
                        z = d[i] + cost
                        d[j] = z if d[j] is None else better(d[j], z)
            answer.append(self.missing if d[-1] is None else d[-1])
        return answer

    def plans(self, s):
        b = self.board
        n, m = s.fields[b.h]["max"], s.fields[b.w]["max"]
        cost = max(abs(c) for c in self.prices if c is not None)
        if max(n, m) >= 1 << 29 or abs(self.missing) >= 1 << 60 or n * cost + abs(self.bias) >= 1 << 59:
            return
        yield Plan(
            "bypass",
            "O(N M²)",
            n * m * (14 + 2 * m),
            3 * n,
            s.input_bytes() + 65536 + 24 * n,
            "int64",
            ("one forward crossing of each forbidden interval",),
        )

    def cpp(self, plan):
        from contract import cpp_char

        b = self.board
        sentinel = "-(1LL<<61)" if self.maximum else "(1LL<<61)"
        op = "max" if self.maximum else "min"
        cost = "".join(
            f"price[{cpp_char(c)}]={v}LL;"
            for c, v in zip(b.alphabet, self.prices, strict=True)
            if v is not None
        )
        return f"""Answer solve(const Input& x){{
            constexpr long long none={sentinel};
            array<long long,256> price;
            price.fill(none);
            {cost}
            int n=x.{b.h},m=x.{b.w};
            auto cost=[&](int i,int j){{return price[(unsigned char)x.{b.field}[{"j" if self.arrival else "i"}][j-i-1]];}};
            // 始点からと終点までの最適値を前後から計算する。
            vector<long long> left(n,none),right(n,none);
            left[0]={self.bias}LL;
            right[n-1]=0;
            for(int i=0;i<n;++i)if(left[i]!=none){{
                for(int j=i+1;j<=min(n-1,i+m);++j)if(cost(i,j)!=none)
                    left[j]={op}(left[j],left[i]+cost(i,j));
            }}
            for(int j=n-1;j>=0;--j)if(right[j]!=none){{
                for(int i=max(0,j-m);i<j;++i)if(cost(i,j)!=none)
                    right[i]={op}(right[i],right[j]+cost(i,j));
            }}
            // 使用できない区間を一度の移動で飛び越える辺で、前後の経路をつなぐ。
            Answer ans(n-{self.width + 1},none);
            for(int i=0;i<n;++i)if(left[i]!=none){{
                for(int j=i+{self.width + 1};j<=min(n-1,i+m);++j){{
                    if(right[j]==none||cost(i,j)==none)continue;
                    long long v=left[i]+cost(i,j)+right[j];
                    for(int t=i;t<j-{self.width};++t)ans[t]={op}(ans[t],v);
                }}
            }}
            for(auto& v:ans)if(v==none)v={self.missing}LL;
            return ans;
        }}"""


def infer_bypasses(s, oracle, seed, log):
    from route_fold import valid

    width = -s.output.get("offset", 0) - 1
    if (
        width < 1
        or s.domain.cases
        or len(s.fields) != 3
        or s.output.get("modulus")
        or s.output.get("modulus_field")
    ):
        return []
    key = next((k for k, v in s.fields.items() if v["type"] == "array"), None)
    if not key:
        return []
    rows = s.fields[key]
    item = rows["element"]
    if item["type"] != "string" or rows.get("offset") or item.get("offset"):
        return []
    b = Board(key, rows["length"], item["length"], item["alphabet"])
    if (
        b.h != s.output["length"]
        or b.h == b.w
        or not b.alphabet.isascii()
        or not 2 <= len(b.alphabet) <= 6
        or not width + 4 <= s.small_bounds(b.h)[1] <= 32
        or not width + 1 <= s.small_bounds(b.w)[1] <= 16
    ):
        return []

    # One jump skipping exactly the gap reveals which symbols describe
    # actual edges. Extending the same route by one edge isolates its price.
    models = []
    for blank in b.alphabet:
        for arrival in (False, True):

            def isolated(c, extra, blank=blank, arrival=arrival):
                n = width + 2 + extra
                grid = [[blank] * (width + 1) for _ in range(n)]
                if c:
                    grid[width + 1 if arrival else 0][width] = c
                    if extra:
                        grid[n - 1 if arrival else n - 2][0] = c
                x = b.pack(list(map("".join, grid)))
                return oracle.ask(x)[0] if valid(s, x) else None

            miss = isolated(None, 0)
            if miss is None:
                continue
            prices = []
            biases = set()
            for c in b.alphabet:
                short = isolated(c, 0)
                if short == miss:
                    prices.append(None)
                    continue
                long = isolated(c, 1)
                if long is None:
                    break
                prices.append(long - short)
                biases.add(2 * short - long)
            if len(prices) == len(b.alphabet) and len(biases) == 1:
                bias = biases.pop()
                for maximum in (False, True):
                    model = AvoidRanges(b, width, tuple(prices), bias, miss, arrival, maximum)
                    if model not in models:
                        models.append(model)

    def probes():
        rng = Random(seed ^ 0x303C)
        for i in range(48):
            n = rng.randint(width + 4, s.small_bounds(b.h)[1])
            m = min(n - 1, s.small_bounds(b.w)[1])
            grid = ["".join(rng.choices(b.alphabet, k=m)) for _ in range(n)]
            if i < len(b.alphabet):
                grid = [b.alphabet[i] * m] * n
            x = b.pack(grid)
            if valid(s, x):
                yield x

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class MarkedRoute(GridModel):
    """Reduce a walk with one-time cell rewards to a budgeted subset order."""

    board: Board
    budget: str
    endpoints: tuple
    prizes: tuple
    cap: int
    base: int
    failure: int
    diagonal: bool

    def describe(self):
        return {"topology": "grid metric", "operator": "prize collecting route", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        b = self.board
        h, w = x[b.h], x[b.w]
        cells = "".join(x[b.field])
        start, end = map(cells.index, self.endpoints)
        gain = dict(zip(b.alphabet, self.prizes, strict=True))
        points = [v for v, c in enumerate(cells) if gain[c]]
        k = len(points)
        # Compute the metric on the small grid, then branch over
        # incomplete itineraries, with the return leg included.
        nodes = [*points, start, end]
        distances = []
        for src in nodes:
            q = [src]
            d = {src: 0}
            for v in q:
                i, j = divmod(v, w)
                for a, c in product((-1, 0, 1), repeat=2):
                    if a and c and not self.diagonal:
                        continue
                    if 0 <= i + a < h and 0 <= j + c < w:
                        u = v + a * w + c
                        if u not in d and gain[cells[u]] is not None:
                            q.append(u)
                            d[u] = d[v] + 1
            distances.append([d.get(v, 1 << 62) for v in nodes])

        @cache
        def cost(mask, last):
            if mask == 0:
                return distances[k][last]
            return min(cost(mask ^ (1 << i), i) + distances[i][last] for i in range(k) if mask >> i & 1)

        score = max(
            (
                self.base + sum(gain[cells[v]] for j, v in enumerate(points) if mask >> j & 1)
                for mask in range(1 << k)
                if cost(mask, k + 1) <= x[self.budget]
            ),
            default=self.failure,
        )
        cost.cache_clear()
        return score

    def plans(self, s):
        b = self.board
        cells = s.fields[b.h]["max"] * s.fields[b.w]["max"]
        k = self.cap
        size = 1 << k
        score = abs(self.base) + k * max(v or 0 for v in self.prizes)
        if (
            cells * (k + 2) >= 1 << 28
            or max(score, abs(self.failure)) >= 1 << (31 if s.kind == "int" else 61)
            or s.fields[self.budget]["max"] >= 1 << 59
        ):
            return
        work = (k + 2) * cells * (24 if self.diagonal else 13) + (k * (k - 1) + 4 * k + 3) * size
        yield Plan(
            "marked-route",
            "O(K H W + K² 2^K)",
            work,
            2 * cells + (k + 1) * size,
            65536 + s.input_bytes() + 16 * cells + 4 * (k + 2) * size + 8 * size,
            "int64",
            (
                "nonnegative once-only rewards",
                "symmetric unit walk",
            ),
        )

    def cpp(self, plan):
        from contract import cpp_char
        from route_fold import subset_routes

        b = self.board
        assign = "".join(
            f"gain[{cpp_char(c)}]={p if p is not None else -1}LL;"
            for c, p in zip(b.alphabet, self.prizes, strict=True)
        )
        a, z = map(cpp_char, self.endpoints)
        seeds = "for(int i=0;i<k;++i)dp[(1<<i)*k+i]=w[k][i];"

        def add(slot, edge):
            return f"if({edge}<inf){slot}=min({slot},v+{edge});"

        read = "if(w[last][k+1]<inf&&v+w[last][k+1]<=limit)ans=max(ans,score[s]);"
        return f"""Answer solve(const Input& x){{
            const int h=x.{b.h},width=x.{b.w};
            const long long limit=x.{self.budget};
            array<long long,256> gain{{}};
            {assign}
            auto cell=[&](int v){{return (unsigned char)x.{b.field}[v/width][v%width];}};
            int start=-1,goal=-1;
            vector<int> point;
            for(int v=0;v<h*width;++v){{
                if(cell(v)=={a})start=v;
                if(cell(v)=={z})goal=v;
                if(gain[cell(v)]>0)point.push_back(v);
            }}
            int k=point.size();
            point.push_back(start);
            point.push_back(goal);
            // 始点と得点のあるマスから幅優先探索し、必要な地点間の距離を求める。
            using V=int;
            constexpr int inf=1<<29;
            vector w(k+1,vector<int>(k+2));
            for(int p=0;p<=k;++p){{
                vector<int> dist(h*width,inf),queue{{point[p]}};
                dist[point[p]]=0;
                for(int t=0;t<ssize(queue);++t){{
                    int v=queue[t];
                    for(int di=-1;di<=1;++di)for(int dj=-1;dj<=1;++dj){{
                        {"if(!di&&!dj)continue;" if self.diagonal else "if(abs(di)+abs(dj)!=1)continue;"}
                        int i=v/width+di,j=v%width+dj;
                        if(i<0||i>=h||j<0||j>=width)continue;
                        int u=i*width+j;
                        if(gain[cell(u)]>=0&&dist[u]==inf){{
                            dist[u]=dist[v]+1;
                            queue.push_back(u);
                        }}
                    }}
                }}
                for(int t=0;t<k+2;++t)w[p][t]=dist[point[t]];
            }}
            if(w[k][k+1]==inf||w[k][k+1]>limit)return {self.failure}LL;
            long long ans={self.base}LL;
            vector<long long> score(1<<k,ans);
            for(unsigned mask=1;mask<score.size();++mask)
                score[mask]=score[mask&(mask-1)]+gain[cell(point[countr_zero(mask)])];
            {subset_routes("inf", seeds, add, read=read)}
            return ans;
        }}"""


def infer_marked_route(s, oracle, seed, log):
    from route_fold import valid

    if s.kind not in ("int", "int64") or len(s.domain.counts) != 1 or s.domain.cases:
        return []
    key, limits = next(iter(s.domain.counts.items()))
    item, axes = s.domain.count_shape(key)
    if len(axes) != 2 or axes[0] == axes[1] or len(s.fields) != 4:
        return []
    b = Board(key, *axes, item["alphabet"])
    budget = next(iter(s.fields.keys() - {key, *axes}))
    terminals = tuple(c for c, (l, h) in limits.items() if l == h == 1)
    if (
        len(terminals) != 2
        or s.fields[budget]["type"] not in ("int", "int64")
        or s.small_bounds(budget)[0] != 1
        or s.small_bounds(budget)[1] < 3
        or s.small_bounds(b.h)[0] != 1
        or s.small_bounds(b.w)[0] != 1
        or min(s.small_bounds(k)[1] for k in axes) < 2
        or max(s.small_bounds(k)[1] for k in axes) < 3
        or any(l for c, (l, h) in limits.items() if c not in terminals)
    ):
        return []
    a, z = terminals

    def line(word, t):
        grid = [word] if s.small_bounds(b.w)[1] >= len(word) else list(word)
        x = {**b.pack(grid), budget: t}
        return oracle.ask(x) if valid(s, x) else None

    base = line(a + z, 1)
    empty = next((c for c in b.alphabet if c not in terminals and limits.get(c, (0, 1))[1]), "")
    if base is None or not empty:
        return []
    failure = line(a + empty + z, 1)
    if failure is None or failure == base:
        return []
    prizes = []
    cap = 0
    for c in b.alphabet:
        if c in terminals or limits.get(c, (0, 1))[1] == 0:
            prizes.append(0)
            continue
        y = line(a + c + z, 2)
        if y is None or y != failure and y < base:
            return []
        prizes.append(None if y == failure else y - base)
        if prizes[-1]:
            if c not in limits:
                return []
            cap += limits[c][1]
    if not 1 <= cap <= 19:
        return []
    models = [
        MarkedRoute(b, budget, terminals, tuple(prizes), cap, base, failure, diag) for diag in (False, True)
    ]

    def probes():
        for c in sorted(set(b.alphabet) - limits.keys()):
            x = {**b.pack([a + c, c + z]), budget: 1}
            if valid(s, x):
                yield x
        rng = Random(seed ^ 0x71BA)
        for i in range(24):
            yield s.draw(rng, i + 2, size=2 + i % 3)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class LatticeActions:
    axes: tuple
    menu: str
    on: str
    moves: tuple
    missing: int

    def describe(self):
        return {
            "topology": "integer lattice",
            "operator": "additive actions",
            "minor_bound": self.delta(),
            **asdict(self),
        }

    def delta(self):
        # In two dimensions the primitive dependence of a minimal dependent
        # set has coefficients bounded by the largest minor of order 1 or 2.
        return max(max(abs(a), abs(b), abs(a * d - b * c)) for a, b in self.moves for c, d in self.moves)

    def evaluate(self, x):
        # Short queries only. Expand all walks by distance, independently of
        # the integer optimization used for the submission.
        target = tuple(x[k] for k in self.axes)
        actions = [m for m, flag in zip(self.moves, x[self.menu], strict=True) if flag == self.on]
        if target == (0, 0):
            return 0
        if not actions:
            return self.missing
        limit = max(map(abs, target)) + 2 * self.delta()
        visited = front = {(0, 0)}
        depth = 0
        while front:
            depth += 1
            front = {
                (u + a, v + b) for u, v in front for a, b in actions if max(abs(u + a), abs(v + b)) <= limit
            } - visited
            if target in front:
                return depth
            visited = visited | front
        return self.missing

    def bounded_evaluate(self, x):
        if all(abs(x[k]) <= 12 for k in self.axes):
            return self.evaluate(x)

    def plans(self, s):
        n = len(self.moves)
        r = self.delta()
        cap = max(abs(s.fields[k][b]) for k in self.axes for b in ("min", "max"))
        times = (s.domain.cases or {"max": 1})["max"]
        if cap >= 2**50 or r > 16 or r**n > 1_000_000:
            return
        yield Plan(
            "minor-enumeration",
            "O(T D^M M^2)",
            times * r**n * (n * (n + 1) // 2 + n),
            4 * n,
            s.input_bytes() + 65536 + 128 * times,
            "int64",
            (
                "nonnegative move multiplicities",
                "unit step costs",
            ),
        )

    def cpp(self, plan):
        values = ", ".join("{" + str(a) + ", " + str(b) + "}" for a, b in self.moves)
        return f"""
        Answer solve(const Input& x){{
            using Point=pair<long long,long long>;
            constexpr Point step[]={{{values}}};
            constexpr int d={self.delta()};
            vector<Point> v;
            int ways=1;
            for(int i=0;i<(int)size(step);i++)if(x.{self.menu}[i]=={json.dumps(self.on)}[0]){{
                v.push_back(step[i]);
                ways*=d;
            }}
            long long ans=LLONG_MAX;
            // 最小回数の解のうち、使用回数の列が辞書順最小のものを考える。
            // d 回以上使う移動に一次従属な組があると、整数関係を足し引きして改善できる。
            for(int code=0;code<ways;code++){{
                int bits=code,used=0;
                long long a=x.{self.axes[0]},b=x.{self.axes[1]};
                for(auto [u,w]:v){{
                    int k=bits%d;
                    bits/=d;
                    used+=k;
                    a-=k*u;
                    b-=k*w;
                }}
                if(!a&&!b)ans=min(ans,(long long)used);
                // 残りの移動は高々二方向。整数かつ非負の解だけを採用する。
                for(int i=0;i<(int)v.size();i++){{
                    auto [u,w]=v[i];
                    if(a*w==b*u){{
                        long long k=u?a/u:b/w;
                        if(k>=0&&u*k==a&&w*k==b)ans=min(ans,used+k);
                    }}
                    for(int j=0;j<i;j++){{
                        auto [p,q]=v[j];
                        long long det=u*q-w*p;
                        if(!det)continue;
                        long long l=a*q-b*p,r=u*b-w*a;
                        if(l%det||r%det||l/det<0||r/det<0)continue;
                        ans=min(ans,used+l/det+r/det);
                    }}
                }}
            }}
            return ans==LLONG_MAX?{self.missing}LL:ans;
        }}
        """


def infer_lattice_actions(s, oracle, seed, log):
    if s.kind != "int64" or s.domain.constraints or s.shifted or len(s.lengths) != 1 or len(s.fields) != 4:
        return []
    (n,) = s.lengths
    cols = [k for k, v in s.fields.items() if v["type"] == "string" and v.get("implicit_length")]
    if len(cols) != 1:
        return []
    key = cols[0]
    alphabet = s.fields[key]["alphabet"]
    length = s.fields[n]["max"]
    axes = tuple(k for k in s.fields if k not in (n, key))
    if (
        not 2 <= length <= 12
        or s.fields[n]["min"] != length
        or len(alphabet) != 2
        or any(
            s.fields[k]["type"] not in ("int", "int64")
            or s.small_bounds(k)[0] > -2
            or s.small_bounds(k)[1] < 2
            or max(map(abs, s.small_bounds(k))) > 32
            for k in axes
        )
    ):
        return []

    def obj(a, b, word):
        return {n: length, key: word, axes[0]: a, axes[1]: b}

    for off, on in (alphabet, alphabet[::-1]):
        empty = off * length
        missing = oracle.ask(obj(1, 0, empty))
        if not -(2**60) < missing < 0 or oracle.ask(obj(0, 0, empty)) != 0:
            continue
        moves = []
        radius = min(3, *[min(-s.small_bounds(k)[0], s.small_bounds(k)[1]) for k in axes])
        points = sorted(product(range(-radius, radius + 1), repeat=2), key=lambda p: max(map(abs, p)))
        for i in range(length):
            word = off * i + on + off * (length - i - 1)
            step = next(((a, b) for a, b in points if (a or b) and oracle.ask(obj(a, b, word)) == 1), None)
            if not step:
                break
            moves.append(step)
        if len(moves) != length:
            continue
        model = LatticeActions(axes, key, on, tuple(moves), missing)
        if not list(model.plans(s)):
            continue
        rng = Random(seed)
        probes = [
            obj(rng.randint(-2, 2), rng.randint(-2, 2), "".join(rng.choices(alphabet, k=length)))
            for _ in range(50)
        ]
        if pool := identify(s, oracle, [model], probes, log):
            return pool
    return []


@dataclass(frozen=True)
class PathHistogram(GridModel):
    board: Board
    rewards: str
    down: int
    right: int
    include_start: bool

    def describe(self):
        return dict(topology="square grid", operator="path support histogram", **asdict(self))

    def evaluate(self, x):
        # Explicit bitsets of reachable totals, independent of interval compression.
        n = x[self.board.h]
        row = [0] * n
        row[0] = 1
        counts = [0] * (2 * n - 1 + int(self.include_start))
        for i, line in enumerate(x[self.board.field][:: self.down]):
            for j, c in enumerate(line[:: self.right]):
                if j:
                    row[j] |= row[j - 1]
                if (i or j or self.include_start) and c in self.rewards:
                    row[j] <<= 1
                mask = row[j]
                while mask:
                    counts[(mask & -mask).bit_length() - 1] += 1
                    mask &= mask - 1
        return counts

    def plans(self, s):
        n = s.fields[self.board.h]["max"]
        if n >= 1 << 29 or n * n >= 1 << 63:
            return
        yield Plan(
            "path-histogram",
            "O(N²)",
            n * n * (8 + len(self.rewards)),
            4 * n + 1,
            s.input_bytes() + 48 * n + 65536,
            "int64",
            (
                "each cell has a binary reward and all cells are passable",
                "paths are monotone from one corner and may stop anywhere",
            ),
        )

    def cpp(self, plan):
        from contract import cpp_char

        i = "n-1-i" if self.down < 0 else "i"
        j = "n-1-j" if self.right < 0 else "j"
        test = "||".join("c==" + cpp_char(c) for c in self.rewards)
        if not self.include_start:
            test = f"(i||j)&&({test})"
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.board.h};
            vector<int> low(n),high(n);
            Answer diff(2*n+{int(self.include_start)});
            for(int i=0;i<n;++i){{
                for(int j=0;j<n;++j){{
                    if(j){{
                        low[j]=i?min(low[j],low[j-1]):low[j-1];
                        high[j]=max(high[j],high[j-1]);
                    }}
                    char c=x.{self.board.field}[{i}][{j}];
                    int gain={test};
                    low[j]+=gain;
                    high[j]+=gain;
                    // 隣り合う二歩を入れ替えると和の変化は高々 1。区間内の全ての値が実現する。
                    ++diff[low[j]];
                    --diff[high[j]+1];
                }}
            }}
            // 到達可能な区間を差分で足した後、各値を実現できるマス数に戻す。
            diff.pop_back();
            partial_sum(diff.begin(),diff.end(),diff.begin());
            return diff;
        }}"""


def infer_histogram(s, oracle, seed, log):
    from identify import identify, valid_probe

    n = s.output["length"]
    if (
        s.kind != "vector"
        or s.domain.cases
        or len(s.fields) != 2
        or n not in s.fields
        or set(s.output) - {"length", "scale", "type", "offset", "line"}
        or s.output.get("scale") != 2
        or s.output.get("offset", 0) not in (-1, 0)
        or any(r["kind"] != "cell" for r in s.domain.constraints)
        or s.fields[n]["min"] < 1
        or not 3 <= s.small_bounds(n)[1] <= 16
    ):
        return []
    key = next(k for k in s.fields if k != n)
    f = s.fields[key]
    e = f.get("element", {})
    if (
        f.get("length") != n
        or e.get("type") != "string"
        or e.get("length") != n
        or not e["alphabet"].isascii()
        or not 2 <= len(e["alphabet"]) <= 5
        or any(
            flag in a
            for a in (e, f)
            for flag in ("scale", "offset", "power_base", "power_of_two", "add_length")
        )
    ):
        return []
    b = Board(key, n, n, e["alphabet"])
    models = []
    for mask in range(1, (1 << len(b.alphabet)) - 1):
        rewards = "".join(c for j, c in enumerate(b.alphabet) if mask >> j & 1)
        for down, right in product((1, -1), repeat=2):
            models.append(PathHistogram(b, rewards, down, right, not s.output.get("offset")))

    def probes():
        for x in b.probes(s, seed):
            if pin := s.domain.pins.get(key):
                s.domain.pin(x, pin)
            if valid_probe(s, x):
                yield x

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class StairPaths:
    n: str
    m: str
    points: str
    axes: tuple
    extra: tuple
    mod: int

    def describe(self):
        return dict(topology="lattice paths", operator="periodic frontier", **asdict(self))

    def evaluate(self, x):
        n = x[self.n]
        a, b = self.axes
        obstacles = {(e[a], e[b]) for e in x[self.points]}
        row = [0] * (n + 1)
        row[1] = 1
        for i in range(1, n + 1):
            for j in range(1, min(n, i + self.extra[(i - 1) % len(self.extra)]) + 1):
                row[j] = 0 if (i, j) in obstacles else (row[j] + row[j - 1]) % self.mod
        return row[n]

    def bounded_evaluate(self, x):
        if x[self.n] <= 200:
            return self.evaluate(x)

    def plans(self, s):
        from functools import cache

        n, m = (s.fields[k]["max"] for k in (self.n, self.m))
        d = len(self.extra)
        width = 1 << (2 * ((n + d - 1) // d)).bit_length()
        if (
            2 * n + max(self.extra) >= self.mod
            or n >= 1 << 26
            or m >= 1 << 26
            or (n > 64 and (self.mod - 1) % width)
        ):
            return

        @cache
        def work(size):
            if size <= 1:
                return 0
            a = size // 2
            l = (a + d - 1) // d
            r = (size - a + d - 1) // d
            k = l + r - 1
            w = 1 << (l + k - 2).bit_length()
            if size <= 64:
                cross = a * (size - a)
            elif min(l, k) <= 60:
                cross = d * d * l * k
            else:
                cross = d * d * w * (3 * (w.bit_length() - 1) + 4) // 2
            return work(a) + work(size - a) + cross

        cells = 8 * n + 16 * width + 16 * m
        yield Plan(
            "stair-paths",
            "O(D N log² N + M N + M²)",
            work(n) + 3 * (m + 1) * (m + n + 1) + 10 * n,
            cells,
            s.input_bytes() + 4 * cells + 65536,
            "modint",
            ("nondecreasing periodic frontier", "right and down steps", "blocked cells"),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        return Template(Path(__file__).with_name("stair_paths.cpp.in").read_text()).substitute(
            MOD=self.mod,
            N=self.n,
            POINTS=self.points,
            X=self.axes[0],
            Y=self.axes[1],
            D=len(self.extra),
            DELTA=", ".join(map(str, self.extra)),
        )


def infer_stairs(s, oracle, seed, log):
    from choices import columns, ref
    from series_product import prime

    if (
        s.kind != "modular"
        or s.missing is not None
        or s.domain.cases
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or s.shifted
        or len(s.domain.constraints) != 2
    ):
        return []
    (m,) = s.lengths
    c = columns(s, m)
    if len(c) != 2 or any(not col.attr or col.minimum != 1 for col in c):
        return []
    a = c[0].array
    n = next(k for k in s.fields if k not in (a, m))
    p = s.output["modulus"]
    if (
        s.fields[n]["type"] not in ("int", "int64")
        or s.fields[n]["min"] < 1
        or not prime(p)
        or s.small_bounds(m)[0] != 0
        or not 2 <= s.small_bounds(m)[1] <= 100
        or s.small_bounds(n)[0] > 6
        or not 7 <= s.small_bounds(n)[1] <= 60
        or p <= 3000000
    ):
        return []
    for col in c:
        if {"kind": "bound", "left": ref(col).replace("$i", "*"), "right": n} not in s.domain.constraints:
            return []
    size = min(12, s.small_bounds(n)[1], *(s.small_bounds(ref(col))[1] for col in c))
    if size < 7 or any(s.small_bounds(ref(col))[0] != 1 for col in c):
        return []

    def observe(i, j):
        return oracle.ask({n: size, m: 1, a: [{c[0].attr: i, c[1].attr: j}]})

    full = oracle.ask({n: size, m: 0, a: []})
    if not 0 < full < comb(2 * size - 2, size - 1) or observe(1, 1) or observe(size, size):
        return []
    # At this scale the number of unrestricted paths is below the
    # modulus. A cell is on some path iff deleting it changes the answer.
    flip = observe(1, size) != full
    if (observe(size, 1) != full) == flip:
        return []
    bounds = []
    for i in range(1, size + 1):
        lo, hi = i, size + 1
        while lo + 1 < hi:
            j = (lo + hi) // 2
            if (observe(j, i) if flip else observe(i, j)) == full:
                hi = j
            else:
                lo = j
        bounds.append(lo)
    exact = [b - i for i, b in enumerate(bounds, 1) if b < size]
    axes = tuple(col.attr for col in (c[::-1] if flip else c))
    rng = Random(seed)
    for d in range(1, len(exact) // 2 + 1):
        delta = tuple(exact[:d])
        if any(delta[(i + 1) % d] + 1 < delta[i] for i in range(d)) or any(
            min(size, i + delta[(i - 1) % d]) != b for i, b in enumerate(bounds, 1)
        ):
            continue
        model = StairPaths(n, m, a, axes, delta, p)
        return identify(s, oracle, [model], (s.draw(rng, i) for i in range(16)), log)
    return []


@dataclass(frozen=True)
class PermutationPaths:
    length: str
    array: str
    base: int
    hole: int
    margins: tuple
    flip: bool
    factor: int
    mod: int

    def describe(self):
        return {"topology": "permutation completion", "operator": "monotone path product", **asdict(self)}

    def evaluate(self, x):
        from itertools import permutations

        n = x[self.length]
        a = x[self.array]
        free = sorted(set(range(self.base, self.base + n)) - set(a))
        top, bottom, left, right = self.margins
        h, w = n + top + bottom, n + left + right
        ans = 0
        for perm in permutations(free):
            remaining = iter(perm)
            pos = [(next(remaining) if v == self.hole else v) - self.base for v in a]
            dp = [1] + [0] * (w - 1)
            for i in range(h):
                hit = -1
                if top <= i < top + n:
                    c = pos[i - top]
                    hit = left + (n - 1 - c if self.flip else c)
                for j in range(w):
                    if j:
                        dp[j] += dp[j - 1]
                    if j == hit:
                        dp[j] *= self.factor
            ans += dp[-1]
        return ans % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        a, b, c, d = self.margins
        cells = (n + c + d + 1) * (n + 1) * 2
        yield Plan(
            "permutation-paths",
            "O(N^3)",
            (n + 1) * (n + a + b) * (n + c + d) * 21,
            cells,
            s.input_bytes() + cells * 4 + 65536,
            "modint",
            (
                "the result sums over all bijective completions",
                "each path receives a constant factor per visited permutation entry",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path

        return (
            Path(__file__)
            .with_name("permutation_paths.cpp.in")
            .read_text()
            .replace("@MOD", str(self.mod))
            .replace("@N", self.length)
            .replace("@A", self.array)
            .replace("@BASE", str(self.base))
            .replace("@MISSING", str(self.hole))
            .replace("@MARGINS", ", ".join(map(str, self.margins)))
            .replace("@FACTOR", str(self.factor))
            .replace("@COL", "n-1-c" if self.flip else "c")
        )


def infer_permutation_paths(s, oracle, seed, log):
    from itertools import permutations

    from series_product import prime

    p = s.output.get("modulus", 0)
    if (
        s.domain.cases
        or s.kind != "modular"
        or s.missing is not None
        or len(s.fields) != 2
        or len(s.domain.constraints) != 1
        or not 13 < p < 1 << 31
        or not prime(p)
    ):
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "partial_permutation":
        return []
    a = rule["array"]
    n = s.fields[a]["length"]
    lo, hi = s.small_bounds(n)
    if lo != 1 or not 4 <= hi <= 8:
        return []
    base, hole = rule["base"], rule["missing"]

    def point(row):
        return {n: len(row), a: list(row)}

    # With one fixed entry split the path count into paths through it
    # and paths avoiding it. This identifies even a large modular factor.
    y = oracle.ask(point([base]))
    models = []
    for margins in product(range(3), repeat=4):
        t, b, l, r = margins
        all_paths = comb(t + b + l + r, t + b)
        via = comb(t + l, l) * comb(b + r, r)
        factor = (1 + (y - all_paths) * pow(via, -1, p)) % p
        if factor == 1:
            continue
        for flip in (False, True):
            models.append(PermutationPaths(n, a, base, hole, margins, flip, factor, p))

    # Test the board geometry on complete permutations before the
    # factorially more expensive checks with hidden entries.
    for size in (2, 3, 4):
        for order in permutations(range(base, base + size)):
            if len(models) < 2:
                break
            x = point(order)
            y = oracle.ask(x)
            models = [m for m in models if m.evaluate(x) == y]
    if len(models) != 1:
        return []

    def probes():
        for mask in range(1, 16):
            yield point([hole if mask >> j & 1 else base + v for j, v in enumerate((2, 0, 3, 1))])
        rng = Random(seed)
        for i in range(20):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)
