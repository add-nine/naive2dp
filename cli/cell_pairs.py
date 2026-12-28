"""Probe two marked cells. Separate point costs from a kernel of their displacement."""

from dataclasses import asdict, dataclass
from itertools import combinations
from math import comb, isqrt
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import fit_integer
from series_product import prime


@dataclass(frozen=True)
class Matrix:
    field: str
    height: str
    width: str

    def shape(self, s):
        return tuple(s.fields[k]["max"] for k in (self.height, self.width))

    def board(self, h, w, value):
        return {self.height: h, self.width: w, self.field: [[value] * w for _ in range(h)]}

    def pairs(self, x):
        cells = [(i, j, v) for i, row in enumerate(x[self.field]) for j, v in enumerate(row)]
        for (i, j, u), (r, c, v) in combinations(cells, 2):
            yield r - i, c - j, u, v


@dataclass(frozen=True)
class PairCost:
    board: Matrix
    parameter: str
    coeff: tuple
    maximize: bool

    def describe(self):
        return {"topology": "grid", "operator": "two-point cost", **asdict(self)}

    def evaluate(self, x):
        offset, scale, a, b, c, d = self.coeff
        t = x.get(self.parameter, 0)
        opt = max if self.maximize else min
        return offset + opt(
            scale * (u + v) + (a + c * t) * dr + (b + d * t) * abs(dc) for dr, dc, u, v in self.board.pairs(x)
        )

    def plans(self, s):
        h, w = self.board.shape(s)
        offset, scale, a, b, c, d = map(abs, self.coeff)

        def max_abs(spec):
            return max(abs(spec["min"]), abs(spec["max"]))

        lim = max_abs(s.fields[self.parameter]) if self.parameter else 0
        v = max_abs(s.fields[self.board.field]["element"])
        top = offset + 2 * scale * v + (a + c * lim) * h + (b + d * lim) * w
        if top >= 2 ** (31 if s.kind == "int" else 60) or max(map(abs, self.coeff)) >= 2**60:
            return
        yield Plan("cell-distance", "O(H W)", 19 * h * w, w, s.input_bytes() + 8 * w + 65536)

    def cpp(self, plan):
        g = self.board
        opt = "max" if self.maximize else "min"
        offset, scale, a, b, c, d = self.coeff

        def step(base, rate):
            return f"{base}LL+({rate}LL)*x.{self.parameter}" if rate else f"{base}LL"

        return f"""
        Answer solve(const Input& x){{
            constexpr long long empty={"-" if self.maximize else ""}(1LL<<61);
            const long long down={step(a, c)},side={step(b, d)};
            const int h=x.{g.height},w=x.{g.width};
            long long ans=empty;
            // 左右の向きを変えて走査し、各組を少なくとも一方で扱う。
            for(int dir:{{1,-1}}){{
                vector<long long> dp(w,empty);
                for(int i=0;i<h;++i)for(int j=dir==1?0:w-1;0<=j && j<w;j+=dir){{
                    long long best=empty,v={scale}LL*x.{g.field}[i][j];
                    if(i)best=dp[j]+down;
                    if(0<=j-dir && j-dir<w)best={opt}(best,dp[j-dir]+side);
                    // 同じマスを二度選ばないように、候補に加える前に答えを更新する。
                    if(best!=empty)ans={opt}(ans,best+v);
                    dp[j]={opt}(v,best);
                }}
            }}
            return ans+({offset}LL);
        }}"""


@dataclass(frozen=True)
class LabelPaths:
    board: Matrix
    reverse: bool
    mod: int
    vertical: int
    horizontal: int
    scale: int
    diagonal: int

    def describe(self):
        return {"topology": "grid", "operator": "equal endpoints", **asdict(self)}

    def evaluate(self, x):
        ans = x[self.board.height] * x[self.board.width] * self.diagonal
        for i, j, u, v in self.board.pairs(x):
            if u != v or (i and (-j if self.reverse else j) < 0):
                continue
            j = abs(j)
            ans += (
                self.scale
                * comb(i + j, i)
                * pow(self.vertical, i, self.mod)
                * pow(self.horizontal, j, self.mod)
            )
        return ans % self.mod

    def plans(self, s):
        h, w = self.board.shape(s)
        n = h * w
        if h + w >= self.mod or n >= 2**30:
            return
        # A label with t points costs O(min(t², H W)). Sum t over labels.
        yield Plan(
            "label-paths",
            "O(H W (sqrt(H W) + log(H W)))",
            n * (6 * (isqrt(n) + 1) + n.bit_length()),
            n + 4 * (h + w),
            s.input_bytes() + 112 * n + 24 * (h + w) + 65536,
            "modint",
        )

    def cpp(self, plan):
        b = self.board
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int h=x.{b.height},w=x.{b.width},n=h*w;
            auto label=[&](int i,int j){{return x.{b.field}[i][{"w-1-j" if self.reverse else "j"}];}};
            map<long long,vector<pair<int,int>>> groups;
            for(int i=0;i<h;++i)for(int j=0;j<w;++j)groups[label(i,j)].emplace_back(i,j);
            vector<Mint> fact(h+w,1),inv(h+w),down(h,1),side(w,1);
            for(int i=1;i<h+w;++i)fact[i]=fact[i-1]*i;
            inv.back()=fact.back().inv();
            for(int i=h+w-1;i>0;--i)inv[i-1]=inv[i]*i;
            for(int i=1;i<h;++i)down[i]=down[i-1]*{self.vertical};
            for(int j=1;j<w;++j)side[j]=side[j-1]*{self.horizontal};
            Mint ans=0;
            for(const auto& [value,points]:groups){{
                int t=points.size();
                if(1LL*t*t<=n){{
                    // 出現回数が少ない値は、両端を選んで経路の重みを直接求める。
                    for(int l=0;l<t;++l)for(int r=l+1;r<t;++r){{
                        int i=points[r].first-points[l].first,j=points[r].second-points[l].second;
                        if(j>=0)ans+=fact[i+j]*inv[i]*inv[j]*down[i]*side[j];
                    }}
                }}else{{
                    // 出現回数が多い値は、全ての始点からの寄与を同時に伝える。
                    vector<Mint> dp(w);
                    for(int i=0;i<h;++i)for(int j=0;j<w;++j){{
                        dp[j]*={self.vertical};
                        if(j)dp[j]+=dp[j-1]*{self.horizontal};
                        if(label(i,j)==value){{ans+=dp[j];dp[j]+=1;}}
                    }}
                }}
            }}
            return (ans*{self.scale}+Mint(n)*{self.diagonal}).val();
        }}"""


def label_weights(s, oracle, board, h, w, lo):
    mod = s.output["modulus"]
    if not prime(mod) or mod <= h * w * 2:
        return []

    def ask(*marks):
        x = board.board(h, w, lo)
        for i, j in marks:
            x[board.field][i][j] = lo + 1
        return oracle.ask(x)

    base = ask()

    def pair(first, last):
        # Each label-equality test involving just one marked cell cancels.
        return (ask(first, last) - ask(first) - ask(last) + base) * pow(2, -1, mod) % mod

    p = (0, 0)
    u, v = pair(p, (1, 0)), pair(p, (0, 1))
    if not u or not v:
        return []
    a = pair(p, (2, 0)) * pow(u, -1, mod) % mod
    b = pair(p, (0, 2)) * pow(v, -1, mod) % mod
    if not a or not b or u * b % mod != v * a % mod:
        return []
    weight = u * pow(a, -1, mod) % mod
    forward = pair(p, (1, 1))
    backward = pair((0, 1), (1, 0))
    if sorted([forward, backward]) != [0, 2 * a * b * weight % mod]:
        return []
    m = LabelPaths(board, bool(backward), mod, a, b, weight, 0)
    single = (base - m.evaluate(board.board(h, w, lo))) * pow(h * w, -1, mod) % mod
    return [LabelPaths(board, bool(backward), mod, a, b, weight, single)]


def extrema(s, oracle, board, h, w, lo, hi, key):
    trials = (0,)
    if key:
        l, r = s.small_bounds(key)
        if l >= r:
            return []
        trials = (l, l + 1)
    out = []
    for large in (False, True):
        mark, back = (hi, lo) if large else (lo, hi)
        equations = []
        for t in trials:
            for dr, dc, change in ((0, 1, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0), (1, 0, 1)):
                x = board.board(h, w, back)
                if key:
                    x[key] = t
                u = mark - change if large else mark + change
                x[board.field][0][0] = mark
                x[board.field][dr][dc] = u
                row = [1, mark + u, dr, dc]
                if key:
                    row.extend([dr * t, dc * t])
                equations.append((row, oracle.ask(x)))
        coeff = fit_integer(equations, unique=True)
        if coeff and coeff[1] and any(coeff[2:]):
            out.append(PairCost(board, key, tuple(coeff) if key else (*coeff, 0, 0), large))
    return out


def infer_cells(s, oracle, seed, log):
    if s.domain.cases or s.shifted or s.kind not in ("int", "int64", "modular"):
        return []
    tables = [(k, a) for k, a in s.fields.items() if a["type"] == "array"]
    if len(tables) != 1:
        return []
    k, a = tables[0]
    item = a["element"]
    if item["type"] != "row" or "length" not in item or item.get("upper") or item.get("positive_sum"):
        return []
    board = Matrix(k, a["length"], item["length"])
    if s.domain.constraints:
        from patches import infer_exclusions

        return infer_exclusions(s, oracle, seed, log, board)
    other = s.fields.keys() - {k, board.height, board.width}
    if len(other) > 1 or any(s.fields[key]["type"] not in ("int", "int64") for key in other):
        return []
    if any(
        s.fields[t]["min"] < 1 or not 3 <= s.small_bounds(t)[1] <= 12 for t in (board.height, board.width)
    ):
        return []
    h, w = (max(3, s.small_bounds(t)[0]) for t in (board.height, board.width))
    lo, hi = s.small_bounds(k + "[$i]")
    if lo == hi:
        return []
    if other:
        from rectangles import infer_extrema

        if models := infer_extrema(s, board, next(iter(other)), oracle, seed, log):
            return models
    if not other and item["min"] == 0 and item["max"] == 1:
        from patches import infer_lines

        if models := infer_lines(s, oracle, seed, log, board):
            return models
    if s.kind == "modular" and not other:
        models = label_weights(s, oracle, board, h, w, lo)
    elif (
        s.kind != "modular"
        and hi - lo >= 4
        and s.fields[board.height]["min"] * s.fields[board.width]["min"] > 1
    ):
        models = extrema(s, oracle, board, h, w, lo, hi, next(iter(other), ""))
    else:
        return []

    def tests():
        rng = Random(seed ^ 0x95B)
        for i in range(18):
            x = s.draw(rng, i + 2, size=3 + i % 5)
            if i % 2:
                for row in x[k]:
                    for j in range(len(row)):
                        row[j] = rng.randint(lo, min(hi, lo + 2))
            yield x

    return identify(s, oracle, models, tests(), log)
