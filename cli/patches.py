"""Recover local disjoint placements from scalar probes or uniquely tagged cells."""

from dataclasses import asdict, dataclass
from functools import lru_cache, reduce
from itertools import permutations, product
from operator import xor

from identify import consistent, identify
from indexed import Plan
from state_summary import samples
from walks import repeat_cpp


def patterns():
    # Every nonempty subset of a two-by-two window, up to translation.
    # Bits are column-major. A canonical pattern touches the top and left.
    return tuple(m for m in range(1, 16) if m & 3 and m & 5)


def cells(mask):
    return tuple((j % 2, j // 2) for j in range(4) if mask >> j & 1)


def shifts(mask, h, w):
    shape = cells(mask)
    for i in range(h - max(u for u, v in shape)):
        for j in range(w - max(v for u, v in shape)):
            yield sum(1 << (i + u + h * (j + v)) for u, v in shape)


def possible(h, w, tiles):
    return [p for mask in tiles for p in shifts(mask, h, w)]


@lru_cache(maxsize=4096)
def covers(h, w, tiles):
    """Enumerate placements in full boards, without frontier compression."""
    all_cells = (1 << (h * w)) - 1
    edges = possible(h, w, tiles)
    by_cell = [[p for p in edges if p >> i & 1] for i in range(h * w)]
    memo = {0: 1}

    def count(mask):
        if mask not in memo:
            i = (mask & -mask).bit_length() - 1
            memo[mask] = sum(count(mask ^ p) for p in by_cell[i] if p & mask == p)
        return memo[mask]

    return count(all_cells)


@dataclass(frozen=True)
class Tiling:
    height: str
    width: str
    tiles: tuple
    mod: int = 0
    field: str = ""

    def describe(self):
        return {"topology": "local placements", "shapes": [cells(p) for p in self.tiles], **asdict(self)}

    def evaluate(self, x):
        h, w = x[self.height], x[self.width]
        if self.mod:
            return covers(h, w, self.tiles) % self.mod
        vals = [x[self.field][i][j] for j in range(w) for i in range(h)]
        reachable = {0}
        for p in possible(h, w, self.tiles):
            reachable.update([m | p for m in reachable if not m & p])
        return max(reduce(xor, (v for j, v in enumerate(vals) if not m >> j & 1), 0) for m in reachable)

    def bounded_evaluate(self, x):
        if x[self.height] * x[self.width] <= 16:
            return self.evaluate(x)

    def plans(self, s):
        if self.mod:
            h = s.fields[self.height]["max"]
            n = 1 << h
            steps = s.fields[self.width]["max"]
            # In the first column there is one way to anchor each shape
            # at the first unoccupied cell.
            work = n * (len(self.tiles) + 1) ** h
            cells = 3 * n * n + 8 * h
            yield Plan(
                "strip-power",
                "O(8^H log W + 2^H (1+D)^H)",
                work + 4 * n**3 * steps.bit_length(),
                cells,
                8 * cells + 65536,
                "modint",
                ("all placements are translates of the inferred patterns",),
            )
        else:
            m = s.domain.constraints[0]["max"]
            yield Plan(
                "covered-subsets",
                "O(2^(HW) D)",
                (6 + len(self.tiles) * 3) * (1 << m),
                2 << m,
                (9 << m) + s.input_bytes() + 65536,
                "int64",
            )

    def cpp(self, plan):
        w = "2" if self.mod else "w"
        setup = f"""
            const int h=x.{self.height};
            // 各形を平行移動し、最初に覆うマスで分類する。
            vector<vector<unsigned>> place(h*{w});
            for(int mask:{{{", ".join(map(str, self.tiles))}}}){{
                for(int j=0;j+bool(mask&12)<{w};++j)for(int i=0;i+bool(mask&10)<h;++i){{
                    unsigned bits=0;
                    for(int b=0;b<4;++b)if(mask>>b&1)bits|=1u<<(i+b%2+h*(j+b/2));
                    int pos=countr_zero(bits);
                    place[pos].push_back(bits);
                }}
            }}"""
        if self.mod:
            return f"""#include <atcoder/modint>
            Answer solve(const Input& x){{
                using V=atcoder::static_modint<{self.mod}>;
                {setup}
                const int n=1<<h;
                long long steps=x.{self.width};
                const V zero=0;
                vector<V> dp(n); dp[0]=1;
                auto combine=plus<V>{{}};
                auto extend=multiplies<V>{{}};
                // 今の列を埋めた時点で、次の列にはみ出した部分だけを引き継ぐ。
                auto edges=[&](auto emit){{
                    for(int from=0;from<n;++from){{
                        auto fill=[&](auto&& self,unsigned used)->void{{
                            int i=countr_one(used);
                            if(i>=h){{emit(from,used>>h,1);return;}}
                            for(auto p:place[i])if(!(p&used))self(self,used|p);
                        }};
                        fill(fill,from);
                    }}
                }};
                {repeat_cpp(True)}
                return dp[0].val();
            }}"""
        return f"""Answer solve(const Input& x){{
            const int w=x.{self.width};
            {setup}
            // 同じ集合を覆う配置は、残ったマスの排他的論理和も等しい。
            int size=1<<(h*w);
            vector<char> can(size);
            vector<long long> score(size);
            can[0]=true;
            for(auto& row:x.{self.field})for(long long v:row)score[0]^=v;
            long long ans=score[0];
            for(unsigned s=1;s<size;++s){{
                int i=countr_zero(s);
                score[s]=score[s&(s-1)]^x.{self.field}[i%h][i/h];
                for(auto p:place[i])if((s&p)==p&&can[s^p]){{
                    can[s]=true;
                    ans=max(ans,score[s]);
                    break;
                }}
            }}
            return ans;
        }}"""


def infer_strip(s, oracle, log):
    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or len(s.fields) != 2
        or any(f["type"] not in ("int", "int64") or f["min"] != 1 for f in s.fields.values())
    ):
        return []
    layout = next(
        ((h, w) for h, w in permutations(s.fields) if s.fields[h]["max"] <= 7 and s.fields[w]["max"] > 32),
        None,
    )
    if not layout:
        return []
    h, w = layout
    a, b = s.small_bounds(h)
    c, d = s.small_bounds(w)
    shapes = sorted(
        (u * v, u, v) for u in range(a, min(b, 5) + 1) for v in range(c, min(d, 6) + 1) if u * v <= 16
    )
    if not (c == 1 and a <= 2 and len(shapes) >= 8 and b * d <= 20):
        return []
    p = s.output["modulus"]
    # Start at the thinnest strip. These counts determine which
    # one-column shapes are available before exploring wider ones.
    options = patterns()
    pool = [
        Tiling(h, w, tuple(m for j, m in enumerate(options) if mask >> j & 1), p)
        for mask in range(1, 1 << len(options))
    ]
    for _, u, v in shapes[:-1]:
        x = {h: u, w: v}
        oracle.budget.remaining()
        groups = {}
        for model in pool:
            groups.setdefault(model.evaluate(x), []).append(model)
        if len(groups) > 1:
            pool = groups.get(oracle.ask(x), [])
        if not pool:
            return []
        if len(pool) == 1:
            model = pool[0]
            if not consistent(s, oracle, pool):
                return []
            log("strip", operators=model.tiles)
            return pool
    return []


def infer_exclusions(s, oracle, seed, log, board):
    h, w, key = board.height, board.width, board.field
    rules = s.domain.constraints
    if (
        s.kind != "int64"
        or set(s.fields) != {h, w, key}
        or len(rules) != 1
        or rules[0]["kind"] != "product_bound"
        or set(rules[0]["terms"]) != {h, w}
        or not 6 <= rules[0]["max"] <= 22
        or h == w
        or any(s.small_bounds(v)[0] > 2 or not 3 <= s.small_bounds(v)[1] <= 6 for v in (h, w))
    ):
        return []
    lo, hi = s.small_bounds(key + "[$i]")
    if lo != 0 or hi < 63:
        return []
    # Use one independent bit per cell. Changing the tag of a single
    # uncovered cell makes precisely the requested complement attain 2^6-1.
    tiles = []
    reachable = {0}
    for mask in sorted(patterns(), key=int.bit_count):
        if mask in reachable:
            continue
        witness = board.board(2, 3, 0)
        rows = witness[key]
        for i in range(6):
            rows[i % 2][i // 2] = 1 << i
        rows[0][2] ^= mask
        if not s.domain.legal(witness) or not s.within_small(witness):
            return []
        if oracle.ask(witness) == 63:
            tiles.append(mask)
            for p in shifts(mask, 2, 3):
                reachable.update([m | p for m in reachable if not m & p])
    if not tiles:
        return []
    model = Tiling(h, w, tuple(tiles), field=key)
    return identify(s, oracle, [model], samples(s, seed), log)


NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def neighborhoods(grid):
    h, w = len(grid), len(grid[0])
    for i, j in product(range(h), range(w)):
        seen = 0
        for d, (a, b) in enumerate(NEIGHBORS):
            if 0 <= i + a < h and 0 <= j + b < w:
                seen |= 1 << (2 * d + (grid[i + a][j + b] ^ grid[i][j]))
        yield seen


@dataclass(frozen=True)
class LineCover:
    field: str
    height: str
    width: str
    clause: int
    transpose: bool
    cost: int
    failure: int

    def describe(self):
        return {"topology": "local constraint", "operator": "line actions", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field]
        best = None
        for flips in range(1 << x[self.width if self.transpose else self.height]):
            b = [
                [v ^ (flips >> (j if self.transpose else i) & 1) for j, v in enumerate(row)]
                for i, row in enumerate(a)
            ]
            if all(mask & self.clause for mask in neighborhoods(b)):
                count = flips.bit_count()
                best = count if best is None else min(best, count)
        return best * self.cost if best is not None else self.failure

    def plans(self, s):
        h, w = (s.fields[k]["max"] for k in (self.height, self.width))
        if max(h, w) * self.cost < 2**60 and abs(self.failure) < 2**60:
            yield Plan(
                "local-lines", "O(H W)", h * w * 8 * (2 + self.clause.bit_count()), 8, s.input_bytes() + 4096
            )

    def cpp(self, plan):
        h, w = (self.width, self.height) if self.transpose else (self.height, self.width)
        terms = []
        for d, (a, b) in enumerate(NEIGHBORS):
            if self.transpose:
                a, b = b, a
            guard = {-1: "i>0", 1: "i+1<h", 0: "j>0" if b < 0 else "j+1<w"}[a]
            for parity in (0, 1):
                if self.clause >> (2 * d + parity) & 1:
                    label = {-1: "prev", 1: "next", 0: "cur"}[a]
                    terms.append(
                        f"({guard} && ((value(i{a:+d},j{b:+d})^{label}){'!=' if parity else '=='}v))"
                    )
        return f"""Answer solve(const Input& x){{
            const int h=x.{h},w=x.{w};
            auto value=[&](int i,int j){{return x.{self.field}{"[j][i]" if self.transpose else "[i][j]"};}};
            // 真ん中の行は両隣の操作が決まった時点で検査できる。
            auto valid=[&](int i,int prev,int cur,int next){{
                for(int j=0;j<w;++j){{
                    int v=value(i,j)^cur;
                    if(!({"||".join(terms)}))return false;
                }}
                return true;
            }};
            constexpr long long inf=1LL<<61;
            array<long long,4> dp={{0,{self.cost},inf,inf}};
            for(int i=0;i<h;++i){{
                array<long long,4> to;
                to.fill(inf);
                for(int s=0;s<4;++s)for(int next=0;next<=(i+1<h);++next){{
                    if(dp[s]==inf||!valid(i,s>>1,s&1,next))continue;
                    int dest=2*(s&1)+next;
                    to[dest]=min(to[dest],dp[s]+{self.cost}LL*next);
                }}
                dp=to;
            }}
            auto best=*min_element(dp.begin(),dp.end());
            return best==inf?{self.failure}LL:best;
        }}"""


def infer_lines(s, oracle, seed, log, board):
    from random import Random

    from identify import discriminate

    h, w, key = board.height, board.width, board.field
    item = s.fields[key]["element"]
    if (
        s.kind != "int64"
        or set(s.fields) != {h, w, key}
        or h == w
        or item["min"] != 0
        or item["max"] != 1
        or s.small_bounds(key + "[$i]") != (0, 1)
        or any(s.small_bounds(k)[0] > 2 or not 3 <= s.small_bounds(k)[1] <= 7 for k in (h, w))
    ):
        return []

    def case(r, c, mask):
        x = board.board(r, c, 0)
        x[key] = [[(mask >> (i * c + j)) & 1 for j in range(c)] for i in range(r)]
        return x

    # With positive costs a zero response is a membership query for
    # the local language, independently of the allowed transformations.
    live = list(range(1, 256))
    positives = []
    missing = set()
    rng = Random(seed ^ 0x29B77)
    tests = [case(2, 2, i) for i in range(8)]
    tests.extend(
        case(r, c, u) for r, c in ((2, 3), (3, 2), (3, 3)) for u in rng.sample(range(1 << (r * c - 1)), 16)
    )
    for x in tests:
        labels = set(neighborhoods(x[key]))
        if len(live) == 1 and missing and positives:
            break
        y = oracle.ask(x)
        if y < 0:
            missing.add(y)
        elif y > 0:
            positives.append(y)
        live = [clause for clause in live if all(v & clause for v in labels) == (y == 0)]
        if not live or len(missing) > 1:
            return []
    if not positives or not missing:
        return []
    pool = [
        LineCover(key, h, w, c, d, min(positives), next(iter(missing))) for c in live for d in (True, False)
    ]
    pool = consistent(s, oracle, pool)
    pool, _ = discriminate(s, oracle, pool, samples(s, seed, 48), audit=8)
    if len(pool) != 1:
        return []
    log("local-lines", clause=pool[0].clause, transpose=pool[0].transpose)
    return pool
