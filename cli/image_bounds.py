"""Recover an interval of increasing tuples from a finite image, then count its paths."""

from collections import deque
from dataclasses import asdict, dataclass
from itertools import combinations, product

from continuations import check
from experiments import image_observer, select
from history import matches_observations
from image_trace import collector, read_image
from indexed import Plan


def paths(n, lower, upper, mod=None):
    # The i-th chosen column must lie between the two observed frontiers.
    ways = [1] + [0] * len(lower)
    for v in range(1, n + 1):
        for i in range(min(v, len(lower)), max(1, len(lower) + v - n) - 1, -1):
            if lower[i - 1] <= v <= upper[i - 1]:
                ways[i] += ways[i - 1]
                if mod:
                    ways[i] %= mod
    return ways[-1]


def interval(rows, n, height, base):
    """Every point lies in the coordinate hull. Equal exact sizes rule out holes."""
    check(rows)
    for row in rows:
        check(len(row) == height and tuple(sorted(set(row))) == row)
        check(not row or (base <= row[0] and row[-1] < n + base))
    columns = list(zip(*rows, strict=True))
    lo, hi = (tuple(op(col) + 1 - base for col in columns) for op in (min, max))
    check(paths(n, lo, hi) == len(rows))
    return lo, hi


@dataclass(frozen=True)
class Boundary:
    # Grow the universe on one side, then erase an extremal selected rank.
    # The labels are birth times, reflected only at the end.
    grow_left: bool
    erase_left: bool

    def project(self, word, plus):
        active = deque()
        n = 0
        for step in word:
            if step == plus:
                n += 1
                active.append(n)
            elif self.grow_left == self.erase_left:
                active.pop()
            else:
                active.popleft()
        if self.grow_left:
            return tuple(n + 1 - v for v in reversed(active))
        return tuple(active)


@dataclass(frozen=True)
class SubsetInterval:
    size: str
    word: str
    plus: int
    lower: Boundary
    upper: Boundary
    mod: int

    def describe(self):
        return dict(topology="interval of increasing tuples", **asdict(self))

    def evaluate(self, x):
        lo, hi = (b.project(x[self.word], self.plus) for b in (self.lower, self.upper))
        return paths(x[self.size], lo, hi, self.mod)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        yield Plan(
            "subset-interval",
            "O(N + (K+1)(N-K+1))",
            4 * (n + 2) ** 2 + 12 * n,
            2 * n + 2,
            64 * (n + 1) + 65536,
            "modint",
            ("one interval without holes", "each boundary grows and erases at fixed ends"),
        )

    def cpp(self, plan):
        def args(b):
            return f"{str(b.grow_left).lower()}, {str(b.grow_left == b.erase_left).lower()}"

        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.size};
            // 追加された順に番号を振り、残った番号から各順位の境界を求める。
            auto boundary=[&](bool reflect, bool newest){{
                int t=0;
                deque<int> q;
                for(auto step:x.{self.word}){{
                    if(step=={self.plus}) q.push_back(++t);
                    else if(newest) q.pop_back();
                    else q.pop_front();
                }}
                if(reflect){{
                    reverse(q.begin(),q.end());
                    for(auto& v:q) v=n+1-v;
                }}
                return vector<int>(q.begin(),q.end());
            }};
            auto lo=boundary({args(self.lower)});
            auto hi=boundary({args(self.upper)});
            int k=lo.size();
            // v を i 番目に選ぶ。残りの列を埋められない状態は省く。
            vector<Mint> dp(k+1);
            dp[0]=1;
            for(int v=1;v<=n;++v){{
                for(int i=min(v,k);i>=max(1,k+v-n);--i){{
                    if(lo[i-1]<=v && v<=hi[i-1]) dp[i]+=dp[i-1];
                }}
            }}
            return dp[k].val();
        }}"""


def walks(a, b):
    for drops in combinations(range(a + b), b):
        if all(i >= 2 * j + 1 for j, i in enumerate(drops)):
            yield tuple(int(i in drops) for i in range(a + b))


@image_observer("subset_intervals")
def observe(s, oracle, source, measure, log):
    if s.kind != "modular" or s.function != "naive" or len(s.fields) != 3 or s.missing is not None:
        return []
    (rule,) = s.domain.structural
    n, d, w = (rule[k] for k in ("up", "down", "array"))
    plus = s.fields[w]["element"]["min"]

    def decode(x, lines, y, query):
        images = read_image(lines, 1, y, s.output["modulus"], allow_empty=True)
        query["elements"] = len(images)
        return [row for (row,) in images]

    probe = measure(collector(s, source, pair=False), decode)
    frontier = []
    for a in range(max(1, s.small_bounds(n)[0]), min(s.small_bounds(n)[1], 6) + 1):
        for b in range(s.small_bounds(d)[0], min(s.small_bounds(d)[1], a) + 1):
            for bits in walks(a, b):
                x = {n: a, d: b, w: [plus + i for i in bits]}
                if s.domain.legal(x):
                    frontier.append(x)
    # The no-erasure face determines the offset of the labels. Subsequent
    # queries discriminate between boundaries even for equal scalar counts.
    check(frontier)
    face = next(x for x in frontier if not x[d])
    rows = probe(face)
    check(len(rows) == 1 and len(rows[0]) == face[n])
    base = rows[0][0]
    boundaries = [Boundary(*sides) for sides in product((False, True), repeat=2)]
    live = [boundaries.copy(), boundaries.copy()]
    for _ in range(6):
        if all(len(c) == 1 for c in live):
            break
        x, split = select(
            frontier, lambda x: (any(len({b.project(x[w], plus) for b in side}) > 1 for side in live), 0)
        )
        check(split)
        frontier.remove(x)
        pair = interval(probe(x), x[n], x[n] - x[d], base)
        for i, target in enumerate(pair):
            live[i] = [b for b in live[i] if b.project(x[w], plus) == target]
            check(live[i])
    check(all(len(side) == 1 for side in live))
    lo, hi = (side[0] for side in live)
    model = SubsetInterval(n, w, plus, lo, hi, s.output["modulus"])
    # Confirm both corners on deeper, interleaved walks before scalar holdout.
    for x in sorted(
        frontier, key=lambda x: (len(x[w]), sum(a != b for a, b in zip(x[w], x[w][1:]))), reverse=True
    )[:6]:
        probe(x)
    for x, rows in probe.cache.values():
        bounds = interval(rows, x[n], x[n] - x[d], base)
        check(bounds == (lo.project(x[w], plus), hi.project(x[w], plus)))
    check(matches_observations(s, model, oracle))
    log("subset-interval", **model.describe())
    return [model]
