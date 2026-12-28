"""Compile elementwise games on sets into linear combinations of independent choices."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import product
from math import prod
from operator import mod

from continuations import check
from experiments import image_observer
from game_values import instrument
from history import matches_observations
from indexed import Plan

MOVES = {
    "remainder": mod,
    "low bits": lambda x, m: x & (m - 1),
    "ceiling": lambda x, m: min(x, m - 1),
    "distance": lambda x, m: min(x % m, m - x % m),
}


def losing_sets(limit, transform, terminal, budget):
    """Sieve supports by legal moves in order of their image bound.

    At the start of step m the family is exact below m: no later move
    is legal there. A move available at max >= m maps every element to
    [0,m), so its losing images can be read from that same family.
    """
    # Zero-suppressed decision diagram, variable order from large to small.
    # Nodes 0 and 1 denote the empty family and the family containing {}.
    nodes = [(0, 0, 0), (0, 0, 0)]
    unique = {}

    def join(k, a, b):
        if not b:
            return a
        key = k, a, b
        if key not in unique:
            check(len(nodes) < 65000)
            unique[key] = len(nodes)
            nodes.append(key)
        return unique[key]

    def family(root, mask=0):
        if root == 1:
            yield mask
        elif root:
            k, a, b = nodes[root]
            yield from family(a, mask)
            yield from family(b, mask | 1 << (k - 1))

    full = 1
    root = int(not terminal)
    for k in range(1, limit + 1):
        root = join(k, root, full)
        full = join(k, full, full)
    visits = 0
    for m in range(1, limit + 1):
        budget.remaining()
        small = root
        while nodes[small][0] >= m:
            small = nodes[small][1]
        bad = set()
        live = {0}
        for mask in family(small):
            bad.add(mask)
            # Keep only partial images that might extend to a losing one.
            queue = [mask]
            while queue:
                sub = queue.pop()
                if sub not in live:
                    live.add(sub)
                    check(len(live) <= 65536)
                    bits = sub
                    while bits:
                        queue.append(sub ^ (bits & -bits))
                        bits &= bits - 1
        effects = [0] + [(1 << transform(i, m)) >> 1 for i in range(1, limit + 1)]

        @cache
        def sieve(u, image, m=m, bad=bad, live=live, effects=effects):
            nonlocal visits
            visits += 1
            check(visits <= 750000)
            k, a, b = nodes[u]
            if image < 0 and k < m:
                return u
            if u < 2:
                return int(u and image not in bad)
            if image >= 0 and image not in live:
                return u
            return join(k, sieve(a, image), sieve(b, max(0, image) | effects[k]))

        root = sieve(root, -1)
        sieve.cache_clear()
    masks = []
    for mask in family(root):
        check(len(masks) < 10000)
        masks.append(mask)
    return masks, len(nodes)


def expansion(masks, winning):
    # Exact support S = sum_{T subset S} (-1)^|S-T| [support subset T].
    # Merge the coefficients before embedding terms in the solver.
    weights = Counter()
    steps = 0
    for mask in masks:
        steps += 1 << mask.bit_count()
        check(steps <= 250000)
        t = mask
        while t:
            weights[t] += (-1 if (mask ^ t).bit_count() % 2 else 1) * (-1 if winning else 1)
            t = (t - 1) & mask
    return tuple(
        (w, tuple(i + 1 for i in range(t.bit_length()) if t >> i & 1)) for t, w in weights.items() if w
    )


@dataclass(frozen=True)
class SupportGame:
    field: str
    modulus: int
    move: str
    terminal: bool
    winning: bool
    terms: tuple
    nodes: int

    def describe(self):
        return {
            "topology": "elementwise support game",
            "move": self.move,
            "terminal": self.terminal,
            "winning": self.winning,
            "diagram_nodes": self.nodes,
            "terms": len(self.terms),
            "field": self.field,
        }

    def evaluate(self, x):
        a = x[self.field]
        y = prod(a) if self.winning else 0
        upper = min(a)
        for w, subset in self.terms:
            if subset[0] <= upper:
                y += w * prod(bisect_right(subset, v) for v in a)
        return y % self.modulus

    bounded_evaluate = evaluate

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        cells = max((len(t) + 1 for _, t in self.terms), default=0) * len(self.terms)
        if cells <= 14000 and self.terms:
            yield Plan(
                "support-game",
                "O(N × terms + support entries)",
                n * (len(self.terms) + n.bit_length() + 1) + cells,
                cells + n,
                s.input_bytes() + 65536 + 8 * (cells + n),
                "modint",
                (
                    "all moves affect each value independently",
                    "zero is inert and repetition is immaterial",
                    "moves 1 through the maximum are legal and reduce it strictly",
                ),
            )

    def cpp(self, plan):
        data = ",\n".join("{" + ", ".join(map(str, (w, *t))) + "}" for w, t in self.terms)
        width = 1 + max(len(t) for _, t in self.terms)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.modulus}>;
            auto a=x.{self.field};
            sort(a.begin(),a.end());
            Mint ans={int(self.winning)};
            {"for(int v:a)ans*=v;" if self.winning else ""}
            // 各行は包除の係数と、その後に選んでよい値を昇順に並べたもの。
            static constexpr int terms[][{width}]={{
                {data}
            }};
            // 上限順に走査し、各位置で選べる値の個数を掛ける。
            for(auto& row:terms){{
                Mint ways=row[0];
                int j=1;
                for(int v:a){{
                    while(j<{width}&&row[j]&&row[j]<=v)++j;
                    ways*=j-1;
                    if(j==1)break;
                }}
                ans+=ways;
            }}
            return ans.val();
        }}"""


@image_observer("support_game", optional_output=True)
def observe(s, oracle, source, measure, log):
    if (
        len(s.fields) != 2
        or len(s.lengths) != 1
        or s.domain.constraints
        or s.domain.cases
        or s.shifted
        or s.missing is not None
        or s.output["modulus"] >= 1 << 31
    ):
        return []
    n = next(iter(s.lengths))
    key = next(k for k in s.fields if k != n)
    f = s.fields[key]
    if f["type"] != "array" or f["element"]["type"] != "int" or f["element"]["min"] != 1:
        return []
    limit = f["element"]["max"]
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(key + "[$i]")
    check(a == lo == s.fields[n]["min"] == 1 and hi >= 2 and 6 <= b <= limit <= 256)
    code = instrument(s, source, "int")
    options = set(MOVES)

    def read(x, lines, y, query):
        roots = set()
        root = None
        edges = 0
        for line in lines:
            depth, *values = map(int, line.split())
            check(len(values) == x[n] and depth in (0, 1))
            if not depth:
                root = tuple(values)
                check(root not in roots)
                roots.add(root)
                i = 0
            else:
                check(root)
                i += 1
                edges += 1
                check(i <= max(root))
                options.intersection_update(
                    name for name in tuple(options) if [MOVES[name](v, i) for v in root] == values
                )
                check(options)
        check(roots == set(product(*(range(1, t + 1) for t in x[key]))) and edges)
        query.update(roots=len(roots), edges=edges)

    probe = measure(code, read)
    for values in ([min(12, b)], [min(b, 8), min(7, b)], [3] * min(4, hi)):
        probe({n: len(values), key: values})
    check(len(options) == 1)
    name = options.pop()

    def model(top, terminal, winning):
        masks, nodes = losing_sets(top, MOVES[name], terminal, oracle.budget)
        return SupportGame(
            key, s.output["modulus"], name, terminal, winning, expansion(masks, winning), nodes
        )

    choices = []
    for terminal, winning in product((True, False), repeat=2):
        m = model(min(b, 12), terminal, winning)
        if all(
            m.evaluate({key: t}) == oracle.ask({n: len(t), key: t})
            for t in ([1], [2], [6], [3, 4], [min(10, b), 6])
        ):
            choices.append((terminal, winning))
    check(len(choices) == 1)
    result = model(limit, *choices[0])
    check(matches_observations(s, result, oracle))
    log("support-game", **result.describe())
    return [result]
