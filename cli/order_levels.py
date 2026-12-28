"""Learn how successive levels order their child blocks, then pack a separation tree."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
from itertools import combinations, pairwise, permutations, product
from pathlib import Path
from random import Random

from identify import identify, valid_probe
from indexed import Plan


@dataclass(frozen=True)
class OrderedLevels:
    word: str
    order: str
    descending: str
    bottom_first: bool
    padding: int
    radix: int

    def describe(self):
        return dict(topology="ordered blocks", operator="aligned child packing", **asdict(self))

    def evaluate(self, x):
        # Small independent interval DP over every possible partition into
        # children. The linear-size separation tree is only used in production.
        word, p = x[self.word], x[self.order]
        n = len(p)
        signs = [int(c == self.descending) for c in word[:: 1 if self.bottom_first else -1]]
        if self.padding >= 0:
            signs.extend([self.padding] * n)
        levels = [[], []]
        for i, r in enumerate(signs, 1):
            levels[r].append(i)
        inf = len(signs) + 1
        height = {(i, i + 1): 0 for i in range(n)}
        for size in range(2, n + 1):
            for l in range(n - size + 1):
                r = l + size
                best = inf
                if max(p[l:r]) - min(p[l:r]) == size - 1:
                    for parts in range(2, min(size, self.radix) + 1):
                        for cuts in combinations(range(l + 1, r), parts - 1):
                            blocks = list(pairwise((l, *cuts, r)))
                            h = max(height[b] for b in blocks)
                            if h >= best:
                                continue
                            sign = int(p[l] > p[r - 1])
                            if any((p[i] > p[j]) != sign for i, j in blocks[:-1]):
                                continue
                            j = bisect_right(levels[sign], h)
                            if j < len(levels[sign]):
                                best = min(best, levels[sign][j])
                height[l, r] = best
        return int(height[0, n] < inf)

    def bounded_evaluate(self, x):
        if len(x[self.order]) <= 12 and len(x[self.word]) <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.order]["length"]]["max"]
        m = s.fields[s.fields[self.word]["length"]]["max"]
        if n + m >= 1 << 28:
            return
        yield Plan(
            "ordered-levels",
            "O(N log(N+M) + M)",
            n * (48 + 4 * (n + m).bit_length()) + 4 * m,
            16 * n + 3 * m,
            s.input_bytes() + 160 * n + 16 * m + 65536,
            "int",
            ("each level has one orientation", "equal branching at all levels", "unused branches allowed"),
        )

    def cpp(self, plan):
        return (
            Path(__file__)
            .with_name("order_levels.cpp.in")
            .read_text()
            .replace("@ORDER", self.order)
            .replace("@WORD", self.word)
            .replace("@DIGIT", str(ord(self.descending)))
            .replace("@INDEX", "i" if self.bottom_first else "m-1-i")
            .replace("@RADIX", str(self.radix))
            .replace(
                "@PAD",
                f"for(int i=1;i<=n;++i)levels[{self.padding}].push_back(m+i);" if self.padding >= 0 else "",
            )
        )


def infer_levels(s, oracle, seed, log):
    if s.kind != "bool" or len(s.fields) != 4 or len(s.derived) != 1 or s.domain.bounds.order:
        return []
    rules = [t for t in s.domain.constraints if t["kind"] == "permutation"]
    if len(rules) != 1 or any(
        t["kind"] not in ("permutation", "letter", "sum", "string_total") for t in s.domain.constraints
    ):
        return []
    p = rules[0]["array"]
    n = s.fields[p]["length"]
    base = rules[0]["base"]
    length, word = next(iter(s.derived.items()))
    letters = s.fields[word]["alphabet"]
    if (
        len(letters) != 2
        or not letters.isascii()
        or not 4 <= s.small_bounds(n)[1] <= 10
        or not 2 <= s.small_bounds(length)[1] <= 16
        or {word, length, p, n} != set(s.fields)
    ):
        return []
    models = [
        OrderedLevels(word, p, *config) for config in product(letters, (False, True), (-1, 0, 1), (2, 3, 4))
    ]

    def probes():
        rng = Random(seed)
        for size in range(2, min(6, s.small_bounds(n)[1]) + 1):
            orders = list(permutations(range(base, base + size)))
            rng.shuffle(orders)
            words = [
                "".join(w)
                for h in range(1, min(4, s.small_bounds(length)[1]) + 1)
                for w in product(letters, repeat=h)
            ]
            for perm in orders[:36]:
                for w in words:
                    x = {p: list(perm), n: size, length: len(w), word: w}
                    if valid_probe(s, x):
                        yield x

    return identify(s, oracle, models, probes(), log, audit=8)
