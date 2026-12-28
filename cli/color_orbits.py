"""Project position exchanges onto two colors and count target colorings by cycles."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path
from random import Random
from string import Template

from identify import consistent
from indexed import Plan


@dataclass(frozen=True)
class ColorOrbits:
    first: str
    second: str
    steps: str
    idle: int
    within: int
    aligned: int
    other: int
    mod: int

    def describe(self):
        return dict(operator="balanced binary coloring", **asdict(self))

    def evaluate(self, x):
        # Explicit state space at observation sizes. Positions in the top
        # row after reversing the moves must pick each original label once.
        p, q = x[self.first], x[self.second]
        n = len(p)
        labels = p + q
        moves = [(i, j, self.within) for i, j in combinations(range(n), 2)]
        moves += [(i, j + n, self.aligned if i == j else self.other) for i, j in product(range(n), repeat=2)]
        dp = {(1 << n) - 1: 1}
        for _ in range(x[self.steps]):
            nxt = defaultdict(int)
            for mask, v in dp.items():
                if self.idle:
                    nxt[mask] += v * self.idle
                for i, j, factor in moves:
                    if not factor:
                        continue
                    flip = (mask >> i ^ mask >> j) & 1
                    nxt[mask ^ (flip << i) ^ (flip << j)] += v * factor
            dp = {m: v % self.mod for m, v in nxt.items()}
        return (
            sum(v for m, v in dp.items() if len({c for i, c in enumerate(labels) if m >> i & 1}) == n)
            % self.mod
        )

    def bounded_evaluate(self, x):
        if len(x[self.first]) <= 6 and x[self.steps] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.first]["length"]]["max"]
        m = s.fields[self.steps]["max"]
        states = (n // 2 + 1) * ((n + 1) // 2 + 1)
        total = self.idle + self.within * n * (n - 1) // 2 + self.aligned * n + self.other * n * (n - 1)
        if (
            max(self.idle, self.within, self.aligned, self.other) >= 1 << 30
            or n > 5000
            or m >= 1 << 31
            or total >= 1 << 31
            or total * (self.mod - 1) >= 1 << 64
        ):
            return
        yield Plan(
            "color-orbits",
            "O(N²M + N³)",
            states * (m * (12 if self.other else 8) + 68) + n**3 * 4 // 3,
            26 * states,
            s.input_bytes() + 176 * states + 512 * n + 65536,
            "modint",
            ("uniform exchange weights", "paired labels", "one occurrence of each color per label"),
        )

    def cpp(self, plan):
        return Template(Path(__file__).with_name("color_orbits.cpp.in").read_text()).substitute(asdict(self))


def infer_color_orbits(s, oracle, seed, log):
    if s.kind != "modular" or s.domain.cases or len(s.fields) != 4 or len(s.domain.constraints) != 2:
        return []
    a, b = s.domain.constraints
    if a["kind"] != "permutation" or b["kind"] != "permutation" or a["base"] != b["base"]:
        return []
    p, q = a["array"], b["array"]
    n = s.fields[p]["length"]
    if n != s.fields[q]["length"]:
        return []
    (steps,) = s.fields.keys() - {p, q, n}
    if s.fields[steps]["type"] not in ("int", "int64"):
        return []
    low, high = s.small_bounds(n)
    start, stop = s.small_bounds(steps)
    if low != 1 or not 3 <= high <= 6 or start > 1 or not 2 <= stop <= 12:
        return []

    def sample(k, m, shift):
        x = list(range(a["base"], a["base"] + k))
        return {n: k, steps: m, p: x, q: x[shift:] + x[:shift]}

    # One exchange separates stationary, intra-row and two kinds of
    # inter-row moves. Shifted rows have no aligned equal pair.
    u, v, w = (oracle.ask(sample(k, 1, 0)) for k in (1, 2, 3))
    within = w - 2 * v + u
    aligned = v - u - within
    idle = u - aligned
    twice = oracle.ask(sample(2, 1, 1)) - idle - within
    if twice % 2 or min(idle, within, aligned, twice) < 0 or not (aligned or twice):
        return []
    model = ColorOrbits(p, q, steps, idle, within, aligned, twice // 2, s.output["modulus"])
    for k, m in product(range(2, high + 1), range(2, min(stop, 4) + 1)):
        for shift in (0, 1):
            x = sample(k, m, shift)
            if oracle.ask(x) != model.evaluate(x):
                return []
    rng = Random(seed)
    for i in range(14):
        oracle.ask(s.draw(rng, i + 2))
    result = consistent(s, oracle, [model])
    if result:
        log("color-orbits", **model.describe())
    return result
