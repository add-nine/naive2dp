"""Two representations sharing the same checks on domain and resource use."""

from dataclasses import dataclass
from math import isqrt


class Stop(Exception):
    def __init__(self, reason, detail):
        self.reason = reason
        super().__init__(detail)


@dataclass(frozen=True)
class Domain:
    alphabet: str
    modulus: int
    height: int
    width: int = 0

    def __post_init__(self):
        p = self.modulus
        if not (2 <= p <= 2_000_000_000) or any(p % i == 0 for i in range(2, isqrt(p) + 1)):
            raise Stop("Unsupported", "a prime modulus is required")
        if not 0 < len(set(self.alphabet)) == len(self.alphabet) <= 8 or self.height < 1 or self.width < 0:
            raise Stop("Unsupported", "expected a nonempty alphabet with at most eight letters")

    def legal(self, point):
        w, k = point
        return 1 <= len(w) <= self.height and 0 <= k <= self.width and all(c in self.alphabet for c in w)


@dataclass(frozen=True)
class Plan:
    layout: str
    operations: int
    bytes: int

    def check(self, memory, operations):
        if self.operations > operations or self.bytes > memory:
            raise Stop("ProductionTooLarge", f"estimated {self.operations} operations, {self.bytes} bytes")
        return self


@dataclass(frozen=True)
class Linear:
    """Coordinate j of a prefix w is the series f(w + suffix[j])."""

    modulus: int
    suffixes: tuple
    initial: dict
    edges: dict

    def plan(self, n, k):
        cells = len(self.suffixes) * (k + 1)
        count = max(map(len, self.edges.values()))
        return Plan(
            "two rows",
            n * (cells + count * (k + 1) + sum(map(len, self.edges.values()))),
            8 * cells + 2 * n + 4096,
        )

    def predict(self, point):
        w, k = point
        width = k + 1
        row = [0] * (width * len(self.suffixes))
        for j, d, value in self.initial[w[0]]:
            if d <= k:
                row[j * width + d] = value
        for letter in w[1:]:
            out = [0] * len(row)
            for i, j, d, value in self.edges[letter]:
                for r in range(width - d):
                    out[j * width + r + d] += row[i * width + r] * value
            row = [x % self.modulus for x in out]
        return row[k]


@dataclass(frozen=True)
class Recurrence:
    """An acyclic pure recurrence advancing exactly one input position."""

    argument: str
    length: str
    result: str
    parameters: tuple
    initial: tuple
    definition: str
    name: str
    calls: int

    @property
    def states(self):
        return 1 << len(self.parameters)

    def plan(self, n, input_bytes=0):
        # Demand traversal. Each child can suspend an invocation only once.
        cells = (n + 1) * self.states
        return Plan(
            "memoized DAG", cells * (1 + self.calls) ** 2, 24 * cells + 16 * (n + 1) + input_bytes + 4096
        )
