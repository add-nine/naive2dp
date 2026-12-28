"""Infer directed transport costs and eliminate the count axis of a spacing constraint."""

from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class Spacing:
    length: str
    word: str
    prices: str
    mark: str
    distance: int
    left: tuple
    right: tuple

    def describe(self):
        return {"topology": "transport on a line", "operator": "separated positions", **asdict(self)}

    def evaluate(self, x):
        # The kth particle is matched to the kth target. Check the inferred
        # costs using last target positions, independently of the slope DP.
        n = x[self.length]

        def prefix(coeff):
            a, b = coeff
            t = [0]
            for v in x[self.prices]:
                t.append(t[-1] + a * v + b)
            return t

        l, r = prefix(self.left), prefix(self.right)
        ans = 0
        best = [0] * n
        for i, s in enumerate(x[self.word]):
            if s != self.mark:
                continue
            prev = best
            best = []
            for j in range(n):
                cost = (l[i] - l[j] if j < i else r[j] - r[i]) + prev[j]
                best.append(min(best[-1], cost) if best else cost)
            ans = best[-1]
            best = [1 << 62] * self.distance + best
        return ans

    def bounded_evaluate(self, x):
        if x[self.length] <= 96:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        total = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        f = s.fields[self.prices]["element"]
        costs = [a * f[t] + b for a, b in (self.left, self.right) for t in ("min", "max")]
        if (
            min(costs) <= 0
            or n >= 1 << 28
            or n * n * max(costs) >= 1 << 61
            or max(abs(v) for row in (self.left, self.right) for v in row) >= 1 << 40
            or any(abs(a * f[t]) >= 1 << 61 for a, b in (self.left, self.right) for t in ("min", "max"))
        ):
            return
        yield Plan(
            "spacing-jumps",
            "O(N log^2 N) expected",
            total * (36 + n.bit_length() ** 2),
            2 * n + 1,
            s.input_bytes() + 128 * n + 65536,
            "int64",
            (
                "particles move without passing each other",
                "the cost of crossing an edge is affine in its price in each direction",
                "the target positions obey one minimum distance",
            ),
        )

    def cpp(self, plan):
        from contract import cpp_char
        from linear_fit import linear_cpp

        def fee(p):
            return linear_cpp(p, [f"1LL*x.{self.prices}[i]", "1"])

        return (
            Path(__file__)
            .with_name("spacing.cpp.in")
            .read_text()
            .replace("@N", self.length)
            .replace("@GAP", str(self.distance))
            .replace("@S", self.word)
            .replace("@MARK", cpp_char(self.mark))
            .replace("@LEFT", fee(self.left))
            .replace("@RIGHT", fee(self.right))
        )


def infer_spacing(s, oracle, seed, log):
    if s.kind != "int64" or s.missing is not None or len(s.fields) != 3 or len(s.lengths) != 1:
        return []
    if len(s.domain.count_divisors) != 1 or any(
        t["kind"] not in ("frequency", "sum") for t in s.domain.constraints
    ):
        return []
    (((word, mark), cap),) = s.domain.count_divisors.items()
    (n,) = s.lengths
    (prices,) = s.fields.keys() - {word, n}
    f = s.fields[prices]
    text = s.fields[word]
    if (
        len(text["alphabet"]) != 2
        or text.get("scale", 1) != 1
        or f.get("type") != "array"
        or f.get("length") != n
        or f.get("offset") != -1
        or f.keys() - {"length", "element", "type", "offset"}
        or f["element"]["type"] not in ("int", "int64")
        or not 2 <= cap <= 16
    ):
        return []
    lo, hi = s.small_bounds(n)
    low, high = s.small_bounds(prices + "[$i]")
    other = next(c for c in text["alphabet"] if c != mark)
    size = max(lo, cap + 1)
    if not size <= hi <= 64 or high <= low:
        return []

    def point(i, j, v):
        w = [other] * size
        w[i] = w[j] = mark
        return {n: size, word: "".join(w), prices: [v] * (size - 1)}

    # Increase the gap until movement ceases. At one unit below this
    # gap a pinned endpoint forces a single crossing in the other direction.
    gap = next((j for j in range(1, cap + 1) if oracle.ask(point(0, j, low)) == 0), None)
    if not gap or gap == 1:
        return []

    def measure(i, j):
        y = oracle.ask(point(i, j, low))
        slope = oracle.ask(point(i, j, low + 1)) - y
        return slope, y - slope * low

    candidate = Spacing(n, word, prices, mark, gap, measure(size - gap, size - 1), measure(0, gap - 1))
    if not any(candidate.plans(s)):
        return []

    def probes():
        rng = Random(seed)
        for i in range(1, gap + 1):
            yield point(size - 1 - i, size - 1, high)
            yield point(0, i, high)
        for i in range(28):
            yield s.draw(rng, i)

    return identify(s, oracle, [candidate], probes(), log)
