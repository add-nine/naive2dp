"""Infer a vertex contribution from histograms on unlabelled trees."""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from indexed import Plan


@dataclass(frozen=True)
class Neighborhood:
    field: str
    size: str
    base: int
    modulus: int
    combine: str
    table: tuple

    def evaluate(self, x):
        # Enumerate colorings here. The emitted implementation instead carries
        # only two bits across a cut and a generating function for the score.
        n = x[self.size]
        neighbors = [0] * n
        for a, b in x[self.field]:
            neighbors[a - self.base] |= 1 << (b - self.base)
            neighbors[b - self.base] |= 1 << (a - self.base)
        result = [0] * (n + 1)
        for colors in range(1 << n):
            score = 0
            for i, adj in enumerate(neighbors):
                active = colors & adj
                summary = int(bool(active)) if self.combine == "|" else active.bit_count() % 2
                score += self.table[2 * ((colors >> i) & 1) + summary]
            result[score] += 1
        return [v % self.modulus for v in result]

    def describe(self):
        return {"topology": "tree", "learner": "neighborhood", "finite_states": 4, **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.size]["max"]
        yield Plan("neighborhood", "O(N²)", 32 * n * n, 16 * n, 320 * n, "modular")

    def cpp(self, plan):
        src = Path(__file__).with_name("neighborhood.cpp.in").read_text()
        for k, v in {
            "FIELD": self.field,
            "SIZE": self.size,
            "BASE": str(self.base),
            "MOD": str(self.modulus),
            "OP": self.combine,
            "RULE": ", ".join(map(str, self.table)),
        }.items():
            src = src.replace("@" + k, v)
        return src


def neighborhoods(schema):
    out = schema.output
    if schema.kind != "vector" or out.get("offset") != 1 or "modulus" not in out:
        return
    for key, spec in schema.graphs.items():
        if (
            spec["type"] != "tree"
            or out["length"] != spec["vertices"]
            or schema.small_bounds(spec["vertices"])[1] > 12
        ):
            continue
        for op, table in product(("|", "^"), product((0, 1), repeat=4)):
            yield Neighborhood(key, spec["vertices"], spec.get("base", 1), out["modulus"], op, table)
