"""Infer equations on a bijection and a readout of supported labels at each coordinate."""

import random
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path

from assignments import Relation
from identify import observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


def attributes(mask):
    if not mask:
        return (1, 0, 0, 0, 0, 0, 0)
    low, high, count = (mask & -mask).bit_length(), mask.bit_length(), mask.bit_count()
    total = sum(i + 1 for i in range(high) if mask >> i & 1)
    return (1, int(count == 1), low if count == 1 else 0, count, low, high, total)


TERMS = ("1", "fixed", "value", "count", "low", "high", "total")


@dataclass(frozen=True)
class Support:
    relation: Relation
    weights: tuple

    def describe(self):
        return {
            "topology": "exact_cover",
            "relation": asdict(self.relation),
            "coefficients": dict(zip(TERMS, self.weights, strict=True)),
        }

    def evaluate(self, x):
        masks = self.relation.project(x) or [0] * x[self.relation.size]
        return [sum(a * b for a, b in zip(attributes(mask), self.weights, strict=True)) for mask in masks]

    def plans(self, schema):
        rel = self.relation
        n = schema.fields[rel.size]["max"]
        m = schema.fields[schema.fields[rel.array]["length"]]["max"]
        bounds = (1, 1, n, n, n, n, n * (n + 1) // 2)
        if sum(abs(a) * b for a, b in zip(self.weights, bounds, strict=True)) >= 2**63:
            return
        cells = 1 << n
        yield Plan(
            "cover",
            "O(N M + N² 2^N)",
            8 * n * m + 4 * n * n * cells,
            cells,
            cells + 128 * m + 256 * n * n,
            "bitmask",
        )

    def cpp(self, plan):
        rel = self.relation
        _, one, pinned, count, low, high, total = self.weights
        features = []
        if one or pinned:
            features.append("bool fixed = has_single_bit(mask);")
        if pinned or low:
            features.append("long long low = countr_zero(mask) + 1;")
        if pinned:
            features.append("long long value = fixed ? low : 0;")
        if count:
            features.append("long long count = popcount(mask);")
        if high:
            features.append("long long high = bit_width(mask);")
        if total:
            features.append("long long total = 0; for(unsigned s=mask;s;s&=s-1) total += countr_zero(s) + 1;")
        src = Path(__file__).with_name("assignment.cpp.in").read_text()
        for key, value in {
            "SIZE": rel.size,
            "ARRAY": rel.array,
            "LEFT": rel.left,
            "RIGHT": rel.right,
            "VALUE": rel.value,
            "REVERSE": "-c" if rel.op == "-" else "c",
            "NEXT": {"-": "y-c", "+": "c-y", "^": "y^c"}[rel.op],
            "EMPTY": str(self.weights[0]) + "LL",
            "FEATURES": "\n".join(features),
            "FORMULA": linear_cpp(self.weights, TERMS),
        }.items():
            src = src.replace("@" + key, value)
        return src


def hypotheses(schema):
    if schema.kind != "vector" or schema.shifted or "modulus" in schema.output or len(schema.fields) != 3:
        return
    n = schema.output["length"]
    if (
        n not in schema.fields
        or not 1 <= schema.fields[n]["min"] <= schema.fields[n]["max"] <= 18
        or schema.small_bounds(n)[1] > 10
    ):
        return
    for name, s in schema.fields.items():
        if s["type"] != "array" or s["length"] == n or s.get("offset"):
            continue
        attrs = s["element"].get("fields", {})
        if len(attrs) != 3 or any(
            col["type"] not in ("int", "int64") or max(abs(col["min"]), abs(col["max"])) > 2**60
            for col in attrs.values()
        ):
            continue
        if schema.domain.witness:
            yield schema.domain.witness.relation
            return
        for a, b, c in permutations(attrs):
            for op in ("-", "+", "^") if a < b else ("-",):
                yield Relation(n, name, a, b, c, op)


def probes(schema, rels, seed, rounds):
    # Construct short, correlated rows under competing hypotheses, even when
    # the user has declared only rectangular bounds. Never override restrictions.
    rng = random.Random(seed)
    array = rels[0].array
    size = rels[0].size
    length = schema.fields[array]["length"]
    lo, hi = schema.small_bounds(size)
    left, right = schema.small_bounds(length)
    if left > 16:
        return
    for i in range(rounds):
        n = min(hi, max(lo, 2 + i // 2)) if i < 10 else rng.randint(lo, hi)
        order = list(range(1, n + 1))
        if i:
            rng.shuffle(order)
        for rel in rels:
            rows = list(rel.rows(schema, n, order, False))
            rng.shuffle(rows)
            m = min(right, len(rows), max(left, 1 if i < 4 else 1 + i % 5))
            if m < left:
                continue
            x = {size: n, length: m, array: rows[:m]}
            if schema.domain.legal(x) and schema.within_small(x):
                yield x


def infer_support(schema, oracle, rels, log):
    if not rels:
        return []
    records = list(observations(schema, oracle))
    # A constant has no evidence about the meaning or orientation of any edge.
    if len({y for _, ys in records for y in ys}) < 2:
        return []
    found = []
    for rel in rels:

        def equations(rel=rel):
            for x, ys in records:
                oracle.budget.remaining()
                masks = rel.project(x) or [0] * x[rel.size]
                for mask, y in zip(masks, ys, strict=True):
                    yield attributes(mask), y

        weights = fit_integer(equations())
        if weights:
            found.append(Support(rel, weights))
    log("support", tried=len(rels), consistent=len(found), observations=len(records))
    return found
