"""Building blocks shared by additive constraints and pairwise exclusions."""

from dataclasses import dataclass

from choices import columns, make_rows, ref
from indexed import Algebra, Column, combine


@dataclass(frozen=True)
class Layout:
    length: str
    fields: tuple[Column, ...]
    parameters: tuple[str, ...]

    @classmethod
    def from_schema(cls, schema):
        if schema.kind not in ("int", "int64", "bool", "modular"):
            return None
        cols = columns(schema)
        if not 1 <= len(cols) <= 6:
            return None
        length = next(iter(schema.lengths))
        params = []
        for key, spec in schema.fields.items():
            if key == length or spec["type"] == "array":
                continue
            if spec["type"] not in ("int", "int64"):
                return None
            params.append(key)
        if len(params) <= 4 and schema.small_bounds(length)[1] <= 18:
            return cls(length, tuple(cols), tuple(params))
        return None

    def point(self, params, rows):
        return {self.length: len(rows), **params, **make_rows(self.fields, rows)}

    def field(self, key):
        return next(c for c in self.fields if ref(c) == key)


@dataclass(frozen=True)
class RowCost:
    """A rounded positive part of a sparse affine function of one row."""

    terms: tuple[tuple[int, Column], ...]
    bias: int
    divisor: int

    @property
    def maximum(self):
        return (
            max(0, self.bias + sum(k * (c.maximum if k > 0 else c.minimum) for k, c in self.terms))
            // self.divisor
        )

    def value(self, obj, i):
        return max(0, self.bias + sum(k * c.value(obj, i) for k, c in self.terms)) // self.divisor

    def cpp(self):
        expression = "".join(f"{k:+}LL*{c.cpp()}" for k, c in self.terms)
        return f"max(0LL,{self.bias}LL{expression})/{self.divisor}LL"


@dataclass(frozen=True)
class Objective:
    algebra: Algebra
    score: Column | RowCost | None = None
    modulus: int = 0
    complement: bool = False

    @property
    def optimize(self):
        return self.algebra in (Algebra.MIN, Algebra.MAX)

    @property
    def missing(self):
        return -1 if self.optimize else 0

    def weight(self, obj, i):
        return self.score.value(obj, i) if self.score else 1

    def merge(self, old, new):
        return combine(self.algebra, self.modulus, old, new)

    def safe(self, schema, n):
        bits = 31 if schema.kind == "int" else 63
        if self.algebra == Algebra.COUNT:
            return bool(self.modulus) or n < bits
        if self.optimize:
            return n * (self.score.maximum if self.score else 1) < 1 << bits
        return True

    def cpp_weight(self):
        return self.score.cpp() if self.score else "1LL"

    def cpp_merge(self, dest, value):
        if self.algebra == Algebra.REACH:
            return f"{dest}=1;"
        if self.algebra == Algebra.COUNT:
            mod = f"%{self.modulus}LL" if self.modulus else ""
            return f"{dest}=({dest}+({value})){mod};"
        op = "min" if self.algebra == Algebra.MIN else "max"
        return f"{dest}={dest}<0?({value}):{op}({dest},({value}));"


def objectives(layout, schema, pairs=False):
    if schema.kind == "bool":
        if not pairs:
            yield Objective(Algebra.REACH)
        return
    yield Objective(Algebra.COUNT, modulus=schema.output.get("modulus", 0))
    if schema.kind == "modular":
        return
    for score in (None, *layout.fields):
        if score and score.minimum < 0:
            continue
        yield Objective(Algebra.MAX, score)
        if pairs:
            yield Objective(Algebra.MAX, score, complement=True)
        else:
            yield Objective(Algebra.MIN, score)


def observations(schema, oracle):
    for key in sorted(oracle.observed.intersection(oracle.cache)):
        yield schema.parse(key), oracle.cache[key]


def learnable(schema, obj):
    return schema.within_small(obj) and schema.domain.legal(obj)
