"""Infer independent subproblems from mixed differences and shifted minors."""

from dataclasses import dataclass, replace
from itertools import chain, combinations, product
from math import gcd
from random import Random

from contract import Schema
from indexed import NoSchedule, Plan


@dataclass(frozen=True)
class Restriction:
    fields: tuple
    sign: int = 0

    def apply(self, x):
        part = {k: x[k] for k in self.fields}
        if self.sign:
            (key,) = self.fields
            keep = max if self.sign > 0 else min
            part[key] = [keep(0, v) for v in x[key]]
        return part

    def project(self, x):
        scalars = {k: v for k, v in x.items() if isinstance(v, int)}
        return {**scalars, **self.apply(x)}

    def schema(self, parent):
        keep = {k for k, v in parent.fields.items() if v["type"] in ("int", "int64")}
        keep.update(self.fields)
        fields = {k: v for k, v in parent.fields.items() if k in keep}
        small = {k: v for k, v in parent.small.items() if k.partition("[")[0] in keep}
        if self.sign:
            (key,) = self.fields
            element = dict(fields[key]["element"])
            element["min" if self.sign > 0 else "max"] = 0
            fields[key] = dict(fields[key], element=element)
            lo, hi = parent.small_bounds(key + "[$i]")
            small[key + "[*]"] = [0, hi] if self.sign > 0 else [lo, 0]
        layout = []
        for row in parent.data["input"]:
            refs = [r for r in row["read"] if r.partition("[")[0] in keep]
            if refs:
                layout.append(dict(row, read=refs))
        return Schema(dict(parent.data, fields=fields, input=layout, oracle={"small": small}))


@dataclass(frozen=True)
class Partition:
    length: str
    anchors: tuple
    left: Restriction
    right: Restriction
    modulus: int
    center: int | None = None

    def origin(self, x):
        n = x[self.length]
        return {
            **x,
            **{k: v * n if isinstance(v, str) else [v] * n for k, v in self.anchors},
        }

    def normalize(self, y):
        return y % self.modulus if self.modulus else y

    def orientations(self, oracle, probes):
        # For A=f(x,b0), B=f(a0,y), Y=f(a0,b0), test addition first.
        # A shifted product has (F-c)(Y-c)=(A-c)(B-c). The quadratic
        # terms cancel, so each mixed difference gives one linear equation.
        active = [False, False]
        offset = False
        center = None
        records = []
        informative = 0
        for x in probes:
            base = self.origin(x)
            y = oracle.ask(base)
            a = oracle.ask({**base, **self.left.apply(x)})
            b = oracle.ask({**base, **self.right.apply(x)})
            f = oracle.ask(x)
            offset |= y != 0
            active[0] |= a != y
            active[1] |= b != y
            delta = self.normalize(f + y - a - b)
            det = self.normalize(f * y - a * b)
            records.append((y, delta, det))
            if delta:
                if not self.modulus or self.left.sign:
                    return ()
                if center is None and gcd(delta, self.modulus) == 1:
                    center = det * pow(delta, -1, self.modulus) % self.modulus
                informative += 1
            if center is not None and (
                self.normalize(delta * center - det) or gcd(y - center, self.modulus) != 1
            ):
                return ()
        if not all(active):
            return ()
        split = self
        if informative:
            if (
                center is None
                or informative < 2
                or any(
                    self.normalize(d * center - e) or gcd(y - center, self.modulus) != 1
                    for y, d, e in records
                )
            ):
                return ()
            split = replace(self, center=center)
        if offset or informative:
            return (split, replace(split, left=self.right, right=self.left))
        return (split,)


def partitions(schema):
    if (
        schema.kind not in ("int", "int64", "modular")
        or schema.domain.cases
        or schema.shifted
        or schema.derived
        or len(schema.lengths) != 1
    ):
        return
    (n,) = schema.lengths
    anchors = {}
    for k, v in schema.fields.items():
        if v["type"] in ("int", "int64"):
            continue
        if v.get("offset") or v.get("length") != n:
            return
        if v["type"] == "string":
            anchors[k] = v["alphabet"][0]
        elif v["type"] == "array" and v["element"]["type"] in ("int", "int64"):
            lo, hi = schema.small_bounds(k + "[$i]")
            anchors[k] = min(hi, max(lo, 0))
        else:
            return
    if any(r["kind"] != "bound" or "[" in r["left"] or "[" in r["right"] for r in schema.domain.constraints):
        return
    mod = schema.output.get("modulus", 0)
    keys = tuple(anchors)
    if len(keys) == 1 and schema.fields[keys[0]]["type"] == "array":
        lo, hi = schema.small_bounds(keys[0] + "[$i]")
        if lo < 0 < hi:
            yield Partition(
                n,
                tuple(anchors.items()),
                Restriction(keys, 1),
                Restriction(keys, -1),
                mod,
            )
    # The first column fixes orientation. Each child has strictly fewer
    # columns, or a strictly smaller sign domain in the final split.
    if 2 <= len(keys) <= 4:
        for size in range(len(keys) - 1):
            for rest in combinations(keys[1:], size):
                left = (keys[0], *rest)
                right = tuple(k for k in keys if k not in left)
                yield Partition(
                    n,
                    tuple(anchors.items()),
                    Restriction(left),
                    Restriction(right),
                    mod,
                )


class UnsupportedView(Exception):
    pass


class ResponseView:
    """Separate projected observations; only root queries enter the disk cache."""

    def __init__(self, parent, partition, schema, subtract):
        self.parent, self.partition, self.schema = parent, partition, schema
        self.right = subtract
        # Only additive restrictions with the same baseline commute.
        # In a product the side being normalized and all ancestors matter.
        self.centered = subtract or getattr(parent, "centered", False)
        self.scope = getattr(parent, "scope", ())
        self.key = (partition.right if subtract else partition.left, self.centered, self.scope)
        if partition.center is not None:
            self.scope = (getattr(parent, "key", ()), partition, subtract)
            self.key = self.scope
        self.budget = parent.budget
        self.observed = set()
        self.cache = {}

    def ask(self, x):
        self.budget.remaining()
        if not self.schema.within_small(x) or not self.schema.domain.legal(x):
            raise UnsupportedView
        text = self.schema.encode(x)
        if text not in self.cache:
            base = self.partition.origin(x)
            y = self.parent.ask({**base, **x})
            c = self.partition.center
            if c is not None:
                y = self.partition.normalize(y - c)
                if self.right:
                    anchor = self.parent.ask(base) - c
                    mod = self.partition.modulus
                    if gcd(anchor, mod) != 1:
                        raise UnsupportedView
                    y = y * pow(anchor, -1, mod) % mod
            elif self.right:
                y = self.partition.normalize(y - self.parent.ask(base))
            bits = 31 if self.schema.kind == "int" else 63
            if not -(1 << bits) <= y < 1 << bits:
                raise UnsupportedView
            self.cache[text] = y
            self.observed.add(text)
        return self.cache[text]


@dataclass(frozen=True)
class Composition:
    partition: Partition
    # Each child is a complete, independently scheduled derivation.
    children: tuple

    def describe(self):
        parts = []
        for view, (model, plan) in zip(
            (self.partition.left, self.partition.right), self.children, strict=True
        ):
            parts.append(
                {
                    "fields": view.fields,
                    "sign": view.sign,
                    "schedule": plan.schedule,
                    "model": model.describe(),
                }
            )
        return {
            "topology": "additive" if self.partition.center is None else "shifted-product",
            "center": self.partition.center,
            "anchor": dict(self.partition.anchors),
            "parts": parts,
            "modulus": self.partition.modulus,
        }

    def evaluate(self, x):
        values = []
        for view, (model, _) in zip((self.partition.left, self.partition.right), self.children, strict=True):
            values.append(model.evaluate(view.project(x)))
        c = self.partition.center
        return self.partition.normalize(sum(values) if c is None else c + values[0] * values[1])

    def plans(self, schema):
        p, q = (plan for _, plan in self.children)
        n = schema.fields[self.partition.length]["max"]
        copy = bool(self.partition.left.sign)
        additive = self.partition.center is None
        condition = (
            "zero mixed differences on tested inputs"
            if additive
            else "shifted minors vanish on probes; training pivots are units"
        )
        yield Plan(
            "additive-composition" if additive else "product-composition",
            p.symbolic_operations + " + " + q.symbolic_operations + (" + O(N)" if copy else ""),
            p.operations + q.operations + 4 + (8 * n if copy else 0),
            max(p.live_cells, q.live_cells) + (n if copy else 0),
            schema.input_bytes() * (1 + int(copy)) + max(p.peak_bytes, q.peak_bytes),
            "int128",
            (condition, *p.assumptions, *q.assumptions),
        )

    def cpp(self, plan):
        includes = {}
        bodies = []
        calls = []
        for i, (model, child_plan) in enumerate(self.children):
            ns = f"part{i + 1}"
            body = []
            for line in model.cpp(child_plan).splitlines():
                if line.lstrip().startswith("#include"):
                    includes[line.strip()] = None
                else:
                    body.append(line)
            bodies.append("namespace " + ns + " {\n" + "\n".join(body) + "\n}")
            calls.append(ns + "::solve")
        a, b = calls
        comment = "基準値を一度だけ含め、二つの部分問題の答えを足す。"
        if self.partition.center is not None:
            comment = "二つの部分問題の答えを掛け合わせ、共通の定数を戻す。"
            evaluate = f"__int128 result=(__int128){a}(x)*{b}(x)+{self.partition.center};"
        elif self.partition.left.sign:
            (field,) = self.partition.left.fields
            positive, negative = calls if self.partition.left.sign > 0 else reversed(calls)
            evaluate = f"""
            // 正の部分と負の部分をそれぞれの部分問題に渡す。
            auto part=x;
            for(auto& v:part.{field}) if(v<0)v=0;
            __int128 result={positive}(part);
            for(size_t i=0;i<x.{field}.size();++i)part.{field}[i]=x.{field}[i]<0?x.{field}[i]:0;
            result+={negative}(part);
            """
        else:
            evaluate = f"__int128 result={a}(x); result+={b}(x);"
        reduce = f"result%={self.partition.modulus};" if self.partition.modulus else ""
        return (
            "\n".join([*includes, *bodies])
            + f"""
        Answer solve(const Input& x){{
            // {comment}
            {evaluate}
            {reduce}
            return static_cast<Answer>(result);
        }}
        """
        )


def combine(schema, oracle, partition, solve, witnesses):
    children = []
    for side in (partition.left, partition.right):
        child = side.schema(schema)
        view = ResponseView(oracle, partition, child, bool(children))
        examples = [side.project(x) for x in witnesses]
        for example in examples:
            view.ask(example)
        result = solve(child, view, examples)
        if not result:
            return None
        children.append(result[3])
    return [Composition(partition, pair) for pair in product(*children)]


def decompose(schema, oracle, seed, solve, log, witnesses):
    for partition in partitions(schema):
        rng = Random(seed ^ 0xBE31)
        trials = (schema.draw(rng, 3 + i, size=4 + i % 5) for i in range(8))
        for split in partition.orientations(oracle, chain(witnesses, trials)):
            log(
                "separate",
                left=split.left.fields,
                right=split.right.fields,
                sign=split.left.sign,
                center=split.center,
            )
            try:
                model = combine(schema, oracle, split, solve, witnesses)
            except (UnsupportedView, NoSchedule):
                continue
            if model:
                yield from model
                break
