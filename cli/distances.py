"""Learn two reductions and an affine distance kernel on all ordered vertex pairs."""

from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from indexed import Plan

REDUCE = {"min": min, "max": max, "sum": sum}


@dataclass(frozen=True)
class Distance:
    vertices: str
    field: str
    endpoint: tuple
    edge: str
    weight: str
    base: int
    slope: str
    intercept: bool
    inner: str
    outer: str
    exclude_self: bool
    tie: int = 0

    def describe(self):
        return {"topology": "tree", "learner": "distance", **asdict(self)}

    def evaluate(self, x):
        n = x[self.vertices]
        g = [[] for _ in range(n)]
        for row in x[self.field]:
            a, b = (row[k] - self.base for k in self.endpoint)
            w = row[self.edge] if self.edge else 1
            g[a].append((b, w))
            g[b].append((a, w))
        values = []
        for root in range(n):
            stack = [(root, -1, 0)]
            scores = []
            while stack:
                v, p, d = stack.pop()
                if v != root or not self.exclude_self:
                    slope = x[self.weight][v] if self.slope == "weight" else 1
                    score = slope * d + (x[self.weight][v] if self.intercept else 0)
                    scores.append((score, self.tie * v) if self.tie else score)
                stack.extend((u, v, d + w) for u, w in g[v] if u != p)
            best = REDUCE[self.inner](scores)
            values.append(self.base + self.tie * best[1] if self.tie else best)
        return REDUCE[self.outer](values) if self.outer else values

    def plans(self, schema):
        n = schema.fields[self.vertices]["max"]

        def magnitude(spec):
            return max(abs(spec["min"]), abs(spec["max"]))

        edge = magnitude(schema.fields[self.field]["element"]["fields"][self.edge]) if self.edge else 1
        vertex = magnitude(schema.fields[self.weight]["element"]) if self.weight else 1
        distance = edge * (vertex if self.slope == "weight" else 1)
        bias = vertex if self.intercept else 0
        # Sum of distances from any one vertex is at most that of an endpoint of a path.
        limit = n * (n - 1) // 2 * distance + n * bias if self.inner == "sum" else (n - 1) * distance + bias
        if self.outer == "sum":
            limit *= n
        if limit >= 2 ** (31 if schema.kind == "int" else 63) or n >= 2**31 or vertex >= 2**63:
            return
        yield Plan("reroot", "O(N)", 90 * n, 12 * n, 480 * n, "int128")

    def cpp(self, plan):
        code = Path(__file__).with_name("distances.cpp.in").read_text()
        left, right = ("row." + k for k in self.endpoint) if self.edge else ("row.first", "row.second")
        weight = "x." + self.weight + "[v]"
        merge = "return {a.value+b.value,a.slope+b.slope};"
        if self.inner != "sum":
            cmp = "<" if self.inner == "min" else ">"
            tie = ""
            if self.tie:
                by = cmp if self.tie == 1 else (">" if cmp == "<" else "<")
                tie = f"if(a.value==b.value)return a.index {by} b.index?a:b;"
            merge = f"if(!a.slope)return b; if(!b.slope)return a; {tie} return a.value {cmp} b.value?a:b;"
        result = "return Answer(values.begin(), values.end());"
        if self.outer == "sum":
            result = "return accumulate(values.begin(),values.end(),Wide(0));"
        elif self.outer:
            result = f"return *ranges::{self.outer}_element(values);"
        for k, s in {
            "SIZE": self.vertices,
            "FIELD": self.field,
            "BASE": str(self.base),
            "A": left,
            "B": right,
            "EDGE": "row." + self.edge if self.edge else "1",
            "SLOPE": weight if self.slope == "weight" else "1",
            "BIAS": weight if self.intercept else "0",
            "MERGE": merge,
            "ID": "int index;" if self.tie else "",
            "INIT": f",v+{self.base}" if self.tie else "",
            "COPY": ",a.index" if self.tie else "",
            "VALUE": "index" if self.tie else "value",
            "READ": "rest" if self.exclude_self else "merge(rest, local(v))",
            "RESULT": result,
        }.items():
            code = code.replace("@" + k + "@", s)
        return code


def distances(schema):
    out = schema.output
    if schema.kind not in ("int", "int64", "vector") or out.get("offset") or out.get("modulus"):
        return
    for field, spec in {**schema.graphs, **schema.domain.trees}.items():
        if spec["type"] != "tree":
            continue
        n = spec["vertices"]
        if schema.small_bounds(n)[1] > 40 or (schema.kind == "vector" and out["length"] != n):
            continue
        ends = (0, 1)
        edges = [""]
        if field in schema.domain.trees:
            tree = next(
                r for r in schema.domain.constraints if r["kind"] == "edge_tree" and r["array"] == field
            )
            ends = (tree["left"], tree["right"])
            edges = [
                k
                for k, v in schema.fields[field]["element"]["fields"].items()
                if k not in ends and v["type"] in ("int", "int64")
            ]
        weights = [
            k
            for k, v in schema.fields.items()
            if v["type"] == "array"
            and v["length"] == n
            and not v.get("offset")
            and v["element"]["type"] in ("int", "int64")
        ]
        outer = [""] if schema.kind == "vector" else ["min", "max", "sum"]
        for edge, inner, final in product(edges, REDUCE, outer):
            kernels = [("", "one", False)]
            for key in weights:
                kernels.append((key, "one", True))
                if inner == "sum":
                    kernels.extend([(key, "weight", False), (key, "weight", True)])
            for key, slope, intercept in kernels:
                for exclude in (False, True):
                    if exclude and (schema.fields[n]["min"] < 2 or (inner == "sum" and not intercept)):
                        continue
                    model = Distance(
                        n,
                        field,
                        ends,
                        edge,
                        key,
                        spec.get("base", 1),
                        slope,
                        intercept,
                        inner,
                        final,
                        exclude,
                    )
                    yield model
                    if not final and inner != "sum":
                        for tie in (-1, 1):
                            yield replace(model, tie=tie)
