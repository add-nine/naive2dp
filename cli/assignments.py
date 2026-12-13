"""Existential constraints on a hidden permutation. No witness enters the input stream."""

from dataclasses import dataclass
from functools import cache

from contract import require


@dataclass(frozen=True)
class Relation:
    size: str
    array: str
    left: str
    right: str
    value: str
    op: str

    def components(self, x):
        # Each equation determines either endpoint given the other. Enumerating
        # one root value therefore enumerates the whole connected component.
        n = x[self.size]
        graph = [[] for _ in range(n)]
        for row in x[self.array]:
            a, b, c = row[self.left] - 1, row[self.right] - 1, row[self.value]
            if not (0 <= a < n and 0 <= b < n):
                return None
            graph[a].append((b, c))
            graph[b].append((a, -c if self.op == "-" else c))
        groups = []
        visited = set()
        for root in range(n):
            if root in visited:
                continue
            options = []
            for first in range(1, n + 1):
                labels = {root: first}
                mask = 1 << (first - 1)
                queue = [root]
                for u in queue:
                    v0 = labels[u]
                    for v, c in graph[u]:
                        z = v0 - c if self.op == "-" else c - v0 if self.op == "+" else v0 ^ c
                        if v in labels:
                            if labels[v] != z:
                                break
                        elif not 1 <= z <= n or mask & (1 << (z - 1)):
                            break
                        else:
                            labels[v] = z
                            mask |= 1 << (z - 1)
                            queue.append(v)
                    else:
                        continue
                    break
                else:
                    options.append((mask, labels))
            if not options:
                return None
            visited.update(options[0][1])
            groups.append(options)
        return sorted(groups, key=len)

    def project(self, x, existence_only=False):
        """Union of the labels supported at each vertex over ALL exact covers."""
        n = x[self.size]
        groups = self.components(x)
        if groups is None:
            return None
        possible = [0] * n

        @cache
        def extend(i, used):
            if i == len(groups):
                return True
            ok = False
            for mask, labels in groups[i]:
                if used & mask or not extend(i + 1, used | mask):
                    continue
                if existence_only:
                    return True
                ok = True
                for v, z in labels.items():
                    possible[v] |= 1 << (z - 1)
            return ok

        ok = extend(0, 0)
        extend.cache_clear()
        return possible if ok else None

    def rows(self, schema, n, order, production):
        values = schema.fields[self.array]["element"]["fields"]

        def limits(key):
            spec = values[key]
            return (
                (spec["min"], spec["max"]) if production else schema.small_bounds(self.array + "[$i]." + key)
            )

        lo, hi = limits(self.value)
        a, b = limits(self.left)
        u, v = limits(self.right)
        for i, x in enumerate(order, 1):
            for j, y in enumerate(order, 1):
                if not (a <= i <= b and u <= j <= v):
                    continue
                z = x - y if self.op == "-" else x + y if self.op == "+" else x ^ y
                if lo <= z <= hi:
                    yield {self.left: i, self.right: j, self.value: z}


class Witness:
    def __init__(self, schema, rule):
        self.schema = schema
        self.relation = rel = Relation(**{key: rule[key] for key in Relation.__annotations__})
        self.unique = rule.get("distinct", False)
        require(rel.op in ("-", "+", "^"), "unsupported permutation equation")
        n = schema.fields.get(rel.size, {})
        require(
            n.get("type") in ("int", "int64") and 1 <= n["min"] <= n["max"] <= 18,
            "permutation witness needs 1..18 vertices",
        )
        spec = schema.fields.get(rel.array, {})
        require(
            spec.get("type") == "array" and spec["element"]["type"] == "record",
            "expected an array of triples",
        )
        self.count = spec["length"]
        require(
            self.count != rel.size and not spec.get("offset"), "use separate sizes for vertices and records"
        )
        fields = spec["element"]["fields"]
        require(
            len(fields) == 3
            and set(fields) == {rel.left, rel.right, rel.value}
            and all(v["type"] in ("int", "int64") for v in fields.values()),
            "use three different integer columns in the permutation equation",
        )
        require(
            sum(s.get("length") == self.count for s in schema.fields.values()) == 1
            and not any(
                col.get("length") == self.count
                or col.get("edges") == self.count
                or col.get("vertices") == self.count
                for col in schema.columns.values()
            )
            and self.count not in schema.derived,
            "record count must be independent",
        )
        require(schema.fields[self.count]["max"] <= 1000000, "too many permutation records")

    def legal(self, x):
        rel = self.relation
        rows = x[rel.array]
        if self.unique and len({(row[rel.left], row[rel.right]) for row in rows}) != len(rows):
            return False
        return rel.project(x, existence_only=True) is not None

    def construct(self, x, rng, trial, production):
        rel = self.relation
        n = x[rel.size]
        order = list(range(1, n + 1))
        if trial == 1:
            order.reverse()
        elif trial > 1:
            rng.shuffle(order)
        choices = list(rel.rows(self.schema, n, order, production))
        if trial > 1:
            rng.shuffle(choices)
        m = x[self.count]
        if self.unique or not choices:
            m = min(m, len(choices))
        low = self.schema.fields[self.count]["min"] if production else self.schema.small_bounds(self.count)[0]
        require(m >= low, "not enough feasible permutation records for the declared minimum")
        x[self.count] = m
        x[rel.array] = [choices[i % len(choices)].copy() for i in range(m)]
