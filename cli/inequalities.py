"""Monotone integer bounds shared by the input reader and the query generator."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

from contract import Failure, require


def owner(ref):
    return ref.split("[")[0] if "[*]" in ref else ""


@dataclass(frozen=True)
class Bound:
    """left <= floor((a * right**2 + b * right + c) / d)."""

    left: str
    right: str
    a: int = 0
    b: int = 1
    c: int = 0
    d: int = 1

    def upper(self, x):
        return ((self.a * x + self.b) * x + self.c) // self.d

    def lower(self, y, lo, hi):
        if not self.a:
            return -((self.c - y * self.d) // self.b)
        if self.upper(hi) < y:
            return hi + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.upper(mid) >= y:
                hi = mid
            else:
                lo = mid + 1
        return lo


class Inequalities:
    def __init__(self, constraints, columns, fields):
        self.fields = fields
        self.optional = {}
        self.limits = {}
        self.parents = {}
        self.sums = {}
        self.products = {}
        graph = TopologicalSorter()
        for rule in constraints:
            if rule["kind"] != "bound":
                continue
            x, y = rule["left"], rule["right"]
            for ref in (x, y):
                spec = columns.get(ref, {})
                require(
                    spec.get("type") in ("int", "int64", "auto"),
                    f"expected integer at {ref}",
                )
                self.limits[ref] = [spec.get("min"), spec.get("max")]
            require(
                not owner(y) or owner(x) == owner(y),
                "use an upper bound from a scalar or the same record",
            )
            coeff = rule.get("coeff", [0, 1, 0, 1])
            require(
                len(coeff) == 4 and all(type(v) is int for v in coeff),
                "invalid integer bound",
            )
            edge = Bound(x, y, *coeff)
            require(
                edge.d > 0 and (edge.a or edge.b > 0),
                "expected an increasing upper bound",
            )
            self.parents.setdefault(x, []).append(edge)
            graph.add(x, y)
            if array := owner(x):
                n = fields[array]["length"]
                empty = -fields[array].get("offset", 0)
                if fields[n].get("min") == empty:
                    self.optional[n] = empty
                    self.limits[n] = [empty, fields[n].get("max")]
                    graph.add(n)
        # Independent simplexes. Reserve the minimum of every unchosen term
        # when sampling, including at the production boundary.
        for rule in constraints:
            if rule["kind"] not in ("sum_bound", "product_bound"):
                continue
            terms = tuple(rule["terms"])
            cap = rule["max"]
            require(len(terms) >= 2 and type(cap) is int, "invalid sum bound")
            for key in terms:
                spec = fields.get(key, {})
                require(
                    key not in self.limits
                    and spec.get("type") in ("int", "int64", "auto")
                    and spec.get("min") is not None,
                    "sum bounds require independent integer fields with lower bounds",
                )
                self.limits[key] = [spec["min"], spec.get("max")]
                graph.add(key)
            if rule["kind"] == "product_bound":
                require(
                    len(terms) == 2 and all(self.limits[k][0] > 0 for k in terms),
                    "a product requires two positive, independent dimensions",
                )
                self.products[terms] = cap
            else:
                self.sums[terms] = cap
        try:
            self.order = tuple(graph.static_order())
        except CycleError as e:
            raise Failure("InvalidBounds", "cyclic bounds: " + " -> ".join(e.args[1])) from None
        self.scalars = [key for key in self.order if not owner(key)]
        self.rows = {}
        for ref in self.order:
            if key := owner(ref):
                self.rows.setdefault(key, []).append(ref)

    def narrow(self, small):
        """Propagate upper limits to children, then required minima back to parents."""
        ranges = {k: list(small.get(k, v)) for k, v in self.limits.items()}
        for terms, cap in self.sums.items():
            slack = cap - sum(ranges[k][0] for k in terms)
            if slack < 0:
                return None
            for k in terms:
                lo, hi = ranges[k]
                ranges[k][1] = lo + slack if hi is None else min(hi, lo + slack)
        for (a, b), cap in self.products.items():
            if ranges[a][0] * ranges[b][0] > cap:
                return None
            for k, other in ((a, b), (b, a)):
                hi = ranges[k][1]
                limit = cap // ranges[other][0]
                ranges[k][1] = limit if hi is None else min(hi, limit)
        inactive = set()
        optional = set()
        for key, refs in self.rows.items():
            array = self.fields[key]
            n = array["length"]
            empty = -array.get("offset", 0)
            lo, hi = ranges.get(n, small.get(n, [self.fields[n].get("min"), self.fields[n].get("max")]))
            if lo is None or lo <= empty:
                optional.update(refs)
            if hi == empty:
                inactive.update(refs)
        for x in self.order:
            lo, hi = ranges[x]
            if x in inactive:
                # There are no values to read, even when the element's lower
                # bound exceeds the upper bound at this particular length.
                if hi is None:
                    ranges[x][1] = lo
                continue
            for edge in self.parents.get(x, ()):
                start, end = ranges[edge.right]
                if edge.a:
                    require(
                        start is not None
                        and end is not None
                        and (
                            start == end or min(edge.a * (2 * t + 1) + edge.b for t in (start, end - 1)) >= 0
                        ),
                        f"expected a nondecreasing expression over the range of {edge.right}",
                    )
                if end is not None:
                    cap = edge.upper(end)
                    hi = cap if hi is None else min(hi, cap)
            if hi is not None and lo is not None and lo > hi:
                return None
            ranges[x][1] = hi
        for x in reversed(self.order):
            if x in inactive or ranges[x][0] is None:
                continue
            for edge in self.parents.get(x, ()):
                if x in optional and not owner(edge.right):
                    continue
                lo, hi = ranges[edge.right]
                needed = edge.lower(ranges[x][0], lo, hi)
                if hi is not None and needed > hi:
                    return None
                if lo is None or needed > lo:
                    ranges[edge.right][0] = needed
        return ranges

    def window(self, small):
        ranges = self.narrow(small)
        if ranges is None:
            return None
        return {**small, **ranges}

    def upper(self, key, values, high):
        for edge in self.parents.get(key, ()):
            high = min(high, edge.upper(values[edge.right]))
        return high

    def draw(self, small, pick):
        """Choose parents first, independently of the order of tokens in the input."""
        # A bound on an element constrains its parent only for nonempty arrays.
        for n, empty in self.optional.items():
            lo, hi = small.get(n, self.limits[n])
            if lo == empty and hi > lo:
                nonempty = {**small, n: [lo + 1, hi]}
                if pick(n, 0, lo, hi) == empty or self.narrow(nonempty) is None:
                    small = {**small, n: [empty, empty]}
                else:
                    small = nonempty
        limits = self.narrow(small)
        require(limits is not None, "infeasible dependent bounds")
        fixed = {}

        def choose(key, i, values):
            lo, hi = limits[key]
            hi = self.upper(key, values, hi)
            require(lo <= hi, f"empty range at {key}")
            values[key] = pick(key, i, lo, hi)

        for terms, cap in self.sums.items():
            slack = cap - sum(limits[k][0] for k in terms)
            for k in terms:
                lo, hi = limits[k]
                fixed[k] = pick(k, 0, lo, min(hi, lo + slack))
                slack -= fixed[k] - lo
        for (a, b), cap in self.products.items():
            fixed[a] = pick(a, 0, *limits[a])
            fixed[b] = pick(b, 0, limits[b][0], min(limits[b][1], cap // fixed[a]))
        for key in self.scalars:
            if key not in fixed:
                choose(key, 0, fixed)

        # The reader consumes all members of one record together. Keep only
        # the current record, even when its columns are declared out of order.
        values = fixed.copy()
        last = {}

        def get(ref, i):
            if ref in fixed:
                return fixed[ref]
            key = owner(ref)
            if last.get(key) != i:
                for field in self.rows[key]:
                    choose(field, i, values)
                last[key] = i
            return values[ref]

        return get

    def legal(self, obj):
        if any(obj[a] * obj[b] > cap for (a, b), cap in self.products.items()):
            return False
        if any(sum(obj[k] for k in terms) > cap for terms, cap in self.sums.items()):
            return False
        for key, edges in self.parents.items():
            array = owner(key)
            if not array:
                if any(obj[key] > e.upper(obj[e.right]) for e in edges):
                    return False
                continue
            attr = key.partition("[*].")[2]
            for edge in edges:
                other = edge.right.partition("[*].")[2]
                if not other:
                    cap = edge.upper(obj[edge.right])
                    if any((row[attr] if attr else row) > cap for row in obj[array]):
                        return False
                elif any(row[attr] > edge.upper(row[other]) for row in obj[array]):
                    return False
        return True
