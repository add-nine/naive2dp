"""Infer a change of coordinates in which responses obey a deletion recurrence."""

from dataclasses import dataclass, replace
from itertools import chain, pairwise
from random import Random

from contract import cpp_char
from identify import identify, observations
from indexed import Plan
from linear_fit import extend_basis, fit_integer, linear_cpp
from sliding import sliding_cpp
from window_fold import candidates


def statistics(a, alphabet, signed):
    if alphabet:
        return (1, *(a.count(c) for c in alphabet))
    total = sum(a)
    if signed:
        return (1, len(a), total, sum(max(0, v) for v in a), max(0, total))
    return (1, len(a), total)


def dot(weights, row):
    return sum(c * v for c, v in zip(weights, row, strict=True))


@dataclass(frozen=True)
class Deletion:
    field: str
    parameter: str
    alphabet: tuple
    signed: bool
    # Stop at K = length if floor is None, otherwise decrement K down to floor.
    floor: int | None
    op: str
    base: tuple
    leaf: tuple

    def canonical(self):
        # For an additive leaf, sum_i sum_j f(a[i+j]) is invariant under
        # exchanging the number of intervals K and their width N-K+1.
        # A constant c per interval contributes c*K = c*(N+1) - c*(N-K+1).
        if self.op != "sum" or self.floor != 1 or (self.signed and self.leaf[-1]):
            return self
        c = self.leaf[0]
        base = list(self.base)
        base[0] += c
        for i in range(1, len(base) if self.alphabet else 2):
            base[i] += c
        return replace(self, floor=None, base=tuple(base), leaf=(-c, *self.leaf[1:]))

    def describe(self):
        names = ["one"]
        if self.alphabet:
            names.extend(f"count({c})" for c in self.alphabet)
        else:
            names.extend(["length", "sum"])
            if self.signed:
                names.extend(["sum(positive)", "positive(sum)"])
        return {
            "topology": "deletion",
            "field": self.field,
            "parameter": self.parameter,
            "operator": self.op,
            "decrement": int(self.floor is not None),
            "stop": "length" if self.floor is None else self.floor,
            "base": dict(zip(names, self.base, strict=True)),
            "terminal_residual": dict(zip(names, self.leaf, strict=True)),
        }

    def evaluate(self, x):
        # Interpret the actual triangular recurrence on small inputs. The
        # emitted program only visits the terminal row.
        a, k = x[self.field], x[self.parameter]
        width = k if self.floor is None else len(a) - k + self.floor
        base = dot(self.base, statistics(a, self.alphabet, self.signed))
        row = [
            dot(self.leaf, statistics(a[i : i + width], self.alphabet, self.signed))
            for i in range(len(a) - width + 1)
        ]
        overlap = [0] * len(row)
        while len(row) > 1:
            if self.op == "sum":
                # The two children share exactly the interval without either end.
                overlap, row = (
                    row,
                    [u + v - overlap[i + 1] for i, (u, v) in enumerate(pairwise(row))],
                )
            else:
                op = min if self.op == "min" else max
                row = [op(u, v) for u, v in pairwise(row)]
        return base + row[0]

    def plans(self, schema):
        field = schema.fields[self.field]
        n = schema.fields[field["length"]]["max"]
        magnitude = 1
        if not self.alphabet:
            elem = field["element"]
            magnitude = max(1, abs(elem["min"]), abs(elem["max"]))
        size = n * magnitude
        copies = n + 1 if self.op == "sum" else 1
        bound = size * (sum(map(abs, self.base)) + copies * sum(map(abs, self.leaf)))
        if n >= 2**30 or size >= 2**63 or bound >= (2**31 if schema.kind == "int" else 2**63):
            return
        yield Plan(
            "deletion-fold",
            "O(N)",
            n * (16 + 8 * len(self.leaf)),
            4 + 2 * len(self.leaf),
            schema.input_bytes() + 65536,
            "int64",
            ("symmetric endpoints", "terminal intervals reduced once", "inferred response identity"),
        )

    def cpp(self, plan):
        # Only accumulate statistics occurring in the recovered expressions.
        if self.alphabet:
            terms = {
                f"count{i}": (lambda j, c=c: f"(a[{j}]=={cpp_char(c)})") for i, c in enumerate(self.alphabet)
            }
        else:
            terms = {"sum": lambda j: f"a[{j}]"}
            if self.signed:
                terms["positive"] = lambda j: f"max<long long>(0,a[{j}])"

        def expression(weights, whole):
            used = {}
            values = ["1"]
            for i, name in enumerate(terms):
                index = 1 + i if self.alphabet else 2 + i
                variable = "all_" + name if whole else name
                if weights[index] or (self.signed and name == "sum" and weights[-1]):
                    used[variable] = terms[name]
                values.append(variable)
            if not self.alphabet:
                if self.signed:
                    values.append(f"max(0LL,{values[1]})")
                values.insert(1, "n" if whole else "k")
            return used, linear_cpp(weights, values)

        totals, base = expression(self.base, True)
        local, score = expression(self.leaf, False)
        width = f"x.{self.parameter}"
        if self.floor is not None:
            width = f"n-{width}" + (f"+{self.floor}" if self.floor else "")
        start = "".join(f"long long {v}=0;" for v in totals)
        if totals:
            start += "for(int i=0;i<n;++i){" + "".join(f"{v}+={t('i')};" for v, t in totals.items()) + "}"
        name = "total" if self.op == "sum" else "best"
        update = "total+=value();" if self.op == "sum" else f"best={self.op}(best,value());"
        initial = f"auto value=[&]() -> long long {{return {score};}}; long long {name}=value();"
        loop = sliding_cpp(local, initial, update)
        result = f"{base}+{name}" if any(self.base) else name
        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            const long long n=a.size(), k={width};
            {start}
            // 両端を削る順序によらず、残る各区間の寄与を一度だけ集計する。
            {loop}
            return {result};
        }}
        """


def fit_relations(ties, ask):
    """Determine both functions in F = B + reduce(H) from tied leaves.

    If all reachable leaves have equal statistics, the unknown extremum
    is linear in H. For a sum we know the exact multiplicity instead.
    Drop the constant of B for extrema since it can be moved into H.
    """
    extrema, sums = [], []
    best_basis, sum_basis = {}, {}
    for obj, parent, leaf, count in ties:
        best_row = parent[1:] + leaf
        sum_row = parent + tuple(count * v for v in leaf)
        best_pivot = extend_basis(best_basis, best_row)
        sum_pivot = extend_basis(sum_basis, sum_row)
        if best_pivot or sum_pivot:
            y = ask(obj)
            if best_pivot:
                extrema.append((best_row, y))
            if sum_pivot:
                sums.append((sum_row, y))
        if len(extrema) == len(best_row) and len(sums) == len(sum_row):
            break
    if weights := fit_integer(extrema, unique=True):
        width = (len(weights) + 1) // 2
        for op in ("min", "max"):
            yield op, (0, *weights[: width - 1]), weights[width - 1 :]
    if weights := fit_integer(sums, unique=True):
        width = len(weights) // 2
        yield "sum", weights[:width], weights[width:]


def infer_deletions(schema, oracle, seed, log):
    """Use only legal restrictions of a sequence with a bounded scalar parameter."""
    shape = next(candidates(schema), None)
    if shape is None or not shape.parameter:
        return []
    key, param = shape.field, shape.parameter
    spec = schema.fields[key]
    n = spec["length"]
    low = schema.fields[param]["min"]
    if (
        low not in (0, 1)
        or schema.fields[n]["min"] < 1
        or len(schema.domain.constraints) != 1
        or not any(
            (e.right, e.a, e.b, e.c, e.d) == (n, 0, 1, 0, 1)
            for e in schema.domain.bounds.parents.get(param, ())
        )
    ):
        return []
    alphabet = tuple(dict.fromkeys(spec.get("alphabet", "")))
    signed = False
    if alphabet:
        values = alphabet
    else:
        elem = spec["element"]
        signed = elem["min"] < 0 < elem["max"]
        lo, hi = schema.small_bounds(key + "[$i]")
        if lo == hi or (signed and not lo < 0 < hi):
            return []
        values = (lo, 0, hi) if signed else (lo, hi)

    def stats(a):
        return statistics(a, alphabet, signed)

    nlo, nhi = schema.small_bounds(n)
    klo, khi = schema.small_bounds(param)

    if nlo > 10 or nhi < 6:
        return []
    rng = Random(seed ^ 0xDED1)
    probes = (schema.draw(rng, i + 3, size=rng.randint(max(nlo, 4), min(nhi, 10))) for i in range(32))

    def restrictions():
        # Short constant and periodic inputs separate the statistics before
        # and after deletion. Ask only for rows contributing a new pivot.
        words = [(v,) * size for v in values for size in (2, 3)]
        for a in values:
            for b in values:
                if a != b:
                    words.extend([(a, b, a), (a, b, b, a), (a, b, a, b)])
        for word in words:
            a = "".join(word) if alphabet else list(word)
            if not nlo <= len(a) <= nhi:
                continue
            for k in range(max(low, klo), min(len(a), khi) + 1):
                obj = {n: len(a), key: a, param: k}
                if schema.within_small(obj) and schema.domain.legal(obj):
                    yield obj

    def ties(floor):
        existing = (x for x, _ in observations(schema, oracle))
        for x in chain(existing, restrictions()):
            steps = x[n] - x[param] if floor is None else x[param] - floor
            width = x[n] - steps
            a = x[key]
            # Each shift drops the same symbol it inserts. All remaining
            # intervals then have identical histograms, including width zero.
            if a[:steps] == a[width:]:
                yield x, stats(a), stats(a[:width]), steps + 1

    pool = {}
    # K can be preserved, or decrease once per deletion. A terminal at
    # zero need not be queried: its coefficients can be identified at K>0.
    for floor in (None, *range(low + 1)):
        for op, base, leaf in fit_relations(ties(floor), oracle.ask):
            model = Deletion(key, param, alphabet, signed, floor, op, base, leaf)
            pool.setdefault(model.canonical(), model)
    return identify(schema, oracle, pool.values(), probes, log)
