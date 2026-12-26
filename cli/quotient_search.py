"""Learn which totals can be identified without changing the final observation."""

from itertools import combinations, product
from math import gcd

from choices import ref
from history import matches_observations
from identify import observations
from indexed import Algebra
from quotient import Axis, FractionBound, Quotient
from subset import Objective, RowCost, SubsetProbe, objectives


def single_axes(layout, schema, columns):
    for p in layout.parameters:
        lo = schema.fields[p]["min"]
        if lo >= 0:
            tests = ["==", "<=", ">="]
            if lo > 0:
                tests += ["%==", "%!="]
            for c, op in product(columns, tests):
                yield Axis(c, op, p)
    for c in columns:
        for k in range(2, 33):
            for op in ("%==", "%!="):
                yield Axis(c, op, k)


def predicates(layout, schema, columns):
    by_param = {}
    constants = []
    for axis in single_axes(layout, schema, columns):
        if isinstance(axis.bound, int):
            constants.append(axis)
        else:
            by_param.setdefault(axis.bound, []).append(axis)
            yield (axis,)
    for left, right in combinations(by_param.values(), 2):
        for a, b in product(left, right):
            if a.column != b.column or a.test != b.test:
                yield a, b
    for axis in constants:
        yield (axis,)


def branches(layout, schema, data, axes):
    """The count on a word is a homogeneous polynomial in skip and take.

    For a singleton, its coefficients are just the truth values on the two
    masks. Use this to eliminate multiplicities before evaluating any DP.
    """
    mod = schema.output.get("modulus", 0)
    pairs = list(product(range(1, 9), repeat=2))
    for x, y in data:
        if x[layout.length] != 1:
            break
        empty = all(a.accepts(0, a.limit(x, 1)) for a in axes)
        whole = all(a.accepts(a.column.value(x, 0), a.limit(x, 1)) for a in axes)
        if not empty and not whole:
            if y:
                return []
            continue
        if mod:
            pairs = [(u, v) for u, v in pairs if (u * empty + v * whole) % mod == y]
        else:
            pairs = [(u, v) for u, v in pairs if u * empty + v * whole == y]
        if not pairs:
            return []
    return pairs


def candidates(layout, schema, data, columns):
    n = layout.length
    # Restricting to the smaller half is justified only for exchangeable sides.
    if schema.kind in ("int", "int64"):
        for col, readout in product(columns, ("direct", "difference", "complement")):
            yield Quotient(n, (Axis(col, "<=", None),), Objective(Algebra.MAX, col), readout=readout)

    negative = any(y < 0 for _, y in data)
    scores = list(objectives(layout, schema))
    for axes in predicates(layout, schema, columns):
        for o in scores:
            if o.algebra == Algebra.COUNT:
                if not negative:
                    for u, v in branches(layout, schema, data, axes):
                        yield Quotient(n, axes, o, u, v)
            elif o.optimize:
                yield Quotient(n, axes, o, fallback=-1 if negative else 0)
            else:
                yield Quotient(n, axes, o)


def prediction(m, probe):
    masks = probe.accepted(m.axes)
    value = probe.evaluate(masks, m.objective, m.skip, m.take) if masks else None
    return m.read(probe.obj, value)


def infer_quotients(layout, schema, oracle, log):
    columns = [c for c in layout.fields if c.minimum >= 0]
    if not columns or len(columns) * max(1, len(layout.parameters)) > 12:
        return []
    data = sorted(
        ((x, y) for x, y in observations(schema, oracle) if 1 <= x[layout.length] <= 7),
        key=lambda xy: (xy[0][layout.length], -abs(xy[1])),
    )
    if len({y for _, y in data}) < 2 or any(y < -1 for _, y in data):
        return []
    # Prefer one representative of each response before the full replay.
    sample = {}
    for obj, y in data:
        sample.setdefault((obj[layout.length], y), obj)
    probes = [(SubsetProbe(x, n), y) for (n, y), x in sample.items()]
    models = []
    for m in candidates(layout, schema, data, columns):
        oracle.budget.remaining()
        if all(prediction(m, p) == y for p, y in probes) and matches_observations(schema, m, oracle):
            models.append(m)
            if len(models) > 256:
                return []
    log("quotient", consistent=len(models))
    return models


def infer_fraction(layout, schema, oracle, log):
    """Isolate the row price on singletons before varying the fraction required."""
    if layout.parameters or schema.kind not in ("int", "int64") or schema.domain.constraints:
        return []
    if not 2 <= len(layout.fields) <= 4 or schema.small_bounds(layout.length)[0] > 1:
        return []
    measures = [c for c in layout.fields if c.minimum > 0]
    if not measures:
        return []
    data = list(observations(schema, oracle))
    if any(y < 0 for _, y in data):
        return []
    singletons = [(x, y) for x, y in data if x[layout.length] == 1]
    limits = [schema.small_bounds(ref(c)) for c in layout.fields]
    # Intervene near ties, including both residues of small denominators.
    for i, (low, high) in enumerate(limits):
        for v in dict.fromkeys([low, high, *range(7)]):
            if low <= v <= high:
                row = [min(b, max(a, 2)) for a, b in limits]
                row[i] = v
                x = layout.point({}, [row])
                singletons.append((x, oracle.ask(x)))
    if len({y for _, y in singletons}) < 2:
        return []

    costs = []
    for i, c in enumerate(layout.fields):
        for d in (None, *layout.fields[i + 1 :]):
            for a, b in product((-2, -1, 1, 2), (-2, -1, 1, 2) if d else (0,)):
                terms = ((a, c), (b, d)) if d else ((a, c),)
                if sum(abs(k) * max(abs(f.minimum), abs(f.maximum), 1) for k, f in terms) >= 2**62:
                    continue
                for divisor in range(1, 5):
                    for bias in range(-divisor, divisor + 1):
                        if gcd(a, b, bias, divisor) > 1:
                            continue
                        cost = RowCost(terms, bias, divisor)
                        if all(cost.value(x, 0) == y for x, y in singletons):
                            costs.append(cost)
    models = []
    for col, cost in product(measures, costs):
        for a, b in ((1, 2), (1, 3), (2, 3), (1, 4), (3, 4)):
            for strict in (False, True):
                axis = Axis(col, ">=", FractionBound(a, b, strict))
                model = Quotient(layout.length, (axis,), Objective(Algebra.MIN, cost))
                if matches_observations(schema, model, oracle):
                    models.append(model)
    log("fraction", prices=len(costs), consistent=len(models))
    return models
