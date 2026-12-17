"""Infer how selected rows can follow each other and expose the cost of a step."""

from itertools import product
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from label_path import Charge, LabelPath
from linear_fit import fit_integer

FREE = Charge((0,), (0,), (0,))


def fit(samples, params):
    # Separate source-only, destination-only and constant terms, allowing
    # each of the three to depend on scalar input parameters.
    # The initial state has no source. On the diagonal, the sum of
    # source and destination rates is observable, but not the summands.
    initial = all(u == 0 for _, u, _, _ in samples)
    diagonal = all(u == v for _, u, v, _ in samples)
    rows = []
    width = 1 + len(params)
    for env, u, v, cost in samples:
        factors = (1, v) if initial or diagonal else (1, u, v)
        row = [factor * z for factor in factors for z in (1, *(env[k] for k in params))]
        rows.append((row, cost))
    coef = fit_integer(rows, unique=True)
    if coef:
        if initial or diagonal:
            return Charge((0,) * width, coef[width:], coef[:width])
        return Charge(coef[width : 2 * width], coef[2 * width :], coef[:width])


def price_model(schema, oracle, n, reward, key, scalars, params):
    low, high = schema.small_bounds(ref(key))
    a, b = schema.small_bounds(ref(reward))
    if b - a < 8 or high - low < 3 or schema.small_bounds(n)[0] > 1:
        return
    price = min(b - 1, max(10000, a + 32))
    first = []
    arcs = [[], [], []]
    axes = []
    for p in params:
        left, right = schema.small_bounds(p)
        axes.append(range(left, min(left + 2, right) + 1))
    for values in product(*axes):
        env = {**scalars, **dict(zip(params, values, strict=True))}

        def ask(rows, env=env):
            x = {n: len(rows), **env, **make_rows((key, reward), rows)}
            if schema.domain.legal(x) and schema.within_small(x):
                return oracle.ask(x)

        single = {}
        for u in range(low, low + 4):
            y = ask([(u, price)])
            if y is None or not 0 < y <= price or ask([(u, price + 1)]) != y + 1:
                return
            single[u] = y
            first.append((env, 0, u, price - y))
        for u, v in product(single, repeat=2):
            both = ask([(u, price), (v, price)])
            if both is None or not max(single[u], single[v]) < both <= single[u] + price:
                return
            # Both choices improve the optimum, so its difference from the
            # one-item optimum isolates their interaction, including sign.
            arcs[1 + (u > v) - (u < v)].append((env, u, v, single[u] + price - both))
    if not any(row[-1] for group in arcs for row in group):
        return
    start = fit(first, params)
    edges = tuple(fit(group, params) for group in arcs)
    if start and all(edges):
        model = LabelPath(n, reward, (key,), ((0, 0),), None, edges, start, params)
        if model.valid_prices(schema):
            return model


def hypotheses(schema, n, cols, params):
    # A selected row enters through a column and exits through a
    # (possibly different) column. Multiple orientations can coexist.
    for reward in cols:
        if schema.small_bounds(ref(reward))[1] < 2:
            continue
        keys = tuple(c for c in cols if c != reward)
        if len(keys) == 1 and len(params) == 1 and schema.fields[params[0]]["min"] >= 0:
            for delete, missing in product((False, True), (-1, 0)):
                yield LabelPath(
                    n, reward, keys, ((0, 0),), None, (FREE, None, FREE), FREE, (), params[0], delete, missing
                )
        if params:
            continue
        if len(keys) == 1:
            yield LabelPath(n, reward, keys, ((0, 0),), None, (FREE, None, FREE), FREE)
            yield LabelPath(n, reward, keys, ((0, 0),), None, (None, FREE, None), FREE)
        if len(keys) == 2:
            for order in (None, reward):
                for mask in range(1, 16):
                    ports = tuple(divmod(j, 2) for j in range(4) if mask >> j & 1)
                    yield LabelPath(n, reward, keys, ports, order, (None, FREE, None), FREE)
        if len(keys) == 3:
            for order in keys:
                rest = tuple(c for c in keys if c != order)
                for ports in (((0, 1),), ((1, 0),), ((0, 1), (1, 0))):
                    yield LabelPath(n, reward, rest, ports, order, (None, FREE, None), FREE)


def challenges(schema, n, cols, scalars, params, rng):
    lo, hi = schema.small_bounds(n)
    for trial in range(64):
        size = rng.randint(max(lo, 3), min(hi, 8))
        x = {n: size, **scalars}
        for key in params:
            l, r = schema.small_bounds(key)
            if key in schema.domain.bounds.parents:
                r = schema.domain.bounds.upper(key, x, r)
            if r < l:
                break
            x[key] = rng.randint(l, min(r, l + 6))
        else:
            rows = []
            for _ in range(size):
                row = []
                for c in cols:
                    l, r = schema.small_bounds(ref(c))
                    path = ref(c).replace("$i", "*")
                    r = schema.domain.bounds.upper(path, x, r)
                    if r < l:
                        break
                    row.append(rng.randint(l, min(r, l + rng.choice((1, 3, 8)))))
                if len(row) != len(cols):
                    break
                rows.append(row)
            if len(rows) != size:
                continue
            if trial % 5 == 0:
                rows[1] = rows[0]
            if trial % 7 == 0:
                j = (trial // 7) % len(cols)
                for row in rows:
                    row[j] = rows[0][j]
            obj = {**x, **make_rows(cols, rows)}
            if schema.domain.legal(obj) and schema.within_small(obj):
                yield obj


def infer_labels(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1:
        return []
    if any(
        r["kind"] not in ("bound", "sum") or "[*]" in r.get("right", "") for r in schema.domain.constraints
    ):
        return []
    n = next(iter(schema.lengths))
    lo, hi = schema.small_bounds(n)
    cols = columns(schema)
    arrays = {c.array for c in cols}
    if lo > 4 or hi < 4 or not 2 <= len(cols) <= 4 or any(c.minimum < 0 for c in cols):
        return []
    others = [k for k in schema.fields if k != n and k not in arrays]
    if len(others) > 3 or any(schema.fields[k].get("offset") for k in arrays):
        return []
    if any(schema.fields[k]["type"] not in ("int", "int64") or schema.fields[k]["min"] < 0 for k in others):
        return []
    # Keep the bounds on the alphabet separate from the costs or counters.
    caps = {r["right"] for r in schema.domain.constraints if r["kind"] == "bound" and "[*]" in r["left"]}
    params = tuple(k for k in others if k not in caps)
    fixed = {k: schema.small_bounds(k)[1] for k in others}
    if len(params) > 2 or any(
        r["kind"] == "bound" and "[*]" not in r["left"] and r["right"] != n for r in schema.domain.constraints
    ):
        return []
    live = list(hypotheses(schema, n, cols, params))
    rng = Random(seed ^ 0x17AE)
    for obj in challenges(schema, n, cols, fixed, params, rng):
        if not live:
            break
        val = oracle.ask(obj)
        live = [m for m in live if m.evaluate(obj) == val]
    if not live and len(cols) == 2:
        for a, b in (cols, cols[::-1]):
            if m := price_model(schema, oracle, n, a, b, fixed, params):
                for x in challenges(schema, n, cols, fixed, params, rng):
                    if oracle.ask(x) != m.evaluate(x):
                        break
                else:
                    live.append(m)
    live = [m for m in live if matches_observations(schema, m, oracle)]
    if len(live) == 1:
        log("label-transitions", ports=live[0].ports, count=live[0].count, params=live[0].params)
        return live
    return []
