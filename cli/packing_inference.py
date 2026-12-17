"""Factor short capacity response curves before attempting longer inputs."""

from itertools import permutations, product
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from label_inference import challenges
from linear_fit import fit_integer
from packing import Packing, linear


def fit_items(schema, oracle, n, cap, cols, params, radix, mode):
    weight, gain, *extra = cols
    quota = mode == "quota"
    if quota and (
        not params or schema.small_bounds(params[0])[0] > 1 or schema.small_bounds(params[0])[1] < 2
    ):
        return
    if quota:
        mode = "opening"
    label = extra[0] if mode in ("minimum", "opening") else None
    stock = extra[0] if mode == "stock" else None
    if mode == "minimum":
        groups = range(label.minimum, label.maximum + 1)
        if not 2 <= len(groups) <= min(6, schema.small_bounds(n)[1]):
            return
    else:
        groups = (schema.small_bounds(ref(label))[0] if label else 0,)
    lo, hi = schema.small_bounds(ref(weight))
    if (radix and (lo != 0 or hi < 2 or weight.maximum > 62)) or (not radix and weight.minimum < 1):
        return
    if hi == lo:
        return
    l, h = schema.small_bounds(ref(gain))
    if h - l < 2:
        return
    extra_value = 0
    if stock:
        sl, sh = schema.small_bounds(ref(stock))
        if sl > 1 or sh < 2:
            return
        extra_value = min(sh, 4)
    base = 1 if radix else lo
    small, large = schema.small_bounds(cap)
    if not small <= base * len(groups) <= large:
        return

    def ask(v, env, amount=1):
        if amount * base * len(groups) > large:
            return
        rows = [(lo, v, *([extra_value if stock else tag] if extra else [])) for tag in groups]
        if label and mode == "opening":
            rows *= amount
        x = {
            n: len(rows),
            cap: amount * base * len(groups),
            **dict(zip(params, env, strict=True)),
            **make_rows(cols, rows),
        }
        if schema.within_small(x) and schema.domain.legal(x):
            return oracle.ask(x)

    # A complete set of labels makes the bottleneck observable. For a
    # per-class first-use reward, compare one and two copies of a row.
    envs = list(product(*(range(a, min(a + 3, b) + 1) for a, b in (schema.small_bounds(k) for k in params))))
    observations = []
    repeated = []
    for env in envs:
        if quota and not env[0]:
            continue
        for v in sorted({l, l + 1, l + 2, min(h, l + 7), min(h, l + 17)}):
            first = ask(v, env)
            if first is None or first < 0:
                return
            if mode == "opening":
                pair = ask(v, env, 2)
                if pair is None or not first <= pair <= 2 * first:
                    return
                observations.append(((1, v, *env), pair - first))
                repeated.append(((1, *env), 2 * first - pair))
            else:
                observations.append(((1, v, *env), first))
    coeff = fit_integer([(r, y) for r, y in observations if y > 0], unique=True)
    if not coeff or not coeff[1] or any(max(0, linear(coeff, r[1:])) != y for r, y in observations):
        return
    opening = ()
    if mode == "opening":
        opening = fit_integer(repeated, unique=True)
        if not opening or (not quota and not any(opening)):
            return
    many = False
    drop = 0
    if not label:
        (_, v, *env), gain1 = max(observations, key=lambda t: t[1])
        gain2 = ask(v, env, 2)
        if gain2 is None or not gain1 <= gain2 <= 2 * gain1:
            return
        many = gain2 > gain1
        drop = 2 * gain1 - gain2 if many else 0
        if stock and (not many or drop) or radix and many:
            return
        if not many and not radix:
            # The ordinary one-use case is already covered by indexed scans.
            return
        if many and not stock and large > 512:
            return
    return Packing(
        n,
        cap,
        weight,
        gain,
        params,
        coeff,
        many,
        drop,
        stock,
        radix,
        label,
        opening,
        mode == "minimum",
        params[0] if quota else "",
    )


def breakpoints(schema, m):
    # Check the jump on both sides, vary stock independently, and
    # separate class collisions from the additive reward of a copy.
    cols = (m.weight, m.gain, *([m.label or m.stock] if m.label or m.stock else []))
    low, high = schema.small_bounds(ref(m.weight))
    a, b = schema.small_bounds(ref(m.gain))
    reward = min(a + 12, b)
    tags = [0]
    if m.label:
        start, finish = schema.small_bounds(ref(m.label))
        tags = list(range(start, min(finish, start + 5) + 1))
    params = {p: min(l + 2, r) for p in m.params for l, r in [schema.small_bounds(p)]}
    min_cap, max_cap = schema.small_bounds(m.capacity)

    def inputs(rows, bound):
        if len(rows) > schema.small_bounds(m.length)[1]:
            return
        for w in (bound - 1, bound):
            if not min_cap <= w <= max_cap:
                continue
            obj = {m.length: len(rows), m.capacity: w, **params, **make_rows(cols, rows)}
            if schema.within_small(obj) and schema.domain.legal(obj):
                yield obj
                if m.quota:
                    for c in (1, 2):
                        alt = {**obj, m.quota: c}
                        if schema.within_small(alt) and schema.domain.legal(alt):
                            yield alt

    for item in range(low, min(low + 4, high) + 1):
        weight = m.radix**item if m.radix else item
        if m.label:
            rows = [(item, reward, t) for t in tags]
            yield from inputs(rows, weight * len(rows))
            yield from inputs(rows[:-1], weight * len(rows)) if len(rows) > 1 else ()
            yield from inputs(rows + [rows[0]], weight * (len(rows) + 1))
        elif m.stock:
            l, r = schema.small_bounds(ref(m.stock))
            for k in range(l, min(l + 2, r) + 1):
                yield from inputs([(item, reward, k)], weight * (k + 1))
        else:
            for count in (1, 2, 3, 4):
                rows = [(item, reward)] * (1 if m.repeated else count)
                yield from inputs(rows, weight * count)


def infer_packing(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or len(schema.lengths) != 1:
        return []
    if any(
        r["kind"] not in ("bound", "sum")
        or (r["kind"] == "bound" and ("[*]" not in r["left"] or "[*]" in r["right"]))
        for r in schema.domain.constraints
    ):
        return []
    n = next(iter(schema.lengths))
    cols = columns(schema)
    if not 2 <= len(cols) <= 3 or any(c.minimum < 0 or schema.fields[c.array].get("offset") for c in cols):
        return []
    scalars = tuple(k for k in schema.fields if k != n and k not in {c.array for c in cols})
    if not 1 <= len(scalars) <= 2 or any(
        schema.fields[k]["type"] not in ("int", "int64") or schema.fields[k]["min"] < 0 for k in scalars
    ):
        return []
    lo, hi = schema.small_bounds(n)
    if lo > 1 or hi < 4:
        return []
    rng = Random(seed ^ 0xC011)
    models = []
    for cap in scalars:
        params = tuple(k for k in scalars if k != cap)
        if schema.small_bounds(cap)[0] > 1 or schema.small_bounds(cap)[1] < 4:
            continue
        for order in permutations(cols):
            for mode in ("plain",) if len(cols) == 2 else ("minimum", "opening", "quota", "stock"):
                if mode == "stock" and order[2].minimum < 1:
                    continue
                for radix in (2, 3, 4) if not order[0].minimum and mode == "plain" else (0,):
                    m = fit_items(schema, oracle, n, cap, order, params, radix, mode)
                    if m and list(m.plans(schema)) and matches_observations(schema, m, oracle):
                        models.append(m)
    models = [m for m in models if all(oracle.ask(x) == m.evaluate(x) for x in breakpoints(schema, m))]
    if not models:
        return []
    for obj in challenges(schema, n, cols, {}, scalars, rng):
        y = oracle.ask(obj)
        models = [m for m in models if m.evaluate(obj) == y]
        if not models:
            return []
    models = [m for m in models if matches_observations(schema, m, oracle)]
    if len(models) != 1:
        return []
    m = models[0]
    log(
        "marginal-rewards",
        weight=m.weight.array,
        radix=m.radix,
        drop=m.drop,
        minimum=m.minimum,
        opening=m.opening,
    )
    return models
