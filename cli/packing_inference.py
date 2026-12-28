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
    if any(c.minimum < 0 for c in cols):
        return infer_balanced(schema, oracle, n, cols, seed, log)
    if not 2 <= len(cols) <= 3 or any(schema.fields[c.array].get("offset") for c in cols):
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


def infer_reuse(s, oracle, seed, log):
    from identify import identify
    from packing import Reusable

    if (
        s.kind not in ("int", "int64")
        or s.domain.cases
        or s.shifted
        or s.missing is not None
        or s.output.get("modulus_field")
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 1
    ):
        return []
    (n,) = s.lengths
    cols = columns(s)
    scalars = s.fields.keys() - {n} - {c.array for c in cols}
    if len(cols) != 2 or len(scalars) != 1 or s.small_bounds(n)[0] != 1 or s.small_bounds(n)[1] < 3:
        return []
    (k,) = scalars
    if (
        s.fields[k]["type"] not in ("int", "int64")
        or s.fields[k]["min"] < 0
        or s.small_bounds(k)[0] != 1
        or not 12 <= s.small_bounds(k)[1] <= 1000
    ):
        return []
    for a, b in permutations(cols):
        u = a.maximum
        if (
            a.minimum != 2
            or s.small_bounds(ref(a))[0] != 2
            or s.small_bounds(ref(b))[0] != 1
            or b.minimum != 1
            or u > 500
            or s.small_bounds(ref(a))[1] < 6
            or s.small_bounds(ref(b))[1] < 5
            or s.domain.constraints
            != [
                {
                    "kind": "bound",
                    "left": ref(b).replace("$i", "*"),
                    "right": ref(a).replace("$i", "*"),
                    "coeff": [0, 1, -1, 1],
                }
            ]
        ):
            continue

        def ask(t, rows, a=a, b=b):
            return {n: len(rows), k: t, **make_rows((a, b), rows)}

        first = oracle.ask(ask(1, [(6, 1)]))
        second = oracle.ask(ask(2, [(6, 1)]))
        base = (2 * first - second, second - first)
        costs = []
        rewards = []
        for high, low in ((2, 1), (3, 1), (3, 2), (4, 2), (5, 4)):

            def gain(t, high=high, low=low, base=base):
                return oracle.ask(ask(t, [(high, low)])) - linear(base, [t])

            v = gain(high)
            if v <= 0 or gain(high - 1) != 0:
                return []
            # On one row the distance to the second jump is the net cost.
            l, r = 0, high
            while r - l > 1:
                mid = (l + r) // 2
                if gain(high + mid) == v:
                    l = mid
                else:
                    r = mid
            if gain(high + r) != 2 * v:
                return []
            rewards.append(((1, high, low), v))
            costs.append(((1, high, low), r))
        cost = fit_integer(costs, unique=True)
        value = fit_integer(rewards, unique=True)
        if not cost or not value or max(map(abs, (*base, *cost, *value))) > 10**6:
            return []
        corners = [(2, 1), (u, 1), (u, u - 1)]
        if any(not 1 <= linear(cost, row) <= row[0] or linear(value, row) < 0 for row in corners):
            return []
        bound = abs(base[0]) + s.fields[k]["max"] * (
            abs(base[1]) + max(linear(value, row) for row in corners)
        )
        if bound >= 1 << (62 if s.kind == "int64" else 31):
            return []
        model = Reusable(n, k, a, b, base, cost, value)
        rng = Random(seed)
        probes = [
            ask(rng.randint(2, 12), [(v := rng.randint(2, 6), rng.randrange(1, v)) for _ in range(i % 3 + 1)])
            for i in range(20)
        ]
        return identify(s, oracle, [model], probes, log)
    return []


def infer_balanced(s, oracle, n, cols, seed, log):
    from identify import identify
    from packing import BalancedActions

    if (
        s.domain.cases
        or s.domain.constraints
        or len(cols) != 2
        or any(s.fields[c.array].keys() - {"type", "length", "element"} for c in cols)
    ):
        return []
    (cost, gain) = sorted(cols, key=lambda c: c.minimum)
    params = s.fields.keys() - {n, cost.array, gain.array}
    if len(params) != 1 or not cost.minimum < 0 < cost.maximum or gain.minimum < 1:
        return []
    (h,) = params
    if s.fields[h]["type"] not in ("int", "int64") or s.fields[h]["min"] != 1:
        return []
    a, b = s.small_bounds(n)
    l, r = s.small_bounds(h)
    u, v = s.small_bounds(ref(cost))
    x, y = s.small_bounds(ref(gain))
    if (
        a != 1
        or not 2 <= b <= 20
        or l != 1
        or not 7 <= r <= 128
        or not -4096 <= u < 0 < v <= 4096
        or y - x < 2
    ):
        return []

    def point(k, moves):
        return {n: len(moves), h: k, **make_rows((cost, gain), moves)}

    def ask(k, c, d):
        return oracle.ask(point(k, [(c, d)]))

    # A single repeated action separates the budget boundary from the
    # reward threshold. The latter can then be varied independently.
    ends = ask(1, u, y), ask(1, v, y)
    if ends not in ((1, -1), (-1, 1)):
        return []
    sign = 1 if ends[0] == 1 else -1
    left, right = sorted((sign * u, sign * v))
    while left + 1 < right:
        mid = (left + right) // 2
        if ask(1, mid * sign, y) == 1:
            left = mid
        else:
            right = mid

    def threshold(d, t):
        lo, hi = 0, r + 1
        while lo + 1 < hi:
            j = (lo + hi) // 2
            if 1 <= ask(j, left * sign, d) <= t:
                lo = j
            else:
                hi = j
        return lo

    rows = []
    offsets = set()
    for d in range(x, min(x + 6, y + 1)):
        one, two = threshold(d, 1), threshold(d, 2)
        if not 1 <= one < two < r:
            continue
        rows.append(((1, d), two - one))
        offsets.add(two - 2 * one)
    if len(rows) < 3 or len(offsets) != 1 or not (coeff := fit_integer(rows, unique=True)):
        return []
    model = BalancedActions(n, h, cost, gain, sign, left, tuple(coeff), offsets.pop())
    if not any(model.plans(s)):
        return []
    lo, hi = sorted((sign * u, sign * v))
    if not lo < left < hi:
        return []

    def probes():
        for a, b in product((lo, left - 1), (left + 1, hi)):
            for j in (r // 2, r):
                yield point(j, [(a * sign, x), (b * sign, min(x + 4, y))])
        rng = Random(seed)
        for j in range(12):
            yield s.draw(rng, j)

    return identify(s, oracle, [model], probes(), log)
