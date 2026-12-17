"""Turn a value-only optimizer into a membership oracle for a language of masks."""

from dataclasses import replace
from random import Random

from choices import columns, ref
from cost_automaton import Costs, CostScan, schedule, separating_tails
from history import matches_observations
from residual import Unobservable, Unsupported, discover


def layout(schema):
    if (
        schema.kind not in ("int", "int64")
        or len(schema.lengths) != 1
        or any(r["kind"] != "sum" for r in schema.domain.constraints)
    ):
        return
    n = next(iter(schema.lengths))
    cols = columns(schema)
    if not 1 <= len(cols) <= 3 or min(c.minimum for c in cols) < 0:
        return
    extras = set(schema.fields) - {n} - {c.array for c in cols}
    if len(extras) > 1 or (not extras and len(cols) == 1):
        return
    tag = next(iter(extras), "")
    alphabet = " "
    if tag:
        s = schema.fields[tag]
        if s["type"] != "string" or s.get("offset") or s.get("spaced"):
            return
        alphabet = s["alphabet"]
    offsets = tuple(schema.fields[c.array].get("offset", 0) for c in cols)
    if any(d not in (0, -1) for d in offsets) or len(alphabet) * (1 << len(cols)) > 12:
        return
    lo, hi = schema.small_bounds(n)
    if lo != schema.fields[n]["min"] or not 1 <= lo <= 4 or hi < lo + 3:
        return
    return Costs(n, cols, offsets, tag, alphabet, 1, 0)


def orient(c, oracle, rng, low, high, floor, top):
    """Infer convexity/concavity and the monotone direction of each column."""

    def ask(tags, rows):
        return oracle.ask(c.pack(tags, rows))

    direction = 0
    signs = [0] * len(c.cols)
    upper = min(top // 2, 13 * floor)

    def add(a, b):
        return [[u + v for u, v in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)]

    def draw(n):
        return [[rng.randint(floor, upper) for _ in c.cols] for _ in range(n)]

    for trial in range(12):
        if trial < 3:
            n = rng.randint(low + 1, min(high, low + 4))
            tags = rng.choices(range(len(c.alphabet)), k=n)
            x, y = draw(n), draw(n)
        else:
            # A short random tag sequence may never force a choice. Probe
            # long runs and opposing price vectors to expose competing paths.
            n = high
            tags = (
                [(trial - 3) % len(c.alphabet)] * n
                if trial < 3 + len(c.alphabet)
                else rng.choices(range(len(c.alphabet)), k=n)
            )
            x = draw(n)
            y = [[upper + floor - v for v in row] for row in x]
        fx = ask(tags, x)
        if ask(tags, add(x, x)) != 2 * fx:
            raise Unsupported("nonhomogeneous prices")
        # A minimum of linear forms is superadditive, a maximum subadditive.
        gap = ask(tags, add(x, y)) - fx - ask(tags, y)
        if gap:
            if direction * gap < 0:
                raise Unsupported("inconsistent curvature")
            direction = 1 if gap > 0 else -1
        for j in range(len(c.cols)):
            z = [row[:] for row in x]
            for row in z:
                row[j] = floor
            diff = fx - ask(tags, z)
            if diff:
                if signs[j] * diff < 0:
                    raise Unsupported("nonmonotone column")
                signs[j] = 1 if diff > 0 else -1
        if trial >= 2 and direction and all(signs):
            return replace(
                c, direction=direction, complement=sum(1 << j for j, s in enumerate(signs) if s != direction)
            )
    raise Unsupported("cost direction is unobservable")


def expose(c, tags, rows, y, ask, bounds):
    """Extract one optimal mask path by fixing ties one coordinate at a time."""
    path = []
    rows = [row[:] for row in rows]
    for i, (tag, row) in enumerate(zip(tags, rows, strict=True)):
        mask = 0
        for j, (_, hi) in enumerate(bounds):
            if i >= len(rows) + c.offsets[j]:
                continue
            # If raising a price leaves the minimum unchanged, keep it raised
            # to exclude all optimal paths using this coordinate. At the upper
            # endpoint lower it instead, favoring paths that include it.
            step = 1 if row[j] < hi else -1
            row[j] += step
            new = ask(tags, rows)
            if new - y not in (0, step):
                raise Unsupported("nonbinary feature")
            take = new != y
            mask |= int(take) << j
            if take == (step < 0):
                y = new
            else:
                row[j] -= step
        path.append(tag * c.masks + mask)
    if sum(v for z, row in zip(path, rows, strict=True) for j, v in enumerate(row) if z >> j & 1) != y:
        raise Unsupported("cost does not decompose into selected entries")
    return tuple(path)


def monotone_witness(machine, costs, test):
    """Every legal mask remains legal when one more price is allowed."""
    tails = separating_tails(machine)
    witnesses = []
    for prefix, row in zip(machine.access, machine.edges, strict=True):
        for a, edge in enumerate(row):
            for j in range(len(costs.cols)):
                b = a | 1 << j
                suffix = tails.get((edge[0], row[b][0]))
                if suffix is not None:
                    witnesses.append((prefix + (a,) + suffix, prefix + (b,) + suffix))
    if witnesses:
        a, b = min(witnesses, key=lambda w: len(w[0]))
        return a if test(a) is None else b


def recover(schema, oracle, c, rng):
    low, high = schema.small_bounds(c.length)
    high = min(high, 14)
    bounds = [schema.small_bounds(ref(col)) for col in c.cols]
    floor = max(1, max(a for a, _ in bounds))
    top = min(b for _, b in bounds)
    barrier = high * len(c.cols) * floor + 1
    if barrier > top:
        raise Unsupported("insufficient price separation")
    c = orient(c, oracle, rng, low, high, floor, top)

    def ask(tags, rows):
        value = oracle.ask(c.pack(tags, rows))
        return c.direction * value + c.bias(rows)

    def query(word):
        if len(word) < low:
            return None
        if len(word) > high:
            raise Unobservable("need longer price probes")
        tags = [letter // c.masks for letter in word]
        rows = [[floor if letter >> j & 1 else barrier for j in range(len(c.cols))] for letter in word]
        for j, d in enumerate(c.offsets):
            if d:
                rows[-1][j] = 0
        value = ask(tags, rows)
        if not 0 <= value <= sum(map(sum, rows)):
            raise Unsupported("out of range loss")
        return 0 if value < barrier else None

    examples = []
    for n in range(low, high + 1):
        for i in range(3):
            tags = tuple(rng.choices(range(len(c.alphabet)), k=n))
            rows = [
                [rng.randint(floor, min(top, 53 * floor)) if r < n + d else 0 for d in c.offsets]
                for r in range(n)
            ]
            examples.append((tags, rows, ask(tags, rows)))

    def separate(machine, test):
        if witness := monotone_witness(machine, c, test):
            return witness

        def observations():
            yield from examples
            for text in sorted(oracle.observed.intersection(oracle.cache)):
                tags, rows = c.unpack(schema.parse(text))
                if low <= len(tags) <= high:
                    yield tags, rows, c.direction * oracle.cache[text] + c.bias(rows)

        for tags, rows, value in observations():
            oracle.budget.remaining()
            predicted, path = c.optimum(machine, tags, rows)
            if predicted == value:
                continue
            if predicted is None or predicted > value:
                path = expose(c, tags, rows, value, ask, bounds)
            if test(path) == machine.predict(path):
                raise Unsupported("unexplained aggregate mismatch")
            return path
        return None

    arity = len(c.alphabet) * c.masks
    challenges = [(c.masks - 1,) * low]
    for n in range(low, min(high, low + 3) + 1):
        challenges.extend(tuple(rng.choices(range(arity), k=n)) for _ in range(6))
    machine, evidence = discover(query, challenges, separate, max_states=36, max_words=3500, arity=arity)
    evidence.update(observation="minimum over subsets of allowed entries", barrier=barrier)
    result = CostScan(c, machine, *schedule(c, machine, low, schema.fields[c.length]["max"]), evidence)
    if not matches_observations(schema, result, oracle):
        raise Unsupported("aggregate mismatch")
    return result


def infer_cost_language(schema, oracle, seed, log):
    if c := layout(schema):
        try:
            model = recover(schema, oracle, c, Random(seed ^ 0x71F9))
        except Unsupported as error:
            log("cost-language", declined=str(error))
        else:
            log(
                "cost-language",
                states=len(model.states),
                arcs=len(model.arcs),
                splits=len(model.discovery["splits"]),
            )
            return [model]
    return []
