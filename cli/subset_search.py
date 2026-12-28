"""Learn additive coordinates and pair exclusions by intervening on short inputs."""

import random
from itertools import combinations, product

from choices import ref
from conflicts import Exclusion, Relation
from factorization import conjunctions
from history import matches_observations
from identify import observations
from indexed import Algebra
from projection import Projected, coordinates, primitive
from quotient import Axis
from quotient_search import infer_fraction, infer_quotients, single_axes
from residual import Unsupported
from subset import Layout, SubsetProbe, learnable, objectives, subset_sums


def interview(layout, schema, rng, production=False):
    """Vary columns independently, but also try exact coincidences and reversals."""

    def limits(key):
        if not production:
            return schema.small_bounds(key)
        spec = schema.columns[key]
        return spec["min"], spec["max"]

    def clamp(key, v):
        lo, hi = limits(key)
        return max(lo, min(v, hi))

    def pick(key):
        lo, hi = limits(key)
        return rng.choice((lo, hi, clamp(key, rng.randrange(-2, 7)), rng.randint(lo, hi)))

    low, high = limits(layout.length)
    keys = [ref(c) for c in layout.fields]
    for t in range(80):
        n = max(low, min(high, (1, 2, 3, 4, 2)[t % 5]))
        if n > 8:
            return
        if schema.domain.bounds.order:
            # Sampling a rectangular box and rejecting invalid rows becomes
            # exponentially unlikely to succeed when every row depends on n.
            x = schema.draw(rng, t, production=production, size=n)
            if t % 3 == 0 and not schema.domain.structural:
                for key in {col.array for col in layout.fields}:
                    x[key] = x[key][:1] * x[layout.length]
            yield x
            continue
        par = {p: pick(p) for p in layout.parameters}
        if t < 10:
            par = {p: clamp(p, 1 + (t // 5 if j % 2 else 0)) for j, p in enumerate(par)}
        rows = [[pick(k) for k in keys] for _ in range(n)]
        if t < 10:
            for i in range(n):
                rows[i] = [
                    clamp(k, 1 + ((i + j + t // 5) % 2 if t % 5 else j % 2)) for j, k in enumerate(keys)
                ]
        elif t % 3 == 0:
            for i in range(1, n):
                rows[i] = list(rows[0])
        elif par and t % 3 == 1:
            scalars = list(par.values())
            for j, key in enumerate(keys):
                rows[0][j] = clamp(key, scalars[j % len(scalars)])
        x = layout.point(par, rows)
        if schema.domain.legal(x):
            yield x


def diff_probes(layout, schema, rng, production=False):
    for key in layout.fields:
        index = layout.fields.index(key)
        spec = schema.columns[ref(key)]
        a, b = (spec["min"], spec["max"]) if production else schema.small_bounds(ref(key))
        for t, obj in enumerate(interview(layout, schema, rng, production)):
            if obj[layout.length] < 2:
                continue
            d = obj[layout.parameters[0]] if layout.parameters else 1
            gap = (0, 1, 2, d - 1, d, d + 1, b - a)[t % 7]
            if not 0 <= gap <= b - a:
                continue
            rows = [[c.value(obj, i) for c in layout.fields] for i in range(obj[layout.length])]
            start = rng.randint(a, b - gap)
            for i, row in enumerate(rows):
                row[index] = min(b, start + (i % 3) * gap)
            point = layout.point({p: obj[p] for p in layout.parameters}, rows)
            if schema.domain.legal(point):
                yield point


def completions(layout, schema, rng, equations):
    """Make the entire selection hit a guard, then vary unrelated coordinates."""
    low, high = schema.small_bounds(layout.length)
    if not low <= 2 <= high:
        return
    keys = [ref(c) for c in layout.fields]

    def clamp(k, v):
        lo, hi = schema.small_bounds(k)
        return min(hi, max(lo, v))

    for eq in equations:
        for t in range(20):
            par = {p: clamp(p, 1 + t % 3) for p in layout.parameters}
            rows = [[clamp(k, rng.randint(1, 3)) for k in keys] for _ in range(2)]
            if t < 8:
                rows[0] = [clamp(k, 1) for k in keys]
                rows[1] = [clamp(k, 1 + t // 4) for k in keys]
            obj = layout.point(par, rows)
            for p in dict.fromkeys(p for _, _, p in eq if p):

                def residual(value, p=p, obj=obj, eq=eq):
                    d, target = coordinates(layout, eq, {**obj, p: value})
                    return sum(d) - target

                intercept = residual(0)
                slope = residual(1) - intercept
                if not slope or intercept % slope:
                    continue
                y = -intercept // slope
                if clamp(p, y) != y:
                    continue
                par[p] = y
                for i, k in enumerate(keys):
                    if any(col == k for _, col, _ in eq):
                        continue
                    for delta in (0, 1, 2, 3):
                        varied = list(rows[1])
                        varied[i] = clamp(k, rows[0][i] + delta)
                        point = layout.point(par, [rows[0], varied])
                        if learnable(schema, point):
                            yield point
                x = layout.point(par, rows)
                if learnable(schema, x):
                    yield x
                break


def separate(models, layout, schema, oracle, rng, probes):
    # Never label a point outside the small contract with an oracle answer.
    # If only such a point separates two explanations, report ambiguity.
    for large in (False, True):
        for x in probes(layout, schema, rng, large):
            if len(models) <= 1:
                break
            oracle.budget.remaining()
            ys = [m.evaluate(x) for m in models]
            if len(set(ys)) == 1:
                continue
            if not learnable(schema, x):
                return []
            value = oracle.ask(x)
            models = [model for model, y in zip(models, ys, strict=True) if y == value]
    return models


def infer_exclusion(layout, schema, oracle, samples, rng, hints):
    if len(layout.fields) > 4 or len(layout.parameters) > 1 or any(y < 0 for _, y in samples):
        return []
    if schema.small_bounds(layout.length)[1] < 3:
        return []
    gaps = [("==", k) for k in range(4)] + [("<=", k) for k in range(1, 4)]
    for _, op, gap in hints.get("distances", ()):
        if isinstance(gap, int) and gap >= 0 and op in ("<", "<=", "==") and (op, gap) not in gaps:
            gaps.append((op, gap))
    for p in layout.parameters:
        if schema.fields[p]["min"] >= 0:
            gaps.extend((op, p) for op in ("==", "<", "<="))
    models = []
    for score in objectives(layout, schema, pairs=True):
        for key, (op, gap) in product(layout.fields, gaps):
            for empty in (True, False) if score.algebra == Algebra.COUNT else (True,):
                models.append(Exclusion(key, op, gap, layout.length, score, empty))
    models.sort(key=lambda m: [ref(m.key), m.relation, m.gap] not in hints.get("distances", ()))
    for obj, y in sorted(samples, key=lambda s: s[0][layout.length]):
        models = [m for m in models if m.evaluate(obj) == y]
        if not models:
            return []
    models = separate(models, layout, schema, oracle, rng, diff_probes)
    if not models:
        return []
    # An additive score alone is not evidence for any particular edge relation.
    # Require examples both creating and breaking an edge, including duplicates.
    for i, x in enumerate(diff_probes(layout, schema, rng)):
        if i >= 12:
            break
        y = oracle.ask(x)
        models = [m for m in models if m.evaluate(x) == y]
        if not models:
            return []
    data = list(observations(schema, oracle))

    def informative(m):
        patterns = set()
        for obj, _ in data:
            d = m.distance(obj)
            for i, j in combinations(range(obj[m.length]), 2):
                patterns.add(m.conflict(m.key.value(obj, i), m.key.value(obj, j), d))
        return len(patterns) == 2

    return [m for m in models if informative(m) and matches_observations(schema, m, oracle)]


def evidence(layout, schema, oracle, samples, rng):
    """Find indivisible feasible subsets without access to the selected mask."""
    data = list(samples)
    for j, x in enumerate(interview(layout, schema, rng)):
        if j >= 12:
            break
        data.append((x, oracle.ask(x)))
    optimize = any(y == -1 for _, y in data)

    def positive(y):
        return y != -1 if optimize else y > 0

    witnesses = []
    budget = 20
    for obj, y in sorted(data, key=lambda s: s[0][layout.length]):
        if not positive(y) or not obj[layout.length]:
            continue
        x = obj
        n = x[layout.length]
        # A non-zero residue on a larger input does not tell us whether a
        # proper subset vanished modulo m. Only use singleton witnesses there.
        if n > 1 and (schema.kind == "modular" or not optimize and schema.kind != "bool"):
            continue
        if n > 1 and (schema.small_bounds(layout.length)[0] > 1 or n > 6 or schema.domain.constraints):
            continue
        for i in range(n - 1, -1, -1):
            if x[layout.length] <= 1 or not budget:
                break
            smaller = {**x, layout.length: x[layout.length] - 1}
            for col in layout.fields:
                a = x[col.array]
                smaller[col.array] = a[:i] + a[i + 1 :]
            if not learnable(schema, smaller):
                break
            budget -= 1
            if positive(oracle.ask(smaller)):
                x = smaller
        # For ordinary reachability the existence of a solution is monotone
        # under insertion. A full, successful deletion pass isolates one.
        if x[layout.length] == 1 or (budget and not schema.domain.constraints):
            witnesses.append(x)
        if len(witnesses) >= 10:
            break
    if not witnesses and schema.small_bounds(layout.length)[0] <= 1 <= schema.small_bounds(layout.length)[1]:
        # Move just one component away from the diagonal. In particular this
        # can expose a ratio even when modular subset counts have cancelled.
        par = {p: schema.small_bounds(p)[0] for p in layout.parameters}
        bounds = [schema.small_bounds(ref(c)) for c in layout.fields]
        base = [max(lo, min(hi, 1)) for lo, hi in bounds]
        for index, (lo, hi) in enumerate(bounds):
            for value in dict.fromkeys((lo, hi, 2, 3, 4)):
                if lo <= value <= hi:
                    row = base.copy()
                    row[index] = value
                    x = layout.point(par, [row])
                    if learnable(schema, x) and positive(oracle.ask(x)):
                        witnesses.append(x)
    return witnesses


def infer_equations(layout, witnesses, hints):
    """Sparse integer null vectors over totals, cardinality and scalar products."""
    keys = [ref(c) for c in layout.fields]
    atoms = list(product([*keys, "#", ""], ["", *layout.parameters]))
    pool = {}

    def add(terms):
        eq = primitive(terms)
        if not eq or not any(key and key != "#" for _, key, _ in eq):
            return
        if any((key, param) not in features for _, key, param in eq):
            return
        pool[eq] = None

    features = {a: [] for a in atoms}
    for x in witnesses:
        n = x[layout.length]
        row = {ref(c): sum(c.value(x, i) for i in range(n)) for c in layout.fields}
        row.update({"#": n, "": 1})
        for col, param in atoms:
            features[col, param].append(row[col] * (x[param] if param else 1))

    for eq in hints.get("equations", ()):
        add(eq)
    for a in keys:
        add([(1, a, "")])
    # Fit a primitive coefficient ratio to an isolated positive observation.
    for a, b in combinations(atoms, 2):
        if not a[0] and not b[0]:
            continue
        for u, v in zip(features[a], features[b], strict=True):
            if u and v:
                add([(v, *a), (-u, *b)])
                break
        for sign in (-1, 1):
            add([(1, *a), (sign, *b)])
    # Two independent observations determine a three-term relation up to
    # scaling. Restrict the columns before taking minors to bound the search.
    simple = [a for a in atoms if not a[1] or not a[0] or a[0] == "#"]
    for a, b, c in combinations(simple, 3):
        if not a[0] or sum(not t[0] for t in (a, b, c)) > 1:
            continue
        for s, t in product((-1, 1), repeat=2):
            add([(1, *a), (s, *b), (t, *c)])
        rows = zip(features[a], features[b], features[c], strict=True)
        first = next((row for row in rows if any(row)), None)
        if first:
            u, v, w = first
            for x, y, z in rows:
                coeff = (v * z - w * y, w * x - u * z, u * y - v * x)
                if any(coeff):
                    add([(k, *atom) for k, atom in zip(coeff, (a, b, c), strict=True)])
                    break

    def fits(eq):
        return all(sum(k * features[key, p][i] for k, key, p in eq) == 0 for i in range(len(witnesses)))

    return [eq for eq in pool if fits(eq)]


def hits(layout, eq, obj):
    shifts, target = coordinates(layout, eq, obj)
    return sum(1 << i for i, s in enumerate(subset_sums(shifts)) if s == target)


def spacing_rules(layout, schema):
    for key in layout.fields:
        for gap in range(4):
            yield Relation(key, "<=", gap)
        for param in layout.parameters:
            if schema.fields[param]["min"] >= 0:
                for op in ("<", "<="):
                    yield Relation(key, op, param)


def conflict_masks(rule, layout, x):
    n = x[layout.length]
    pairs = []
    for i, j in combinations(range(n), 2):
        if rule.conflict(rule.key.value(x, i), rule.key.value(x, j), rule.distance(x)):
            pairs.append((1 << i) | (1 << j))
    return sum(1 << mask for mask in range(1, 1 << n) if any(mask & p == p for p in pairs))


def observation_test(probes, objective):
    """Convert an aggregate answer into constraints on accepted subsets."""
    forbidden = 0
    required = []
    counts = []
    for probe, y, shift, full in probes:
        if objective.optimize:
            if y == -1:
                forbidden |= full
                continue
            totals = probe.totals(objective.score)
            equal = better = 0
            for i, score in enumerate(totals):
                if score == y:
                    equal |= 1 << i
                elif (score < y) == (objective.algebra == Algebra.MIN):
                    better |= 1 << i
            if not equal:
                return None
            required.append((equal << shift, 1))
            forbidden |= better << shift
        elif y < 0 or y > full.bit_count():
            return None
        elif not y and (not objective.modulus or objective.modulus > full.bit_count()):
            forbidden |= full
        else:
            if y:
                required.append((full, y))
            if objective.algebra == Algebra.COUNT:
                counts.append((full, y))

    def conflict(active):
        for bits, minimum in required:
            if (bits & active).bit_count() < minimum:
                return None
        if bad := active & forbidden:
            return bad & -bad
        for bits, y in counts:
            survivors = active & bits
            count = survivors.bit_count()
            if (count % objective.modulus if objective.modulus else count) != y:
                return survivors
        return 0

    return conflict, forbidden


def compose(layout, probes, signatures, scores, budget, *, mixed):
    """Choose guards jointly, without assuming their individual answers match."""
    universe = sum(full for _, _, _, full in probes)
    nonempty = universe ^ sum(1 << shift for _, _, shift, _ in probes)
    models = []
    for objective, (test, forbidden) in scores:
        for active in (nonempty, universe) if mixed else (nonempty,):
            # The second search only adds answers that actually use the empty
            # subset. Once no empty subset survives, the first search covers it.
            def check(bits, active=active, test=test):
                return None if active == universe and not bits & ~nonempty else test(bits)

            for guards in conjunctions(active, signatures, check, budget, forbidden=forbidden):
                bounds = tuple(a for a in guards if isinstance(a, Axis))
                if mixed and not bounds:
                    continue
                spacing = [g for g in guards if isinstance(g, Relation)]
                if len(spacing) > 1:
                    continue
                equations = tuple(g for g in guards if isinstance(g, tuple))
                if not equations and not bounds:
                    continue
                if active == universe:
                    accepted = nonempty
                    for rule in guards:
                        accepted &= signatures[rule]
                    if test(accepted) == 0:
                        continue
                models.append(
                    Projected(
                        layout, equations, objective, next(iter(spacing), None), bounds, active == universe
                    )
                )
                if len(models) > 256:
                    raise Unsupported("too many consistent subset models")
    return models


def fit_guards(layout, schema, oracle, rng, models):
    models = [m for m in models if matches_observations(schema, m, oracle)]
    if models:
        axes = list(dict.fromkeys(eq for model in models for eq in model.equations))
        for x in completions(layout, schema, rng, axes[:6]):
            if len(models) <= 1:
                break
            oracle.budget.remaining()
            values = [m.evaluate(x) for m in models]
            if len(set(values)) > 1:
                y = oracle.ask(x)
                models = [m for m, v in zip(models, values, strict=True) if v == y]
    return separate(models, layout, schema, oracle, rng, interview)


def subset_constraints(layout, schema, oracle, samples, rng, hints, log):
    if any(y < -1 for _, y in samples) or schema.small_bounds(layout.length)[0] > 8:
        return
    witnesses = evidence(layout, schema, oracle, samples, rng)
    small = sorted(
        ((x, y) for x, y in observations(schema, oracle) if x[layout.length] <= 8),
        key=lambda xy: (xy[1] <= 0, xy[0][layout.length]),
    )
    if len({y for _, y in small}) < 2:
        return
    # Bound the working table only. Every surviving model is checked against
    # all observations by its independent sparse interpreter.
    if len(small) > 96:
        small = [small[i * (len(small) - 1) // 95] for i in range(96)]
    probes = []
    offset = 0
    for x, y in small:
        n = x[layout.length]
        full = ((1 << (1 << n)) - 1) << offset
        probes.append((SubsetProbe(x, n), y, offset, full))
        offset += 1 << n
    scores = [(o, test) for o in objectives(layout, schema) if (test := observation_test(probes, o))]
    if not scores:
        return
    signatures = {}

    def record(rule, evaluate):
        oracle.budget.remaining()
        accepted = 0
        for probe, y, shift, full in probes:
            masks = evaluate(probe) & (full >> shift)
            if y > 0 and not masks or y > 1 and not masks & ~1:
                return
            accepted |= masks << shift
        signatures[rule] = accepted

    equations = infer_equations(layout, witnesses, hints)
    for eq in equations:
        record(eq, lambda p, eq=eq: hits(layout, eq, p.obj))
    log("projection", witnesses=len(witnesses), equations=len(equations), surviving=len(signatures))
    have_equations = bool(signatures)

    def fit(mixed):
        if not mixed and not have_equations:
            return []
        try:
            models = compose(layout, probes, signatures, scores, oracle.budget, mixed=mixed)
        except Unsupported as error:
            log("subset-prune", reason=str(error))
            return []
        log("subset-prune", consistent=len(models), guards=len(signatures), mixed=mixed)
        return fit_guards(layout, schema, oracle, rng, models) if models else []

    for rule in spacing_rules(layout, schema):
        record(rule, lambda p, rule=rule: ~conflict_masks(rule, layout, p.obj))
    yield fit(False)

    # Add the bounded axes only when the simpler schedules failed.
    columns = [c for c in layout.fields if c.minimum >= 0]
    for axis in single_axes(layout, schema, columns):
        record(axis, lambda p, axis=axis: p.accepted((axis,)))
    yield fit(True)


def subset_groups(schema, oracle, samples, seed, hints, log):
    layout = Layout.from_schema(schema)
    if not layout or not samples:
        return
    rng = random.Random(seed ^ 0xC105E)
    hints = hints.get("subset", {})
    if not hints.get("equations"):
        yield infer_exclusion(layout, schema, oracle, samples, rng, hints)
    combined = subset_constraints(layout, schema, oracle, samples, rng, hints, log)
    yield next(combined, [])
    if hints.get("equations"):
        yield infer_exclusion(layout, schema, oracle, list(observations(schema, oracle)), rng, hints)
    for infer in (infer_quotients, infer_fraction):
        models = infer(layout, schema, oracle, log)
        if models:
            yield separate(models, layout, schema, oracle, rng, interview)
    yield from combined


def infer_rule(s, oracle, seed, log):
    """Synthesize one shared Boolean function for all sites of a labelled set."""
    from identify import identify
    from mask_dynamics import SiteRule

    if s.kind != "modular" or s.output.get("modulus", 1 << 31) >= 1 << 31:
        return []
    form = s.integer_sequence(1, constraints=("bound",))
    if not form:
        return []
    size, field, params = form
    if len(params) != 1 or not 2 <= s.fields[size]["max"] <= 16:
        return []
    n = params[0]
    if (
        s.domain.constraints != [{"kind": "bound", "left": field + "[*]", "right": size}]
        or s.fields[field]["element"]["min"] != 1
        or s.fields[n]["min"] < 1
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(size)[0] != 1
        or s.small_bounds(size)[1] < 3
        or s.small_bounds(n)[1] < 4
        or s.small_bounds(n)[1] > 64
        or s.small_bounds(size)[1] > 9
    ):
        return []
    mod = s.output["modulus"]
    # Each site has a private bit. Encode its enabled value by zero.
    # On the selected site the old bit is known, eliminating two free entries.
    candidates = [
        SiteRule(size, field, n, mod, t, rev) for t in product((0, 1), repeat=6) for rev in (False, True)
    ]

    def probes():
        for m in (1, 2, 3):
            for steps in (2, 3, 4):
                for a in product(range(1, m + 1), repeat=m):
                    x = {size: m, n: steps, field: list(a)}
                    if s.within_small(x) and s.domain.legal(x):
                        yield x

    return identify(s, oracle, candidates, probes(), log)
