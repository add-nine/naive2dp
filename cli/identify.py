"""Eliminate finite hypotheses using cached observations and separating probes."""

from collections import Counter
from itertools import islice

from contract import Failure
from experiments import priority


def valid_probe(s, x):
    """Check tailored probes, including implicit lengths and full field bounds."""
    try:
        return s.within_small(x) and s.domain.legal(x) and s.parse(s.encode(x)) == x
    except Failure:
        return False


def observations(schema, oracle, *, exclude=()):
    """Replay only answered inputs in the active search window."""
    for key in sorted(oracle.observed.intersection(oracle.cache)):
        if key not in exclude:
            oracle.budget.remaining()
            yield schema.parse(key), oracle.cache[key]


def consistent(schema, oracle, models):
    """Every provider must also explain evidence collected by the other providers."""
    live = list(models)
    if not live:
        return []
    for x, y in observations(schema, oracle):
        out = []
        for m in live:
            oracle.budget.remaining()
            if schema.same(m.evaluate(x), y):
                out.append(m)
        live = out
        if not live:
            break
    return live


def discriminate(schema, oracle, models, probes, *, audit=0):
    """Prefer a small worst-case survivor group, then a shorter input.

    For exact outputs each distinct prediction defines one possible group.
    Tolerances may overlap, so use a disagreement only for floating point.
    The first audit probes are mandatory even if all predictions agree.
    """
    tested = oracle.observed.intersection(oracle.cache)
    probes = iter(probes)
    live = list(models)
    examined = 0
    while live and (len(live) > 1 or examined < audit):
        # Avoid speculative evaluations of large families. Recompute
        # scores after each answer, reusing all surviving predictions.
        width = 4 if 2 <= len(live) <= 32 and not schema.floating else 1
        if examined < audit:
            width = min(width, audit - examined)
        pending = []
        batch = list(islice(probes, width))
        if not batch:
            break
        for x in batch:
            oracle.budget.remaining()
            key = schema.encode(x)
            examined += 1
            if key not in tested:
                tested.add(key)
                values = [m.evaluate(x) for m in live]
                pending.append((x, values, len(key)))
        ids = list(range(len(live)))

        def score(probe, ids):
            _, values, cost = probe
            if schema.floating:
                return int(priority((values[j] for j in ids), same=schema.same)[0]), -cost
            counts = Counter(tuple(values[j]) if isinstance(values[j], list) else values[j] for j in ids)
            return len(ids) - max(counts.values()), -cost

        while ids and pending:
            j = max(range(len(pending)), key=lambda i, ids=ids: score(pending[i], ids))
            if examined > audit and not score(pending[j], ids)[0]:
                break
            x, values, _ = pending.pop(j)
            y = oracle.ask(x)
            ids = [i for i in ids if schema.same(values[i], y)]
        live = [live[j] for j in ids]
    return live, examined


def identify(schema, oracle, models, probes, log, *, audit=12):
    live = consistent(schema, oracle, models)
    live, n = discriminate(schema, oracle, live, probes, audit=audit)
    if n >= audit and len(live) == 1:
        log("identify", model=live[0].describe(), probes=n)
        return live
    # Don't choose an arbitrary representative of an unresolved tie.
    return []


def separate_boundary(schema, oracle, models, probes, log):
    """Use costly profiled inputs only when they can distinguish surviving candidates."""
    from copy import copy

    if len(models) < 2 or not hasattr(oracle, "window"):
        return models
    boundary = copy(schema)
    boundary.small = getattr(schema, "checked_boundary", schema.small)
    unanswered = []
    for x in probes:
        if (
            boundary.within_small(x)
            and boundary.domain.legal(x)
            and boundary.encode(x) not in oracle.observed
        ):
            unanswered.append(x)
    live = models
    while len(live) > 1 and unanswered:
        best = None
        for i, x in enumerate(unanswered):
            oracle.budget.remaining()
            groups = Counter(m.evaluate(x) for m in live)
            score = (len(live) - max(groups.values()), -len(boundary.encode(x)))
            if score[0] and (best is None or score > best[0]):
                best = score, i
        if not best:
            break
        x = unanswered.pop(best[1])
        with oracle.window(boundary):
            y = oracle.ask(x)
        size = len(live)
        live = [m for m in live if schema.same(m.evaluate(x), y)]
        log("separate", candidates=size, remaining=len(live), extended=not schema.within_small(x))
    return live
