"""Eliminate finite hypotheses using cached observations and separating probes."""


def observations(schema, oracle, *, exclude=()):
    """Replay only answered inputs in the active search window."""
    for key in sorted(oracle.observed.intersection(oracle.cache)):
        if key not in exclude:
            oracle.budget.remaining()
            yield schema.parse(key), oracle.cache[key]


def identify(schema, oracle, models, probes, log):
    live = list(models)
    if not live:
        return []
    tested = oracle.observed.intersection(oracle.cache)
    for obj, value in observations(schema, oracle):
        live = [m for m in live if schema.same(m.evaluate(obj), value)]
        if not live:
            return []
    for i, obj in enumerate(probes):
        oracle.budget.remaining()
        key = schema.encode(obj)
        if key not in tested:
            predictions = [m.evaluate(obj) for m in live]
            if i >= 12 and all(y == predictions[0] for y in predictions):
                continue
            y = oracle.ask(obj)
            tested.add(key)
            live = [m for m, v in zip(live, predictions, strict=True) if schema.same(v, y)]
            if not live:
                return []
        if i >= 11 and len(live) == 1:
            log("identify", model=live[0].describe(), probes=i + 1)
            return live
    # Don't choose an arbitrary representative of an unresolved tie.
    return []
