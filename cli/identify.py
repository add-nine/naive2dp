"""Eliminate finite hypotheses using cached observations and separating probes."""


def identify(schema, oracle, models, probes, log):
    live = list(models)
    if not live:
        return []
    for text in sorted(oracle.observed.intersection(oracle.cache)):
        oracle.budget.remaining()
        obj = schema.parse(text)
        live = [m for m in live if schema.same(m.evaluate(obj), oracle.cache[text])]
        if not live:
            return []
    for i, obj in enumerate(probes):
        oracle.budget.remaining()
        predictions = [m.evaluate(obj) for m in live]
        if i >= 12 and all(y == predictions[0] for y in predictions):
            continue
        y = oracle.ask(obj)
        live = [m for m, v in zip(live, predictions, strict=True) if schema.same(v, y)]
        if not live:
            return []
        if i >= 11 and len(live) == 1:
            log("identify", model=live[0].describe(), probes=i + 1)
            return live
    # Don't choose an arbitrary representative of an unresolved tie.
    return []
