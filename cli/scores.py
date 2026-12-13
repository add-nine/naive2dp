"""Learn a choice-dependent objective from ordinary arrays of scores."""

from dataclasses import replace
from functools import partial
from itertools import product

from choices import ChoiceScan
from history import challenges, matches_observations
from indexed import Algebra, Column
from residual import Unobservable, Unsupported, discover


def score_layout(schema):
    if schema.kind not in ("int", "int64") or len(schema.fields) != 2:
        return None
    for key, spec in schema.fields.items():
        if spec["type"] == "array" and spec["element"]["type"] in ("int", "int64"):
            n = spec["length"]
            lo, hi = schema.small_bounds(n)
            if lo <= 1 and hi >= 3:
                return n, key
    return None


def infer_scores(schema, oracle, samples, seed, log):
    layout = score_layout(schema)
    if not layout:
        return []
    n, key = layout
    lo, hi = schema.small_bounds(key + "[$i]")
    start, upper = schema.small_bounds(n)
    spec = schema.fields[key]["element"]
    actions = (None, Column(key, "", spec["max"], spec["min"]))
    signed = lo < 0 < hi
    if not signed and (spec["min"] < 0 or hi <= lo):
        return []
    if signed and min(-lo, hi) < 2:
        return []
    # Raising a single value by d changes the optimum by an amount in [0,d].
    # Reject incompatible objectives cheaply before attempting table closure.
    for b in (hi, lo):
        for x, y in (([lo, b], [hi, b]), ([b, lo], [b, hi])):
            low_value = oracle.ask({n: 2, key: x})
            high_value = oracle.ask({n: 2, key: y})
            if not 0 <= high_value - low_value <= hi - lo:
                return []
    words = tuple(challenges(upper, seed))
    candidates = []
    for algebra in (Algebra.MAX, Algebra.MIN):
        direction = 1 if algebra == Algebra.MAX else -1

        def query(word, empty, direction=direction):
            size = len(word)
            if not size and start:
                return empty
            if not start <= size <= upper:
                raise Unobservable("unavailable length")
            selected = word.count("1")
            if signed:
                # On a +/-B probe, choosing a different mask loses B times its
                # Hamming distance from this word. Equal residuals at two
                # scales imply the selected word was optimal at the larger one.
                magnitude = min(-lo, hi, 10**6)

                def residual(b):
                    items = [direction * b if c == "1" else -direction * b for c in word]
                    return oracle.ask({n: size, key: items}) - direction * selected * b

                value = residual(magnitude)
                return value if value == residual(magnitude // 2) else None
            # For nonnegative scores the downward (max) or upward (min)
            # closure of the feasible set has the same optimum.
            if direction == 1:
                if selected and (size - selected) * lo >= hi:
                    raise Unobservable("insufficient score separation")
                values = [hi if c == "1" else lo for c in word]
                return 0 if oracle.ask({n: size, key: values}) >= selected * hi else None
            if selected < size and selected * lo >= hi:
                raise Unobservable("insufficient score separation")
            values = [lo if c == "1" else hi for c in word]
            return 0 if 0 <= oracle.ask({n: size, key: values}) <= selected * lo else None

        def check(machine, ask, algebra=algebra):
            model = ChoiceScan(n, actions, algebra, machine)
            for x, y in samples:
                if model.evaluate(x) == y:
                    continue
                if x[n] <= 12:
                    for bits in product("01", repeat=x[n]):
                        w = "".join(bits)
                        try:
                            if machine.predict(w) != ask(w):
                                return w
                        except Unobservable:
                            continue
                raise Unsupported("score mismatch")
            return None

        for empty in (0, None) if start else (0,):
            try:
                control, evidence = discover(partial(query, empty=empty), words, check, signed=signed)
            except Unsupported as error:
                log("history", mode=algebra, reason=str(error))
                continue
            model = ChoiceScan(n, actions, algebra, control)
            if model not in candidates and matches_observations(schema, model, oracle):
                evidence.update(
                    observation="signed scores" if signed else "monotone closure", missing_empty=empty
                )
                candidates.append(replace(model, discovery=evidence))
                log(
                    "history",
                    mode=algebra,
                    states=len(control.edges),
                    histories=evidence["tested_histories"],
                    splits=len(evidence["splits"]),
                )
        consistent = [m for m in candidates if matches_observations(schema, m, oracle)]
        if consistent:
            return consistent
    return []
