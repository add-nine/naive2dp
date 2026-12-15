"""Structured validation inputs drawn independently of training and random holdouts."""

import random


def boundaries(schema, seed):
    """Exercise equal keys, one exceptional position and both orders at the size limit."""
    rng = random.Random(seed ^ 0x67C9E2)
    # Change entire records together. Never detach columns from their constraints.
    for i in range(8):
        obj = schema.draw(rng, i + 3, size=2**63)
        for key, spec in schema.fields.items():
            kind = spec["type"]
            if kind not in ("array", "string") or len(obj[key]) < 2:
                continue
            values = obj[key]
            if kind == "array" and spec["element"]["type"] in ("row", "word"):
                continue
            if i < 2:

                def order(v):
                    return tuple(v.values()) if isinstance(v, dict) else v

                seq = sorted(values, key=order, reverse=bool(i))
            elif i == 2:
                seq = [values[0]] * len(values)
            elif i == 3:
                seq = [values[j % 2] for j in range(len(values))]
            else:
                seq = [values[0]] * len(values)
                pos = (0, len(seq) // 2, -1, -2)[i - 4]
                seq[pos] = values[1]
            obj[key] = "".join(seq) if kind == "string" else seq
        if schema.within_small(obj) and schema.domain.legal(obj):
            yield obj


def literals(schema, source):
    """Test words that are easy to miss by independently drawing letters."""
    from continuations import TOKEN

    if len(schema.lengths) != 1 or len(schema.fields) != 2:
        return
    n = next(iter(schema.lengths))
    key = next(k for k in schema.fields if k != n)
    spec = schema.fields[key]
    if spec["type"] != "string" or spec.get("offset"):
        return
    lo, hi = schema.small_bounds(n)
    alphabet = set(spec["alphabet"])
    offered = set()
    for match in TOKEN.finditer(source):
        token = match[0]
        if not token.startswith('"'):
            continue
        word = token[1:-1]
        if len(word) < 2 or len(word) > hi or not set(word) <= alphabet:
            continue
        for trial in (word, word[::-1], word * 2, word[:1] + word, word + word[-1:]):
            trial = trial.ljust(lo, word[0])
            if trial in offered or len(trial) > hi:
                continue
            offered.add(trial)
            obj = {n: len(trial), key: trial}
            if schema.domain.legal(obj):
                yield obj
            if len(offered) >= 24:
                return
