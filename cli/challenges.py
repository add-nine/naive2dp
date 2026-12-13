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
