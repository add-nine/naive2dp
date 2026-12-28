"""Structured validation inputs drawn independently of training and random holdouts."""

import random


def boundaries(schema, seed):
    """Exercise equal keys, one exceptional position and both orders at the size limit."""
    rng = random.Random(seed ^ 0x67C9E2)
    yield from crossed_bounds(schema, seed)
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


def crossed_bounds(schema, seed):
    """Vary the scalar independently of the column, retaining its value constraints."""
    from identify import valid_probe

    layout = schema.integer_sequence(1, constraints=("distinct", "increasing", "le"))
    if not layout or not layout[2] or schema.exponential:
        return
    n, _, (param,) = layout
    low, high = schema.small_bounds(n)
    rng = random.Random(seed)
    for size in dict.fromkeys((min(high, max(low, 2)), high)):
        a, b = (schema.draw(rng, trial, size=size) for trial in (0, 1))
        if a[n] != b[n] or a[param] == b[param]:
            continue
        for base, other in ((a, b), (b, a)):
            point = {**base, param: other[param]}
            if valid_probe(schema, point):
                yield point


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


def sum_witness(left, right, kl, kr, length):
    """Shortest nonempty interval whose sum can be in [kl, kr]."""
    lo, hi = 1, length
    # For a width w all integers between w*left and w*right occur.
    for a, b in ((left, kr), (-right, -kl)):
        if a > 0:
            hi = min(hi, b // a)
        elif a < 0:
            lo = max(lo, -(b // -a))
        elif b < 0:
            return None
    if lo <= hi:
        return lo, max(kl, lo * left)
    return None


def interval_sums(schema, seed):
    """Put a segment of a prescribed sum inside independently drawn arrays."""
    if schema.exponential or not (layout := schema.integer_sequence(1)):
        return
    n, key, params = layout
    if not params:
        return
    (param,) = params
    low, high = schema.small_bounds(n)
    high = min(high, 16)
    left, right = schema.small_bounds(key + "[$i]")
    kl, kr = schema.small_bounds(param)
    if low > high or not (witness := sum_witness(left, right, kl, kr, high)):
        return
    rng = random.Random(seed ^ 0x7DE3)
    first, _ = witness
    for width in dict.fromkeys((first, first + 1, high // 2, high)):
        if not 1 <= width <= high:
            continue
        a, b = max(width * left, kl), min(width * right, kr)
        if b < a:
            continue
        size = max(low, min(high, width + 2))
        obj = schema.draw(rng, 4, size=size)
        offset = rng.randrange(size - width + 1)
        target = obj[param] = rng.randint(a, b)
        for i in range(width):
            rest = width - i - 1
            value = rng.randint(max(left, target - rest * right), min(right, target - rest * left))
            obj[key][offset + i] = value
            target -= value
        yield obj
