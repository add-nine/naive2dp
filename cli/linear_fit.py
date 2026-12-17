"""Fit integer readouts on observed features, without modular reconstruction."""

from fractions import Fraction


def fit_integer(rows, *, unique=False):
    """Exact echelon reduction, preferring earlier features on ties."""
    pivots = {}
    width = None
    for features, target in rows:
        if width is None:
            width = len(features)
        assert width == len(features)
        row = [*features, target]
        for i, prior in sorted(pivots.items()):
            if row[i]:
                row = [a * prior[i] - b * row[i] for a, b in zip(row, prior, strict=True)]
        j = next((i for i in range(width) if row[i]), None)
        if j is None:
            if row[-1]:
                return None
        else:
            pivots[j] = row
    if not pivots or (unique and len(pivots) < width):
        return None
    weights = [0] * width
    for i, row in sorted(pivots.items(), reverse=True):
        value = Fraction(row[-1] - sum(a * b for a, b in zip(weights, row[:-1], strict=True)), row[i])
        if value.denominator != 1:
            return None
        weights[i] = int(value)
    return tuple(weights)


def linear_cpp(weights, terms):
    expr = ""
    for w, t in zip(weights, terms, strict=True):
        if not w:
            continue
        if expr:
            expr += "+" if w > 0 else "-"
        elif w < 0:
            expr += "-"
        if t == "1":
            expr += str(abs(w)) + "LL"
        elif abs(w) == 1:
            expr += t
        else:
            expr += str(abs(w)) + "LL*" + t
    return expr or "0LL"
