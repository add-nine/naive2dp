"""Fit integer or modular coefficients without lifting residues to integers."""

from fractions import Fraction
from math import gcd


def modular_basis(rows, mod, *, augmented=False, limit=None):
    """Select independent rows using unit pivots in the coefficient columns.

    An augmented right-hand side is never a pivot. A nonzero residual without
    a unit pivot cannot be used, including an inconsistent augmented row.
    """
    selected = []
    pivots = {}
    for i, raw in enumerate(rows):
        row = [x % mod for x in raw]
        for j, prior in pivots.items():
            if scale := row[j]:
                row = [(a - scale * b) % mod for a, b in zip(row, prior, strict=True)]
        if not any(row):
            continue
        width = len(row) - int(augmented)
        pivot = next((j for j in range(width) if gcd(row[j], mod) == 1), None)
        if pivot is None or (limit is not None and len(selected) >= limit):
            return None
        selected.append(i)
        inverse = pow(row[pivot], -1, mod)
        pivots[pivot] = [x * inverse % mod for x in row]
    return selected, pivots


def back_substitute(pivots, mod):
    """Recover the unique coefficients from a full-rank augmented system."""
    solution = [0] * len(pivots)
    for j, row in reversed(pivots.items()):
        solution[j] = (row[-1] - sum(x * y for x, y in zip(row[:-1], solution, strict=True))) % mod
    return tuple(solution)


def solve_mod(rows, mod):
    basis = modular_basis(rows, mod, augmented=True)
    if not basis:
        return None
    _, pivots = basis
    if not pivots:
        return None
    width = len(next(iter(pivots.values()))) - 1
    return back_substitute(pivots, mod) if len(pivots) == width else None


def extend_basis(pivots, features, target=0):
    """Return True for a new pivot, False for a redundant row, None on conflict."""
    row = [*features, target]
    for i, prior in sorted(pivots.items()):
        if row[i]:
            row = [a * prior[i] - b * row[i] for a, b in zip(row, prior, strict=True)]
    j = next((i for i in range(len(features)) if row[i]), None)
    if j is None:
        return None if row[-1] else False
    # Keep fraction-free elimination from repeatedly squaring row contents.
    if abs(row[j]) >= 1 << 64 and (scale := gcd(*row)) > 1:
        row = [v // scale for v in row]
    pivots[j] = row
    return True


def fit_integer(rows, *, unique=False):
    """Exact echelon reduction, preferring earlier features on ties."""
    pivots = {}
    width = None
    for features, target in rows:
        if width is None:
            width = len(features)
        assert width == len(features)
        if extend_basis(pivots, features, target) is None:
            return None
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
