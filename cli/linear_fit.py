"""Fit integer or modular coefficients without lifting residues to integers."""

from fractions import Fraction
from itertools import pairwise
from math import comb, gcd

from experiments import priority, select


def forward(values, mod=None):
    # Keep two differences for checking that the assumed degree suffices.
    out = []
    while len(values) >= 3 and len(out) <= 3:
        out.append(values[0])
        values = [b - a if mod is None else (b - a) % mod for a, b in pairwise(values)]
        if not any(values):
            return tuple(out)
    return None


def term(row, i):
    return sum(c * comb(i, j) for j, c in enumerate(row))


def reduce_mod(row, pivots, mod):
    """Reduce one observation, optionally including the right-hand side."""
    row = [x % mod for x in row]
    for j, prior in pivots.items():
        if scale := row[j]:
            row = [(a - scale * b) % mod for a, b in zip(row, prior, strict=True)]
    return row


def pivot_mod(row, pivots, mod, augmented):
    width = len(row) - int(augmented)
    pivot = next((j for j in range(width) if gcd(row[j], mod) == 1), None)
    if pivot is None:
        return False
    inverse = pow(row[pivot], -1, mod)
    pivots[pivot] = [x * inverse % mod for x in row]
    return True


def modular_basis(rows, mod, *, augmented=False, limit=None):
    """Select independent rows using unit pivots in the coefficient columns."""
    selected = []
    pivots = {}
    for i, raw in enumerate(rows):
        row = reduce_mod(raw, pivots, mod)
        if not any(row):
            continue
        if (limit is not None and len(selected) >= limit) or not pivot_mod(row, pivots, mod, augmented):
            return None
        selected.append(i)
    return selected, pivots


class ObservedSystem:
    """Decide which queries could add information to a fixed linear hypothesis."""

    def __init__(self, width, mod):
        self.width = width
        self.mod = mod
        self.pivots = {}
        self.support = []
        self.failure = None

    def predict(self, features):
        row = reduce_mod([*features, 0], self.pivots, self.mod)
        return None if any(row[:-1]) else -row[-1] % self.mod

    def add(self, features, target, key):
        row = reduce_mod([*features, target], self.pivots, self.mod)
        if not any(row):
            return
        self.support.append(key)
        if not any(row[:-1]):
            # Left side identically zero with a nonzero right side. The original
            # independent observations and this one suffice to replay the conflict.
            self.failure = "inconsistent"
        elif not pivot_mod(row, self.pivots, self.mod, True):
            self.failure = "nonunit"

    def evidence(self):
        rank = len(self.pivots)
        return {
            "status": self.failure or ("determined" if rank == self.width else "underdetermined"),
            "rank": rank,
            "width": self.width,
            "support": self.support,
        }


def select_probe(frontier, equations):
    """Prefer conflicting predictions, then a rank gain in as many systems as possible."""

    def score(key):
        return priority((system.predict(row) for system, row in equations(key)), unknown=None)

    return select(frontier, score)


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


def recurrence_frontier(schema, oracle, series, stop, systems, point, features, log, *, convert=None):
    """Query independent equations or disagreements across multiple sequences.

    A unanimous implication may supply a premise of a later equation.
    Keep these values local: they are consequences of the hypotheses and
    never become observations, verification examples or cache entries.
    """
    rows = {k: list(v) for k, v in series.items()}
    live = dict(systems)
    forced = asked = 0
    while live:
        oracle.budget.remaining()
        if all(len(a.pivots) == a.width for a in live.values()) and len(live) == 1:
            break
        frontier = []
        for k, y in rows.items():
            while len(y) < stop:
                x = point(k, len(y))
                if not schema.within_small(x) or not schema.domain.legal(x):
                    return {}
                key = schema.encode(x)
                eq = [(a, features(h, k, y)) for h, a in live.items()]
                pred = [a.predict(r) for a, r in eq]
                split, gain = priority(pred, unknown=None)
                if not split and not gain and key not in oracle.observed:
                    y.append(pred[0])
                    forced += 1
                    continue
                # Reuse answers before spending a query. Within a tie,
                # short prefixes precede long and usually more costly ones.
                frontier.append(((key in oracle.observed, split, gain, -len(y)), key, x, y, eq))
                break
        if not frontier:
            break
        _, key, x, y, eq = max(frontier, key=lambda e: e[0])
        asked += int(key not in oracle.observed)
        v = oracle.ask(x)
        if convert:
            v = convert(y, v)
        y.append(v)
        for a, r in eq:
            a.add(r, v, key)
        live = {h: a for h, a in live.items() if not a.failure}
    log(
        "linear-probes",
        method="recurrence",
        queries=asked,
        implied=forced,
        systems=[a.evidence() for a in systems.values()],
    )
    return {h: back_substitute(a.pivots, a.mod) for h, a in live.items() if len(a.pivots) == a.width}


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


def fit_integer(rows, *, unique=False, evidence=None):
    """Exact echelon reduction, preferring earlier features on ties."""
    pivots = {}
    width = None
    for features, target in rows:
        if width is None:
            width = len(features)
        assert width == len(features)
        outcome = extend_basis(pivots, features, target)
        if evidence is not None and outcome is not False:
            evidence.setdefault("support", []).append([features, target])
        if outcome is None:
            if evidence is not None:
                evidence.update(status="inconsistent", rank=len(pivots), width=width)
            return None
    if evidence is not None:
        evidence.update(
            rank=len(pivots),
            width=width,
            status="underdetermined" if not pivots or len(pivots) < width else "determined",
        )
    if not pivots or (unique and len(pivots) < width):
        return None
    weights = [0] * width
    for i, row in sorted(pivots.items(), reverse=True):
        value = Fraction(row[-1] - sum(a * b for a, b in zip(weights, row[:-1], strict=True)), row[i])
        if value.denominator != 1:
            if evidence is not None:
                evidence["status"] = "nonintegral"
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


def unique_mixture(rows, budget, limit=7000):
    """Find the unique convex combination, or decline if the data are ambiguous.

    Rows end in the requested output. The caller supplies integer measurements,
    not residues. Normalization makes the nonnegative solution set bounded.
    A nonsingleton bounded polytope must have at least two distinct vertices.
    """
    from itertools import combinations
    from math import comb

    if not rows or not rows[0]:
        return
    width = len(rows[0]) - 1
    system = [([1] * width, 1)] + [(row[:-1], row[-1]) for row in rows]
    pivots = {}
    for a, y in system:
        if extend_basis(pivots, a, y) is None:
            return
    rank = len(pivots)
    if comb(width, rank) > limit:
        return
    # Include degenerate vertices. Several bases may give the same weights
    # when some of their coordinates vanish.
    solution = None
    for index, cols in enumerate(combinations(range(width), rank)):
        if index % 64 == 0:
            budget.remaining()
        active = {}
        if any(extend_basis(active, [a[j] for j in cols], y) is None for a, y in system):
            continue
        if len(active) != rank:
            continue
        x = [Fraction(0)] * rank
        for j in reversed(range(rank)):
            row = active[j]
            x[j] = Fraction(row[-1] - sum(v * t for v, t in zip(row[:-1], x, strict=True)), row[j])
            if x[j] < 0:
                break
        else:
            vertex = tuple((j, v) for j, v in zip(cols, x, strict=True) if v)
            if solution is not None and vertex != solution:
                return
            solution = vertex
    return solution


def rational_step(observations, mod, *, width, denominator):
    """Fit a recurrence b = a * U(x)/V(x), using nested feature prefixes.

    Each row is (a, b, features) with a leading constant. V(0)=1.
    The caller must check that V is invertible over the entire target domain.
    """
    rows = list(observations)
    if not rows:
        return
    d = len(rows[0][2])
    for total in range(1, min(width + 1, len(rows))):
        for den in range(min(total, denominator + 1, d)):
            num = total - den
            if num > d:
                continue
            matrix = [[*(a * t for t in f[:num]), *(-b * t for t in f[1 : den + 1]), b] for a, b, f in rows]
            if coeff := solve_mod(matrix, mod):
                return coeff[:num], (1, *coeff[num:])
