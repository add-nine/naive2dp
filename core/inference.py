"""Solve translation-invariant transition equations in a shared suffix basis."""

from .model import Linear, Stop


def solve(rows, variables, outputs, modulus):
    """Eliminate all output columns together. An inconsistent column names a new context."""
    pivots = {}
    conflict = outputs
    for lhs, rhs in rows:
        a = lhs + rhs
        for i in range(variables):
            if not a[i]:
                continue
            if i not in pivots:
                inv = pow(a[i], -1, modulus)
                pivots[i] = [x * inv % modulus for x in a]
                break
            c = a[i]
            a = [(x - c * y) % modulus for x, y in zip(a, pivots[i], strict=True)]
        else:
            for j in range(conflict):
                if a[variables + j]:
                    conflict = j
                    break
    if conflict < outputs:
        return None, conflict
    # Use one representative with the undetermined coefficients set to zero.
    answers = [[0] * outputs for _ in range(variables)]
    for i in sorted(pivots, reverse=True):
        row = pivots[i]
        for j in range(outputs):
            answers[i][j] = (
                row[variables + j] - sum(row[l] * answers[l][j] for l in range(i + 1, variables))
            ) % modulus
    return answers, None


def requirements(domain, prefixes, suffixes):
    words = {a + s for a in domain.alphabet for s in suffixes}
    for p in prefixes:
        for s in suffixes:
            words.add(p + s)
            words.update(p + a + s for a in domain.alphabet)
    if max(map(len, words)) > domain.height:
        raise Stop("OracleRangeInsufficient", "a distinguishing context exceeds the available length")
    return [(w, k) for w in sorted(words, key=lambda w: (len(w), w)) for k in range(domain.width + 1)]


def fit(domain, table, prefixes, suffixes, degree):
    p = domain.modulus
    columns = [(j, d) for d in range(degree + 1) for j in range(len(suffixes))]
    # A cheap separating suffix leaves more of the input budget for the prefix.
    order = sorted(range(len(suffixes)), key=lambda j: len(suffixes[j]))
    targets = [(a, j) for j in order for a in domain.alphabet]

    def equations():
        for w in sorted(prefixes):
            for k in range(domain.width + 1):
                yield (
                    [table[w + suffixes[j], k - d] % p if k >= d else 0 for j, d in columns],
                    [table[w + a + suffixes[j], k] % p for a, j in targets],
                )

    answers, conflict = solve(equations(), len(columns), len(targets), p)
    if conflict is not None:
        a, j = targets[conflict]
        return None, a + suffixes[j]
    initial = {a: [] for a in domain.alphabet}
    edges = {a: [] for a in domain.alphabet}
    for a, j in targets:
        for k in range(domain.width + 1):
            value = table[a + suffixes[j], k] % p
            if value:
                initial[a].append((j, k, value))
    for (i, d), coeffs in zip(columns, answers, strict=True):
        for (a, j), v in zip(targets, coeffs, strict=True):
            if v:
                edges[a].append((i, j, d, v))
    return Linear(p, tuple(suffixes), initial, edges), None
