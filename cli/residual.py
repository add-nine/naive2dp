"""Infer a deterministic additive machine from observations of finite choices.

A missing output rejects a word. Two prefixes may share a state when every
tested continuation agrees, up to one additive constant for the whole row.
"""

from dataclasses import asdict, dataclass
from functools import cache


class Unsupported(Exception):
    """A hypothesis exceeded the observed domain or the bounded search."""


@dataclass(frozen=True)
class Control:
    access: tuple[str | tuple[int, ...], ...]
    initial: int
    # Each row has one edge per action; None means that no completion can contribute.
    edges: tuple[tuple[tuple[int, int] | None, ...], ...]
    final: tuple[int | None, ...]

    def predict(self, history):
        q, cost = 0, self.initial
        for bit in history:
            edge = self.edges[q][int(bit)]
            if edge is None:
                return None
            q, delta = edge
            cost += delta
        return None if self.final[q] is None else cost + self.final[q]

    def normalized(self, signed=False):
        # Push the least accepting continuation cost to the incoming arcs.
        # The potential telescopes along every path, including the terminal.
        n = len(self.edges)
        dist = [None if v is None else (0 if signed else v) for v in self.final]
        for _ in range(n):
            old = dist.copy()
            for q, row in enumerate(self.edges):
                for edge in row:
                    if edge is None:
                        continue
                    target, delta = edge
                    if old[target] is not None:
                        val = (0 if signed else delta) + old[target]
                        if dist[q] is None or val < dist[q]:
                            dist[q] = val
            if old == dist:
                break
        else:
            raise Unsupported("negative cost cycle")
        if dist[0] is None or (not signed and self.initial + dist[0] < 0):
            raise Unsupported("no nonnegative accepting path")
        live = {q: i for i, q in enumerate(q for q in range(n) if dist[q] is not None)}

        def push(q, edge):
            if edge is None or edge[0] not in live:
                return None
            target, delta = edge
            return live[target], delta + dist[target] - dist[q]

        return Control(
            tuple(self.access[q] for q in live),
            self.initial + dist[0],
            tuple(tuple(push(q, edge) for edge in self.edges[q]) for q in live),
            tuple(None if self.final[q] is None else self.final[q] - dist[q] for q in live),
        )


def close_table(ask, suffixes, limit, symbols):
    @cache
    def row(prefix):
        values = [ask(prefix + e) for e in suffixes]
        base = min((v for v in values if v is not None), default=0)
        return tuple(v - base if v is not None else None for v in values), base

    first, initial = row(suffixes[0])
    ids = {first: 0}
    access = [suffixes[0]]
    edges, final = [], []
    # Breadth-first access words keep all probes as short as possible.
    for prefix in access:
        signature, base = row(prefix)
        final.append(signature[0])
        arcs = []
        for bit in symbols:
            child, cost = row(prefix + bit)
            if child not in ids:
                if len(access) >= limit:
                    raise Unsupported("state budget")
                ids[child] = len(access)
                access.append(prefix + bit)
            arcs.append((ids[child], cost - base))
        edges.append(tuple(arcs))
    model = Control(tuple(access), initial, tuple(edges), tuple(final))
    return model, tuple(row(p)[1] for p in access)


def distinguish(model, bases, ask, word):
    # Walk backwards over cuts of the counterexample. At the first change,
    # replacing the prefix by its access word loses an observable distinction.
    path = [(0, model.initial)]
    for bit in word:
        q, cost = path[-1]
        target, delta = model.edges[q][int(bit)]
        path.append((target, cost + delta))
    expected = model.predict(word)
    for i in reversed(range(len(word))):
        q, cost = path[i]
        raw = ask(model.access[q] + word[i:])
        value = None if raw is None else cost - bases[q] + raw
        if value != expected:
            return word[i + 1 :]
    raise Unsupported("inconsistent history observation")


def discover(query, challenges, aggregate_test, max_states=12, max_words=768, signed=False, arity=None):
    observed = {}

    def ask(word):
        if word not in observed:
            if len(observed) >= max_words:
                raise Unsupported("history probe budget")
            observed[word] = query(word)
        return observed[word]

    # Preserve the binary string API for existing mask oracles. Integer words
    # can index an arbitrary number of columns without encoding collisions.
    symbols = "01" if arity is None else tuple((i,) for i in range(arity))
    if not symbols:
        raise Unsupported("empty alphabet")
    suffixes = ["" if arity is None else ()]
    splits = []
    for _ in range(2 * max_states):
        machine, bases = close_table(ask, suffixes, max_states, symbols)
        witness = next((w for w, y in observed.items() if machine.predict(w) != y), None)
        if witness is None:
            for word in challenges:
                try:
                    y = ask(word)
                except Unobservable:
                    continue
                if y != machine.predict(word):
                    witness = word
                    break
        if witness is None:
            witness = aggregate_test(machine, ask)
        if witness is None:
            result = machine.normalized(signed)
            if any(result.predict(w) != y for w, y in observed.items()):
                raise Unsupported("history replay failed")
            return result, {
                "suffixes": suffixes,
                "splits": splits,
                "tested_histories": len(observed),
                "before_normalization": asdict(machine),
            }
        suffix = distinguish(machine, bases, ask, witness)
        if suffix in suffixes:
            raise Unsupported("no separating continuation")
        splits.append(
            {
                "history": witness,
                "prediction": machine.predict(witness),
                "observed": ask(witness),
                "suffix": suffix,
            }
        )
        suffixes.append(suffix)
    raise Unsupported("history refinement budget")


class Unobservable(Unsupported):
    """The input contract does not permit isolation of this decision word."""


def membership(allowed, upper, words, *, monotone=False):
    """Infer the zero-cost control exposed by attaining a sharp bound.

    In monotone mode, retain two antichains per length. A feasible subset
    certifies its supersets, an infeasible superset rules out its subsets.
    These implications are local to this hypothesis, never oracle answers.
    """
    frontier = {}
    skipped = 0

    def query(word):
        nonlocal skipped
        n = len(word)
        if n > upper:
            raise Unobservable("longer distinguishing continuation needed")
        if not monotone or n == 0:
            return 0 if allowed(word) else None
        mask = int(word, 2)
        yes, no = frontier.setdefault(n, (set(), set()))
        if any(t & mask == t for t in yes):
            skipped += 1
            return 0
        if any(t & mask == mask for t in no):
            skipped += 1
            return None
        if allowed(word):
            yes.difference_update({t for t in yes if t & mask == mask})
            yes.add(mask)
            return 0
        no.difference_update({t for t in no if t & mask == t})
        no.add(mask)
        return None

    if monotone:
        # Visit middle layers first to expose both kinds of implication.
        words = sorted(words, key=lambda w: (len(w), abs(2 * w.count("1") - len(w))))
    control, evidence = discover(query, words, lambda m, ask: None, max_states=32 if monotone else 12)
    evidence["implied_histories"] = skipped
    return control, evidence


def reachable(control):
    """Keep states reachable from the initial state in breadth-first order."""
    order = [0]
    ids = {0: 0}
    for i in order:
        for edge in control.edges[i]:
            if edge and edge[0] not in ids:
                ids[edge[0]] = len(order)
                order.append(edge[0])
    return Control(
        tuple(control.access[i] for i in order),
        control.initial,
        tuple(tuple((ids[e[0]], e[1]) if e else None for e in control.edges[i]) for i in order),
        tuple(control.final[i] for i in order),
    )


def upward(control, minimum):
    """Certify monotonicity of a bit language and nonempty feasible choices.

    Check pairs of strings x<=y coordinatewise. After the legal length
    threshold, depth no longer matters and we can close this relation.
    """

    def step(q, b):
        e = None if q is None else control.edges[q][b]
        return e[0] if e else None

    def accept(q):
        return q is not None and control.final[q] is not None

    for t in (0, 1):
        q = 0
        for i in range(minimum + len(control.edges) + 1):
            if i >= minimum and accept(q) != bool(t):
                return False
            q = step(q, t)
    pending = [(0, 0, 0)]
    seen = set(pending)
    for q, r, i in pending:
        if i == minimum and accept(q) and not accept(r):
            return False
        for a, b in ((0, 0), (0, 1), (1, 1)):
            new = (step(q, a), step(r, b), min(i + 1, minimum))
            if new not in seen and new[0] is not None:
                seen.add(new)
                pending.append(new)
    return True


def trimmable(control):
    """Every accepted word of length >= 2 has an accepted prefix or suffix
    one symbol shorter. Iteration then preserves feasibility in some window
    of *every* positive smaller length.
    """

    def step(q, b):
        edge = control.edges[q][b] if q is not None else None
        return edge[0] if edge else None

    def accept(q):
        return q is not None and control.final[q] is not None

    work = [(step(0, b), 0) for b in (0, 1)]
    seen = set(work)
    for q, r in work:
        for b in (0, 1):
            t, u = step(q, b), step(r, b)
            if accept(t) and not (accept(q) or accept(u)):
                return False
            if t is not None and (t, u) not in seen:
                seen.add((t, u))
                work.append((t, u))
    return True
