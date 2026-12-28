"""Learn a choice-dependent objective from ordinary arrays of scores."""

from dataclasses import asdict, dataclass, replace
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
    if (
        signed
        and start == 1
        and upper >= 5
        and not schema.domain.constraints
        and not schema.domain.cases
        and (found := infer_support(schema, oracle, n, key, lo, hi, upper, seed, log))
    ):
        return found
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


@dataclass(frozen=True)
class Scaled(Column):
    scale: int

    def value(self, obj, i):
        return self.scale * super().value(obj, i)

    def cpp(self):
        return f"({self.scale}LL*{super().cpp()})"


def activation(machine, kind, bias):
    """Extend the language by leading and/or trailing zero-score actions.

    Starting and stopping are regular operations. A fresh start state
    prevents a later return to the initial residual from reopening a gap.
    """
    from residual import Control

    if kind == "full":
        return replace(machine, initial=bias)
    lead = kind in ("interval", "suffix")
    tail = kind in ("interval", "prefix")
    stop = len(machine.edges) + int(lead)
    rows = []
    final = []

    def action(q):
        return tuple(None if e is None else (e[0] + int(lead), e[1]) for e in machine.edges[q])

    if lead:
        rows.append((*action(0), (0, 0)))
        final.append(None)
    for i, v in enumerate(machine.final):
        skip = (i, 0) if kind == "subsequence" else (stop, v) if tail and v is not None else None
        rows.append((*action(i), skip))
        final.append(v)
    if tail:
        rows.append((None, None, (stop, 0)))
        final.append(0)
    access = (("start",) if lead else ()) + machine.access + (("stop",) if tail else ())
    return Control(access, bias, tuple(rows), tuple(final))


def infer_support(schema, oracle, n, key, lo, hi, upper, seed, log):
    from random import Random

    from identify import identify

    def ask(seq):
        return oracle.ask({n: len(seq), key: seq})

    plus = ask([2]) - ask([1])
    offset = ask([1]) - plus
    minus = offset - ask([-1])
    if (
        not plus * minus < 0
        or max(abs(plus), abs(minus), abs(offset)) >= 2**52
        or ask([-2]) != offset - 2 * minus
    ):
        return []
    algebra = Algebra.MAX if plus > minus else Algebra.MIN
    direction = 1 if plus > minus else -1
    spec = schema.fields[key]["element"]

    def scaled(v):
        a, b = v * spec["min"], v * spec["max"]
        return Scaled(key, "", max(a, b), min(a, b), v)

    actions = scaled(minus), scaled(plus)

    from residual import Control, membership, reachable

    def allowed(word):
        # For this input each position has a unique best slope.
        # Hitting the sum of the individual bounds forces all of them.
        if not word:
            return True
        row = [1 if c == "1" else -1 for c in word]
        exact = offset + word.count("1") * plus - word.count("0") * minus
        delta = direction * (exact - ask(row))
        if delta < 0:
            raise Unsupported("observed score outside the additive bound")
        return not delta

    try:
        machine, evidence = membership(allowed, upper, challenges(upper, seed))
    except Unsupported as err:
        log("history", mode="exposed slopes", reason=str(err))
        return []
    raw = Control(**evidence.pop("before_normalization"))
    kinds = ["full", "prefix", "suffix", "interval", "subsequence"]
    # An unconstrained sign language never benefits from skipping:
    # one of the two unrestricted actions is always nonnegative.
    if all(v == 0 for v in machine.final) and all(all(row) for row in machine.edges):
        kinds = kinds[:1]
    models = [
        ChoiceScan(
            n,
            actions if kind == "full" else (*actions, None),
            algebra,
            reachable(activation(machine, kind, offset)),
            discovery={
                **evidence,
                "observation": "exposed slopes",
                "support": kind,
                "before_normalization": asdict(activation(raw, kind, offset)),
            },
        )
        for kind in kinds
    ]

    def probes():
        rng = Random(seed ^ 0x587192)
        for i in range(40):
            size = min(upper, 4 + i % 7)
            row = [rng.randint(max(lo, -9), min(hi, 9)) for _ in range(size)]
            yield {n: size, key: row}

    return identify(schema, oracle, models, probes(), log)
