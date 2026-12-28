"""Sharing, scheduling, challenge generation, and counterexample refinement."""

import random
from collections import Counter
from itertools import product

from .inference import fit, requirements
from .model import Stop


def distinguish(ledger, hypotheses, probes, cost, *, adaptive=True):
    """Minimize worst-case survivors per cost. Absence of a split isn't an impossibility proof."""
    live = list(hypotheses)
    if len(live) < 2:
        return live
    for x, value in ledger.train.items():
        live = [m for m in live if m.predict(x) == value]
    pool = list(dict.fromkeys(x for x in probes if x not in ledger.train and ledger.legal(x)))
    while len(live) > 1 and pool:
        ledger.check()

        def score(x, live=live):
            largest = max(Counter(m.predict(x) for m in live).values())
            return (len(live) - largest) / max(cost(x), 1e-9)

        x = max(pool, key=score) if adaptive else pool[0]
        if adaptive and score(x) == 0:
            break
        pool.remove(x)
        value = ledger.observe(x, "split")
        rejected = [m.predict(x) for m in live if m.predict(x) != value]
        if rejected:
            ledger.rejections.append({"reason": "Split", "point": x, "expected": value, "rejected": rejected})
        live = [m for m in live if m.predict(x) == value]
    return live


def probes(domain, seed):
    rng = random.Random(seed)
    a = domain.alphabet
    edge = domain.height
    for letter in a:
        for length in (edge, edge - 1, edge // 2, 3):
            if 0 < length <= edge:
                yield letter * length, 0
        for other in a:
            if other != letter:
                yield letter * (edge // 2) + other * (edge - edge // 2), 0
                yield (letter + other) * (edge // 2), 0
    for _ in range(32):
        n = rng.randint(1, edge)
        yield "".join(rng.choices(a, k=n)), rng.randint(0, domain.width)


def holdouts(domain, used, seed, count):
    rng = random.Random(seed ^ 0x317B)
    fresh = set()
    size = sum(len(domain.alphabet) ** n for n in range(1, domain.height + 1)) * (domain.width + 1)
    if size <= 2048:
        pool = [
            ("".join(w), k)
            for n in range(1, domain.height + 1)
            for w in product(domain.alphabet, repeat=n)
            for k in range(domain.width + 1)
        ]
        rng.shuffle(pool)
    else:
        pool = [
            (
                "".join(rng.choices(domain.alphabet, k=rng.randint(1, domain.height))),
                rng.randint(0, domain.width),
            )
            for _ in range(20 * count)
        ]
    for x in pool:
        if x not in used and x not in fresh:
            fresh.add(x)
            yield x
            if len(fresh) >= count:
                return


def infer(domain, ledger, seed=12345, *, max_shift=2, max_states=10, extrapolate=False):
    if extrapolate and not domain.width:
        raise Stop("OracleRangeInsufficient", "cannot observe a positive index")
    prefixes = set(domain.alphabet)
    suffixes = [""]
    tests = list(dict.fromkeys(x for x in probes(domain, seed) if domain.legal(x)))
    if domain.width:
        tests.extend((w, domain.width) for w, k in list(tests)[:12] if not k)
    for _ in range(32):
        ledger.check()
        if len(suffixes) > max_states:
            raise Stop("SearchIncomplete", "suffix basis budget exhausted")
        for x in requirements(domain, prefixes, suffixes):
            ledger.observe(x, "basis")
        candidates = []
        for degree in range(min(max_shift, domain.width) + 1):
            model, conflict = fit(domain, ledger.train, prefixes, suffixes, degree)
            if model is not None and model not in candidates:
                candidates.append(model)
        if not candidates:
            if conflict in suffixes:
                raise Stop(
                    "RepresentationInsufficient", "inconsistent equations within the fixed shift basis"
                )
            ledger.rejections.append(
                {"reason": "InconsistentClosure", "suffix": conflict, "width": domain.width}
            )
            suffixes.append(conflict)
            continue
        remaining = distinguish(ledger, candidates, tests, lambda x: len(x[0]))
        if len(remaining) > 1:
            raise Stop("SearchIncomplete", "different transition hypotheses survive the challenge pool")
        model = (remaining or candidates)[0]
        # Even a single surviving hypothesis must face unseen contexts.
        for x in dict.fromkeys([*ledger.train, *tests]):
            actual = ledger.observe(x, "challenge")
            prediction = model.predict(x)
            if prediction != actual:
                ledger.rejections.append(
                    {"reason": "Counterexample", "point": x, "expected": actual, "predicted": prediction}
                )
                w, _ = x
                before = len(prefixes)
                room = domain.height - max(map(len, suffixes)) - 1
                for j in range(2, min(room + 1, len(w))):
                    if w[:j] not in prefixes:
                        prefixes.add(w[:j])
                        break
                if len(prefixes) == before:
                    raise Stop("OracleRangeInsufficient", "additional independent contexts are needed")
                break
        else:
            if extrapolate and any(
                k == domain.width and v for terms in model.initial.values() for _, k, v in terms
            ):
                raise Stop("OracleRangeInsufficient", "initial support reaches the observed boundary")
            return model
    raise Stop("SearchIncomplete", "refinement limit reached")


def verify(ledger, points, run):
    count = 0
    for point in points:
        expected = ledger.observe(point, "verify")
        actual = run(point)
        if actual != expected:
            ledger.rejections.append(
                {"reason": "Validation", "point": point, "expected": expected, "predicted": actual}
            )
            raise Stop("VerificationFailed", f"{point!r}: expected {expected}, got {actual}")
        count += 1
    if not count:
        raise Stop("InsufficientObservations", "no fresh validation inputs")
    return count


def calibrate(ledger, proof, alternative, pilot, extended):
    for point in pilot:
        ledger.observe(point, "pilot")
        # Exclude process startup from the estimate.
        if len(ledger.train) >= 3 and ledger.events[-1][1].seconds >= 0.005:
            break
    if alternative and extended and ledger.enable_memo(alternative, proof, future=len(extended)):
        for point in extended:
            ledger.observe(point, "extended")
        return True
    return False


def check_extended(ledger, run):
    """Cross-check the two implementations. Never count this as independent validation."""
    count = 0
    for point, evidence in ledger.events:
        if evidence.phase == "extended":
            if run(point) != evidence.value:
                raise Stop("VerificationFailed", "memoized and iterative evaluations differ")
            count += 1
    return count
