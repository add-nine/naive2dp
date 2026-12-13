"""Recover a per-choice observation by isolating one subset in an aggregate query."""

import math
import random
from dataclasses import replace
from itertools import product

from controlled import ControlledScan
from indexed import Algebra, layouts
from residual import Unobservable, Unsupported, discover


def isolate(w_lo, w_hi, k_lo, k_hi, selected, skipped, capacity):
    # With selected weight a and skipped weight b, a different subset of
    # the same sum has to exchange at least b/g selected for a/g skipped.
    if not selected:
        target = k_lo if capacity else 0
        if k_lo <= target <= k_hi and w_hi > target:
            return 0, w_hi, target
        raise Unobservable("cannot observe an empty selection")
    lower = max(w_lo, 1, 0 if capacity else (k_lo + selected - 1) // selected)
    upper = min(w_hi, k_hi // selected)
    if lower <= upper:
        for a in range(lower, min(upper + 1, lower + 32)):
            target = max(a * selected, k_lo)
            if not skipped or w_hi > target:
                return a, w_hi, target
            if capacity:
                continue
            for b in range(w_hi, max(w_lo - 1, w_hi - 32, 0), -1):
                g = math.gcd(a, b)
                if b // g > selected or a // g > skipped:
                    return a, b, target
    raise Unobservable("weight or index interval too narrow")


def bounds(schema, col):
    ref = col.array + "[$i]" + ("." + col.attr if col.attr else "")
    return schema.small_bounds(ref)


def assign(obj, col, i, value):
    if col.attr:
        obj[col.array][i][col.attr] = value
    else:
        obj[col.array][i] = value


class MaskOracle:
    def __init__(self, schema, oracle, n, k, col, reward):
        self.schema, self.oracle = schema, oracle
        self.n, self.k, self.col, self.reward = n, k, col, reward
        self.lo, self.hi = schema.small_bounds(n)
        self.w_range = bounds(schema, col)
        self.k_range = schema.small_bounds(k)
        self.vector = schema.kind == "vector"
        self.unit = 0
        if reward:
            low, high = bounds(schema, reward)
            self.unit = max(low, 1)
            if self.unit > high:
                raise Unsupported("no positive reward")
        self.results = {}

    def read(self, word):
        if word in self.results:
            return self.results[word]
        if not self.lo <= len(word) <= self.hi:
            raise Unobservable("history length outside oracle.small")
        count = word.count("1")
        if self.vector and count == 0:
            raise Unobservable("vector starts at 1")
        a, b, target = isolate(
            *self.w_range,
            0 if self.vector else self.k_range[0],
            self.k_range[1],
            count,
            len(word) - count,
            self.reward is not None,
        )
        x = self.schema.draw(random.Random(0), 0, size=len(word))
        x[self.k] = max(self.k_range[0], target)
        for i, bit in enumerate(word):
            assign(x, self.col, i, a if bit == "1" else b)
            if self.reward:
                assign(x, self.reward, i, self.unit)
        if not self.schema.within_small(x):
            raise Unsupported("invalid history probe")
        value = self.oracle.ask(x)
        if self.vector:
            value = value[target - 1]
        self.results[word] = value
        return value

    def query(self, word, mode, empty):
        try:
            y = self.read(word)
        except Unobservable:
            # All-skip histories cannot contribute to a positive exact sum.
            # The empty input is also free when the contract starts at N=1.
            if "1" not in word and (
                not word or self.vector or (not self.reward and self.schema.fields[self.k]["min"] > 0)
            ):
                return empty
            raise
        if mode == "reward":
            maximum = word.count("1") * self.unit
            if y < -1 or y > maximum:
                raise Unsupported("not a maximum of selected rewards")
            return 0 if y == maximum else None
        if mode == "predicate":
            if y not in (0, 1):
                raise Unsupported("not a single-subset predicate")
            return 0 if y else None
        if y < -1:
            raise Unsupported("negative choice cost")
        return None if y == -1 else y


def challenges(upper, seed):
    for n in range(1, min(upper, 5) + 1):
        for bits in product("01", repeat=n):
            yield "".join(bits)
    rng = random.Random(seed ^ 0xCCBB903)
    for n in range(6, min(upper, 16) + 1):
        yield "0" * n
        yield "1" * n
        yield "1" + "0" * (n - 2) + "1"
        yield "01" * (n // 2) + "0" * (n % 2)
        for _ in range(4):
            yield "".join(rng.choices("01", k=n))


def reductions(probe, machine, mode):
    schema = probe.schema

    def make(algebra, missing):
        return ControlledScan(
            probe.n,
            probe.k,
            probe.col,
            machine,
            algebra,
            schema.output.get("modulus", 0),
            probe.vector,
            probe.reward,
            missing,
        )

    if mode == "predicate":
        if "modulus" not in schema.output:
            yield make(Algebra.REACH, 0)
        if schema.kind != "bool":
            yield make(Algebra.COUNT, 0)
    elif mode == "cost":
        yield make(Algebra.MIN, -1)
        yield make(Algebra.MAX, -1)
    else:
        yield make(Algebra.MAX, 0)
        yield make(Algebra.MAX, -1)


def contributing_words(probe, x, target):
    # Only a history contributing to a failed coefficient can explain it.
    n = x[probe.n]
    if n > 16:
        return
    weights = [probe.col.value(x, i) for i in range(n)]

    def walk(i, remaining, prefix):
        if i == n:
            if remaining == 0 or probe.reward:
                yield prefix
            return
        if weights[i] <= remaining:
            yield from walk(i + 1, remaining - weights[i], prefix + "1")
        yield from walk(i + 1, remaining, prefix + "0")

    yield from walk(0, target, "")


def fit(probe, mode, empty, samples, words):
    schema = probe.schema

    def check(machine, ask):
        failures = []
        for model in reductions(probe, machine, mode):
            failed = []
            for x, y in samples:
                probe.oracle.budget.remaining()
                prediction = model.evaluate(x)
                if not schema.same(prediction, y):
                    k = x[probe.k]
                    if probe.vector:
                        k = next(i for i, (a, b) in enumerate(zip(prediction, y), 1) if a != b)
                    failed.append((x, k))
            if not failed:
                return None
            failures.append(failed)
        for failed in sorted(failures, key=len):
            for x, k in failed:
                for w in contributing_words(probe, x, k):
                    probe.oracle.budget.remaining()
                    try:
                        if machine.predict(w) != ask(w):
                            return w
                    except Unobservable:
                        continue
        raise Unsupported("aggregate mismatch without an isolatable witness")

    def query(word):
        return probe.query(word, mode, empty)

    machine, evidence = discover(query, words, check)
    return list(reductions(probe, machine, mode)), evidence


def infer_histories(schema, oracle, samples, seed, log):
    if schema.kind not in ("int", "int64", "bool", "modular", "vector"):
        return []
    opt = schema.kind in ("int", "int64", "vector") and "modulus" not in schema.output
    for n, k, cols in layouts(schema):
        lo, hi = schema.small_bounds(n)
        if lo > 1 or hi < 3:
            continue
        words = tuple(challenges(hi, seed))
        experiments = []
        if opt and schema.kind != "vector":
            for weight, reward in product(cols, repeat=2):
                if weight != reward:
                    experiments.append((weight, reward, ("reward",)))
        for weight in cols:
            experiments.append((weight, None, ("predicate", "cost") if opt else ("predicate",)))
        for col, reward, modes in experiments:
            try:
                probe = MaskOracle(schema, oracle, n, k, col, reward)
            except Unsupported:
                continue
            for mode in modes:
                candidates = []
                for empty in (0, None):
                    try:
                        models, evidence = fit(probe, mode, empty, samples, words)
                    except Unsupported as error:
                        log("history", mode=mode, reason=str(error))
                        continue
                    for model in models:
                        if model in candidates:
                            continue
                        if matches_observations(schema, model, oracle):
                            candidates.append(
                                replace(
                                    model, discovery={**evidence, "observation": mode, "missing_empty": empty}
                                )
                            )
                            log(
                                "history",
                                mode=mode,
                                states=len(model.machine.edges),
                                histories=evidence["tested_histories"],
                                splits=len(evidence["splits"]),
                            )
                # The second convention for unobservable histories may have
                # added distinguishing inputs. Recheck against their union.
                consistent = [m for m in candidates if matches_observations(schema, m, oracle)]
                if consistent:
                    return consistent
    return []


def matches_observations(schema, model, oracle):
    for text in sorted(oracle.observed.intersection(oracle.cache)):
        oracle.budget.remaining()
        if not schema.same(oracle.cache[text], model.evaluate(schema.parse(text))):
            return False
    return True
