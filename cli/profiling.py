"""Measure the oracle separately from the small inputs used by model interpreters."""

import random
import time

from contract import Failure, Schema
from digit_product import digit_width
from process import STATE, save


def axes(schema):
    """A size is not necessarily an array length (it can be a recursion depth)."""
    manual = schema.oracle.get("small", {})
    for key, item in schema.fields.items():
        if item["type"] not in ("int", "int64"):
            continue
        lo, hi = schema.small_bounds(key)
        if any(r["kind"] == "disjoint" and key in r["fields"] for r in schema.domain.constraints):
            continue
        if lo < 0:
            continue
        if key in manual:
            hi = manual[key][1]
        else:
            hi = item["max"]
            # Very short radix strings already represent large enumeration bounds.
            width = digit_width(schema, key)
            if width is not None:
                hi = min(hi, max(lo, width))
        yield key, (lo, hi)


def trials(schema, limits):
    steps = [0, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16]
    if len(schema.fields) == 1 and schema.kind in ("int", "int64", "modular"):
        steps.extend((32, 64, 128, 512, 2048, 10000))
    # Honor explicit ranges for non-length parameters above the default ladder.
    manual = schema.oracle.get("small", {})
    for key in limits.keys() - schema.lengths:
        if key in manual and manual[key][1] > 16:
            steps.append(min(128, manual[key][1]))
            # A high lower bound can collapse an independent target to a
            # single value before the first identifying observation.
            if manual[key][0] >= 8:
                steps.append(manual[key][1])
    # Targets are constructed from the rows, not independent knobs.
    totals = [r for r in schema.domain.constraints if r["kind"] in ("column_sum", "column_limit")]
    last = None
    for size in sorted(set(steps)):
        ranges = dict(schema.small)
        # Start again from explicit column limits when the length window grows.
        for path, full in schema.domain.bounds.limits.items():
            if path not in limits:
                ranges[path] = manual.get(path, full)
        for key, (lo, hi) in limits.items():
            extent = min(size, 16) if key in schema.lengths else size
            # The modulus controls arithmetic, not a loop bound. A
            # large lower limit must not collapse it to a single point.
            if key == schema.output.get("modulus_field") and size:
                extent = hi
            ranges[key] = [lo, min(hi, max(lo, extent))]
        for rule in schema.domain.constraints:
            if rule["kind"] in ("distinct", "increasing"):
                array = rule["array"]
                key = schema.fields[array]["length"]
                member = rule.get("member")
                a, b = schema.small_bounds(array + "[$i]" + ("." + member if member else ""))
                ranges[key][1] = min(ranges[key][1], b - a + 1)
        for rule in totals:
            key = rule["target"]
            n = schema.fields[rule["array"]]["length"]
            lower, _ = schema.domain.column_limits(rule, False)
            lo, hi = schema.small_bounds(key)
            required = ranges[n][1] * sum(lower)
            if required > hi:
                return
            ranges[key] = [lo, max(required, min(hi, max(lo, size)))]
        ranges = schema.domain.bounds.window(ranges)
        if ranges is not None and ranges != last and schema.domain.can_fill(ranges):
            yield ranges
            last = ranges


def training_schemas(schema):
    """Try cheap interpreters on a subdomain first, then widen for longer witnesses."""
    # Do not narrow only one side of a dependent column sum.
    if schema.lengths and not any(
        r["kind"] in ("column_sum", "column_limit") for r in schema.domain.constraints
    ):
        ranges = dict(schema.small)
        # An interpreter enumerating subsets of cells pays for the area.
        grid = {
            k
            for f in schema.fields.values()
            if f["type"] == "array" and f["element"]["type"] == "string"
            for k in (f["length"], f["element"]["length"])
        }
        for key in schema.fields:
            if any(r["kind"] == "disjoint" and key in r["fields"] for r in schema.domain.constraints):
                continue
            if key not in ranges or key == schema.output.get("modulus_field"):
                continue
            lo, hi = ranges[key]
            cap = 4 if key in grid else 8
            if key not in schema.lengths and lo >= cap:
                continue
            ranges[key] = [lo, min(hi, max(lo, cap))]
        # Small coordinates produce collisions and intervals inside small arrays.
        # Keep the full value range for validation and for the second pass.
        if not schema.domain.constraints:
            for ref, col in schema.columns.items():
                if "[$i]." not in ref or col["type"] not in ("int", "int64"):
                    continue
                lo, hi = schema.small_bounds(ref)
                if 0 <= lo <= 1 and hi > 8:
                    ranges[ref.replace("$i", "*")] = [lo, 8]
        ranges = schema.domain.bounds.window(ranges)
        if ranges is not None and ranges != schema.small and schema.domain.can_fill(ranges):
            narrow = Schema(schema.data)
            narrow.small = ranges
            yield narrow
    yield schema


def profile(schema, oracle, args, meta, binary_hash):
    rng = random.Random(args.seed ^ 0xA772)
    seconds = min(3.0, args.budget * 0.1)
    end = time.monotonic() + seconds
    report = {
        "source_hash": meta["input_sha256"],
        "schema_hash": meta["schema_sha256"],
        "binary_hash": binary_hash,
        "seed": args.seed,
        "timeout": oracle.timeout,
        "memory": args.memory,
        "tested_sizes": [],
        "timeouts": [],
        "untested_regions": [],
    }
    original = schema.small
    selected = None
    # Materialize before varying schema.small: steps must all start from the contract.
    limits = dict(axes(schema))
    schedule = list(trials(schema, limits))
    if candidate := getattr(args, "recursion", None):
        caps = candidate.oracle_caps(schema)
        report["recursion_caps"] = caps
        windows = []
        for ranges in schedule:
            for ref, cap in caps.items():
                lo, hi = ranges.get(ref, schema.small_bounds(ref.replace("*", "$i")))
                ranges[ref] = [lo, max(lo, min(hi, cap))]
            ranges = schema.domain.bounds.window(ranges)
            if ranges is not None and (not windows or windows[-1] != ranges):
                windows.append(ranges)
        schedule = windows
    dependent = {s.get("edges") for s in schema.graphs.values()}
    dependent.update(
        r["target"] for r in schema.domain.constraints if r["kind"] in ("column_sum", "column_limit")
    )
    dependent.update(schema.domain.bounds.scalars)
    dependent.update(r["field"] for r in schema.domain.constraints if r["kind"] == "prime")
    dependent.update(r["left"] for r in schema.domain.constraints if r["kind"] == "sum_upper")
    scalar = limits.keys() - schema.lengths - dependent
    try:
        for trial_ranges in schedule:
            if not schema.domain.can_fill(trial_ranges):
                continue
            current = {k: v[1] for k, v in trial_ranges.items() if k in schema.fields}
            schema.small = trial_ranges
            if schema.input_bytes(small=True) > args.memory:
                break
            if schema.vector and schema.answer_size() * 64 > args.memory:
                break
            started = time.monotonic()
            count = 0
            slowest = 0.0
            for pattern in (0, 1, 2, 5):
                if time.monotonic() + min(oracle.timeout, seconds / 4) > end:
                    break
                obj = schema.draw(rng, pattern, size=2**63)
                if pattern >= 2:
                    for key in scalar:
                        obj[key] = current[key]
                old_timeout = oracle.timeout
                oracle.timeout = min(old_timeout, max(0.001, end - time.monotonic()))
                try:
                    t = time.monotonic()
                    oracle.ask(obj, fresh=True)
                    slowest = max(slowest, time.monotonic() - t)
                except Failure as exc:
                    if exc.kind != "OracleTimeout":
                        raise
                    report["timeouts"].append({"sizes": current, "pattern": pattern})
                    if selected is None:
                        raise
                    break
                finally:
                    oracle.timeout = old_timeout
                count += 1
            elapsed = time.monotonic() - started
            report["tested_sizes"].append(
                {"sizes": current, "passed": count, "seconds": elapsed, "slowest": slowest}
            )
            if count < 4:
                break
            # A single expensive pattern can be close to the per-call deadline
            # even when the sum looks cheap. Keep headroom for unseen inputs.
            if selected is not None and slowest > oracle.timeout / 2:
                # All probes succeeded, but this size is too costly for broad
                # exploration. Allow a separating probe only within an explicit
                # user range. The normal per-query deadline remains in force.
                if all(key in schema.oracle.get("small", {}) for key in limits):
                    schema.checked_boundary = trial_ranges
                report["near_timeout"] = current
                break
            selected = trial_ranges
            if elapsed > min(0.35, 2 * oracle.timeout):
                break
        if selected is None:
            raise Failure(
                "OracleRangeInsufficient",
                "no complete joint profile, use @small and --no-profile",
            )
    finally:
        schema.small = selected if selected is not None else original
        report["selected_ranges"] = schema.small
        for ref, col in schema.columns.items():
            if col["type"] in ("int", "int64", "real") and schema.small_bounds(ref) != (
                col["min"],
                col["max"],
            ):
                report["untested_regions"].append({"field": ref, "outside": schema.small_bounds(ref)})
        save(STATE / "profile.json", report)
    return report
