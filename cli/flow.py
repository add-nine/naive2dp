"""Normalize choice programs once and compare independently scheduled forms with the oracle."""

from dataclasses import replace
from random import Random

from choice_state import SearchWindow, WindowEnded, candidates
from continuations import Unsupported, check
from flow_algebra import (
    affine_cycle,
    product_classes,
    progression,
    xor_extremum,
    xor_preimage,
    zeta_power,
)
from flow_constraints import Groups, System, min_cost
from flow_counts import WeightedSum, binomial_plan, multiplicities
from flow_eliminate import cumulative, threshold
from flow_ir import Relation
from flow_loops import binary, digits
from flow_memory import Neighbors, Relaxation, worklist
from flow_permutation import (
    Assignment,
    assignment_table,
    band_assignment,
    endpoints,
    extract,
)
from flow_plan import additive, homogeneous, monotone_mask, order
from flow_projection import project  # noqa: F401
from flow_ranges import ranges
from flow_search import Form, doubling, explore
from flow_source import Analysis
from flow_table import rolling

DECLINED = (
    Unsupported,
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    OverflowError,
    RecursionError,
    ZeroDivisionError,
    StopIteration,
)


def analyze(s, src, record):
    if s.kind not in ("int", "int64", "bool", "modular") or s.function != "naive":
        return None
    if not any(t in src for t in ("for", "while", "[&]", "next_permutation")):
        return None
    reader = None
    try:
        if "map" in src and "&&" in src:
            from recursive_ir import without_memo

            try:
                src = without_memo(s, src)
                record["memo"] = "full argument key"
            except DECLINED:
                pass
        reader = Analysis(s, src)
        result = extract(reader) if any(n.type == "do_statement" for n in reader.body) else reader.analyze()
        if isinstance(result, tuple):
            try:
                result = binary(result, s)
            except DECLINED:
                pass
        if isinstance(result, System):
            record.update(stage="constraints", modulus=result.modulus, changes=len(result.changes))
        elif isinstance(result, Relaxation):
            record.update(stage="relaxation", dimensions=len(result.shape))
        elif isinstance(result, Assignment):
            record.update(stage="assignment")
        elif isinstance(result, Relation):
            record.update(
                stage="equations",
                edges=len(result.edges),
                registers=result.registers,
                live=result.live(),
            )
        else:
            record.update(stage="effects", writes=len(result))
        return result
    except DECLINED:
        if reader and reader.effects:
            record.update(
                partial_writes=len(reader.effects),
                effect_lines=sorted({e.line for e in reader.effects}),
            )
        record.update(
            stage=reader.stage if reader else "syntax",
            line=reader.location if reader else 0,
        )
        return None


def schedules(
    ir,
    s,
    remaining=lambda: None,
    *,
    depth=None,
    disabled=None,
    stats=None,
    xs=(),
    translate=None,
):
    def try_rule(rule, source, *args):
        remaining()
        try:
            yield rule(source, s, *args)
        except DECLINED:
            return

    if isinstance(ir, Relation) and ir.exclusions:
        # All other schedules must explicitly account for set filters
        # before they can consume this form.
        yield from try_rule(multiplicities, ir)
        return
    if isinstance(ir, (Assignment, Relation)):
        yield from try_rule(band_assignment, ir)
    if isinstance(ir, Assignment) and not ir.accept:
        yield from try_rule(assignment_table, ir)
        yield from try_rule(endpoints, ir)
        return
    if isinstance(ir, tuple):
        yield from try_rule(digits, ir)
        return
    if not isinstance(ir, (Relation, Assignment, Relaxation, System)):
        return
    if isinstance(ir, Relation) and ir.plain and not ir.excluded_constant_paths:
        from flow_sets import exchangeable

        yield from try_rule(exchangeable, ir, remaining)
        yield from try_rule(monotone_mask, ir)
    if isinstance(ir, Relation) and ir.excluded_constant_paths:
        try:
            yield from try_rule(xor_extremum, ir, order(ir, s))
        except DECLINED:
            pass
        return

    def lower(form, layer):
        if isinstance(form, Groups):
            yield from try_rule(min_cost, form)
        elif isinstance(form, WeightedSum):
            yield from try_rule(binomial_plan, form)
        elif isinstance(form, Neighbors):
            yield from try_rule(worklist, form)
        if not isinstance(form, Form) or layer is None:
            return
        eq = form.ir
        if form.measure is None and eq.reduction == "count":
            yield from try_rule(zeta_power, eq, layer)
        if form.power:
            yield from try_rule(doubling, form, layer)
        elif form.thin:
            yield from try_rule(rolling, eq, layer, form)
        elif form.measure is None and not eq.plain:
            if eq.reduction in ("count", "any") and not eq.controller:
                yield from try_rule(rolling, eq, layer)
        elif form.measure is None and eq.plain:
            yield from try_rule(multiplicities, eq)
            if translate is not None:
                try:
                    translate(additive(eq, s, layer))
                except DECLINED:
                    pass
            for rule in (
                xor_extremum,
                homogeneous,
                product_classes,
                progression,
                xor_preimage,
                affine_cycle,
                cumulative,
                threshold,
                ranges,
                rolling,
            ):
                yield from try_rule(rule, eq, layer)

    try:
        for form, layer, path, rows in explore(ir, s, remaining, depth, disabled, stats, xs):
            for plan in lower(form, layer):
                yield replace(
                    plan,
                    source=ir,
                    transforms=path,
                    projection=rows,
                    projected=form.ir if rows else None,
                    rules=(*path, *plan.rules),
                )
    except DECLINED:
        return


def propose(ir, s, oracle, args, log):
    if ir is None:
        return []
    models = []
    window = SearchWindow(oracle.budget)
    try:
        window.remaining()
        rng = Random(args.seed ^ 0x5DE11)
        xs = [s.draw(rng, j + 2, size=2 + j % 5) for j in range(8)]
        translated = set()

        def translate(candidate):
            if candidate not in translated:
                translated.add(candidate)
                models.extend(candidates(candidate, s, oracle, args, log))

        stats = {}
        plans = []
        seen = set()
        for plan in schedules(ir, s, window.remaining, stats=stats, xs=xs[:3], translate=translate):
            if plan.schedule.fits(args) and plan.body not in seen:
                plans.append(plan)
                seen.add(plan.body)
        if plans:
            for m in plans:
                try:
                    for x in xs:
                        window.remaining()
                        check(s.same(m.evaluate(x), oracle.ask(x)))
                except DECLINED:
                    continue
                models.append(m)
        log("guarded-flow", feasible=len(plans), consistent=len(models), **stats)
    except WindowEnded:
        log("guarded-flow", stopped="search budget")
    return models
