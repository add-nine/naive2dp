"""Observation-driven planning shared by the root problem and its restrictions."""

from copy import copy
from random import Random

from decompose import decompose
from identify import observations
from indexed import NoSchedule

MAX_TASKS = 12


def alternatives(schema, models, args):
    for model in models:
        for plan in model.plans(schema):
            if plan.fits(args):
                yield model, plan


def choose(schema, candidates, args, log, seen, record=None, options=None):
    feasible = list(alternatives(schema, candidates, args))
    if not feasible:
        log("infeasible", candidates=len(candidates))
        return None
    frontier = []
    for pair in sorted(feasible, key=lambda pair: (pair[1].operations, pair[1].peak_bytes)):
        if not frontier or pair[1].peak_bytes < frontier[-1][1].peak_bytes:
            frontier.append(pair)
    if len(frontier) > 8:
        frontier = [frontier[i * (len(frontier) - 1) // 7] for i in range(8)]
    model, plan = frontier[0]
    names = sorted({p.schedule for _, p in feasible})
    if record is not None:
        record["alternatives"] = names
        record["frontier"] = [p.schedule for _, p in frontier]
    log(
        "plan",
        schedule=plan.schedule,
        alternatives=names,
        operations=plan.operations,
        cells=plan.live_cells,
        bytes=plan.peak_bytes,
    )
    if options is not None:
        options.extend(frontier)
    return model, plan, seen


class Planner:
    def __init__(self, args, log, rounds, trace):
        self.args = args
        self.log = log
        self.rounds = rounds
        self.trace = trace
        self.tasks = 0
        self.solved = {}

    def solve(self, schema, oracle, extra=(), depth=0, parent=None, witnesses=()):
        self.tasks += 1
        task = len(self.trace) + 1
        args = copy(self.args)
        if depth:
            # Hints refer to the caller's source, never to a residual function.
            args.hints = {}
            args.choice = None
            args.flow = None
        seen = set()
        step = {
            "task": task,
            "depth": depth,
            "parent": parent,
            "witnesses": len(witnesses),
            "fields": list(schema.fields),
            "observations": len(oracle.observed),
            "rounds": [],
        }
        self.trace.append(step)

        def child(view, queries, examples):
            if queries.key in self.solved:
                previous, result = self.solved[queries.key]
                step.setdefault("reused", []).append(previous)
                return result
            if self.tasks >= MAX_TASKS:
                step["task_limit"] = True
                return None
            number = len(self.trace) + 1
            result = self.solve(view, queries, depth=depth + 1, parent=task, witnesses=examples)
            if result:
                self.solved[queries.key] = (number, result)
            return result

        rejected = False

        def log(stage, **data):
            self.log(stage, task=task, **data)

        def collect(rules):
            nonlocal rejected
            for rule in rules:
                try:
                    yield from rule(schema, oracle, args.seed, log) or ()
                except NoSchedule as error:
                    rejected = True
                    log("infeasible", stage_name=rule.__name__, reason=str(error))

        # A decomposition proposes a new problem, not a plan. Re-enter this
        # same solver on both restrictions before comparing the recomposition.
        derived = list(decompose(schema, oracle, args.seed, child, log, witnesses))
        step["compositions"] = len(derived)
        for name, group in self.rounds(schema, oracle, args, log, extra, seen, collect):
            oracle.budget.remaining()
            pool = [*derived, *(group or ())]
            derived = []
            if not pool:
                continue
            # Providers may have used disjoint probes. A later observation
            # can disprove an earlier candidate even before compilation.
            before = len(oracle.observed)
            live = self.compare(schema, oracle, pool)
            record = {
                "stage": name,
                "proposed": len(pool),
                "consistent": len(live),
                "distinguishing_queries": len(oracle.observed) - before,
            }
            step["rounds"].append(record)
            if not live:
                continue
            options = []
            result = choose(schema, live, args, log, seen, record, options if depth else None)
            if result:
                _, plan, seen = result
                seen.update(oracle.observed)
                step.update(
                    schedule=plan.schedule,
                    observed=len(seen),
                    operations=plan.operations,
                    peak_bytes=plan.peak_bytes,
                )
                # Only a subtask needs the other nondominated schedules.
                return result if not depth else (*result, options)
            rejected = True
        step.update(observed=len(oracle.observed), schedule=None)
        if rejected:
            raise NoSchedule("no consistent schedule within operation, numeric and memory bounds")
        return None

    def compare(self, schema, oracle, models):
        def filter_on(x, y):
            out = []
            for m in models:
                oracle.budget.remaining()
                if schema.same(m.evaluate(x), y):
                    out.append(m)
            return out

        for x, y in observations(schema, oracle):
            models = filter_on(x, y)
            if not models:
                return []
        # Only spend another query on a disagreement. This seed is distinct
        # from both provider probes and the independent submission checks.
        rng = Random(self.args.seed ^ 0x714DB)
        for i in range(24):
            if len(models) < 2:
                break
            oracle.budget.remaining()
            x = schema.draw(rng, i + 3, size=1 + i % 9)
            if schema.encode(x) in oracle.observed:
                continue
            values = [m.evaluate(x) for m in models]
            if any(not schema.same(values[0], v) for v in values[1:]):
                y = oracle.ask(x)
                models = [m for m, v in zip(models, values, strict=True) if schema.same(y, v)]
        return models
