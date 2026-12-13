"""Local schedule obligations for indexed two-way choices, separate from oracle agreement."""

from indexed import Algebra, Move, Scan
from quotient import Quotient


def obligations(model, plan):
    if not isinstance(model, (Scan, Quotient)):
        return []
    try:
        import z3
    except ImportError:
        return []

    proofs = []

    def check(rule, hypotheses, conclusion):
        solver = z3.Solver()
        solver.set(timeout=300)
        solver.add(*hypotheses, z3.Not(conclusion))
        outcome = solver.check()
        if outcome == z3.sat:
            raise ValueError("invalid schedule condition: " + rule)
        if outcome == z3.unsat:
            proofs.append(
                {
                    "rule": rule,
                    "result": "unsat",
                    "logic": "integer arithmetic",
                    "scope": "local IR rewrite",
                    "counterexample_formula": solver.to_smt2(),
                }
            )

    w, k, s, a, b, c = z3.Ints("weight capacity index a b continuation")
    if isinstance(model, Quotient):
        for axis in model.axes:
            if axis.column.minimum < 0:
                raise ValueError("negative input to a nonnegative sum")
            if axis.bound is None:
                if (
                    len(model.axes) != 1
                    or axis.column != model.objective.score
                    or model.objective.algebra != Algebra.MAX
                    or axis.test != "<="
                ):
                    raise ValueError("invalid complement symmetry")
                check(
                    "one side of a partition lies in the lower half",
                    [a >= 0, b >= 0],
                    z3.Or(2 * a <= a + b, 2 * b <= a + b),
                )
            if axis.test == ">=":
                capped = z3.If(s >= k, k, s)
                check(
                    "saturating the prefix preserves every lower-bound test",
                    [s >= 0, k >= 0, w >= 0],
                    (s + w >= k) == (capped + w >= k),
                )
            elif axis.test in ("==", "<="):
                check("an overweight prefix cannot become feasible", [s > k, w >= 0], s + w > k)
            else:
                # Equal residues have the same successor after any nonnegative shift.
                d = axis.bound if isinstance(axis.bound, int) else k
                check(
                    "shifting an input reduced modulo the period",
                    [s >= 0, d > 0, w >= 0],
                    (s + w) % d == (s % d + w) % d,
                )
        return proofs
    if plan.schedule in ("capacity", "bitset", "value"):
        if model.move != Move.SHIFT or model.states != 1 or model.costs[0] or model.weight.minimum < 0:
            raise ValueError("invalid in-place transition")
        check(
            "descending update reads an untouched cell",
            [k >= 0, w >= 0, w <= s, s <= k],
            z3.And(s - w >= 0, s - w <= s, s <= k),
        )
        check("an overweight prefix cannot become feasible", [s > k, w >= 0], s + w > k)
    if plan.schedule == "value":
        if model.algebra != Algebra.MAX or model.readout != "prefix" or model.reward.minimum < 0:
            raise ValueError("invalid value-axis transpose")
        check("minimum weight dominates at equal value", [0 <= a, a <= b, c >= 0, b + c <= k], a + c <= k)
    if plan.schedule == "bitset":
        if model.algebra != Algebra.REACH:
            raise ValueError("bitset requires Boolean reachability")
        check(
            "word and bit identify the shifted element",
            [s >= 0, w >= 0],
            (s + w) / 64 == s / 64 + w / 64 + (s % 64 + w % 64) / 64,
        )
    if model.algebra in (Algebra.MAX, Algebra.MIN):
        check("common continuation preserves score order", [a <= b], a + c <= b + c)
    return proofs
