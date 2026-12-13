"""Optional bounded integer synthesis. Samples constrain costs, never prove a model."""

from indexed import Algebra, Scan, layouts


def infer_costs(schema, samples, budget, log):
    if schema.kind not in ("int", "int64", "vector") or "modulus" in schema.output:
        return
    try:
        import z3
    except ImportError:
        log("smt", result="unavailable")
        return

    for length, bound, columns in layouts(schema):
        for column in columns:
            for algebra in (Algebra.MIN, Algebra.MAX):
                costs = [z3.Int(f"cost_{i}") for i in range(4)]
                solver = z3.Solver()
                for cost in costs:
                    solver.add(cost >= 0, cost <= 1000000)
                for obj, output in samples:
                    if obj[length] > 8:
                        continue
                    # Enumerate actual subsets, preserving their order and multiplicity.
                    paths = {(0, 1, (0, 0, 0, 0))}
                    for i in range(obj[length]):
                        expanded = set()
                        for s, prev, counts in paths:
                            for take in range(2):
                                dest = s + take * column.value(obj, i)
                                if dest <= obj[bound]:
                                    row = list(counts)
                                    row[2 * prev + take] += 1
                                    expanded.add((dest, take, tuple(row)))
                        paths = expanded
                    expected = enumerate(output, 1) if isinstance(output, list) else [(obj[bound], output)]
                    for t, answer in expected:
                        values = [
                            z3.Sum([c * k for c, k in zip(costs, counts) if k])
                            for s, _, counts in paths
                            if s == t
                        ]
                        if values:
                            solver.add(z3.Or([v == answer for v in values]))
                            for v in values:
                                solver.add(v >= answer if algebra == Algebra.MIN else v <= answer)
                        elif answer != -1:
                            solver.add(False)
                    solver.set(timeout=min(300, max(1, int(budget.remaining() * 100))))
                    if solver.check() != z3.sat:
                        break
                else:
                    if solver.check() != z3.sat:
                        continue
                    model = solver.model()
                    weights = tuple(model[c].as_long() for c in costs)
                    yield Scan(
                        length, bound, column, algebra, "point", costs=weights, vector=schema.kind == "vector"
                    )
