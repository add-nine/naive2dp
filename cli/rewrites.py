"""Local schedule obligations for inferred recurrences, separate from oracle agreement."""

from block_cost import BlockCost
from chain_memory import ChainMemory
from indexed import Algebra, Move, Scan
from isotonic import Projection
from label_path import LabelPath
from marginals import Marginals
from occurrence import Occurrence
from packing import Packing
from projection import Projected
from quotient import Quotient
from relations import Deletion
from renewal import Strides
from resource_vectors import Resources
from selected_sum import Diagonal
from subsequences import Predictor
from tiles import PrefixTiles
from window_fold import WindowFold


def obligations(model, plan):
    if not isinstance(
        model,
        (
            Scan,
            Quotient,
            Projected,
            Projection,
            ChainMemory,
            Occurrence,
            Strides,
            Diagonal,
            Predictor,
            PrefixTiles,
            LabelPath,
            BlockCost,
            Marginals,
            Resources,
            Packing,
            WindowFold,
            Deletion,
        ),
    ):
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
    if isinstance(model, Projection):
        if model.drift:
            rise, fall, _ = model.drift
            step = rise * z3.If(a < b, b - a, 0) + fall * z3.If(a > b, a - b, 0)
            check("subtract the cumulative lower bound", [], (w - k >= step) == (w - s - step >= k - s))
            if rise:
                check("both shifted targets move down", [], z3.And(-step <= 0, b - step <= a))
                check(
                    "uncross ordered decisions against descending targets",
                    [a >= b, k <= w],
                    z3.Abs(a - k) + z3.Abs(b - w) >= z3.Abs(a - w) + z3.Abs(b - k),
                )
            else:
                check(
                    "interval loss identity",
                    [a <= b],
                    z3.Abs(a - k) + z3.Abs(b - k) == b - a + 2 * z3.If(k < a, a - k, z3.If(k > b, k - b, 0)),
                )
            return proofs
        if not model.order:
            check(
                "uncross two assignments at no additional cost",
                [a <= b, s <= w],
                z3.Abs(a - s) + z3.Abs(b - w) <= z3.Abs(a - w) + z3.Abs(b - s),
            )
        d = model.gap.distance
        check(
            "a fixed gap becomes a shared origin" if model.gap.exact else "a minimum gap becomes an order",
            [],
            ((b - a == d) == (b - (k + 1) * d == a - k * d))
            if model.gap.exact
            else ((b - a >= d) == (b - (k + 1) * d >= a - k * d)),
        )
        if model.label:
            width = (k - 1) * d + model.separation
            check(
                "block width accounts for the internal and external gaps",
                [k >= 1],
                (a + (k - 1) * d + model.separation <= b) == (a - s <= b - (s + width)),
            )
        return proofs
    if isinstance(model, (WindowFold, Deletion)):
        circular = isinstance(model, WindowFold) and model.circular
        if isinstance(model, Deletion):
            # a and c are contributions of the two end intervals. b covers
            # their intersection; for an extremum it occurs in both children.
            if model.op == "sum":
                check("subtract the intersection once", [], (a + b) + (b + c) - b == a + b + c)
            else:

                def merge(u, v):
                    better = u < v if model.op == "min" else u > v
                    return z3.If(better, u, v)

                check(
                    "an overlapping extremum contributes once",
                    [],
                    merge(merge(a, b), merge(b, c)) == merge(merge(a, b), c),
                )
        n, left = z3.Ints("length left")
        right = left + k
        incoming = z3.If(right >= n, right - n, right) if circular else right
        check(
            "both endpoints of a window shift are valid indices",
            [n >= 1, 0 <= k, k <= n, 0 <= left, left < (n - 1 if circular else n - k)],
            z3.And(left < n, 0 <= incoming, incoming < n),
        )
        check(
            "a sliding update equals the next prefix difference",
            [s == b - a],
            s - w + c == (b + c) - (a + w),
        )
        return proofs
    if isinstance(model, Resources):
        if plan.hidden == 2:
            check("a larger count remains better after the same choices", [a >= b], a + s >= b + s)
        else:
            check(
                "smaller consumption preserves every feasible continuation",
                [0 <= a, a <= b, s >= 0, b + s <= k],
                z3.And(a + s <= k, a + s <= b + s),
            )
        check("a nonnegative step cannot recover an exceeded budget", [a > k, b >= 0], a + b > k)
        return proofs
    if isinstance(model, Packing):
        if plan.schedule == "packing-density":
            # If both differences contain at least 2B units, alternate
            # their signs towards zero. The 2B+1 partial sums in this
            # interval repeat, giving a nonempty equal-weight exchange.
            size = z3.Int("removed_weight")
            check(
                "alternating signs keep running sums inside 2B integers",
                [b >= 1, 1 <= w, w <= b, 1 - b <= s, s <= b],
                z3.And(1 - b <= z3.If(s <= 0, s + w, s - w), z3.If(s <= 0, s + w, s - w) <= b),
            )
            check(
                "the smaller difference and two short tails bound both weights",
                [
                    b >= 1,
                    size >= 0,
                    a >= 0,
                    size - a < b,
                    a - size < b,
                    z3.Or(size < 2 * b * b, a < 2 * b * b),
                ],
                z3.And(size <= 2 * b * b + b, a <= 2 * b * b + b),
            )
        if plan.schedule == "packing-carry":
            radix = model.radix
            check(
                "rounding incomplete bundles up preserves the remaining capacity test",
                [s >= 0, k >= 0, 0 <= a, a < radix],
                (s <= k * radix + a) == ((s - a + radix - 1) / radix <= k),
            )
        if plan.schedule == "packing-hull":
            d = model.drop
            check(
                "the marginal reward expansion gives the same line evaluation",
                [0 <= a, a <= b],
                2 * s + 2 * (b - a) * w - d * (b - a) * (b - a - 1)
                == 2 * b * w - d * b * (b - 1) - (-2 * d * a * b + 2 * a * w + d * a * (a + 1) - 2 * s),
            )
        if plan.schedule == "packing-window":
            check("separate the value of a bounded run", [b >= a], s + (b - a) * w == (s - a * w) + b * w)
        if plan.schedule == "packing-floor":
            check(
                "independent least costs cannot sum to more than a feasible allocation",
                [a <= s, b <= w, s + w <= k],
                a + b <= k,
            )
        if plan.schedule == "packing-open":
            check(
                "only the first selection in a class earns the opening reward",
                [],
                z3.If(a + c >= b, a + c, b) + w == z3.If(a + c + w >= b + w, a + c + w, b + w),
            )
        return proofs
    if isinstance(model, Marginals):
        # An up-step inserts one marginal cost. A down-step inserts its
        # credit, then removes the new minimum to enforce balance >= 0.
        lo, hi, price = z3.Ints("left_slope right_slope price")

        def minimum(x, y):
            return z3.If(x < y, x, y)

        def maximum(x, y):
            return z3.If(x > y, x, y)

        check(
            "one extra unit merges the purchase cost into sorted differences",
            [lo <= hi],
            maximum(s, s + lo - price) - maximum(s - hi, s - price) == minimum(maximum(lo, price), hi),
        )
        check(
            "one release merges the credit into sorted differences",
            [lo <= hi],
            maximum(s + lo, s + price) - maximum(s, s - hi + price) == minimum(maximum(lo, price), hi),
        )
        check(
            "the smallest marginal cost determines the gain at zero balance",
            [],
            maximum(s, s - lo + price) == s + price - minimum(lo, price),
        )
        check(
            "an opposing pair cannot improve the best value", [price <= hi, k >= 0], s + k * (price - hi) <= s
        )
        return proofs
    if isinstance(model, BlockCost):
        left, right, before, after, x, dp = z3.Ints("left right before after coordinate prior")
        check(
            "a cut contributes one line plus the common prefix terms",
            [],
            dp + (right - left) * x - (after - before) == right * x - after + (-left * x + dp + before),
        )
        if plan.schedule == "block-hull":
            y = z3.Int("later")
            check(
                "a dominated line remains dominated as coordinates increase",
                [y >= x, a >= b, a * x + s >= b * x + k],
                a * y + s >= b * y + k,
            )
        return proofs
    if isinstance(model, LabelPath):
        if plan.schedule == "edge-prices":
            env = {p: z3.Int("param_" + p) for p in model.params}
            for i, edge in enumerate(model.edges):
                left, right = (("0", "j"), ("j", "j+1"), ("j+1", "m"))[i]
                # Identify the actual query covering this part of the order.
                ranks = {"0": 0, "j": 1, "j+1": 2, "m": 3}
                (group,) = [
                    e
                    for l, r, e in model.price_groups()
                    if ranks[l] <= ranks[left] and ranks[r] >= ranks[right]
                ]
                u, v, t = edge.at(env, model.params)
                p, q, r = group.at(env, model.params)
                check(
                    ("lower", "equal", "upper")[i] + " query preserves the move cost",
                    [(a < b, a == b, a > b)[i]],
                    s - (u * a + v * b + t) == (s - p * a) - q * b - r,
                )
        elif plan.schedule == "distinct-ends":
            # An arbitrary discarded endpoint cannot improve a query
            # excluding one key. Repeated keys share their best score.
            winner = z3.If(k == a, w, s)
            discarded = z3.Int("discarded")
            check(
                "two distinct endpoints suffice to exclude one key",
                [a != b, s >= w, c != k, discarded <= z3.If(c == a, s, w)],
                discarded <= winner,
            )
        else:
            check(
                "prefix aggregation commutes with extending a matched endpoint",
                [],
                z3.If(a >= b, a, b) + w == z3.If(a + w >= b + w, a + w, b + w),
            )
        return proofs
    if isinstance(model, PrefixTiles):
        if plan.schedule == "prefix-band":
            left, right = model.slopes()
            # A path to diagonal d costs at least the total cost of its
            # positive and negative steps. Split it at an arbitrary visited z.
            d, z = z3.Ints("end_diagonal visited_diagonal")

            def cost(t):
                return z3.If(t >= 0, left * t, -right * t)

            feasible = [k >= 0, cost(z) + cost(d - z) <= k]
            lo, hi = z3.If(d < 0, d, 0), z3.If(d > 0, d, 0)
            extra = (k - cost(d)) / (left + right)
            check(
                "every displacement pays its directional lower bound",
                [],
                z3.And(*(z3.And(abs(t.x - t.y) <= 1, cost(t.x - t.y) <= t.weight) for t in model.moves)),
            )
            check(
                "a feasible path stays inside the diagonal band",
                feasible,
                z3.And(k >= cost(d), z >= lo - extra, z <= hi + extra),
            )
            check(
                "band fits the planned number of columns",
                [k >= cost(d)],
                hi - lo + 2 * extra <= k / min(left, right),
            )
        return proofs
    if isinstance(model, Strides):
        check(
            "equal remainders select exactly multiples of the stride",
            [0 <= a, a < b, k > 0],
            (a % k == b % k) == ((b - a) % k == 0),
        )
        return proofs
    if isinstance(model, Diagonal):
        check("signed shifts preserve the sum class", [k > 0], (s + w) % k == (s % k + w % k) % k)
        return proofs
    if isinstance(model, Predictor):
        # Check each residual against the shifted suffix of a full window.
        coeff = model.rule[:-1]
        d = len(coeff)
        tail = [z3.Int(f"tail_{i}") for i in range(d)]

        def residual(values, j):
            return sum(coeff[i] * values[i + j] for i in range(d - j))

        for j in range(d):
            check(
                f"continuation residual {j} after appending one element",
                [],
                residual(tail[1:] + [w], j) == residual(tail, j + 1) + coeff[d - 1 - j] * w,
            )
        return proofs
    if isinstance(model, ChainMemory):
        g, d, v, need, last = z3.Ints("gap slack value need last")
        bounds = [g >= 0, d >= 0]

        def successor(tail):
            return z3.If(v >= tail - d, v, tail - d)

        check(
            "one threshold captures both predecessor tests",
            bounds,
            (z3.If(b >= a - d, b, a - d) <= v + g) == z3.And(b <= v + g, a <= v + g + d),
        )
        check(
            "a smaller tail cannot increase the next threshold",
            [*bounds, a <= b],
            successor(a) <= successor(b),
        )
        check(
            "a smaller row extends to the common minimum threshold",
            [*bounds, b < v, need <= b + g],
            z3.And(need <= v + g, successor(b) == v),
        )
        check(
            "every appended state obeys its row bounds",
            [*bounds, b <= v + g],
            z3.And(v <= successor(b), successor(b) <= v + g),
        )
        # The chronological ordering of the two rows supplies the length
        # inequality. This checks only the local dominance implication.
        check(
            "extension of the last eligible row dominates an older blocked state",
            [*bounds, v <= b, b < last, last <= v + g, need > v + g, k > s],
            z3.And(v <= b, successor(last) <= need, k + 1 >= s),
        )
        return proofs
    if isinstance(model, Occurrence):
        count = z3.Int("count")
        for j in range(1, len(model.changes) + 1):
            excess = z3.If(count > j, count - j, 0)
            extended = z3.If(count + 1 > j, count + 1 - j, 0)
            check(
                f"increment at occurrence threshold {j}",
                [count >= 0],
                extended - excess == z3.If(count >= j, 1, 0),
            )
        check("common additions preserve both extrema", [a <= b], a + c <= b + c)
        return proofs
    if isinstance(model, (Projected, Quotient)):
        axes = model.bounds if isinstance(model, Projected) else model.axes
        for axis in axes:
            if axis.column.minimum < 0:
                raise ValueError("negative input to a nonnegative sum")
            if axis.bound is None:
                if (
                    isinstance(model, Projected)
                    or len(model.axes) != 1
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
    if plan.schedule == "dominating-bits":
        check("the highest differing weight determines order", [a >= 0, b >= 0, w > a, w > b], a < w + b)
        check("declining a feasible weight frees the entire prefix", [s >= 0, w > s, k >= w], k >= s)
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
