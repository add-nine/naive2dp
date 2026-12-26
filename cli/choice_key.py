"""Counterexample-guided state projection. Samples propose keys, never justify merging."""

from dataclasses import replace
from itertools import product

from choice_ir import bounds, op, subst, value
from continuations import Unsupported, check


def symbolic(e, env, z3):
    if isinstance(e, int):
        return z3.IntVal(e)
    if isinstance(e, str) or op(e) in ("item", "field"):
        return env[e]
    t = e[0]
    u = symbolic(e[1], env, z3)
    if t == "!":
        return z3.If(u == 0, 1, 0)
    v = symbolic(e[2], env, z3)
    if t == "?":
        return z3.If(u != 0, v, symbolic(e[3], env, z3))
    if t == "+":
        return u + v
    if t == "-":
        return u - v
    if t == "*":
        return u * v
    if t in ("/", "%"):
        # Bounds checked before lifting ensure a positive divisor.
        q = z3.If(u >= 0, u / v, -((-u) / v))
        return q if t == "/" else u - v * q
    if t == "min":
        return z3.If(u < v, u, v)
    if t == "max":
        return z3.If(u > v, u, v)
    if t in ("&", "|", "^"):
        raise Unsupported
    condition = {
        "==": u == v,
        "!=": u != v,
        "<": u < v,
        ">": u > v,
        "<=": u <= v,
        ">=": u >= v,
        "&&": z3.And(u != 0, v != 0),
        "||": z3.Or(u != 0, v != 0),
    }[t]
    return z3.If(condition, 1, 0)


def collisions(scan, d, x, examples):
    """Try common continuations at each cut, from short to long."""
    n = x[d.length] - d.start
    if not 1 <= n <= 6:
        return
    order = list(scan.positions(d, x))
    for k in range(1, min(4, n) + 1) if scan.split else (n,):
        prefixes = {(): scan.states(x, k)}
        for depth in range(n + 1):
            following = {}
            for width in range(n - depth + 1):
                for tail in product(range(2), repeat=width):
                    classes = {}
                    for h, state in prefixes.items():
                        t = state
                        for i, v in zip(order[depth:], tail, strict=False):
                            t = scan.advance(x, {"i": i, "take": v, "target": k}, t)
                            if t is None:
                                break
                        if width == 1 and t is not None:
                            following[(*h, *tail)] = t
                        out = t is not None
                        if out and depth + width == n:
                            env = {"target": k, "best": 0, **{f"s{j}": v for j, v in enumerate(t)}}
                            out = (
                                all(value(g, x, env) for g in scan.guards),
                                value(scan.contribution, x, env),
                            )
                        for answer, (other, prev) in classes.items():
                            if answer == out:
                                continue
                            delta = tuple(j for j in range(len(state)) if state[j] != prev[j])
                            if delta and delta not in examples:
                                examples[delta] = {
                                    "left": other,
                                    "right": h,
                                    "continuation": tail,
                                    "different": delta,
                                    "target": k,
                                    "input": x,
                                }
                        classes.setdefault(out, (h, state))
            prefixes = following


def choose(axes, clauses, z3):
    opt = z3.Optimize()
    opt.set(timeout=200)
    keys = [z3.Bool(f"keep{i}") for i in range(len(axes))]
    for row in clauses:
        opt.add(z3.Or(*(keys[i] for i in row)))
    # A multiplicative table size becomes approximately additive in bits.
    opt.minimize(
        sum(z3.If(keep, 1 + (a.high - a.low).bit_length(), 0) for keep, a in zip(keys, axes, strict=True))
    )
    opt.minimize(sum(z3.If(k, 1 << i, 0) for i, k in enumerate(keys)))
    check(opt.check() == z3.sat)
    model = opt.model()
    return tuple(i for i, k in enumerate(keys) if z3.is_true(model.eval(k)))


def distinguish(scan, schema, n, keep, z3):
    from choice_ir import walk

    s = z3.Solver()
    s.set(timeout=250)
    envs = [{}, {}]

    def var(name, lo, hi):
        x = z3.Int(name)
        s.add(x >= lo, x <= hi)
        return x

    shared = {
        "target": var("target", 1, n),
        "take": var("take", 0, 1),
        "best": var("best", -(2**63), 2**63 - 1),
        "i": var("i", 0, n - 1),
    }
    for e in (*scan.allowed, *scan.guards, scan.contribution):
        for leaf in walk(e):
            if op(leaf) in ("field", "item") and leaf not in shared:
                shared[leaf] = var("x" + str(len(shared)), *bounds(leaf, schema, n))
    for env in envs:
        env.update(shared)
    pairs = []
    for i, a in enumerate(scan.axes):
        key = f"s{i}"
        u = var("a" + key, a.low, a.high)
        v = u if i in keep else var("b" + key, a.low, a.high)
        pairs.append((u, v))
        envs[0][key], envs[1][key] = u, v

    def read(env):
        def test(exprs):
            return z3.And(*(symbolic(e, env, z3) != 0 for e in exprs))

        return test(scan.allowed), test(scan.guards), symbolic(scan.contribution, env, z3)

    left, right = map(read, envs)
    s.add(z3.Or(*(u != v for u, v in zip(left, right, strict=True))))
    answer = s.check()
    check(answer != z3.unknown)
    if answer == z3.unsat:
        return ()
    m = s.model()
    return tuple(i for i, (u, v) in enumerate(pairs) if z3.is_true(m.eval(u != v)))


def project(scan, schema, d, xs, budget):
    if not scan.axes:
        return scan, {}
    import z3

    examples = {}
    n = schema.fields[d.length]["max"]
    for x in xs:
        budget.remaining()
        collisions(scan, d, x, examples)
    clauses = set(examples)
    # A cardinality cap also controls legal transitions, outside "allowed".
    clauses.update((i,) for i, a in enumerate(scan.axes) if a.kind in ("cardinality", "first", "previous"))
    for _ in range(32):
        budget.remaining()
        keep = choose(scan.axes, sorted(clauses), z3)
        if len(keep) == len(scan.axes):
            break
        conflict = distinguish(scan, schema, n, keep, z3)
        if not conflict:
            break
        check(conflict not in clauses)
        clauses.add(conflict)
    else:
        raise Unsupported
    # Every register updates from its own previous value, the choice and
    # immutable input only. Equality on 'keep' is consequently inductive.
    mapping = {f"s{i}": f"s{keep.index(i)}" if i in keep else a.low for i, a in enumerate(scan.axes)}

    def update(e):
        return subst(e, mapping)

    result = replace(
        scan,
        axes=tuple(scan.axes[i] for i in keep),
        allowed=tuple(map(update, scan.allowed)),
        guards=tuple(map(update, scan.guards)),
        contribution=update(scan.contribution),
    )
    return result, {
        "kept": keep,
        "removed": len(scan.axes) - len(keep),
        "separators": list(examples.values())[:8],
        "constraints": len(clauses),
        "check": "identity" if len(keep) == len(scan.axes) else "unsat",
    }
