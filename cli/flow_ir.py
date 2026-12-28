"""Guarded transition equations independent of C++ spelling and table layout."""

from dataclasses import asdict, dataclass
from functools import lru_cache

from choice_ir import add, diff, ite, negate, op, uses, value, walk
from continuations import Unsupported, check


def expr(t, *args):
    if t == "+":
        return add(*args)
    if t == "-":
        return diff(*args)
    if t == "?":
        return ite(*args)
    if t == "!":
        return negate(*args)
    if t == "*" and 1 in args:
        return args[1] if args[0] == 1 else args[0]
    if t in ("&&", "||") and isinstance(args[0], int):
        return int(t == "||") if bool(args[0]) == (t == "||") else ("!=", args[1], 0)
    if all(type(v) is int for v in args) and t not in ("child", "sum"):
        return value((t, *args), {}, {})
    return (t, *args)


def simplify(e, env):
    if e in env:
        return env[e]
    if not isinstance(e, tuple) or op(e) in ("field", "row"):
        return e
    if op(e) == "item":
        return ("item", e[1], simplify(e[2], env))
    return expr(e[0], *(simplify(v, env) for v in e[1:]))


def depends(e, names):
    return any(t in names for t in walk(e))


def increment(e, key):
    if e == key:
        return 0
    if op(e) in ("+", "-") and e[1] == key:
        return e[2] if op(e) == "+" else diff(0, e[2])
    if op(e) == "+" and e[2] == key:
        return e[1]
    raise Unsupported


@dataclass(frozen=True)
class Domain:
    start: object
    stop: object
    step: object = 1
    inclusive: bool = False

    def values(self, x, env):
        a, b, c = (value(v, x, env) for v in (self.start, self.stop, self.step))
        check(c > 0)
        return range(a, b + int(self.inclusive), c)


@dataclass(frozen=True)
class Edge:
    dest: tuple
    guards: tuple = ()
    domain: Domain | None = None
    weight: object = 0


@dataclass(frozen=True)
class Relation:
    initial: tuple
    edges: tuple
    boundary: object
    payoff: object
    reduction: str
    default: object
    preconditions: tuple = ()
    controller: object = None
    registers: tuple = ()
    excluded_constant_paths: tuple = ()
    accept: tuple = ()
    each: bool = False
    starts: Domain | None = None
    empty: int | None = None
    exclusions: tuple = ()

    @property
    def plain(self):
        return not (self.accept or self.each or self.starts or self.empty is not None)

    @property
    def keys(self):
        return tuple(f"r{i}" for i in range(len(self.initial)))

    def live(self):
        """Least fixed point of the read dependencies, including control dependencies."""
        uses_now = [
            self.boundary,
            self.payoff,
            *self.preconditions,
            *self.accept,
            self.controller,
        ]
        for _, pairs in self.exclusions:
            uses_now.extend(k for _, k in pairs)
        for edge in self.edges:
            uses_now.extend((*edge.guards, edge.weight))
            if edge.domain:
                uses_now.extend((edge.domain.start, edge.domain.stop, edge.domain.step))
        marked = set()
        while True:
            added = {
                j for j, k in enumerate(self.keys) if j not in marked and any(uses(v, k) for v in uses_now)
            }
            if not added:
                return tuple(sorted(marked))
            marked.update(added)
            uses_now = [e.dest[i] for e in self.edges for i in added]

    def evaluate(self, x, mod, observe=None):
        """Literal guarded equations, before any range, order or dominance optimization."""
        count = 0
        default = value(self.default, x, {})

        @lru_cache(maxsize=24000)
        def visit(state, excluded):
            result = step(state, excluded)
            if observe is not None:
                observe(state, result)
            return result

        def step(state, excluded):
            nonlocal count
            env = dict(zip(self.keys, state, strict=True))
            if not all(value(t, x, env) for t in self.preconditions):
                return default
            for field, pairs in self.exclusions:
                if any(all((row[a] if a else row) == env[k] for a, k in pairs) for row in x[field]):
                    return default
            stop = value(self.boundary, x, env)
            how = self.reduction
            local = default
            if (stop or self.each) and not excluded and all(value(t, x, env) for t in self.accept):
                v = value(self.payoff, x, env)
                if how in ("min", "max"):
                    local = (min if how == "min" else max)(default, v)
                else:
                    local = v % mod if mod else v
            if stop:
                return local
            if self.controller is not None:
                how = "min" if value(self.controller, x, env) else "max"
            out = None if self.controller is not None else local
            for j, e in enumerate(self.edges):
                options = e.domain.values(x, env) if e.domain else (0,)
                for u in options:
                    count += 1
                    check(count <= (350000 if observe is None else 2000))
                    env["u"] = u
                    if not all(value(t, x, env) for t in e.guards):
                        continue
                    dest = tuple(value(t, x, env) for t in e.dest)
                    v = visit(dest, excluded & (1 << j)) + value(e.weight, x, env)
                    if out is None:
                        out = v
                    elif how == "count":
                        out = (out + v) % mod if mod else out + v
                    elif how == "any":
                        out = int(bool(out or v))
                    else:
                        out = (min if how == "min" else max)(out, v)
            check(out is not None)
            return out

        try:

            def start(u):
                return visit(
                    tuple(value(t, x, {"seed": u}) for t in self.initial),
                    sum(1 << i for i in self.excluded_constant_paths),
                )

            if self.starts:
                seeds = self.starts.values(x, {})
                check(len(seeds) <= 24000)
                combine = {"min": min, "max": max}[self.reduction]
                ans = combine(map(start, seeds), default=default)
            else:
                ans = start(0)
            return self.empty if self.empty is not None and ans == default else ans
        finally:
            visit.cache_clear()


@dataclass(frozen=True)
class Machine:
    """Same reference equations for every schedule proposed for one input."""

    source: object
    schedule: object
    rules: tuple
    state: tuple
    body: str
    mod: int = 0
    projection: tuple = ()
    projected: Relation | None = None
    transforms: tuple = ()

    def describe(self):
        return {
            "topology": "guarded-flow",
            "equations": asdict(self.source),
            "state": self.state,
            "local_rules": self.rules,
            **({"transforms": self.transforms} if self.transforms else {}),
            "projection": self.projection,
            "after_projection": asdict(self.projected) if self.projected else None,
            "live": self.source.live() if isinstance(self.source, Relation) else (),
        }

    @property
    def checks(self):
        return self.rules

    def evaluate(self, x):
        try:
            return self.source.evaluate(x, self.mod)
        except (
            Unsupported,
            RecursionError,
            IndexError,
            KeyError,
            ValueError,
            TypeError,
            ArithmeticError,
        ):
            # A failed literal evaluation never supplies evidence for a candidate.
            return None

    def bounded_evaluate(self, x):
        # An assignment interpreter may enumerate n! permutations.
        return self.evaluate(x) if isinstance(self.source, Relation) else None

    def plans(self, schema):
        yield self.schedule

    def cpp(self, plan):
        check(plan == self.schedule)
        return self.body
