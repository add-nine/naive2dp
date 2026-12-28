"""A finite choice, followed by predicates and a reduction over its assignments."""

from dataclasses import dataclass
from math import gcd

from continuations import Unsupported, check

# Leaves are integer constants and bound variables. Operators are immutable
# tuples so substitutions and dependency checks never depend on C++ spelling.
COUNT = ("fold", 0, "take")


def op(e):
    return e[0] if isinstance(e, tuple) else None


def walk(e):
    yield e
    if isinstance(e, tuple) and e[0] not in ("field", "row"):
        if e[0] == "member":
            yield from walk(e[1])
        else:
            start = 2 if e[0] in ("item", "cell") else 1
            for child in e[start:]:
                yield from walk(child)


def uses(e, x):
    return any(t == x for t in walk(e))


def subst(e, replacements):
    if e in replacements:
        return replacements[e]
    if not isinstance(e, tuple) or op(e) in ("field", "row"):
        return e
    if op(e) in ("item", "cell"):
        return (e[0], e[1], *(subst(t, replacements) for t in e[2:]))
    if op(e) == "member":
        return ("member", subst(e[1], replacements), e[2])
    return (e[0], *(subst(t, replacements) for t in e[1:]))


def negate(t):
    inv = {"==": "!=", "!=": "==", "<": ">=", ">": "<=", "<=": ">", ">=": "<"}
    if op(t) == "!":
        return t[1]
    if op(t) in inv:
        return (inv[t[0]], *t[1:])
    if isinstance(t, int):
        return int(not t)
    return ("!", t)


def terms(t, operator):
    if op(t) == operator:
        return terms(t[1], operator) + terms(t[2], operator)
    return (t,)


def add(a, b):
    if not a:
        return b
    if not b:
        return a
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    return ("+", a, b)


def diff(a, b):
    if not b:
        return a
    if a == b:
        return 0
    if isinstance(a, int) and isinstance(b, int):
        return a - b
    return ("-", a, b)


def ite(c, a, b):
    if a == b:
        return a
    if isinstance(c, int):
        return a if c else b
    if (a, b) == (1, 0) and c == "take":
        return c
    if op(c) == "!":
        return ite(c[1], b, a)
    return ("?", c, a, b)


def value(e, x, env):
    if isinstance(e, int):
        return e
    if isinstance(e, str):
        return env[e]
    t, a, *rest = e
    if t == "bit":
        return env["history"][value(a, x, env)]
    if t == "field":
        return x[a]
    if t == "row":
        return env["row"][a]
    if t == "member":
        return value(a, x, env)[rest[0]]
    if t == "cell":
        i, j = (value(index, x, env) for index in rest)
        check(0 <= i < len(x[a]) and 0 <= j < len(x[a][i]))
        return ord(x[a][i][j])
    if t == "item":
        pos = value(rest[0], x, env)
        check(0 <= pos < len(x[a]))
        v = x[a][pos]
        return ord(v) if isinstance(v, str) else v
    u = value(a, x, env)
    if t == "!":
        return int(not u)
    if t == "abs":
        return abs(u)
    if t == "onehot":
        check(0 <= u < 62)
        return 1 << u
    if t == "popcount":
        return u.bit_count()
    if t == "ones":
        return (u ^ (u + 1)).bit_length() - 1
    if t == "?":
        return value(rest[0 if u else 1], x, env)
    if t == "&&" and not u:
        return 0
    if t == "||" and u:
        return 1
    v = value(rest[0], x, env)
    if t == "+":
        return u + v
    if t == "-":
        return u - v
    if t == "*":
        return u * v
    if t in ("<<", ">>"):
        check(0 <= v < 63)
        return u << v if t == "<<" else u >> v
    if t in ("%", "/"):
        check(v > 0)
    if t == "%":
        return (1 if u >= 0 else -1) * (abs(u) % v)
    if t == "/":
        return (1 if u >= 0 else -1) * (abs(u) // v)
    if t == "gcd":
        return gcd(u, v)
    if t == "min":
        return min(u, v)
    if t == "max":
        return max(u, v)
    if t == "&":
        return u & v
    if t == "^":
        return u ^ v
    if t == "|":
        return u | v
    if t == "&&" or t == "||":
        return int(bool(v))
    return int(
        {
            "<": u < v,
            "<=": u <= v,
            ">": u > v,
            ">=": u >= v,
            "==": u == v,
            "!=": u != v,
        }[t]
    )


def cpp(e):
    if e == -(1 << 63):
        return "LLONG_MIN"
    if isinstance(e, int):
        return f"({e}LL)" if e < 0 else f"{e}LL"
    if isinstance(e, str):
        return e
    t, a, *rest = e
    if t == "field":
        return f"(long long)x.{a}"
    if t == "row":
        return f"(long long)row.{a}"
    if t == "member":
        return f"(long long)x.{a[1]}[{cpp(a[2])}].{rest[0]}"
    if t == "cell":
        return f"(long long)x.{a}[{cpp(rest[0])}][{cpp(rest[1])}]"
    if t == "item":
        return f"(long long)x.{a}[{cpp(rest[0])}]"
    if t == "abs":
        return f"abs({cpp(a)})"
    if t == "onehot":
        return f"(1LL<<({cpp(a)}))"
    if t == "popcount":
        return f"popcount((unsigned long long)({cpp(a)}))"
    if t == "ones":
        return f"countr_one((unsigned long long)({cpp(a)}))"
    if t == "!":
        return "(!" + cpp(a) + ")"
    if t == "?":
        return f"({cpp(a)} ? {cpp(rest[0])} : {cpp(rest[1])})"
    if t in ("min", "max", "gcd"):
        return f"{t}<long long>({cpp(a)},{cpp(rest[0])})"
    return f"({cpp(a)} {t} {cpp(rest[0])})"


def bounds(e, schema, n, variables=None):
    if isinstance(e, int):
        check(-(2**63) <= e < 2**63)
        return e, e
    if isinstance(e, str):
        if variables and e in variables:
            return variables[e]
        if e == "i":
            return 0, n - 1
        if e in ("first", "prev"):
            return 0, 1
        check(e == "take")
        return 0, 1
    t, a, *rest = e
    if t == "cell":
        chars = list(map(ord, schema.fields[a]["element"]["alphabet"]))
        check(max(chars) < 128)
        return min(chars), max(chars)
    if t == "member":
        check(op(a) == "item")
        f = schema.fields[a[1]]["element"]["fields"][rest[0]]
        check(f["type"] in ("int", "int64"))
        return f["min"], f["max"]
    if t in ("field", "item"):
        f = schema.fields[a]
        if t == "item":
            check(not f.get("offset") and not f.get("power_of_two"))
            if f["type"] == "string":
                codes = list(map(ord, f["alphabet"]))
                check(max(codes) < 128)
                return min(codes), max(codes)
            f = f["element"]
        return f["min"], f["max"]
    if t == "?":
        if isinstance(a, int):
            return bounds(rest[0 if a else 1], schema, n, variables)
        bounds(a, schema, n, variables)
        u, v = bounds(rest[0], schema, n, variables)
        p, q = bounds(rest[1], schema, n, variables)
        return min(u, p), max(v, q)
    u, v = bounds(a, schema, n, variables)
    if t == "!":
        return 0, 1
    if t == "onehot":
        check(0 <= u <= v < 62)
        return 1 << u, 1 << v
    if t == "popcount":
        check(0 <= u)
        return 0, v.bit_length()
    if t == "abs":
        check(u > -(2**63))
        return 0, max(abs(u), abs(v))
    p, q = bounds(rest[0], schema, n, variables)
    if t == "fold":
        r = (u + n * min(p, 0), v + n * max(q, 0))
    elif t == "+":
        r = (u + p, v + q)
    elif t == "-":
        r = (u - q, v - p)
    elif t == "*":
        products = (u * p, u * q, v * p, v * q)
        r = min(products), max(products)
    elif t == "gcd":
        check(min(u, p) > -(2**63))
        r = 0, max(abs(u), abs(v), abs(p), abs(q))
    elif t == "min":
        r = min(u, p), min(v, q)
    elif t == "max":
        r = max(u, p), max(v, q)
    elif t in ("%", "/"):
        check(p >= 1)
        r = (0 if u >= 0 else 1 - q, q - 1) if t == "%" else (min(0, u), max(0, v))
    elif t in ("&", "|", "^"):
        check(min(u, p) >= 0)
        r = (0, min(v, q) if t == "&" else (1 << max(v, q).bit_length()) - 1)
    elif t in ("<", "<=", ">", ">=", "==", "!=", "&&", "||"):
        return 0, 1
    else:
        raise Unsupported
    check(-(2**63) < r[0] <= r[1] < 2**63)
    return r


@dataclass(frozen=True)
class Decision:
    length: str
    domain: str = "binary"
    start: int = 0
    alphabet: tuple = ()


@dataclass(frozen=True)
class Pattern:
    field: str
    many: bool
    required: bool
    subsequence: bool = False

    def entries(self, x):
        return x[self.field] if self.many else (x[self.field],)

    def accepts(self, word, history):
        if self.subsequence:
            it = iter(history)
            found = all(c in it for c in word)
        else:
            found = word in history
        return self.required == found


@dataclass(frozen=True)
class ChoiceIR:
    decision: Decision
    reduction: str
    initial: object
    guards: tuple = ()
    contribution: object = 1
    # Quantified constraints over choices. Variables i and j are bound locally.
    conflicts: tuple = ()
    # (input record array, deadline, item predicate, predicate on count)
    prefixes: tuple = ()
    patterns: tuple = ()
    # Each row constrains two first-occurrence indices. Absent items have index N.
    orderings: tuple = ()

    @property
    def folds(self):
        return tuple(
            dict.fromkeys(t for e in (*self.guards, self.contribution) for t in walk(e) if op(t) == "fold")
        )

    def apply(self, x, history):
        """Literal semantics for a complete path, independent of any DP representation."""
        d = self.decision
        if d.domain == "word" and not all(p.accepts(w, history) for p in self.patterns for w in p.entries(x)):
            return None
        if d.domain == "permutation":
            if len(set(history)) != len(history):
                return None
            positions = {v: i for i, v in enumerate(history)}
            for name, a, b, strict in self.orderings:
                for row in x[name]:
                    if positions.get(row[a], len(history)) + int(strict) > positions.get(
                        row[b], len(history)
                    ):
                        return None
            for name, limit, predicate, test in self.prefixes:
                for row in x[name]:
                    env = {"row": row}
                    width = value(limit, x, env)
                    env["count"] = sum(value(predicate, x, {**env, "item": v}) for v in history[:width])
                    if value(test, x, env):
                        return None
        for a, b, test in self.conflicts:
            if any(
                all(value(c, x, {"i": i, "j": j}) for c in test)
                for i, p in enumerate(history)
                if p == a
                for j, q in enumerate(history)
                if q == b
            ):
                return None
        totals = {
            f: value(f[1], x, {})
            + sum(
                value(f[2], x, {"i": i, "take": a, "history": history})
                for i, a in enumerate(history, d.start)
            )
            for f in self.folds
        }
        if not all(value(subst(t, totals), x, {}) for t in self.guards):
            return None
        return value(subst(self.contribution, totals), x, {})
