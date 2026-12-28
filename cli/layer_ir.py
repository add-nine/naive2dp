"""One invocation of a recursive function, with explicit data and control dependencies."""

import re
from dataclasses import dataclass, replace

from continuations import NAME, Unsupported, check
from recursive_ir import Parser, cpp, extract, literal, memo_map, number


class StepParser(Parser):
    def member(self, a):
        return ("field", a, self.identifier())

    def primary(self):
        if self.head in ("gcd", "lcm"):
            op = self.take()
            self.need("(")
            a = self.arguments(")")
            check(len(a) == 2)
            return (op, *a)
        if self.head in ("abs", "int", "popcount", "n2_inverse"):
            op = self.take()
            self.need("(")
            value = self.expr()
            self.need(")")
            return (op, value)
        if re.fullmatch(r'"[a-zA-Z0-9?()]+"', self.head):
            value = self.take()
            self.need("[")
            index = self.expr()
            self.need("]")
            return ("at", value, index)
        if re.fullmatch(r"'[a-zA-Z0-9?()]'", self.head):
            return self.take()
        e = super().primary()
        if self.match("["):
            e = ("at", e, self.expr())
            self.need("]")
        return e

    def statement(self, loop=False):
        if self.match("int"):
            key = self.identifier()
            self.need("=")
            value = self.expr()
            if self.match(","):
                other = self.identifier()
                self.need("=")
                expr = self.expr()
                self.need(";")
                return ("pair", key, value, other, expr)
            self.need(";")
            return ("let", "int", key, value)
        if self.tokens[-2:-1] == ["["] and self.head != "auto":
            dst = self.primary()
            op = self.take()
            check(op in ("=", "+=", "-="))
            val = self.expr()
            self.need(";")
            return ("store", op, dst, val)
        if self.tokens[-3:-1] == ["=", "|"]:
            key = self.identifier()
            self.need("|", "=")
            val = self.expr()
            self.need(";")
            return ("write", "|=", key, val)
        if self.match("for"):
            self.need("(")
            if self.match("auto"):
                self.need("[")
                names = [self.identifier()]
                while self.match(","):
                    names.append(self.identifier())
                self.need("]", ":")
                col = self.expr()
                self.need(")")
                return ("scan", tuple(names), col, self.block())
            char = self.match("char")
            if not char:
                self.need("int")
            key = self.identifier()
            if self.match(":"):
                self.need("{")
                values = self.arguments("}")
                self.need(")")
                return ("chars" if char else "each", key, values, self.block())
            self.need("=")
            first = self.expr()
            self.need(";")
            cond = self.expr()
            self.need(";")
            if self.match("++"):
                self.need(key)
            else:
                self.need(key, "++")
            self.need(")")
            return ("char_range" if char else "range", key, first, cond, self.block())
        return super().statement(loop)


def bounds(field):
    check(field["type"] in ("int", "int64"))
    return field["min"], field["max"]


def field_ref(schema, f, key):
    check(isinstance(key, str) and key.startswith(f.input + "."))
    name = key.split(".")[1]
    check(name in schema.fields)
    return schema.fields[name]


def parse_block(text, f):
    p = StepParser("{ " + text + " }", f)
    body = p.block()
    check(not p.tokens)
    return body


def normalized(schema, f):
    """Resolve length expressions only when the contract proves that equality."""

    def size(m):
        spec = schema.fields.get(m[1], {})
        check(spec.get("type") in ("array", "string") and not spec.get("offset"))
        return f.input + " . " + spec["length"]

    expr = rf"int \( {f.input} \. ({NAME}) \. size \( \) \)"
    body = re.sub(expr, size, f.body)
    body = re.sub(rf"int \( (?:std :: )?ssize \( {f.input} \. ({NAME}) \) \)", size, body)
    body = re.sub(
        rf"(long long {NAME} = (?:LLONG_MAX|LLONG_MIN|-? ?[0-9]+(?:LL)?)) , ({NAME} = )",
        r"\1 ; long long \2",
        body,
    )
    return replace(f, body=body)


def entry(schema, source):
    f = normalized(schema, extract(schema, source))
    check(
        (f.result in ("int", "long long", "bool") and schema.kind in ("int", "int64", "modular", "bool"))
        or (f.result == "long double" and schema.kind == "real")
    )
    check(all(t in ("int", "bool", "long long") for t, name in f.params))
    check(f.self_name != f.name)
    return f


@dataclass(frozen=True)
class Invocation:
    args: tuple
    guards: tuple


def replace_names(e, aliases):
    if isinstance(e, str):
        return aliases.get(e, e)
    if e[0] == "field":
        return ("field", replace_names(e[1], aliases), e[2])
    return (e[0], *(replace_names(x, aliases) for x in e[1:]))


def has_child(e):
    return isinstance(e, tuple) and (e[0] == "child" or any(map(has_child, e[1:])))


def tail(f):
    """A single initial call and an optional scalar transformation of its answer."""
    nodes = parse_block(f.tail, f)
    check(len(nodes) in (1, 2) and nodes[-1][0] == "return")
    if len(nodes) == 2:
        let = nodes[0]
        check(let[0] == "let" and let[1] in ("auto", f.result))
        initial = let[3]
        check(not has_child(nodes[-1][1]) and let[2] not in {v for _, v in f.params})
        finish = f"{let[1]} {let[2]} = n2_answer; return {cpp(nodes[-1][1])};"
    else:
        initial = nodes[0][1]
        finish = "return n2_answer;"
    check(isinstance(initial, tuple) and initial[0] == "child" and not any(map(has_child, initial[1:])))
    return initial[1:], finish


def constant_prefix(f):
    # Local constants only. References, caches, helpers and writes to captured
    # data must first be represented by an explicit, checked transformation.
    pattern = rf"(?:const )?(?:int|long long|bool|auto) ({NAME}) = -? ?(?:\d+(?:[eE]\d+|LL)?|true|false) ;"
    rest = f.prefix
    names = set()
    while rest:
        m = re.match(pattern, rest)
        check(m and m[1] not in names)
        names.add(m[1])
        rest = rest[m.end() :].strip()
    return names


class Step:
    """Collect guarded edges, including those in short-circuit expressions."""

    def __init__(self, schema, f, constants, body, *, positive_array=None, positive_sum=None):
        self.positive_sum = positive_sum
        self.positive_array = positive_array
        self.schema = schema
        self.f = f
        self.keys = tuple(k for _, k in f.params)
        self.inputs = {f.input + "." + key for key in schema.fields}
        self.edges = []
        self.buckets = {}
        self.reads = set()
        self.accesses = []
        self.positive = {}
        self.work = 0
        self.constants = constants
        self.body = body
        self.bound = set(self.keys) | constants | {f.name, f.self_name, f.input}
        check(body and body[-1][0] == "return")
        self.visit(body, set(self.keys) | constants, {}, ())

    def read(self, e, local, aliases, guards):
        if isinstance(e, str):
            check(
                e in local
                or e in self.inputs
                or literal(e)
                or e in ("true", "false")
                or e.startswith(("'", '"'))
            )
            return
        op, *values = e
        if op == "field":
            self.read(values[0], local, aliases, guards)
            return
        if op == "child":
            check(not any(map(has_child, values)))
            self.edges.append(Invocation(tuple(replace_names(x, aliases) for x in values), guards))
        elif op == "at":
            check(
                values[0] == self.positive_array
                or values[0] in self.inputs
                or isinstance(values[0], str)
                and values[0].startswith('"')
            )
            index = replace_names(values[1], aliases)
            self.reads.add((values[0], index))
            self.accesses.append((values[0], index, guards))
        elif op in ("front", "back", "count"):
            raise Unsupported
        elif op in ("/", "%", "<<", ">>"):
            divisor = replace_names(values[1], aliases)
            if op == "/" and divisor == self.positive_sum:
                pass
            elif op == "/" and isinstance(divisor, tuple) and divisor[:2] == ("gcd", values[0]):
                check(literal(divisor[2]) and 0 < number(divisor[2]) <= 64)
            elif op in ("/", "%") and (
                divisor in self.positive
                or isinstance(divisor, tuple)
                and divisor[:2] == ("at", self.positive_array)
            ):
                pass
            else:
                check(
                    literal(divisor) and (number(divisor) > 0 if op in ("/", "%") else number(divisor) < 31)
                )
        for i, value in enumerate(values):
            condition = guards
            if i and op in ("&&", "||", "?:"):
                positive = op == "&&" or (op == "?:" and i == 1)
                guard = replace_names(values[0], aliases)
                condition += (guard if positive else ("u!", guard),)
            self.read(value, local, aliases, condition)

    def visit(self, block, local, aliases, guards):
        local = set(local)
        aliases = dict(aliases)
        for op, *args in block:
            self.work += 1
            if op == "if":
                self.read(args[0], local, aliases, guards)
                cond = replace_names(args[0], aliases)
                # Declarations in a branch leave scope at its closing brace.
                outer = self.bound.copy()
                self.visit(args[1], local, aliases, guards + (cond,))
                for name in self.bound - outer:
                    self.positive.pop(name, None)
                self.bound = outer
                if args[1] and args[1][-1][0] == "return":
                    guards += (("u!", cond),)
            elif op == "let":
                check(args[1] not in self.bound)
                self.read(args[2], local, aliases, guards)
                self.bound.add(args[1])
                local.add(args[1])
                if self.positive_array and args[0] == "auto" and not has_child(args[2]):
                    aliases[args[1]] = replace_names(args[2], aliases)
                if args[0] == "long long" and args[2] == "1":
                    self.positive[args[1]] = 1
            elif op == "unpack":
                check(not set(args[0]) & self.bound)
                self.read(args[1], local, aliases, guards)
                check(isinstance(args[1], tuple) and args[1][0] == "at")
                elem = field_ref(self.schema, self.f, args[1][1]).get("element", {})
                check(elem)
                check(elem["type"] == "record" and len(args[0]) == len(elem["fields"]))
                for name, attr in zip(args[0], elem["fields"], strict=True):
                    aliases[name] = ("field", args[1], attr)
                self.bound.update(args[0])
                local.update(args[0])
            elif op == "join":
                names, _, _, inner = args
                check(not set(names) & self.bound)
                self.bound.update(names)
                self.visit(inner, local | set(names), {**aliases, **{k: k for k in names}}, guards)
            elif op == "bucket":
                key, vertex, limits, inner = args
                check(key not in self.bound and vertex in self.keys)
                self.bound.add(key)
                self.buckets[key] = limits
                self.visit(inner, local | {key}, aliases, guards)
            elif op == "each":
                check(args[0] not in self.bound and len(args[1]) <= 16)
                self.bound.add(args[0])
                check(not set(aliases) & {args[0]})
                outer = self.bound.copy()
                for value in args[1]:
                    self.read(value, local, aliases, guards)
                    self.bound = outer.copy()
                    self.visit(
                        args[2],
                        local | {args[0]},
                        dict(aliases, **{args[0]: value}),
                        guards,
                    )
            elif op == "return":
                self.read(args[0], local, aliases, guards)
            elif op == "write":
                check(
                    args[1] in local
                    and args[1] not in self.buckets
                    and args[1] not in self.constants
                    and args[1] not in self.keys
                    and args[1] not in aliases
                )
                self.read(args[2], local, aliases, guards)
                k, e = args[1], args[2]
                if k in self.positive:
                    if args[0] == "=" and isinstance(e, tuple) and e[:2] == ("lcm", k):
                        lo, hi = bounds(field_ref(self.schema, self.f, e[2]))
                        self.positive[k] *= hi
                        check(lo > 0 and self.positive[k] < 2**62)
                    else:
                        del self.positive[k]
            else:
                raise Unsupported


def contains(t, value):
    return t == value or isinstance(t, tuple) and any(contains(v, value) for v in t)


def uncached(f):
    """Remove only lookups and stores keyed by every argument in declaration order."""
    f, _ = memo_map(f)
    if len(f.params) != 2 or not f.prefix:
        return f
    (_, x), (_, y) = f.params
    m = re.fullmatch(
        rf"vector ({NAME}) \( {f.input} \. ({NAME}) \+ 1 , vector < {f.result} > \( {f.input} \. ({NAME}) \+ 1 , - 1 \) \) ;",
        f.prefix,
    )
    if not m:
        return f
    table = m[1]
    match = re.search(
        rf"auto & ({NAME}) = {table} \[ {x} \] \[ {y} \] ; if \( \1 >= 0 \) return \1 ; \1 = 0 ;",
        f.body,
    )
    check(match)
    body = f.body.replace(match[0], f"{f.result} {match[1]} = 0 ;", 1)
    check(not re.search(rf"\b{table}\b", body))
    return replace(f, prefix="", body=body)
