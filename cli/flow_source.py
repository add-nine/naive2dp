"""Symbolically execute local assignments. Only explicit, pure effects may escape a scope."""

import re
from dataclasses import dataclass, replace

from choice_ir import add, bounds, ite, negate, op, subst, terms, uses, walk
from choice_source import (
    Reader,
    assignment,
    call,
    comparison,
    conditional,
    ident,
    insert,
    nodes,
    one,
    part,
    returned,
    statements,
    text,
    unwrap,
)
from continuations import Unsupported, check
from flow_ir import Domain, Edge, Relation, expr

INTEGER = ("int", "longlong", "auto", "Answer", "bool")


@dataclass(frozen=True)
class Effect:
    target: object
    action: str
    rhs: object
    guards: tuple
    loops: tuple
    line: int


def declarations(n):
    ty = text(part(n, "type")).replace("std::", "").replace(" ", "")
    ds = n.children_by_field_name("declarator")
    check(ds and len(nodes(n)) == len(ds) + 1)
    for d in ds:
        check(d.type == "init_declarator")
        yield ty, ident(part(d, "declarator")), part(d, "value")


def invert(guard):
    return tuple(terms(negate(guard), "&&"))


def complement(gs):
    check(gs)
    e = gs[0]
    for g in gs[1:]:
        e = ("&&", e, g)
    return negate(e)


class Analysis(Reader):
    def __init__(self, schema, source):
        super().__init__(schema, source)
        self.child = None
        self.effects = []
        self.captured = set()
        self.counter = 0
        self.arrays = {}
        self.tables = {}
        self.copies = {}
        self.sets = []
        self.stage = "declarations"
        self.location = 0

    def narrow_int(self, e):
        a, b = bounds(e, self.s, 1)
        check(-(1 << 31) <= a <= b < 1 << 31)
        return e

    def expr(self, node, env):
        node = unwrap(node)
        t = node.type
        self.counter += 1
        check(self.counter <= 8000)
        if t == "unary_expression" and text(part(node, "operator")) == "!":
            a = self.expr(part(node, "argument"), env)
            return ("!=", a[1], 0) if op(a) == "!" else negate(a)
        if t == "char_literal":
            a = text(node)
            check(len(a) == 3 and 0 <= ord(a[1]) < 128)
            return ord(a[1])
        if t == "cast_expression":
            check(text(part(node, "type")) in ("long long", "int"))
            e = self.expr(part(node, "value"), env)
            return self.narrow_int(e) if text(part(node, "type")) == "int" else e
        if t == "call_expression":
            f, args = call(node)
            if f == self.child:
                check(ident(args[0]) == f)
                return ("child", *(self.expr(a, env) for a in args[1:]), *(env[k] for k in self.sets))
            obj, _, method = f.partition(".")
            if obj in self.sets:
                if method == "size" and not args:
                    return ("popcount", env[obj])
                check(method in ("contains", "count") and len(args) == 1)
                bit = ("onehot", self.expr(args[0], env))
                return ("!=", ("&", env[obj], bit), 0)
            if f in (
                "abs",
                "llabs",
                "gcd",
                "int",
                "max",
                "min",
                "countr_one",
                "__builtin_popcount",
                "popcount",
            ):
                if f == "countr_one" and len(args) == 1 and args[0].type == "cast_expression":
                    check(text(part(args[0], "type")) == "unsigned")
                    args = [part(args[0], "value")]
                vals = [self.expr(a, env) for a in args]
                if f in ("min", "max", "gcd"):
                    check(len(vals) == 2)
                    return (f, *vals)
                check(len(vals) == 1)
                if f == "int":
                    return self.narrow_int(vals[0])
                if f in ("popcount", "__builtin_popcount"):
                    return ("popcount", vals[0])
                return ("ones" if f == "countr_one" else "abs", vals[0])
            if not args and re.fullmatch(r"\w+\.\w+\.size", f):
                obj, key, _ = f.split(".")
                check(obj == self.input and key in self.s.fields)
                col = self.s.fields[key]
                if "length" in col and not col.get("offset") and not col.get("power_of_two"):
                    return ("field", col["length"])
                check(col["type"] == "string")
                return ("size", key)
            raise Unsupported
        if t == "subscript_expression":
            base = part(node, "argument")
            idx = self.expr(one(part(node, "indices")), env)
            if base.type == "field_expression":
                k = self.field(base)
                check(self.s.fields[k]["type"] in ("array", "string"))
                return ("item", k, idx)
            if base.type == "identifier" and ident(base) in self.arrays:
                return ("lookup", self.arrays[ident(base)], idx)
            if base.type == "subscript_expression":
                row = self.expr(base, env)
                if op(row) == "item":
                    # Only table sweeps currently prove both subscript bounds.
                    check(self.tables and not self.child)
                    return ("cell", row[1], row[2], idx)
                return ("lookup", row, idx)
            raise Unsupported
        if t == "field_expression" and self.copies and part(node, "argument").type == "identifier":
            name = self.field(node)
            if self.s.fields[name]["type"] == "array":
                return ("column", name)
        if t == "field_expression" and part(node, "argument").type == "subscript_expression":
            return (
                "member",
                self.expr(part(node, "argument"), env),
                text(part(node, "field")),
            )
        if t == "binary_expression":
            left = self.expr(part(node, "left"), env)
            right = self.expr(part(node, "right"), env)
            operator = text(part(node, "operator"))
            check(
                operator
                in (
                    "+",
                    "-",
                    "*",
                    "/",
                    "%",
                    "<",
                    ">",
                    "<=",
                    ">=",
                    "==",
                    "!=",
                    "&&",
                    "||",
                    "<<",
                    ">>",
                    "&",
                    "|",
                    "^",
                )
            )
            # Swap only pure integer comparisons. Keep the loop-dependent side first.
            reverse = {
                "<": ">",
                ">": "<",
                "<=": ">=",
                ">=": "<=",
                "==": "==",
                "!=": "!=",
            }

            def constant(v):
                return all(type(a) is int or op(a) in ("field", "+", "-", "*", "<<", ">>") for a in walk(v))

            if operator in reverse and constant(left) and not constant(right):
                operator, left, right = reverse[operator], right, left
            return expr(operator, left, right)
        return super().expr(node, env)

    def add_vars(self, n, env):
        for ty, name, v in declarations(n):
            check(name not in env and name not in self.arrays and name != self.input)
            if (
                not self.child
                and not self.effects
                and ty in ("auto", "vector<int>", "vector<longlong>")
                and v.type == "field_expression"
                and part(v, "argument").type == "identifier"
            ):
                source = self.field(v)
                if self.s.fields[source]["type"] == "array":
                    self.copies[name] = source
                    self.arrays[name] = env[name] = ("copy", name)
                    continue
            if ty in (
                "vector",
                "vector<int>",
                "vector<longlong>",
                "vector<vector<int>>",
                "vector<vector<longlong>>",
            ):
                check(not self.child and not self.effects and v.type == "argument_list")
                size, fill = nodes(v)
                shape = [self.expr(size, env)]
                if fill.type == "call_expression":
                    fn, args = call(fill)
                    check(fn in ("vector", "vector<int>"))
                    size, fill = args
                    shape.append(self.expr(size, env))
                self.arrays[name] = ("table", name)
                self.tables[name] = (tuple(shape), self.expr(fill, env))
                continue
            check(ty in INTEGER)
            x = self.expr(v, env)
            if (
                ty == "bool"
                and op(x) not in ("!", "==", "!=", "<", "<=", ">", ">=", "||", "&&")
                and x not in (0, 1)
            ):
                x = ("!=", x, 0)
            env[name] = x

    def loop(self, n, env, key):
        ((ty, k, start),) = list(declarations(part(n, "initializer")))
        check(ty in ("int", "longlong", "auto"))
        begin = self.expr(start, env)
        local = insert(env, k, key)
        cond = self.expr(part(n, "condition"), local)
        name, action, step = assignment(part(n, "update"))
        check(name == k)
        amount = self.expr(step, local) if step else 1
        if action == "/=":
            check(cond in (key, (">", key, 0), ("!=", key, 0)) and isinstance(amount, int) and amount >= 2)
            return local, ("digits", begin, amount)
        check(action == "+=" and op(cond) in ("<", "<=") and cond[1] == key and not uses(cond[2], key))
        check(not uses(amount, key))
        inclusive, stop = cond[0] == "<=", cond[2]
        if (
            amount == 1
            and op(stop) == ("-" if inclusive else "+")
            and stop[2] == 1
            and op(stop[1]) == "field"
        ):
            f = self.s.fields[stop[1][1]]
            if 0 <= f["min"] <= f["max"] < 2**31 - 1:
                inclusive, stop = not inclusive, stop[1]
        return local, Domain(begin, stop, amount, inclusive)

    def record(self, n, target, action, v, guards, loops):
        check(len(self.effects) < 128)
        self.effects.append(Effect(target, action, v, guards, loops, n.start_point.row + 1))

    def block(self, stmts, env, guards=(), loops=(), depth=0):
        """A lane is an environment and its path condition. A return closes just that lane."""
        check(depth <= 20 and len(loops) <= 5)
        lanes = [(env.copy(), guards)]
        skip = 0
        for idx, n in enumerate(stmts):
            if skip:
                skip -= 1
                continue
            self.location = n.start_point.row + 1
            out = []
            for local, path in lanes:
                self.counter += 1
                check(self.counter < 8000 and len(path) <= 40)
                kind = n.type
                if kind == "declaration":
                    self.add_vars(n, local)
                elif kind in ("if_statement", "compound_statement"):
                    branches = [(n, ())]
                    if kind == "if_statement":
                        test = self.expr(part(n, "condition"), local)
                        check(not any(op(t) == "child" for t in walk(test)))
                        alt = n.child_by_field_name("alternative")
                        branches = [
                            (part(n, "consequence"), terms(test, "&&")),
                            (one(alt) if alt else None, invert(test)),
                        ]
                    start = len(out)
                    for b, conditions in branches:
                        if 0 in conditions:
                            continue
                        guard = (*path, *(g for g in conditions if g != 1))
                        for state, gs in self.block(
                            statements(b) if b else [], local, guard, loops, depth + 1
                        ):
                            out.append(({k: state[k] for k in local}, gs))
                    if len(branches) == 2 and len(out) == start + 2:
                        (left, g), (right, h) = out[start:]
                        if g == (*path, *branches[0][1]) and h == (
                            *path,
                            *branches[1][1],
                        ):
                            # Both arms fall through. Merge values without
                            # duplicating the suffix or its escaping effects.
                            merged = {k: ite(test, left[k], right[k]) for k in local}
                            for k, v in merged.items():
                                if op(v) == "?" and op(v[2]) == "+" and v[2][1] == v[3]:
                                    merged[k] = add(v[3], ite(v[1], v[2][2], 0))
                            out[start:] = [(merged, path)]
                    continue
                elif kind == "return_statement":
                    check(not loops)
                    if nodes(n):
                        self.record(n, "return", "=", self.expr(returned(n), local), path, loops)
                    continue
                elif kind == "continue_statement":
                    check(loops)
                    continue
                elif kind == "for_statement":
                    var = "u" + str(len(loops))
                    scope, dom = self.loop(n, local, var)
                    body = statements(part(n, "body"))
                    # Discover the complete write set before reading one iteration.
                    writes = set()

                    def visit(st, local=local, writes=writes, scope=scope):
                        if st.type in ("assignment_expression", "update_expression"):
                            if (
                                st.type == "assignment_expression"
                                and part(st, "left").type == "subscript_expression"
                            ):
                                check(self.tables or self.copies)
                                return
                            k, _, _ = assignment(st)
                            if k in local:
                                writes.add(k)
                            check(k not in set(scope) - set(local))
                        for c in nodes(st):
                            visit(c)

                    for st in body:
                        visit(st)
                    # A loop with a changing upper bound or stride has no
                    # fixed iteration domain. Never hoist a carried read.
                    for slot in ("condition", "update"):
                        check(
                            not any(
                                re.search(
                                    r"(?<![.\w])" + re.escape(w) + r"\b",
                                    text(part(n, slot)),
                                )
                                for w in writes
                            )
                        )
                    outer = self.captured
                    self.captured = outer | writes
                    for w in sorted(writes):
                        if w not in outer:
                            scope[w] = ("acc", w)
                            self.record(n, w, "init", local[w], path, loops)
                    self.block(body, scope, path, (*loops, dom), depth + 1)
                    self.captured = outer
                    for w in sorted(writes - outer):
                        local[w] = ("acc", w)
                elif kind == "for_range_loop":
                    k = ident(part(n, "declarator"))
                    right = part(n, "right")
                    check(right.type == "initializer_list" and 0 < len(nodes(right)) <= 16)
                    for node in nodes(right):
                        scope = insert(local, k, self.expr(node, local))
                        inner = self.block(statements(part(n, "body")), scope, path, loops, depth + 1)
                        check(len(inner) == 1 and inner[0][1] == path)
                        local = {w: inner[0][0][w] for w in local}
                elif kind == "expression_statement":
                    st = unwrap(n)
                    if st.type == "call_expression":
                        f, args = call(st)
                        obj, _, method = f.partition(".")
                        if obj in self.sets and method == "insert":
                            # A fresh insertion bracketed around exactly one call
                            # is a persistent child value. Reject unmatched edits.
                            check(self.child and len(args) == 1 and idx + 2 < len(stmts))
                            recur, undo = stmts[idx + 1 : idx + 3]
                            check(recur.type == undo.type == "expression_statement")
                            fn, removed = call(undo)
                            check(fn == obj + ".erase" and len(removed) == 1)
                            key = self.expr(args[0], local)
                            check(self.expr(removed[0], local) == key and not uses(key, local[obj]))
                            bit = ("onehot", key)
                            check(("==", ("&", local[obj], bit), 0) in path)
                            child = self.expr(unwrap(recur), {**local, obj: ("|", local[obj], bit)})
                            skip = 2
                        else:
                            child = self.expr(st, local)
                        check(op(child) == "child")
                        self.record(n, "call", "=", child, path, loops)
                    elif (
                        st.type == "assignment_expression" and part(st, "left").type == "subscript_expression"
                    ):
                        target = self.expr(part(st, "left"), local)
                        check(
                            (self.tables or self.copies)
                            and text(part(st, "operator")) == "="
                            and op(target) == "lookup"
                        )
                        self.record(
                            n,
                            target,
                            "=",
                            self.expr(part(st, "right"), local),
                            path,
                            loops,
                        )
                    else:
                        k, act, rhs = assignment(st)
                        check(k in local and act in ("=", "+=", "-=", "|=", "^=", "*="))
                        v = self.expr(rhs, local) if rhs else 1
                        if k in self.captured:
                            self.record(n, k, act, v, path, loops)
                        else:
                            local[k] = v if act == "=" else expr(act[0], local[k], v)
                else:
                    raise Unsupported
                check(sum(1 for v in local.values() for _ in walk(v)) <= 3000)
                out.append((local, path))
            check(len(out) <= 64)
            lanes = out
        return lanes

    def exclusion(self, loop, local, registers):
        """Lift a read-only scan followed by a zero return into a set lookup."""
        field = self.field(part(loop, "right"))
        col = self.s.fields[field]
        check(col["type"] == "array" and not col.get("power_of_two") and not col.get("offset"))
        item = col["element"]
        attrs = item.get("fields", {"": item})
        check(all(v["type"] in ("int", "int64") for v in attrs.values()))
        decl = part(loop, "declarator")
        if decl.type == "reference_declarator":
            decl = one(decl)
        labels = (
            list(map(ident, nodes(decl))) if decl.type == "structured_binding_declarator" else [ident(decl)]
        )
        check(len(labels) == len(attrs) and not set(labels).intersection(local))
        check(decl.type == "structured_binding_declarator" or item["type"] != "record")
        keys = dict(zip(labels, attrs, strict=True))
        test, then = conditional(
            one(part(loop, "body")) if part(loop, "body").type == "compound_statement" else part(loop, "body")
        )
        check(len(then) == 1 and self.expr(returned(then[0]), local) == 0)

        def pairs(node):
            if text(part(node, "operator")) == "&&":
                for arg in comparison(node, "&&"):
                    yield from pairs(arg)
            else:
                key, v = comparison(node, "==", lambda sub: text(sub) in keys)
                check(ident(v) in registers)
                yield keys[ident(key)], local[ident(v)]

        return field, tuple(pairs(test))

    def recursive(self, lam, name, env, tail):
        self.stage = "recursion"
        check(text(part(lam, "captures")) == "[&]")
        params = nodes(part(part(lam, "declarator"), "parameters"))
        self.child = ident(one(part(params[0], "declarator")))
        names = tuple(ident(part(v, "declarator")) for v in params[1:])
        check(
            1 <= len(names) <= 8
            and all(text(part(v, "type")).replace(" ", "") in ("int", "longlong", "bool") for v in params[1:])
        )
        check(len({*names, name, self.child, self.input, *env}) == len(names) + 3 + len(env))
        check(len(tail) in (1, 2))
        result = empty = starts = None
        start_env = env
        first = tail[0]
        if len(tail) == 2:
            out = unwrap(returned(tail[1]))
            if out.type == "conditional_expression":
                result = ident(part(out, "alternative"))
                read = {**env, result: ("acc", result)}
                test = self.expr(part(out, "condition"), read)
                check(test == ("==", ("acc", result), env[result]))
                empty = self.expr(part(out, "consequence"), read)
                check(isinstance(empty, int))
            else:
                result = ident(out)
            check(result in env)
            self.captured = {result}
            if first.type == "for_statement":
                start_env, starts = self.loop(first, {**env, result: ("acc", result)}, "seed")
                check(isinstance(starts, Domain))
                (first,) = statements(part(first, "body"))
            else:
                start_env = {**env, result: ("acc", result)}
        f, args = call(first if result else returned(first))
        check(f == name and ident(args[0]) == name and len(args) == 1 + len(names))
        initial = tuple(self.expr(a, start_env) for a in args[1:])
        check(not any(op(t) == "acc" for v in initial for t in walk(v)))
        check(not set(self.sets).intersection((*names, *env, self.input, name, self.child)))
        names = (*names, *self.sets)
        initial = (*initial, *(0 for _ in self.sets))
        local = {**env, **{k: f"r{i}" for i, k in enumerate(names)}}
        if result:
            local[result] = ("acc", result)

        # A write to an outer scalar would affect the caller after returning.
        # Apart from the declared reduction, reject such aliases.
        def pure(node):
            if node.type in ("assignment_expression", "update_expression"):
                if node.type == "assignment_expression" and part(node, "left").type == "subscript_expression":
                    check(ident(part(part(node, "left"), "argument")) in self.copies)
                else:
                    k, _, _ = assignment(node)
                    check(k not in env or k == result)
            for c in nodes(node):
                pure(c)

        pure(part(lam, "body"))
        body = nodes(part(lam, "body"))
        exclusions = []
        while body and body[0].type == "for_range_loop" and part(body[0], "right").type == "field_expression":
            check(not self.copies and not self.sets and not result and not starts)
            exclusions.append(self.exclusion(body.pop(0), local, names))
        paths = self.block(body, local)
        check(result or not paths)
        if self.copies:
            from flow_constraints import constraints

            self.stage = "array constraints"
            check(not starts and not self.sets and result)
            return constraints(self, names, initial, result, env[result], empty)
        self.stage = "transition equations"
        ir = self.equations(names, initial, result, env.get(result, 0))
        check(not starts or ir.reduction in ("min", "max"))
        check(not exclusions or ir.default == 0 and ir.reduction in ("any", "count"))
        return replace(ir, starts=starts, empty=empty, exclusions=tuple(exclusions))

    def equations(self, names, initial, result, default):
        edges = []
        terminals = []
        reductions = set()
        controller = None
        sums = {e.target: e.rhs for e in self.effects if e.action == "init"}
        check(len(sums) == sum(e.action == "init" for e in self.effects))
        consumed = set()
        zeros = []

        def edge(v, guards, loops, weight=0):
            check(op(v) == "child" and len(v) == len(names) + 1 and len(loops) <= 1)
            check(not any(op(t) in ("child", "acc") for k in (*v[1:], *guards, weight) for t in walk(k)))
            dom = loops[0] if loops else None
            check(dom is None or isinstance(dom, Domain))
            edges.append(
                Edge(
                    tuple(subst(k, {"u0": "u"}) for k in v[1:]),
                    tuple(subst(k, {"u0": "u"}) for k in guards),
                    dom,
                    weight,
                )
            )

        def calls(v, gs, how):
            if op(v) == {"count": "+", "any": "||", "min": "min", "max": "max"}[how]:
                calls(v[1], gs, how)
                calls(v[2], gs, how)
            elif how == "count" and not any(op(t) in ("child", "acc") for t in walk(v)):
                check(gs and zeros and gs == (negate(zeros[0][0][0]),))
                terminals.append((gs, v))
            elif op(v) == "?":
                check(how in ("count", "any") or 0 not in v[2:])
                if v[2] != 0:
                    calls(v[2], (*gs, *terms(v[1], "&&")), how)
                if v[3] != 0:
                    calls(v[3], (*gs, negate(v[1])), how)
            elif how in ("min", "max") and op(v) == "+" and "child" in (op(v[1]), op(v[2])):
                child, w = v[1:]
                if op(child) != "child":
                    child, w = w, child
                edge(child, gs, (), w)
            else:
                edge(v, gs, ())

        for e in self.effects:
            t, v, gs = e.target, e.rhs, e.guards
            if e.action == "init":
                continue
            if t == "call":
                check(result is not None)
                edge(v, gs, e.loops)
            elif t == result:
                check(not e.loops)
                if e.action == "+=":
                    reductions.add("count")
                else:
                    check(e.action == "=" and op(v) in ("min", "max") and ("acc", t) in v[1:])
                    reductions.add(v[0])
                    v = v[1] if v[2] == ("acc", t) else v[2]
                terminals.append((gs, v))
            elif t in sums:
                check(e.action == "+=" and sums[t] == 0)
                edge(v, gs, e.loops)
                reductions.add("count")
            else:
                check(t == "return" and not result)
                if op(v) == "%" and self.s.kind == "modular" and v[2] == self.s.output["modulus"]:
                    v = v[1]
                if op(v) == "acc":
                    check(v[1] in sums and v[1] not in consumed)
                    consumed.add(v[1])
                    check(all(a.guards[: len(gs)] == gs for a in self.effects if a.target == v[1]))
                elif any(op(t) == "child" for t in walk(v)):
                    if op(v) == "?" and {op(v[2]), op(v[3])} == {"min", "max"}:
                        check(not edges and v[2][1:] == v[3][1:])
                        controller = v[1] if op(v[2]) == "min" else negate(v[1])
                        reductions.add("game")
                        for c in v[2][1:]:
                            edge(c, gs, ())
                    else:
                        how = (
                            op(v)
                            if op(v) in ("min", "max")
                            else ("any" if self.s.kind == "bool" else "count")
                        )
                        reductions.add(how)
                        calls(v, gs, how)
                elif v != 0:
                    terminals.append((gs, v))
                else:
                    zeros.append((gs, v))
        if reductions & {"min", "max", "game"}:
            terminals.extend(zeros)
        check(edges and len(terminals) == 1 and len(reductions) == 1 and consumed == set(sums))
        how = next(iter(reductions))
        check(how not in ("max", "min", "game") or self.s.kind in ("int", "int64", "bool"))
        check(how != "count" or self.s.kind in ("int", "int64", "modular") and default == 0)
        gs, payoff = terminals[0]
        check(not any(op(t) in ("child", "acc") for t in walk(payoff)))

        # A negated conjunction on the continuing branch may correspond
        # to multiple consecutive tests on the return branch.
        def split():
            for j in range(len(gs)):
                for end in range(j + 1, len(gs) + 1):
                    strip = (*gs[:j], complement(gs[j:end]))
                    if all(e.guards[: len(strip)] == strip for e in edges):
                        return gs[:j], negate(strip[-1]), gs[end:], strip

        parts = split()
        if parts:
            pre, stop, accept, strip = parts
            each = False
        else:
            check(result or (how == "count" and len(zeros) == 1))
            if result:
                # All paths may contribute. Keep the exact guard on each child.
                check(edges[0].guards)
                strip = edges[0].guards[:1]
                stop = negate(strip[0])
                accept = gs
            else:
                (stop,) = zeros[0][0]
                strip = (negate(stop),)
                check(gs == strip)
                accept = gs
            check(all(e.guards[: len(strip)] == strip for e in edges))
            pre, each = (), True
        check(not any(op(t) in ("child", "acc") for v in (*gs, controller) for t in walk(v)))
        edges = tuple(Edge(e.dest, e.guards[len(strip) :], e.domain, e.weight) for e in edges)
        if how in ("min", "max") and not result:
            # Lift a returned sum of edge rewards into an explicit running
            # score, with the same semantics as a void DFS reduction.
            check(
                not pre
                and not accept
                and not each
                and payoff == 0
                and all(not e.guards and not e.domain for e in edges)
            )
            payoff = f"r{len(names)}"
            initial = (*initial, 0)
            edges = tuple(Edge((*e.dest, add(payoff, e.weight))) for e in edges)
            default = 2**63 - 1 if how == "min" else -(2**63)
            names = (*names, "score")
        return Relation(
            initial,
            edges,
            stop,
            payoff,
            how,
            default,
            pre,
            controller,
            names,
            accept=accept,
            each=each,
        )

    def analyze(self):
        body = self.body
        env = {}
        for i, n in enumerate(body):
            if n.type != "declaration":
                break
            if text(part(n, "type")).replace("std::", "").replace(" ", "") in (
                "set<int>",
                "unordered_set<int>",
            ):
                check(len(nodes(n)) == 2)
                self.sets.append(ident(part(n, "declarator")))
                check(len(set(self.sets)) == len(self.sets))
                continue
            decls = list(declarations(n))
            if len(decls) == 1 and decls[0][2].type == "lambda_expression":
                _, name, v = decls[0]
                check(not self.tables)
                return self.recursive(v, name, env, body[i + 1 :])
            self.add_vars(n, env)
        check(not self.sets and not self.copies)
        self.stage = "loops"
        self.block(body[i:], env)
        if self.tables:
            from flow_memory import memory

            return memory(self.tables, self.effects)
        return tuple(self.effects)
