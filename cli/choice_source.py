"""Translate a closed C++ subset into quantified constraints and additive folds."""

import re

from choice_ir import (
    COUNT,
    ChoiceIR,
    Decision,
    Pattern,
    add,
    diff,
    ite,
    negate,
    op,
    subst,
    terms,
    uses,
    walk,
)
from continuations import Unsupported, check


def parser():
    try:
        import tree_sitter_cpp
        from tree_sitter import Language, Parser

        return Parser(Language(tree_sitter_cpp.language()))
    except (ImportError, TypeError, ValueError, OSError):
        return None


def part(node, name):
    check(node is not None)
    child = node.child_by_field_name(name)
    check(child is not None)
    return child


def nodes(node):
    return [c for c in node.named_children if c.type != "comment"]


def one(node):
    children = nodes(node)
    check(len(children) == 1)
    return children[0]


def statements(node):
    return nodes(node) if node.type == "compound_statement" else [node]


def text(node):
    return node.text.decode()


def ident(node):
    check(node.type == "identifier")
    return text(node)


def unwrap(n):
    while n.type in ("parenthesized_expression", "condition_clause", "expression_statement"):
        n = one(n)
    return n


def declaration(n):
    check(n.type == "declaration" and len(nodes(n)) == 2)
    ty = text(part(n, "type")).replace("std::", "").replace(" ", "")
    dec = part(n, "declarator")
    check(dec.type == "init_declarator")
    return ty, ident(part(dec, "declarator")), part(dec, "value")


def call(n):
    n = unwrap(n)
    check(n.type == "call_expression")
    return text(part(n, "function")).removeprefix("std::"), nodes(part(n, "arguments"))


def assignment(n):
    n = unwrap(n)
    if n.type == "update_expression":
        return ident(part(n, "argument")), text(part(n, "operator"))[0] + "=", None
    check(n.type == "assignment_expression")
    return ident(part(n, "left")), text(part(n, "operator")), part(n, "right")


def returned(n):
    check(n.type == "return_statement")
    return one(n)


def conditional(n):
    check(n.type == "if_statement" and n.child_by_field_name("alternative") is None)
    return unwrap(part(n, "condition")), statements(part(n, "consequence"))


def insert(env, name, v):
    check(name not in env)
    return {**env, name: v}


def selected(cond, index):
    if cond == ("bit", index):
        return 1
    if cond == ("!", ("bit", index)):
        return 0
    raise Unsupported


def count_loop(n):
    check(n.type == "for_statement")
    ty, k, begin = declaration(part(n, "initializer"))
    check(ty in ("int", "longlong", "unsigned"))
    name, action, _ = assignment(part(n, "update"))
    test = unwrap(part(n, "condition"))
    check(name == k and action == "+=" and unwrap(part(n, "update")).type == "update_expression")
    check(
        test.type == "binary_expression"
        and text(part(test, "operator")) == "<"
        and ident(part(test, "left")) == k
    )
    return k, begin, part(test, "right"), statements(part(n, "body"))


def size_of(node, name):
    t = unwrap(node)
    if t.type != "call_expression":
        return False
    f, args = call(t)
    if f in ("int", "size_t", "static_cast<int>") and len(args) == 1:
        return size_of(args[0], name)
    if f in ("size", "ssize"):
        return len(args) == 1 and text(unwrap(args[0])) == name
    member = part(t, "function")
    return (
        not args
        and member.type == "field_expression"
        and text(part(member, "argument")) == name
        and text(part(member, "field")) in ("size", "length")
    )


def comparison(t, operator, flip=None):
    t = unwrap(t)
    check(t.type == "binary_expression" and text(part(t, "operator")) == operator)
    a, b = (unwrap(part(t, k)) for k in ("left", "right"))
    if flip and flip(b):
        a, b = b, a
    return a, b


def cursor_check(body, word, pattern, index, env_zero):
    """Only accept a prefix increment after a successful character match.
    A post-increment compares the old index and has different semantics.
    """
    inner = body[1]
    check(inner.type == "for_range_loop" and ident(part(inner, "right")) == word)
    check(text(part(inner, "type")) in ("char", "auto", "int"))
    c = ident(part(inner, "declarator"))
    check(c not in (word, pattern, index))
    test, then = conditional(one_body(part(inner, "body")))
    check(len(then) == 1)
    left, right = comparison(test, "&&")

    def at_end(t, op):
        size, pos = comparison(t, op, lambda node: size_of(node, pattern))
        check(size_of(size, pattern))
        return pos

    def same_char(t):
        sub, letter = comparison(t, "==", lambda node: node.type == "subscript_expression")
        check(
            ident(letter) == c
            and sub.type == "subscript_expression"
            and ident(part(sub, "argument")) == pattern
        )
        check(ident(one(part(sub, "indices"))) == index)

    if len(body) == 2:
        same_char(left)
        pos = at_end(right, "==")
        check(pos.type == "update_expression" and part(pos, "operator").start_byte == pos.start_byte)
        check(assignment(pos) == (index, "+=", None) and env_zero(returned(then[0])))
        return False
    check(len(body) == 3)
    pos, size = comparison(left, "<")
    check(ident(pos) == index and size_of(size, pattern))
    same_char(right)
    check(assignment(then[0]) == (index, "+=", None))
    last, reject = conditional(body[2])
    check(len(reject) == 1 and env_zero(returned(reject[0])))
    op = text(part(last, "operator"))
    check(op in ("==", "!=") and ident(at_end(last, op)) == index)
    return op == "!="


class Reader:
    def __init__(self, schema, source):
        self.s = schema
        p = parser()
        check(p is not None and len(source) <= 65536)
        self.tree = p.parse(source.encode())
        root = self.tree.root_node
        check(not root.has_error)
        functions = []
        for child in nodes(root):
            if child.type == "function_definition":
                functions.append(child)
            else:
                check(
                    re.fullmatch(
                        r'#\s*include\s*(?:<bits/stdc\+\+\.h>|<atcoder/(?:modint|all)>|"input.hpp")|using\s+namespace\s+std\s*;',
                        text(child).strip(),
                    )
                )
        check(len(functions) == 1)
        f = functions[0]
        signature = part(f, "declarator")
        check(ident(part(signature, "declarator")) == schema.function)
        arg = text(one(part(signature, "parameters")))
        match = re.fullmatch(r"const\s+Input\s*&\s*(\w+)", arg)
        check(match)
        self.input = match[1]
        self.body = nodes(part(f, "body"))
        self.n = ""
        self.path = None
        self.tests = []
        self.conflicts = []
        self.prefixes = []
        self.orderings = []
        self.output = None

    def size(self, e):
        check(op(e) == "field" and self.s.fields[e[1]]["min"] >= 0)
        self.n = e[1]

    def field(self, n):
        check(n.type == "field_expression" and ident(part(n, "argument")) == self.input)
        name = text(part(n, "field"))
        check(name in self.s.fields)
        return name

    def expr(self, node, env):
        node = unwrap(node)
        t = node.type
        if t == "identifier":
            k = text(node)
            if k in env:
                return env[k]
            if k in ("LLONG_MAX", "LLONG_MIN", "INT_MAX", "INT_MIN"):
                return {
                    "INT_MAX": 2**31 - 1,
                    "INT_MIN": -(2**31),
                    "LLONG_MAX": 2**63 - 1,
                    "LLONG_MIN": -(2**63),
                }[k]
            raise Unsupported
        if t == "number_literal":
            s = text(node).replace("'", "")
            check(re.fullmatch(r"-?(?:0|[1-9]\d{0,18})(?:LL|ll|U|u)?", s))
            return int(s.rstrip("LlUu"))
        if t in ("true", "false"):
            return int(t == "true")
        if t == "field_expression":
            k = self.field(node)
            check(self.s.fields[k]["type"] in ("int", "int64"))
            return ("field", k)
        if t == "subscript_expression":
            base = part(node, "argument")
            idx = self.expr(one(part(node, "indices")), env)
            if base.type == "identifier":
                if env.get(text(base)) == "path":
                    check(idx == "i")
                    return ("bit", idx)
                check(env.get(text(base)) == "permutation" and idx == "i")
                return "item"
            k = self.field(base)
            f = self.s.fields[k]
            check(f["type"] == "array" and f["length"] == self.n and f["element"]["type"] in ("int", "int64"))
            check(idx in ("i", "j") or type(idx) is int and 0 <= idx < self.s.fields[self.n]["min"])
            return ("item", k, idx)
        if t == "binary_expression":
            a = self.expr(part(node, "left"), env)
            b = self.expr(part(node, "right"), env)
            o = text(part(node, "operator"))
            if o == "&" and b == 1 and op(a) == "^" and all(op(q) == ">>" and q[1] == "mask" for q in a[1:]):
                return ("^", ("bit", a[1][2]), ("bit", a[2][2]))
            if o == "&" and b == 1 and op(a) == ">>" and a[1] == "mask":
                return ("bit", a[2])
            if o == "&" and a == "mask" and op(b) == "<<" and b[1] == 1:
                return ("bitflag", b[2])
            check(
                o
                in (
                    "+",
                    "-",
                    "*",
                    "/",
                    "%",
                    "<",
                    "<=",
                    ">",
                    ">=",
                    "==",
                    "!=",
                    "&&",
                    "||",
                    ">>",
                    "<<",
                    "&",
                    "|",
                    "^",
                )
            )
            return (o, a, b)
        if t == "unary_expression":
            a = self.expr(part(node, "argument"), env)
            o = text(part(node, "operator"))
            if o == "!":
                return negate(a)
            check(o == "-")
            return diff(0, a)
        if t == "conditional_expression":
            return ite(*(self.expr(part(node, k), env) for k in ("condition", "consequence", "alternative")))
        if t == "call_expression":
            fn, args = call(node)
            a = [self.expr(v, env) for v in args]
            if fn in ("__builtin_popcount", "__builtin_popcountll", "popcount") and a == ["mask"]:
                return COUNT
            if fn in ("min", "max") and len(a) == 2:
                return (fn, *a)
        raise Unsupported

    def reduce(self, body, env, answer, initial):
        # A single write to the external accumulator is the only escaping effect.
        while len(body) == 1 and body[0].type == "if_statement":
            cond, body = conditional(body[0])
            self.tests.extend(terms(self.expr(cond, env), "&&"))
        check(len(body) == 1)
        n = body[0]
        if n.type == "return_statement":
            check(initial == 0 and self.expr(returned(n), env) == 1 and self.s.kind == "bool")
            self.output = ("any", 0, 1)
            return
        name, o, rhs = assignment(n)
        check(name == answer)
        if o == "+=":
            self.output = ("count", initial, self.expr(rhs, env) if rhs else 1)
        elif o == "=":
            f, args = call(rhs)
            check(f in ("min", "max") and len(args) == 2 and ident(args[0]) == answer)
            self.output = (f, initial, self.expr(args[1], env))
        else:
            raise Unsupported

    def finish(self, d):
        check(self.output is not None)
        reduction, initial, score = self.output
        if reduction == "count" and op(score) in ("==", "!=", "<", "<=", ">", ">=", "&&", "||", "!"):
            self.tests.extend(terms(score, "&&"))
            score = 1
        if reduction in ("max", "min"):
            check(self.s.kind in ("int", "int64"))
        if reduction == "count":
            check(self.s.kind in ("int", "int64", "modular"))
        return ChoiceIR(
            d,
            reduction,
            initial,
            tuple(self.tests),
            score,
            tuple(self.conflicts),
            tuple(self.prefixes),
            orderings=tuple(self.orderings),
        )

    def constraints(self, loop, env, flags):
        k, zero, end, body = count_loop(loop)
        check(self.expr(zero, env) == 0 and self.expr(end, env) == ("field", self.n))
        ie = insert(env, k, "i")
        check(len(body) == 1)
        flag, body = conditional(body[0])
        a = selected(self.test(flag, ie), "i")
        check(len(body) == 1)
        j, zero, end, body = count_loop(body[0])
        check(self.expr(zero, env) == 0 and self.expr(end, env) == ("field", self.n) and len(body) == 1)
        je = insert(ie, j, "j")
        cond, body = conditional(body[0])
        test = terms(self.test(cond, je), "&&")
        b = selected(test[0], "j")
        check(len(body) == 1 and len(test) > 1 and a != b)
        name, o, rhs = assignment(body[0])
        check(name in flags and o == "=" and rhs and self.expr(rhs, env) == 0)
        flags[name] = True
        self.conflicts.append((a, b, test[1:]))

    def test(self, node, env):
        e = self.expr(node, env)

        def logical(v):
            if op(v) == "bitflag":
                return ("bit", v[1])
            if op(v) in ("!", "&&", "||"):
                return (v[0], *(logical(t) for t in v[1:]))
            return v

        return logical(e)

    def mask_body(self, body, env, answer, initial):
        locals_ = set()
        updates = {}
        flags = {}
        while len(body) > 1:
            n, *body = body
            if n.type == "declaration":
                ty, k, r = declaration(n)
                check(ty in ("int", "longlong", "auto", "bool"))
                v = self.expr(r, env)
                if ty == "bool" and v == 1:
                    flags[k] = False
                elif ty in ("longlong", "int"):
                    locals_.add(k)
                env = insert(env, k, v)
            elif n.type == "if_statement":
                cond, rest = conditional(n)
                check(len(rest) == 1 and rest[0].type == "continue_statement")
                self.tests.append(negate(self.expr(cond, env)))
            elif n.type == "for_statement":
                k, zero, end, inside = count_loop(n)
                check(self.expr(zero, env) == 0 and self.expr(end, env) == ("field", self.n))
                local = insert(env, k, "i")
                cond = 1
                if len(inside) == 1 and inside[0].type == "if_statement":
                    test, inside = conditional(inside[0])
                    cond = self.test(test, local)
                if len(inside) == 1 and inside[0].type == "for_statement":
                    self.constraints(n, env, flags)
                    continue
                delta_by_name = {}

                def collect(block, guard, env=env, local=local, delta_by_name=delta_by_name):
                    for st in block:
                        if st.type == "if_statement":
                            test, then = conditional(st)
                            predicate = self.test(test, local)
                            collect(then, predicate if guard == 1 else ("&&", guard, predicate))
                            continue
                        name, action, rhs = assignment(st)
                        check(name in locals_ and name not in updates and action in ("+=", "-="))
                        delta = self.expr(rhs, local) if rhs else 1
                        if action == "-=":
                            delta = diff(0, delta)
                        delta = subst(ite(guard, delta, 0), {("bit", "i"): "take"})
                        if delta == ("?", "take", 1, 0):
                            delta = "take"
                        delta_by_name[name] = add(delta_by_name.get(name, 0), delta)

                collect(inside, cond)
                for name, delta in delta_by_name.items():
                    # Reject loop-carried reads, including aliases through another accumulator.
                    check(
                        len(re.findall(r"(?<![.\w])" + re.escape(name) + r"\b", text(n)))
                        == len(re.findall(r"(?<![.\w])" + re.escape(name) + r"\s*(?:[+-]=|\+\+|--)", text(n)))
                    )
                    check(not any(op(t) == "fold" for t in walk(delta)))
                    updates[name] = ("fold", env[name], delta)
                env = {**env, **updates}
            else:
                raise Unsupported
        if any(flags.values()):
            check(len(flags) == 1 and len(body) == 1)
            name, o, r = assignment(body[0])
            check(name == answer and o == "+=" and r and ident(r) == next(iter(flags)))
            self.output = ("count", initial, 1)
        else:
            self.reduce(body, env, answer, initial)

    def permutation(self, loop, env, p, answer, initial):
        fn, args = call(part(loop, "condition"))
        check(fn == "next_permutation" and [text(a) for a in args] == [p + ".begin()", p + ".end()"])
        body = statements(part(loop, "body"))
        check(len(body) >= 3)
        ty, ok, b = declaration(body[0])
        check(ty == "bool" and self.expr(b, env) == 1)
        for n in body[1:-1]:
            check(n.type == "for_range_loop")
            field = self.field(part(n, "right"))
            f = self.s.fields[field]
            check(f["type"] == "array" and f["element"]["type"] == "record")
            cols = f["element"]["fields"]
            names = list(map(ident, nodes(part(n, "declarator"))))
            check(len(names) == len(cols) == len(set(names)) and not (set(names) & set(env)))
            e = {**env, **{k: ("row", v) for k, v in zip(names, cols, strict=True)}}
            steps = statements(part(n, "body"))
            if len(steps) == 1:
                cond, inside = conditional(steps[0])
                (update,) = inside
                target, action, z = assignment(update)
                check(target == ok and action == "=" and z and self.expr(z, e) == 0)
                check(cond.type == "binary_expression")
                cmp = text(part(cond, "operator"))
                check(cmp in ("<", ">", "<=", ">="))
                pair = []
                for side in ("left", "right"):
                    search, xs = call(part(cond, side))
                    check(
                        search == "find"
                        and len(xs) == 3
                        and [text(a) for a in xs[:2]] == [p + ".begin()", p + ".end()"]
                    )
                    item = self.expr(xs[2], e)
                    check(op(item) == "row")
                    pair.append(item[1])
                # Rejecting A >= B is equivalent to B requiring A in its strict prefix.
                if cmp[0] == "<":
                    pair.reverse()
                self.orderings.append((field, *pair, len(cmp) == 2))
                continue
            check(len(steps) == 3)
            ty, count, r = declaration(steps[0])
            check(ty in ("int", "longlong") and self.expr(r, e) == 0)
            k, begin, end, inside = count_loop(steps[1])
            check(self.expr(begin, e) == 0 and len(inside) == 1)
            name, o, r = assignment(inside[0])
            check(name == count and o == "+=" and r)
            predicate = self.expr(r, insert(e, k, "i"))
            deadline = self.expr(end, e)
            cond, inside = conditional(steps[2])
            check(len(inside) == 1)
            name, o, r = assignment(inside[0])
            check(name == ok and o == "=" and r and self.expr(r, e) == 0)
            test = self.expr(cond, insert(e, count, "count"))
            self.prefixes.append((field, deadline, predicate, test))
        name, o, r = assignment(body[-1])
        check(name == answer and o == "+=" and r and ident(r) == ok)
        self.output = ("count", initial, 1)

    def parse(self):
        env = {}
        body = self.body
        perm = None
        while body and body[0].type == "declaration":
            dec = part(body[0], "declarator")
            if dec.type == "identifier":
                check(self.path is None and len(nodes(body[0])) == 2)
                check(text(part(body[0], "type")).replace("std::", "").replace(" ", "") == "vector<int>")
                self.path = ident(dec)
                env = insert(env, self.path, "path")
                body = body[1:]
                continue
            ty, k, r = declaration(body[0])
            body = body[1:]
            if r.type == "lambda_expression":
                return self.recursive(r, k, env, body)
            if ty == "vector<int>":
                self.size(self.expr(one(r), env))
                fn, args = call(body[0])
                check(
                    fn == "iota"
                    and len(args) == 3
                    and [text(a) for a in args[:2]] == [k + ".begin()", k + ".end()"]
                )
                perm = (k, self.expr(args[2], env))
                check(type(perm[1]) is int)
                body = body[1:]
                env = insert(env, k, "permutation")
            else:
                check(ty in ("longlong", "int", "auto", "Answer", "bool"))
                env = insert(env, k, self.expr(r, env))
        check(len(body) == 2 and not self.path)
        result = unwrap(returned(body[1]))
        if result.type == "binary_expression" and text(part(result, "operator")) == "%":
            check(
                self.s.kind == "modular" and self.expr(part(result, "right"), env) == self.s.output["modulus"]
            )
            result = unwrap(part(result, "left"))
        answer = ident(result) if result.type == "identifier" else None
        initial = env.pop(answer) if answer in env else self.expr(result, env)
        if perm:
            check(body[0].type == "do_statement")
            self.permutation(body[0], env, perm[0], answer, initial)
            return self.finish(Decision(self.n, "permutation", 0, (perm[1],)))
        k, begin, end, inner = count_loop(body[0])
        size = self.expr(end, env)
        check(op(size) == "<<" and size[1] == 1)
        self.size(size[2])
        start = self.expr(begin, env)
        check(start in (0, 1))
        if start:
            self.tests.append(("!=", COUNT, 0))
        self.mask_body(inner, insert(env, k, "mask"), answer, initial)
        return self.finish(Decision(self.n))

    def recursive(self, lam, name, env, body):
        check(len(body) in (1, 2) and text(part(lam, "captures")) == "[&]")
        params = nodes(part(part(lam, "declarator"), "parameters"))
        check(len(params) >= 2)
        selfname = ident(one(part(params[0], "declarator")))
        names = [ident(part(t, "declarator")) for t in params[1:]]
        check(len({name, selfname, *names}) == len(names) + 2 and not (set(names) & set(env)))
        if len(body) == 2:
            check(all(text(part(t, "type")) in ("int", "long long") for t in params[1:]))
            return self.enumerator(lam, body, name, env, selfname, names)
        check(not self.path)
        symbol, args = call(returned(body[0]))
        check(symbol == name and len(args) == len(names) + 1 and ident(args[0]) == name)
        steps = nodes(part(lam, "body"))
        if text(part(params[1], "type")).removeprefix("std::") == "string":
            check(len(names) == 1 and text(args[1]) == '""')
            return self.words(steps, names[0], selfname, env)
        check(all(text(part(t, "type")) in ("int", "long long") for t in params[1:]))
        check(len(steps) in (2, 3))
        cond, base = conditional(steps[0])
        check(len(base) == 1)
        ie = insert(env, names[0], "i")
        test = self.expr(cond, ie)
        check(op(test) == "==" and test[1] == "i")
        self.size(test[2])
        start, *init = [self.expr(a, env) for a in args[1:]]
        check(isinstance(start, int) and 0 <= start <= self.s.fields[self.n]["min"])
        renaming = {k: f"r{j}" for j, k in enumerate(names[1:])}
        local = {**ie, **renaming}
        target = self.expr(returned(base[0]), local)

        def children(n, e):
            fn, variables = call(n)
            check(fn == selfname and ident(variables[0]) == selfname and len(variables) == len(names) + 1)
            step, *values = [self.expr(a, e) for a in variables[1:]]
            check(step == ("+", "i", 1))
            ds = []
            for reg, v in zip(renaming.values(), values, strict=True):
                if v == reg:
                    d = 0
                else:
                    check(op(v) in ("+", "-") and v[1] == reg)
                    d = v[2] if op(v) == "+" else diff(0, v[2])
                check(not any(uses(d, r) for r in renaming.values()))
                ds.append(d)
            return ds

        if len(steps) == 3 and steps[1].type == "for_range_loop":
            loop = steps[1]
            check(loop.type == "for_range_loop" and self.expr(returned(steps[2]), env) == 0)
            k = ident(part(loop, "declarator"))
            vals = part(loop, "right")
            check(vals.type == "initializer_list" and len(nodes(vals)) == 2)
            condition, then = conditional(one_body(part(loop, "body")))
            check(len(then) == 1 and self.expr(returned(then[0]), env) == 1)
            ds = [children(condition, insert(local, k, self.expr(v, ie))) for v in nodes(vals)]
            reduction = "any"
        else:
            v = unwrap(returned(steps[1]))
            check(len(steps) == 2 and v.type == "binary_expression")
            o = text(part(v, "operator"))
            if o == "%" and self.s.kind == "modular":
                check(self.expr(part(v, "right"), env) == self.s.output["modulus"])
                v = unwrap(part(v, "left"))
                o = text(part(v, "operator"))
            check(o in ("+", "||"))
            ds = [children(part(v, t), local) for t in ("left", "right")]
            reduction = "any" if o == "||" else "count"
        check(self.s.kind in (("bool",) if reduction == "any" else ("int", "int64", "modular")))
        updates = {
            r: ("fold", b, ite("take", a1, a0))
            for r, b, a0, a1 in zip(renaming.values(), init, *ds, strict=True)
        }
        check(not uses(target, "i"))
        guards = terms(subst(target, updates), "&&")
        check(all(op(t) in ("==", "!=", "<", "<=", ">", ">=") for t in guards))
        return ChoiceIR(Decision(self.n, start=start), reduction, 0, guards)

    def enumerator(self, lam, body, fn, env, selfname, params):
        # dfs(i, mask) or dfs(i, totals...) with two exhaustive recursive calls.
        name, args = call(body[0])
        check(name == fn and len(args) == len(params) + 1 and ident(args[0]) == fn)
        ans = ident(returned(body[1]))
        initial = env.pop(ans)
        seeds = [self.expr(arg, env) for arg in args[1:]]
        check(seeds[0] == 0)
        block = nodes(part(lam, "body"))
        check(len(block) == (7 if self.path else 3))
        test, base = conditional(block[0])
        check(base[-1].type == "return_statement" and not nodes(base[-1]))
        test = self.expr(test, insert(env, params[0], "i"))
        check(op(test) == "==" and test[1] == "i")
        self.size(test[2])
        local = insert(env, params[0], "i")
        for j, k in enumerate(params[1:]):
            local = insert(local, k, f"r{j}")
        if self.path:
            # Restore the same external vector on both returns. Only indexed
            # reads inside the terminal fold may observe the complete path.
            check(len(params) == 1)
            for off, bit in ((1, 0), (4, 1)):
                push, bit_args = call(block[off])
                pop, pop_args = call(block[off + 2])
                check(push == self.path + ".push_back" and len(bit_args) == 1)
                check(self.expr(bit_args[0], env) == bit)
                check(pop == self.path + ".pop_back" and not pop_args)
            block = [block[0], block[2], block[5]]
        calls = []
        for st in block[1:]:
            f, values = call(st)
            check(f == selfname and len(values) == len(params) + 1 and ident(values[0]) == selfname)
            step, *rest = [self.expr(a, local) for a in values[1:]]
            check(step == ("+", "i", 1))
            calls.append(rest)
        if self.path:
            self.mask_body(base[:-1], env, ans, initial)
        elif len(params) == 2 and seeds[1] == 0 and calls == [["r0"], [("|", "r0", ("<<", 1, "i"))]]:
            self.mask_body(base[:-1], insert(env, params[1], "mask"), ans, initial)
        else:
            lifted = {}
            for j, (a, b) in enumerate(zip(*calls, strict=True)):
                name = f"r{j}"

                def change(v, name=name):
                    if v == name:
                        return 0
                    check(op(v) in ("+", "-") and v[1] == name)
                    check(not any(uses(v[2], f"r{l}") for l in range(len(params) - 1)))
                    return v[2] if v[0] == "+" else diff(0, v[2])

                lifted[params[j + 1]] = ("fold", seeds[j + 1], ite("take", change(b), change(a)))
            self.reduce(base[:-1], {**env, **lifted}, ans, initial)
        return self.finish(Decision(self.n))

    def pattern_checks(self, loop, s, env, terminal):
        check(loop.type == "for_range_loop")
        source = part(loop, "right")
        many = source.type != "initializer_list"
        fields = [self.field(source)] if many else [self.field(x) for x in nodes(source)]
        check(fields)
        for name in fields:
            col = self.s.fields[name]
            check(
                (col["type"] == "array" and col["element"]["type"] == "word")
                if many
                else col["type"] == "string"
            )
        decl = part(loop, "declarator")
        a = ident(one(decl) if decl.type == "reference_declarator" else decl)
        check(a != s)
        body = statements(part(loop, "body"))
        if len(body) in (2, 3):
            ty, index, zero = declaration(body[0])
            check(ty in ("int", "auto", "size_t") and self.expr(zero, env) == 0 and index not in (s, a))
            required = cursor_check(body, s, a, index, lambda node: self.expr(node, env) == 0)
            check(terminal or not required)
            return [Pattern(k, many, required, True) for k in fields]
        test, then = conditional(one_body(part(loop, "body")))
        check(len(then) == 1 and self.expr(returned(then[0]), env) == 0)
        required = False
        method = ".contains"
        if test.type == "unary_expression":
            check(text(part(test, "operator")) == "!")
            required = True
            test = unwrap(part(test, "argument"))
        elif test.type == "binary_expression":
            cmp = text(part(test, "operator"))
            check(cmp in ("!=", "=="))
            npos = ("string::npos", "std::string::npos")
            sentinel, test = comparison(test, cmp, lambda node: text(node) in npos)
            check(text(sentinel) in npos)
            required = cmp == "=="
            method = ".find"
        fn, args = call(test)
        check(fn == s + method and len(args) == 1 and ident(args[0]) == a)
        # A missing match on a proper prefix may still appear later.
        check(terminal or not required)
        return [Pattern(k, many, required) for k in fields]

    def words(self, steps, s, selfname, env):
        check(self.s.kind == "modular")
        patterns = []
        while steps and steps[0].type == "for_range_loop":
            patterns.extend(self.pattern_checks(steps[0], s, env, False))
            steps = steps[1:]
        check(len(steps) in (2, 4))
        test, then = conditional(steps[0])
        size, limit = comparison(test, "==", lambda node: size_of(node, s))
        check(size_of(size, s))
        self.size(self.expr(limit, env))
        for loop in then[:-1]:
            patterns.extend(self.pattern_checks(loop, s, env, True))
        check(patterns and self.expr(returned(then[-1]), env) == 1)
        v = unwrap(returned(steps[-1]))
        check(
            v.type == "binary_expression"
            and text(part(v, "operator")) == "%"
            and self.expr(part(v, "right"), env) == self.s.output["modulus"]
        )

        def letters(n):
            n = unwrap(n)
            if n.type == "binary_expression":
                check(text(part(n, "operator")) == "+")
                return letters(part(n, "left")) + letters(part(n, "right"))
            f, args = call(n)
            check(f == selfname and len(args) == 2 and ident(args[0]) == selfname)
            arg = unwrap(args[1])
            check(
                arg.type == "binary_expression"
                and text(part(arg, "operator")) == "+"
                and ident(part(arg, "left")) == s
            )
            letter = text(part(arg, "right"))
            check(re.fullmatch(r"""["'][a-zA-Z0-9]["']""", letter))
            return (letter[1],)

        if len(steps) == 2:
            alphabet = letters(part(v, "left"))
        else:
            ty, total, zero = declaration(steps[1])
            check(
                ty in ("int", "longlong", "Answer")
                and self.expr(zero, env) == 0
                and ident(part(v, "left")) == total
            )
            loop = steps[2]
            check(loop.type == "for_statement")
            check(ty != "int" or self.s.output["modulus"] <= 2**31 // 62)
            ty, c, start = declaration(part(loop, "initializer"))
            check(ty in ("char", "int", "auto") and c not in (s, total, selfname, self.input))
            test = unwrap(part(loop, "condition"))
            cmp = text(part(test, "operator"))
            check(cmp in ("<", "<=") and ident(part(test, "left")) == c)
            check(assignment(part(loop, "update")) == (c, "+=", None))
            lo, hi = text(start), text(part(test, "right"))

            def character(t):
                if re.fullmatch("'[A-Za-z0-9]'", t):
                    return ord(t[1])
                check(re.fullmatch("[1-9][0-9]{0,2}", t) and int(t) <= 127)
                return int(t)

            alphabet = tuple(map(chr, range(character(lo), character(hi) + int(cmp == "<="))))
            k, action, rhs = assignment(one_body(part(loop, "body")))
            check(k == total and action == "+=" and rhs)
            f, args = call(rhs)
            check(f == selfname and len(args) == 2 and ident(args[0]) == selfname)
            arg = unwrap(args[1])
            check(
                text(part(arg, "operator")) == "+"
                and ident(part(arg, "left")) == s
                and ident(part(arg, "right")) == c
            )
        check(
            len(set(alphabet)) == len(alphabet)
            and 2 <= len(alphabet) <= 62
            and all(c.isalnum() for c in alphabet)
        )
        return ChoiceIR(Decision(self.n, "word", alphabet=alphabet), "count", 0, patterns=tuple(patterns))


def one_body(node):
    steps = statements(node)
    check(len(steps) == 1)
    return steps[0]


def read(schema, source):
    if schema.function != "naive" or schema.kind not in ("int", "int64", "modular", "bool"):
        return None
    if not any(k in source for k in ("<<", "next_permutation", "[&]")):
        return None
    try:
        ir = Reader(schema, source).parse()
        check(len(ir.folds) <= 8)
        return ir
    except (Unsupported, RecursionError, IndexError, KeyError, TypeError, ValueError):
        return None
