"""A small, closed C++ fragment for extracting pure recurrence equations.

Expressions are immutable trees. In particular, a child is an expression, not
a list of unconditional outgoing edges: evaluating it must respect && and ||.
"""

import re
from dataclasses import dataclass, replace

from continuations import NAME, TOKEN, Unsupported, check

LEX = re.compile(r"::|<<|>>|<=|>=|!=|\|\||\+=|\*=|-=|--|" + TOKEN.pattern, re.DOTALL)
BINARY = {
    op: i
    for i, group in enumerate(("||", "&&", "|", "^", "&", "== !=", "< > <= >=", "<< >>", "+ -", "* / %"), 2)
    for op in group.split()
}
TYPES = ("bool", "int", "long long", "long double", "unsigned", "char")


@dataclass(frozen=True)
class Lambda:
    input: str
    name: str
    self_name: str
    params: tuple
    result: str
    prefix: str
    body: str
    tail: str
    history: str = ""


def extract(schema, source, *, offsets=False):
    check("&&" in source and len(source) <= 1 << 18 and "\\\n" not in source)
    check(not (schema.domain.cases or schema.witness or (schema.shifted and not offsets)))
    tokens = [t for t in LEX.findall(source) if not t.startswith(("//", "/*"))]
    check(len(tokens) < 4096 and not any(t.startswith("n2_") for t in tokens))
    stream = " ".join(tokens)
    # Never copy arbitrary preprocessor directives, globals or helper functions.
    stream = re.sub(
        r"^(?:# include < (?:bits / stdc \+\+ \. h|atcoder / (?:modint|all)) > )*",
        "",
        stream,
    )
    stream = stream.removeprefix("using namespace std ; ")
    result_type = "auto|Answer|bool|int|long long|long double"
    if schema.kind == "modular" and (alias := re.match(rf"using ({NAME}) = atcoder :: ", stream)):
        # The modular branch checks the alias and its modulus in the prefix.
        result_type += "|" + alias[1]
    signature = re.match(
        rf"(.*?)\b(?:{result_type}) {schema.function} \( const Input & ({NAME}) \) \{{ "
        rf"(.*?)\bauto ({NAME}) = \[ & \] \( auto && ({NAME}) , ([^()]+?) \) -> ([\w ]+?) \{{ ",
        stream,
    )
    check(signature)
    header, arg, prefix, name, recur, params, result = signature.groups()
    check(result in (*TYPES, "void"))
    fields = tuple(tuple(p.rsplit(" ", 1)) for p in params.split(" , "))
    check(1 <= len(fields) <= 6 and all(len(p) == 2 and p[0] in (*TYPES, "vector < int >") for p in fields))
    names = [arg, name, recur, *(p[1] for p in fields)]
    check(len(set(names)) == len(names) and all(re.fullmatch(NAME, v) for v in names))
    start = signature.end()
    level = 1
    for brace in re.finditer("[{}]", stream[start:]):
        level += 1 if brace[0] == "{" else -1
        if level == 0:
            break
    check(level == 0)
    end = start + brace.start()
    tail = stream[end:].removeprefix("} ; ")
    check(tail.endswith(" }"))
    return Lambda(
        arg,
        name,
        recur,
        fields,
        result,
        (header + prefix).strip(),
        stream[start:end].strip(),
        tail[:-2],
    )


def project_history(f):
    """Translate the observable operations of an append-only distinct path.

    Membership, length and the final index factor through (set, last).
    The graph analysis must still prove freshness at every append site.
    """
    check(len(f.params) == 1 and not f.prefix)
    path = f.params[0][1]
    check(f.tail == f"return {f.name} ( {f.name} , {{ }} ) ;")
    body = f.body
    copy = re.search(rf"\bauto ({NAME}) = {path} ; \1 \. push_back \( ({NAME}) \) ; ", body)
    check(copy)
    temp, index = copy.groups()
    # Membership becomes a shift. Use only the bounded append index.
    seen = rf"\b(?:std :: )?ranges :: contains \( {path} , {index} \)"
    body = re.sub(seen, f"( n2_mask >> {index} & 1 )", body)
    body = re.sub(rf"\b{path} \. empty \( \)", "( ! n2_mask )", body)
    body = re.sub(rf"\b{path} \. size \( \)", "n2_count ( n2_mask )", body)
    body = re.sub(rf"\b{path} \. back \( \)", "n2_last", body)
    last = "n2_last" in body
    param = (("int", "n2_mask"),) + ((("int", "n2_last"),) if last else ())
    # A copy must be consumed by exactly one recursive call. Never rewrite an
    # arbitrary mutation, a captured path or an access to an older position.
    check(len(re.findall(rf"\b{temp}\b", body)) == 3)
    prefix, suffix = body.split(copy[0], 1)
    check(not re.search(rf"\b{path}\b", prefix + suffix))
    call = f"{f.self_name} ( {f.self_name} , {temp} )"
    before, found, after = suffix.partition(call)
    check(found and (before in ("return ", "if ( ! ") or re.fullmatch(rf"{NAME} \+= ", before)))
    next_state = f"n2_mask | 1 << {index}" + (f" , {index}" if last else "")
    body = prefix + before + f"{f.self_name} ( {f.self_name} , {next_state} )" + after
    tail = f"return {f.name} ( {f.name} , " + " , ".join("0" for _ in param) + " ) ;"
    return replace(f, params=param, body=body, tail=tail, history=path)


def literal(t):
    return isinstance(t, str) and re.fullmatch(r"(?:0|[1-9]\d{0,18})(?:LL|U)?", t)


def number(t):
    check(literal(t))
    return int(t.rstrip("LU"))


class Parser:
    def __init__(self, text, frame):
        self.tokens = text.split()[::-1]
        self.frame = frame

    @property
    def head(self):
        return self.tokens[-1] if self.tokens else ""

    def take(self):
        check(self.tokens)
        return self.tokens.pop()

    def match(self, token):
        if self.head == token:
            self.take()
            return True
        return False

    def need(self, *tokens):
        for t in tokens:
            check(self.match(t))

    def identifier(self):
        name = self.take()
        check(re.fullmatch(NAME, name))
        return name

    def arguments(self, end):
        args = [self.expr()]
        while self.match(","):
            args.append(self.expr())
        self.need(end)
        return tuple(args)

    def member(self, a):
        method = self.identifier()
        if self.head != "(":
            return ("field", a, method)
        check(method in ("front", "back"))
        self.need("(", ")")
        return (method, a)

    def primary(self):
        t = self.take()
        if t == "(":
            a = self.expr()
            self.need(")")
        elif t in ("!", "-", "~"):
            a = ("u" + t, self.expr(12))
        elif t == self.frame.self_name or t == self.frame.name:
            self.need("(", t, ",")
            a = ("child", *self.arguments(")"))
            check(len(a) == 1 + len(self.frame.params))
        elif t in ("abs", "__builtin_popcount") and self.match("("):
            a = (t, self.expr())
            self.need(")")
        elif t == "n2_count":
            self.need("(", "n2_mask", ")")
            a = ("count", "n2_mask")
        elif t in ("min", "max") and self.match("("):
            a = (t, *self.arguments(")"))
            check(len(a) == 3)
        else:
            check(literal(t) or re.fullmatch(NAME, t))
            a = t
            if t == self.frame.input:
                self.need(".")
                a += "." + self.identifier()
        if self.match("["):
            a = ("at", a, self.expr())
            self.need("]")
            if self.match("."):
                a = self.member(a)
        elif self.tokens[-3:-2] != ["("] and self.match("."):
            a = self.member(a)
        return a

    def expr(self, precedence=1):
        a = self.primary()
        while BINARY.get(self.head, 0) >= precedence:
            op = self.take()
            a = (op, a, self.expr(BINARY[op] + 1))
        if precedence == 1 and self.match("?"):
            yes = self.expr()
            self.need(":")
            a = ("?:", a, yes, self.expr())
        return a

    def block(self, loop=False):
        if not self.match("{"):
            return (self.statement(),)
        return self.statements(loop)

    def statements(self, loop):
        body = []
        while not self.match("}"):
            stmt = self.statement(loop)
            if stmt[0] == "skip":
                body.append(("if", ("u!", stmt[1]), self.statements(True)))
                break
            body.append(stmt)
        return tuple(body)

    def statement(self, loop=False):
        if self.match("if"):
            self.need("(")
            test = self.expr()
            self.need(")")
            if loop and self.match("continue"):
                self.need(";")
                return ("skip", test)
            return ("if", test, self.block())
        if self.match("for"):
            self.need("(", "int")
            key = self.identifier()
            if self.match(":"):
                self.need("{")
                values = self.arguments("}")
                check(all(literal(v) for v in values))
                self.need(")")
                return ("each", key, values, self.block())
            self.need("=")
            first = self.expr()
            self.need(";", key, "<")
            bound = self.expr()
            self.need(";")
            if self.match("++"):
                self.need(key)
            else:
                self.need(key, "++")
            self.need(")")
            body = self.block(loop=True)
            if first != "0":
                check(
                    isinstance(first, tuple)
                    and first[0] == "+"
                    and first[2] == "1"
                    and isinstance(first[1], str)
                )
                return ("loop_after", key, bound, first[1], body)
            return ("loop", key, bound, body)
        if self.match("return"):
            node = ("return", self.expr())
        elif self.head == "auto" and self.tokens[-2:-1] != ["["]:
            self.take()
            key = self.identifier()
            self.need("=")
            node = ("let", "auto", key, self.expr())
        elif self.match("auto"):
            self.need("[")
            names = [self.identifier()]
            while self.match(","):
                names.append(self.identifier())
            self.need("]", "=")
            node = ("unpack", tuple(names), self.expr())
        elif self.head in ("int", "bool", "long", "unsigned"):
            typ = self.take()
            if typ == "long":
                typ += " " + self.take()
            check(typ in TYPES)
            key = self.identifier()
            self.need("=")
            node = ("let", typ, key, self.expr())
        else:
            key, op = self.identifier(), self.take()
            check(op in ("=", "+=", "-=", "*="))
            node = ("write", op, key, self.expr())
        self.need(";")
        return node


def cpp(e, prec=0):
    if isinstance(e, str):
        return e
    op, *args = e
    if op == "count":
        return "size_t(popcount(unsigned(n2_mask)))"
    if op == "lookup":
        return f"n2_sum({cpp(args[0])})"
    if op == "field":
        return f"{cpp(args[0])}.{args[1]}"
    if op == "at":
        return f"{cpp(args[0])}[{cpp(args[1])}]"
    if op in ("front", "back"):
        return f"{cpp(args[0])}.{op}()"
    if op == "visit":
        return "n2_self(n2_self, " + ", ".join(map(cpp, args)) + ")"
    if op in (
        "child",
        "min",
        "max",
        "lcm",
        "gcd",
        "abs",
        "int",
        "popcount",
        "__builtin_popcount",
    ):
        fn = "n2_next" if op == "child" else op
        return fn + "(" + ", ".join(map(cpp, args)) + ")"
    if op in ("u!", "u-", "u~"):
        return op[1] + " " + cpp(args[0], 12)
    if op == "?:":
        value = f"{cpp(args[0], 2)} ? {cpp(args[1])} : {cpp(args[2])}"
        level = 1
    else:
        level = BINARY[op]
        value = f"{cpp(args[0], level)} {op} {cpp(args[1], level + 1)}"
    return value if prec <= level else "(" + value + ")"


def project_calls(e, indices, memo):
    if isinstance(e, str):
        return e
    if e[0] == "child":
        return ("visit" if memo else "child", *(e[j + 1] for j in indices))
    return tuple(project_calls(v, indices, memo) for v in e)


def render(body, indices, memo):
    def value(e):
        return cpp(project_calls(e, indices, memo))

    for op, *args in body:
        if op == "return":
            expr = value(args[0])
            yield f"return n2_store({expr});" if memo else f"return {expr};"
        elif op == "unpack":
            yield f"auto [{', '.join(args[0])}] = {value(args[1])};"
        elif op == "let":
            yield f"{args[0]} {args[1]} = {value(args[2])};"
        elif op == "write":
            yield f"{args[1]} {args[0]} {value(args[2])};"
        else:
            if op == "if":
                yield f"if ({value(args[0])}) {{"
            elif op == "loop":
                yield f"for(int {args[0]}=0; {args[0]} < {cpp(args[1])}; ++{args[0]}) {{"
            elif op == "loop_after":
                yield f"for(int {args[0]}={args[2]}+1;{args[0]}<{cpp(args[1])};++{args[0]}){{"
            elif op == "join":
                names, col, keys, _ = args
                yield f"for(int n2_id=n2_find({', '.join(keys)});n2_id>=0;n2_id=n2_link[n2_id]){{"
                yield f"const auto& [{', '.join(names)}]={col}[n2_id];"
            elif op == "bucket":
                yield f"for (int {args[0]} : n2_adj[{args[1]}]) {{"
            elif op == "each":
                yield ("for(int " + args[0] + " : {" + ", ".join(map(cpp, args[1])) + "}) {")
            else:
                raise Unsupported
            yield from render(args[-1], indices, memo)
            yield "}"


def analyze(schema, source):
    from branching import branching
    from recurrence_graph import Equations, layout

    try:
        f = extract(schema, source)
        if f.result == "void":
            return branching(schema, f)
        check(
            (schema.kind, f.result)
            in (
                ("bool", "bool"),
                ("int", "int"),
                ("int64", "long long"),
                ("real", "long double"),
            )
        )
        if f.params[0][0] == "vector < int >":
            f = project_history(f)
        return layout(Equations(schema, f))
    except (Unsupported, RecursionError):
        return None


def memo_map(f):
    """Elide an exact argument-keyed memo; leave all other captures for the caller to validate."""
    types = " , ".join(t for t, _ in f.params)
    args = " , ".join(name for _, name in f.params)
    m = re.search(rf"\bmap < (tuple|pair) < {types} > , {f.result} > ({NAME}) ;$", f.prefix)
    if not m:
        return f, None
    kind, table = m.groups()
    check(kind == "tuple" or len(f.params) == 2)
    bind = re.search(rf"auto ({NAME}) = {kind} \( {args} \) ;", f.body)
    key = bind[1] if bind else "{ " + args + " }"
    method = "contains" if f"{table} . contains ( {key} )" in f.body else "count"
    hit = f"if ( {table} . {method} ( {key} ) ) return {table} [ {key} ] ;"
    store = f"return {table} [ {key} ] = "
    check(f.body.count(hit) == 1 and f.body.count(store) >= 1 and f.body.index(store) > f.body.index(hit))
    body = f.body
    if bind:
        check(f.body.index(hit) == bind.end() + 1)
        body = body.replace(bind[0], "")
    body = body.replace(hit, "").replace(store, "return ")
    prefix = f.prefix[: m.start()].strip()
    for name in (table, key) if bind else (table,):
        check(not any(re.search(rf"\b{name}\b", t) for t in (body, prefix, f.tail)))
    return replace(f, prefix=prefix, body=body.strip()), f"{table}.{method}({key.replace(' ', '')})"


def unpack_memo(f):
    clean, condition = memo_map(f)
    check(condition and not clean.prefix)
    return condition, clean.body


def without_memo(schema, source):
    """Return a pure candidate for the expression reader, never code to execute."""
    f = extract(schema, source)
    _, body = unpack_memo(f)
    params = ", ".join(t + " " + v for t, v in f.params)
    return (
        (
            f"Answer {schema.function}(const Input& {f.input}){{"
            f"auto {f.name}=[&](auto&& {f.self_name}, {params}) -> {f.result} {{{body}}};"
            f"{f.tail}}}"
        )
        .replace(" . ", ".")
        .replace(" :: ", "::")
    )
