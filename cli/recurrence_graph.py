"""Infer finite state coordinates and a strict rank from guarded recursive calls."""

import math
import re
from dataclasses import dataclass

from continuations import NAME, check
from indexed import Plan
from recursive_ir import Parser, cpp, literal, number, render


def without_cache(f):
    """Elide only a local map with the complete, ordered argument tuple as key."""
    if len(f.params) == 2:
        (a, x), (b, y) = f.params
        decl = re.search(rf"\bmap < pair < {a} , {b} > , {f.result} > ({NAME}) ;$", f.prefix)
        if decl:
            memo = decl[1]
            lookup = re.search(
                rf"\bauto ({NAME}) = pair \( {x} , {y} \) ; if \( {memo} \. contains \( \1 \) \) "
                rf"return {memo} \[ \1 \] ; ",
                f.body,
            )
            check(lookup)
            body = f.body[: lookup.start()] + f.body[lookup.end() :]
            body = body.replace(f"return {memo} [ {lookup[1]} ] = ", "return ")
            check(not re.search(rf"\b({memo}|{lookup[1]})\b", body))
            return f.prefix[: decl.start()].strip(), body
    return f.prefix, f.body


def vars_in(e):
    if isinstance(e, str):
        return set() if literal(e) or e in ("true", "false") else {e}
    return set().union(*(vars_in(v) for v in e[1:]))


@dataclass(frozen=True)
class Edge:
    args: tuple
    guards: frozenset


class Equations:
    def __init__(self, schema, f):
        self.schema = schema
        self.f = f
        self.keys = tuple(k for _, k in f.params)
        self.types = {k: t for t, k in f.params}
        self.fields = {f.input + "." + k: v for k, v in schema.fields.items()}
        self.sizes = {k: (v["max"], (k.split(".")[1],)) for k, v in self.fields.items() if v["type"] == "int"}
        self.arrays = {k: f.input + "." + v["length"] for k, v in self.fields.items() if v["type"] == "array"}
        self.last_widths = set()
        self.index_reads = []
        self.records = {}
        self.lower = {}
        self.loops = {}
        self.constants = set()
        self.total = True
        self.edges = []
        self.relevant = set()
        self.bound = set(self.keys) | {f.input, f.self_name, f.name}
        self.prefix, body = without_cache(f)
        self.captures()
        p = Parser("{ " + body + " }", f)
        self.body = p.block()
        check(not p.tokens and self.body and self.body[-1][0] == "return")
        p = Parser(f.tail, f)
        p.need("return")
        child = p.expr()
        check(isinstance(child, tuple) and child[0] == "child")
        self.initial = child[1:]
        p.need(";")
        check(not p.tokens)
        self.work = self.visit(
            self.body,
            set(self.keys) | set(self.fields) | set(self.sizes) | set(self.arrays),
            {},
            frozenset(),
        )
        check(self.edges)
        # Bits of history passed only to dead arguments do not enter the key.
        while True:
            old = set(self.relevant)
            for edge in self.edges:
                for k, arg in zip(self.keys, edge.args, strict=True):
                    if k in self.relevant:
                        self.relevant.update(vars_in(arg))
            if old == self.relevant:
                break
        self.active = tuple(k for k in self.keys if k in self.relevant)

    def captures(self):
        # Immutable, random-access views of input fields. Retain their lengths
        # symbolically so that a joint bound survives concatenation.
        if not self.prefix:
            return
        p = Parser(self.prefix, self.f)
        if p.match("int"):
            key = p.identifier()
            p.need("[", "]", "=", "{")
            fields = p.arguments("}")
            check(all(k in self.fields and self.fields[k]["type"] == "int" for k in fields))
            p.need(";")
            self.arrays[key] = str(len(fields))
            self.bind(key, set())
        else:
            p.need("auto")
            key = p.identifier()
            self.bind(key, set())
            p.need("=")
            refs = [p.expr()]
            p.need(";")
            while p.match(key):
                p.need(".", "insert", "(", key, ".", "end", "(", ")", ",")
                a = p.expr()
                p.need(".", "begin", "(", ")", ",")
                check(p.expr() == a)
                p.need(".", "end", "(", ")", ")", ";")
                refs.append(a)
            check(all(r in self.arrays for r in refs))
            terms = tuple(self.fields[r]["length"] for r in refs)
            limit = sum(self.schema.fields[k]["max"] for k in terms)
            if len(set(terms)) == len(terms):
                for group, cap in self.schema.domain.bounds.sums.items():
                    if set(terms) == set(group):
                        limit = min(limit, cap)
            p.need("int")
            size = p.identifier()
            self.bind(size, set())
            p.need("=", key, ".", "size", "(", ")", ";")
            self.sizes[size] = (limit, terms)
            self.arrays[key] = size
        check(not p.tokens)

    def bind(self, key, scope):
        check(key not in self.bound and key not in self.loops and key not in self.constants)
        self.bound.add(key)
        scope.add(key)

    def size(self, key):
        if literal(key):
            return number(key), ()
        check(key in self.sizes)
        return self.sizes[key]

    def inspect(self, e, scope, aliases, guards, in_child=False):
        if isinstance(e, str):
            if vars_in(e):
                check(e in scope)
                if not in_child:
                    self.relevant.add(e)
            return aliases.get(e, e)
        op = e[0]
        if op == "field":
            a = self.inspect(e[1], scope, aliases, guards, in_child)
            a = self.records.get(a, a)
            check(isinstance(a, tuple) and a[0] == "at" and a[1] in self.fields)
            check(e[2] in self.fields[a[1]].get("element", {}).get("fields", {}))
            return e
        if op in ("/", "%") and (not literal(e[2]) or number(e[2]) == 0):
            # Tabulation may visit masks that are unreachable from the seed.
            self.total = False
        if op in ("<<", ">>"):
            shift = e[2]
            if literal(shift):
                check(number(shift) < 31)
            else:
                check(
                    shift in self.sizes
                    and self.size(shift)[0] <= 30
                    or shift in self.loops
                    and self.size(self.loops[shift])[0] <= 31
                )
        if op == "child":
            check(not in_child)
            args = tuple(self.inspect(v, scope, aliases, guards, True) for v in e[1:])
            self.edges.append(Edge(args, guards))
            return e
        args = []
        for v in e[1:]:
            arg = self.inspect(v, scope, aliases, guards, in_child)
            args.append(arg)
            if op == "&&":
                guards = guards | facts(arg)
        if op == "at":
            arr, i = args
            check(arr in self.arrays)
            if self.f.history and i == "n2_last":
                self.last_widths.add(self.arrays[arr])
            else:
                if i not in self.loops:
                    self.index_reads.append((self.arrays[arr], i))
                else:
                    check(self.loops[i] == self.arrays[arr])
        if op in ("front", "back"):
            a = args[0]
            check(isinstance(a, tuple) and a[0] == "at" and a[1] in self.fields)
            col = self.fields[a[1]]["element"]
            check(col["type"] == "word" and col["min_size"] > 0)
        return (op, *args)

    def visit(self, body, outer, aliases, guards):
        scope, aliases = set(outer), dict(aliases)
        work = 0
        for op, *args in body:
            work += 1
            if op in ("loop", "each", "loop_after"):
                if op == "loop_after":
                    key, limit, after, inner = args
                    check(after in scope and after in self.loops and self.loops[after] == limit)
                    op = "loop"
                else:
                    key, limit, inner = args
                if op == "loop":
                    count, _ = self.size(limit)
                    check(0 <= count < 2**31)
                    check(key not in self.constants and (key not in self.loops or self.loops[key] == limit))
                    self.loops[key] = limit
                else:
                    check(key not in self.loops)
                    self.constants.add(key)
                    count = len(limit)
                # The same loop variable may be declared in sibling scopes.
                check(key not in scope and key not in self.bound)
                work += count * self.visit(inner, scope | {key}, aliases, guards)
            elif op == "if":
                test = self.inspect(args[0], scope, aliases, guards)
                work += self.visit(args[1], scope, aliases, guards | facts(test))
            else:
                expr = self.inspect(args[-1], scope, aliases, guards)
                if op == "let":
                    self.bind(args[1], scope)
                    if args[0] == "auto" and isinstance(expr, tuple) and expr[0] == "at":
                        self.records[args[1]] = expr
                    if args[0] == "int" and isinstance(expr, tuple) and expr[0] in ("|", "^", "&"):
                        aliases[args[1]] = expr
                elif op == "write":
                    check(
                        args[1] in scope
                        and args[1] in self.bound
                        and args[1] not in self.keys
                        and args[1] not in self.arrays
                        and args[1] not in self.sizes
                        and args[1] not in aliases
                        and args[1] not in self.lower
                        and args[1] not in self.records
                    )
                elif op == "unpack":
                    check(isinstance(expr, tuple) and expr[0] == "at" and expr[1] in self.fields)
                    rec = self.fields[expr[1]]["element"]
                    check(rec["type"] == "record" and len(rec["fields"]) == len(args[0]))
                    for k, spec in zip(args[0], rec["fields"].values(), strict=True):
                        self.bind(k, scope)
                        if spec["type"] == "int":
                            self.lower[k] = spec["min"]
        return work


def facts(test):
    if isinstance(test, tuple) and test[0] == "&&":
        return facts(test[1]) | facts(test[2])
    return frozenset((test,))


def bit_index(expr):
    check(isinstance(expr, tuple) and expr[:2] == ("<<", "1"))
    return expr[2]


def delta(expr):
    """Factor a mask update into an old register, a removal and an insertion."""
    add = []
    remove = None
    while isinstance(expr, tuple) and expr[0] == "|":
        add.append(bit_index(expr[2]))
        expr = expr[1]
    if isinstance(expr, tuple) and expr[0] == "^":
        remove = bit_index(expr[2])
        expr = expr[1]
    check(isinstance(expr, str))
    return expr, remove, add


def initial_masks(eq, keys, width):
    seeds = dict(zip(eq.keys, eq.initial, strict=True))
    if all(literal(seeds[k]) for k in keys):
        chosen = 0
        for k in keys:
            v = number(seeds[k])
            check(not chosen & v)
            chosen |= v
        _, terms = eq.size(width)
        minimum = sum(eq.schema.fields[t]["min"] for t in terms) if terms else number(width)
        check(chosen.bit_length() <= minimum)
        return
    _, terms = eq.size(width)
    check(len(keys) == 2 and len(terms) >= 2)
    a, b = (eq.f.input + "." + t for t in terms[:2])
    check(seeds[keys[0]] == ("-", ("<<", "1", a), "1"))
    check(seeds[keys[1]] == ("<<", ("-", ("<<", "1", b), "1"), a))


def occupied(key, i):
    return ("&", (">>", key, i), "1")


def rank_masks(eq, keys, columns):
    """Prove disjointness inductively and collect a common well-founded rank."""
    width = None
    rank = {"increasing occupancy", "decreasing occupancy", "decreasing weight"}
    order = None
    for edge in eq.edges:
        changes = [delta(edge.args[j]) for j in columns]
        check({c[0] for c in changes} == set(keys))
        remove, add = [], []
        for base, i, j in changes:
            for pos in (i, *j):
                if pos is not None:
                    check(pos in eq.loops)
                    width = width or eq.loops[pos]
                    check(eq.loops[pos] == width)
            if i is not None:
                check(occupied(base, i) in edge.guards)
                remove.append(i)
            for inserted in j:
                union = keys[0] if len(keys) == 1 else ("|", *keys)
                check(("u!", occupied(union, inserted)) in edge.guards)
                add.append(inserted)
        check(len(remove) <= 1 and (len(add) <= 1 or not remove and len(keys) == 1))
        if len(add) <= len(remove):
            rank.discard("increasing occupancy")
        if len(add) >= len(remove):
            rank.discard("decreasing occupancy")
        if not remove:
            rank.discard("decreasing weight")
        elif add:
            # Rank each element by its position in the sorted distinct values.
            # Only a strict exchange decreases this sum, including with ties.
            witnesses = {
                a for a in eq.arrays if ("<", ("at", a, add[0]), ("at", a, remove[0])) in edge.guards
            }
            order = witnesses if order is None else order & witnesses
            if not order:
                rank.discard("decreasing weight")
    check(width is not None)
    n, _ = eq.size(width)
    check(1 <= n <= 30)
    initial_masks(eq, keys, width)
    return width, n, sorted(rank)


@dataclass(frozen=True)
class Axis:
    key: str
    count: int
    coordinate: str
    kind: str


def axis(eq, key, seed, j):
    values = [(e.args[j], e.guards) for e in eq.edges]
    if eq.types[key] == "char":
        check(literal(seed) and number(seed) == 0)
        codes = {0}
        for v, _ in values:
            if v == key:
                continue
            check(isinstance(v, tuple) and v[0] in ("front", "back"))
            chars = eq.fields[v[1][1]]["element"]["alphabet"]
            check(chars.isascii())
            codes.update(map(ord, chars))
        # The zero sentinel gets its own slot outside the alphabet interval.
        check(len(codes) > 1)
        lo, hi = min(codes - {0}), max(codes)
        return Axis(key, hi - lo + 2, f"({key} ? {key}-{lo}+1 : 0)", "symbol")
    check(eq.types[key] == "int")
    if seed in eq.fields:
        field = eq.fields[seed]
        check(field["type"] == "int" and field["min"] >= 0)
        for v, guards in values:
            check(isinstance(v, tuple) and v[:2] == ("-", key))
            cost = v[2]
            check((number(cost) if literal(cost) else eq.lower.get(cost, 0)) > 0)
            check(("<=", cost, key) in guards or (">=", key, cost) in guards)
        return Axis(key, field["max"] + 1, key, "budget")
    check(literal(seed) and all(v in eq.loops for v, _ in values))
    count = max(number(seed) + 1, *(eq.size(eq.loops[v])[0] for v, _ in values))
    return Axis(key, count, key, "index")


def layout(eq):
    keys = set()
    for edge in eq.edges:
        for key, expr in zip(eq.keys, edge.args, strict=True):
            if key in eq.active and isinstance(expr, tuple) and expr[0] in ("|", "^"):
                base, _, _ = delta(expr)
                keys.update((key, base))
    check(keys and keys <= set(eq.active) and len(keys) <= 2 and all(eq.types[k] == "int" for k in keys))
    masks = tuple(k for k in eq.keys if k in keys)
    columns = tuple(eq.keys.index(k) for k in masks)
    width, n, ranks = rank_masks(eq, masks, columns)
    check(eq.last_widths <= {width})
    axes = tuple(
        axis(eq, k, eq.initial[j], j) for j, k in enumerate(eq.keys) if k in eq.active and k not in keys
    )
    for size, index in eq.index_reads:
        check(size == width)
        _, terms = eq.size(size)
        minimum = sum(eq.schema.fields[k]["min"] for k in terms) if terms else number(size)
        if literal(index):
            check(number(index) < minimum)
        elif isinstance(index, tuple):
            # Only reachable states are evaluated. The oracle must guard the full set.
            check(index[0] == "__builtin_popcount" and index[1] in masks)
            eq.total = False
        else:
            check(any(a.key == index and a.kind == "index" for a in axes))
            check(number(eq.initial[eq.keys.index(index)]) < minimum)
            check(all(eq.loops[e.args[eq.keys.index(index)]] == width for e in eq.edges))
    budgets = [a for a in axes if a.kind == "budget"]
    if budgets:
        ranks = ["decreasing budget"]
    check(ranks)
    for k, seed in zip(eq.keys, eq.initial, strict=True):
        if k not in eq.active:
            check(literal(seed))
    return Graph(eq, width, n, masks, axes, ranks[0])


@dataclass(frozen=True)
class Graph:
    eq: Equations
    width: str
    n: int
    masks: tuple
    axes: tuple
    rank: str

    @property
    def cells(self):
        return (1 + len(self.masks)) ** self.n * math.prod(a.count for a in self.axes)

    @property
    def ordered(self):
        return len(self.masks) == len(self.axes) == 1 and self.axes[0].kind == "budget" and self.eq.total

    def describe(self):
        return {
            "topology": "recursive-dag",
            "arguments": list(self.eq.keys),
            "projected_history": self.eq.f.history or None,
            "key": list(self.eq.active),
            "masks": list(self.masks),
            "radix": 1 + len(self.masks),
            "width": self.width,
            "axes": [vars(a) for a in self.axes],
            "rank": self.rank,
            "calls": [[cpp(v) for v in e.args] for e in self.eq.edges],
        }

    def plan(self, schema):
        depth = self.n**2 + 1 if self.rank == "decreasing weight" else self.n + 1
        if self.rank == "decreasing budget":
            depth = 1 if self.ordered else min(a.count for a in self.axes if a.kind == "budget")
        check(depth <= 1024)
        packed = len(self.masks) > 1
        aux = (1 << self.n) if packed else 0
        typ = self.eq.f.result
        unit = {"bool": 1, "int": 4, "long long": 8, "long double": 16}[typ]
        peak = (
            self.cells * (unit + (not self.ordered and typ != "bool"))
            + 4 * aux
            + schema.input_bytes()
            + depth * 512
        )
        return Plan(
            "ranked-tabulation" if self.ordered else "ranked-memo",
            f"O({len(self.masks) + 1}^width × auxiliary states × work per state)",
            self.cells * self.eq.work + aux,
            self.cells + aux,
            peak,
            typ,
            (self.rank, "equation defined for every mask and budget") if self.ordered else (self.rank,),
        )

    def cpp(self, plan):
        eq = self.eq
        indices = [eq.keys.index(k) for k in eq.active]
        params = ", ".join(eq.types[k] + " " + k for k in eq.active)
        args = ", ".join(eq.active)
        seed = ", ".join(cpp(eq.initial[i]) for i in indices)
        typ = eq.f.result
        step = "\n".join(render(eq.body, indices, not self.ordered))
        # The disjointness proof permits ternary encoding; never allocate
        # a Cartesian table of two independent masks.
        setup = eq.prefix
        size = f"(1 << {self.width})"
        key = self.masks[0]
        if len(self.masks) == 2:
            setup += f"""
            // 各要素がどちらの集合に属するか、未使用かを 3 進数で表す。
            vector<int> n2_base({size});
            int n2_states=1;
            for(int n2_bit=0;n2_bit<{self.width};++n2_bit)n2_states*=3;
            for(int n2_bit=1;n2_bit<{size};++n2_bit)n2_base[n2_bit]=n2_base[n2_bit>>1]*3+(n2_bit&1);
            """
            key = f"n2_base[{key}] + 2*n2_base[{self.masks[1]}]"
            size = "n2_states"
        if self.ordered:
            key = f"{self.axes[0].key}*{size}+{key}"
            limit = cpp(eq.initial[eq.keys.index(self.axes[0].key)])
            size += f"*({limit}+1)"
        else:
            for a in self.axes:
                key = f"({key})*{a.count}+{a.coordinate}"
                size += f"*{a.count}"
        storage = "signed char" if typ == "bool" else typ
        sentinel = typ == "bool" and not self.ordered
        table = f"vector<{storage}> n2_dp({size}{', -1' if sentinel else ''});"
        if self.ordered:
            mask, budget = self.masks[0], self.axes[0]
            run = f"""
            // すべての遷移先で残量が減るため、残量の小さい順に計算する。
            auto n2_next=[&]({params})->{typ}{{return n2_dp[{key}];}};
            auto n2_step=[&]({params})->{typ}{{
                {step}
            }};
            for(int {budget.key}=0;{budget.key}<={limit};++{budget.key})
                for(int {mask}=0;{mask}<(1<<{self.width});++{mask})
                    n2_dp[{key}]=n2_step({args});
            return n2_next({seed});
            """
        else:
            run = f"""
            {"" if sentinel else "vector<unsigned char> n2_seen(n2_dp.size());"}
            // 初期状態から到達する状態だけを計算し、同じ状態の答えを共有する。
            auto n2_visit=[&](auto&& n2_self,{params})->{typ}{{
                int n2_id={key};
                if({"n2_dp[n2_id]!=-1" if sentinel else "n2_seen[n2_id]"}) return n2_dp[n2_id];
                auto n2_store=[&]({typ} value){{
                    {"" if sentinel else "n2_seen[n2_id]=1;"}
                    n2_dp[n2_id]=value;
                    return value;
                }};
                {step}
            }};
            return n2_visit(n2_visit,{seed});
            """
        code = f"Answer solve(const Input& {eq.f.input}){{{setup}\n{table}\n{run}}}"
        # Drop the internal prefix only for identifiers free in the user's equation.
        names = set(re.findall(NAME, code))
        return re.sub(r"\bn2_(\w+)\b", lambda m: m[0] if m[1] in names else m[1], code)

    def observer(self):
        """Execute the original equation using full tuples, without the inferred encoding."""
        eq = self.eq
        f = eq.f
        params = ", ".join(t + " " + k for t, k in f.params)
        args = ", ".join(eq.keys)
        seed = ", ".join(map(cpp, eq.initial))
        types = ", ".join(t for t, _ in f.params)
        prefix, body = without_cache(f)
        if f.history:
            body = body.replace("n2_count ( n2_mask )", "size_t(popcount(unsigned(n2_mask)))")
        return (
            eq.schema.header()
            + f"""
        Answer observe(const Input& {f.input}) {{
            {prefix}
            auto {f.name}=[&](auto&& {f.self_name},{params})->{f.result}{{{body}}};
            map<tuple<{types}>,{f.result}> n2_table;
            int n2_calls=0;
            auto n2_visit=[&](auto&& n2_self,{params})->{f.result}{{
                ++n2_calls;
                auto n2_key=make_tuple({args});
                if(auto it=n2_table.find(n2_key);it!=n2_table.end())return it->second;
                return n2_table[n2_key]={f.name}(n2_self,{args});
            }};
            auto n2_answer=n2_visit(n2_visit,{seed});
            cerr<<n2_calls<<' '<<n2_table.size()<<'\\n';
            return n2_answer;
        }}
        int main() {{
            if(cin.peek()==EOF)return 0;
            print_answer(observe(read_input()));
        }}
        """
        )

    def oracle_caps(self, schema):
        # The oracle still runs the exponential expansion. Estimate the
        # branching factor without assuming short-circuiting will save us.
        _, lengths = self.eq.size(self.width)
        caps = {}
        if self.rank == "decreasing weight":
            caps = {k: max(1, 8 // len(lengths)) for k in lengths}
        elif self.rank == "decreasing budget":
            roots = dict(zip(self.eq.keys, self.eq.initial, strict=True))
            for a in self.axes:
                if a.kind == "budget":
                    depth = int(math.log(1_000_000, max(2, self.n * len(self.eq.edges))))
                    caps[roots[a.key].split(".")[1]] = max(1, depth)
        else:
            caps = {k: 10 for k in lengths}
        return caps


class Observer:
    def __init__(self, model, oracle, compile_unit):
        self.schema = oracle.schema
        self.oracle = oracle
        self.binary = compile_unit(model.observer(), "continuation")
        self.requests = self.expanded = 0

    def evaluate(self, obj):
        text = self.schema.encode(obj)
        result, counts = self.oracle.budget.execute(
            [self.binary], text, self.oracle.timeout, self.oracle.memory, "Probe"
        )
        calls, states = map(int, counts.split())
        self.requests += calls
        self.expanded += states
        return self.schema.answer(result, obj)
