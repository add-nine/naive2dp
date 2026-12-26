"""Use the distance of permutation reads to find a history key for assignment reductions."""

from dataclasses import dataclass
from itertools import permutations
from math import factorial

from choice_ir import bounds, cpp, op, subst, uses, value, walk
from choice_source import call, ident, nodes, one, part, statements, text, unwrap
from continuations import check
from flow_ir import Domain
from flow_loops import reduction
from flow_plan import Layer, invariant, limit, machine, safe_items
from flow_source import complement, declarations


@dataclass(frozen=True)
class Assignment:
    length: str
    base: int
    fixed: int
    start: int
    test: object
    cost: object
    how: str
    initial: object
    edges: tuple = ()
    accept: tuple = ()

    def evaluate(self, x, mod):
        n = x[self.length]
        seq = tuple(range(self.base, self.base + n))
        result = value(self.initial, x, {})
        graph = set()
        if self.edges:
            key, directions = self.edges
            for row in x[key]:
                for a, b in directions:
                    graph.add((row[a], row[b]))
        for p in permutations(seq[self.fixed :]):
            path = seq[: self.fixed] + p
            score = 0
            for i in range(self.start, n):
                env = {
                    "i": i,
                    "last": path[i - 1],
                    "next_value": path[i],
                    "linked": int((path[i - 1], path[i]) in graph),
                }
                if not value(self.test, x, env):
                    break
                score += value(self.cost, x, env)
            else:
                if not all(value(g, x, {"score": score}) for g in self.accept):
                    continue
                if self.how == "count":
                    result += 1
                else:
                    result = (min if self.how == "min" else max)(result, score)
        return result % mod if mod else result


def matrix(reader, decl, loop):
    check(text(part(decl, "type")) == "bool" and len(nodes(decl)) == 2)
    a = part(decl, "declarator")
    check(text(part(a, "value")).replace(" ", "") == "{}")
    b = part(a, "declarator")
    for _ in range(2):
        check(b.type == "array_declarator" and part(b, "size").type == "number_literal")
        b = part(b, "declarator")
    name = ident(b)
    check(loop.type == "for_range_loop")
    field = reader.field(part(loop, "right"))
    spec = reader.s.fields[field]
    check(spec["type"] == "array" and spec["element"]["type"] == "record")
    cols = spec["element"]["fields"]
    names = list(map(ident, nodes(part(loop, "declarator"))))
    check(len(names) == len(cols) == 2 and len(set(names)) == 2)
    bind = dict(zip(names, cols, strict=True))
    directions = []
    (st,) = statements(part(loop, "body"))
    v = unwrap(st)
    while v.type == "assignment_expression":
        check(text(part(v, "operator")) == "=")
        target = part(v, "left")
        left = part(target, "argument")
        check(ident(part(left, "argument")) == name)
        first, second = (bind[ident(one(part(t, "indices")))] for t in (left, target))
        check(first != second)
        directions.append((first, second))
        v = unwrap(part(v, "right"))
    check(reader.expr(v, {}) == 1 and directions)
    return name, (field, tuple(directions))


def extract(reader):
    reader.stage = "permutation dependencies"
    env = {}
    body = reader.body
    p = None
    adj = ()
    while body[0].type == "declaration":
        decl, *body = body
        ty = text(part(decl, "type")).replace("std::", "").replace(" ", "")
        if ty == "vector<int>":
            check(not p)
            ((_, p, init),) = declarations(decl)
            length = reader.expr(one(init), env)
            check(op(length) == "field")
            fn, args = call(body[0])
            check(
                fn == "iota"
                and len(args) == 3
                and [text(a) for a in args[:2]] == [p + ".begin()", p + ".end()"]
            )
            base = reader.expr(args[2], env)
            check(base in (0, 1))
            body = body[1:]
            reader.arrays[p] = "permutation"
        elif ty == "bool" and part(part(decl, "declarator"), "declarator").type == "array_declarator":
            check(not adj)
            k, adj = matrix(reader, decl, body[0])
            reader.arrays[k] = "graph"
            body = body[1:]
        else:
            reader.add_vars(decl, env)
    check(p and len(body) == 2 and body[0].type == "do_statement")
    fn, args = call(part(body[0], "condition"))
    check(fn == "next_permutation" and len(args) == 2 and text(args[1]) == p + ".end()")
    first = text(args[0]).replace(" ", "")
    check(first in (p + ".begin()", p + ".begin()+1"))
    fixed = int(first.endswith("+1"))
    # Model one permutation as one iteration of an outer loop. Only an
    # associative reduction is allowed to escape.
    from choice_source import returned

    ret = unwrap(returned(body[1]))
    if ret.type == "binary_expression" and text(part(ret, "operator")) == "%":
        check(reader.expr(part(ret, "right"), env) == reader.s.output.get("modulus"))
        ret = unwrap(part(ret, "left"))
    ans = ident(ret)
    initial = env[ans]
    env[ans] = ("acc", ans)
    reader.captured = {ans}
    reader.record(body[0], ans, "init", initial, (), ())
    reader.block(statements(part(body[0], "body")), env, (), ("permutation",))
    reader.record(body[1], "return", "=", ("acc", ans), (), ())
    _, writes, out, how, score = reduction(reader.effects, reader.s)
    init, change = writes
    check(out.loops == init.loops == ("permutation",) and not init.guards)
    check(init.action == "init" and change.target == init.target)
    accept = ()
    if out.guards or score != ("acc", init.target):
        check(how == "count" and init.rhs == 0 and change.action == "+=" and not change.guards)
        accept = tuple(subst(t, {("acc", init.target): "score"}) for t in out.guards)
        if score != 1:
            check(op(score) in ("<", "<=", ">", ">=", "=="))
            accept += (subst(score, {("acc", init.target): "score"}),)
        check(
            accept
            and all(
                op(t) in ("<", "<=", ">", ">=", "==") and t[1] == "score" and invariant(t[2]) for t in accept
            )
        )
    _, dom = change.loops
    check(dom in (Domain(0, length), Domain(1, length)))
    check(1 <= limit(reader.s, length)[0] and reader.s.small_bounds(length[1])[1] <= 9)
    if how == "count" and not accept:
        check(init.rhs == 1 and change.action == "=" and change.rhs == 0 and change.guards)
        test = complement(change.guards)
        cost = 0
    else:
        check(init.rhs == 0 and change.action == "+=" and not change.guards)
        test = 1
        cost = change.rhs
    mapping = {("lookup", "permutation", "u1"): "next_value", "u1": "i"}
    if dom.start:
        mapping[("lookup", "permutation", ("-", "u1", 1))] = "last"

    def lower(e):
        e = subst(e, mapping)
        if adj:
            e = subst(e, {("lookup", ("lookup", "graph", "last"), "next_value"): "linked"})
        check(not any(op(t) in ("lookup", "acc") for t in walk(e)))
        safe_items(e, reader.s, Layer(0, length, 0, "i", ()))
        return e

    return Assignment(
        length[1],
        base,
        fixed,
        dom.start,
        lower(test),
        lower(cost),
        how,
        initial,
        adj,
        accept,
    )


def assignment_table(ir, s):
    n = s.fields[ir.length]["max"]
    check(1 <= n <= 22 and s.kind in ("modular", "int", "int64"))
    mod = s.output.get("modulus")
    check(ir.how == "count" or not mod)
    prev = any(uses(e, k) for e in (ir.cost, ir.test) for k in ("last", "linked"))
    variables = {
        "next_value": (ir.base, n - 1 + ir.base),
        "last": (ir.base, n - 1 + ir.base),
        "linked": (0, 1),
    }
    bounds(ir.test, s, n, variables)
    lo, hi = bounds(ir.cost, s, n, variables)
    bits = 31 if s.kind == "int" else 63
    check(
        (mod or factorial(n) < 1 << bits)
        if ir.how == "count"
        else max(abs(lo), abs(hi)) * n < (1 << bits) - 1
    )
    check(not ir.fixed or ir.start == 1)
    graph = ""
    if ir.edges:
        key, arcs = ir.edges
        graph = f"""bool graph[{n + 1}][{n + 1}]={{}};
        for(const auto& row:x.{key}){{"""
        for a, b in arcs:
            graph += (
                f"""if(0<=row.{a}&&row.{a}<={n}&&0<=row.{b}&&row.{b}<={n})graph[row.{a}][row.{b}]=true;"""
            )
        graph += "}"
    width = n if prev else 1
    cells = width * (1 << n)
    zero = {"min": "LLONG_MAX", "max": "LLONG_MIN", "count": "0"}[ir.how]

    def fold(dest, v):
        if ir.how == "count":
            return f"{dest}+=({v});" + (f"if({dest}>={mod}){dest}-={mod};" if mod else "")
        return f"{dest}={ir.how}<long long>({dest},{v});"

    body = f"""
    Answer solve(const Input& x){{
        int n=x.{ir.length},width={"n" if prev else 1};
        {graph}
        // 使用済み集合と、後続の判定から参照する履歴を添字にする。
        vector<long long> dp((1<<n)*width,{zero});
        dp[{ir.fixed}*width]={int(ir.how == "count")};
        for(int mask={ir.fixed};mask<(1<<n);mask++){{
            int i=__builtin_popcount(mask);
            for(int q=0;q<width;q++){{
                long long cur=dp[mask*width+q],last=q+{ir.base};
                if(cur=={zero})continue;
                for(int j=0;j<n;j++)if(!(mask>>j&1)){{
                    long long next_value=j+{ir.base};
                    {"bool linked=graph[last][next_value];" if ir.edges else ""}
                    if(i>={ir.start}&&!({cpp(ir.test)}))continue;
                    auto& v=dp[(mask|(1<<j))*width+{"j" if prev else "0"}];
                    {fold("v", f"cur+(i>={ir.start}?{cpp(ir.cost)}:0)")}
                }}
            }}
        }}
        long long ans={cpp(ir.initial)};
        for(int q=0;q<width;q++){{
            long long v=dp[((1<<n)-1)*width+q];
            {fold("ans", "v")}
        }}
        return ans;
    }}"""
    return machine(
        s,
        ir,
        "flow-assignment",
        "O(2^N N H)",
        n * cells,
        cells,
        8 * cells,
        ["prefix read distance", "permutation multiplicity"],
        ["使用済み集合", *(["直前の値"] if prev else [])],
        body,
    )


def endpoints(ir, s):
    check(not ir.edges and not ir.fixed and not ir.start and ir.how == "max" and ir.test == 1)
    check(s.kind in ("int", "int64") and op(ir.cost) == "*")
    weight, dist = ir.cost[1:]
    if op(weight) == "abs":
        weight, dist = dist, weight
    check(op(dist) == "abs" and op(dist[1]) == "-" and "next_value" in dist[1][1:])
    center = dist[1][1] if dist[1][2] == "next_value" else dist[1][2]
    n = s.fields[ir.length]["max"]
    check(not any(uses(v, "next_value") or uses(v, "last") for v in (weight, center)))
    a, b = bounds(weight, s, n)
    c, d = bounds(center, s, n)
    check(a >= 0 and max(abs(c), abs(d)) + n + 1 < 2**62)
    check(n * b * (max(abs(c), abs(d)) + n + 1) < 1 << (31 if s.kind == "int" else 63))
    body = f"""
    Answer solve(const Input& x){{
        const int n=x.{ir.length};
        vector<pair<long long,long long>> items;
        for(int i=0;i<n;i++)items.emplace_back({cpp(weight)},{cpp(center)});
        // 最大の重みの割当先を遠い側の端へ交換しても、相手の損失は増分を超えない。
        sort(items.rbegin(),items.rend());
        vector<long long> dp(n+1);
        for(int i=0;i<n;i++){{
            auto [w,p]=items[i];
            // 左側から使った個数が決まれば、右側の残りも決まる。
            for(int j=i;j>=0;j--){{
                long long a=dp[j]+w*abs(p-({ir.base}+j));
                long long b=dp[j]+w*abs(p-({ir.base}+n-1-i+j));
                dp[j+1]=max(dp[j+1],a);dp[j]=b;
            }}
        }}
        return max<long long>({cpp(ir.initial)},*max_element(dp.begin(),dp.end()));
    }}"""
    return machine(
        s,
        ir,
        "flow-ends",
        "O(N²)",
        4 * n * n,
        3 * n,
        48 * n,
        ["nonnegative weights", "Lipschitz exchange", "two interval endpoints"],
        ["左端から使用した個数"],
        body,
    )
