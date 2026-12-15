"""Close over mutations that are live across a recursive call.

There are two proofs of sufficiency: earlier cells outside a read window
cannot be read again, or a missing coordinate follows from conservation.
"""

import re
from dataclasses import dataclass
from math import isqrt

from continuations import NAME, check
from indexed import Plan
from layer_ir import bounds, field_ref, parse_block, tail
from layer_rules import one
from recursive_ir import cpp, literal, number


@dataclass(frozen=True)
class Frontier:
    f: object
    rule: str
    live: str
    cells: int
    work: int
    code: str
    projection: str

    def plan(self, schema):
        return Plan(
            self.rule,
            "O(layers × reachable frontier states × choices × guard cost)",
            self.work,
            2 * self.cells,
            schema.input_bytes() + 40 * self.cells + 4096,
            self.f.result,
            ("only the recorded part of the capture is read by descendants",),
        )

    def describe(self):
        return {"topology": "captured state", "state": self.live, "rewrite": self.rule}

    def cpp(self):
        return f"Answer solve(const Input& {self.f.input}){{\n{self.code}\n}}"


def conjunction(e):
    if isinstance(e, tuple) and e[0] == "&&":
        yield from conjunction(e[1])
        yield from conjunction(e[2])
    else:
        yield e


def power(base, n):
    check(0 <= n <= 30 and 1 < base <= 32)
    v = base**n
    check(v < 2**30)
    return v


def frontier(s, f):
    check(len(f.params) == 1 and f.params[0][0] == "int")
    i = f.params[0][1]
    initial, finish = tail(f)
    check(initial == ("0",))
    body = parse_block(f.body, f)
    check(len(body) in (4, 5) and body[0][0] == "if")
    _, test, block = body[0]
    check(isinstance(test, tuple) and test[:2] == ("==", i))
    base = one(block)
    check(base[0] == "return")
    if f.prefix.startswith("array "):
        return conserved(s, f, i, test[2], base[1], body, finish)
    check(s.kind == "modular" and base[1] == "1" and finish == "return n2_answer;")
    cap = re.fullmatch(rf"(?:auto|string) ({NAME}) = {f.input} \. ({NAME}) ;", f.prefix)
    check(cap)
    buf, col = cap.groups()
    src = f.input + "." + col
    field = field_ref(s, f, src)
    init, loop, ret = body[-3:]
    mod = s.output["modulus"]
    check(init[:2] == ("let", "long long") and init[3] == "0" and f.result == "long long")
    check(ret == ("return", ("%", init[2], str(mod))))
    check(loop[0] in ("chars", "char_range"))
    v = loop[1]
    if loop[0] == "chars":
        values = [number(x) for x in loop[2]]
    else:
        check(isinstance(loop[3], tuple) and loop[3][:2] == ("<=", v))
        a, b = number(loop[2]), number(loop[3][2])
        check(a <= b < 127)
        values = list(range(a, b + 1))
    check(len(set(values)) == len(values) and all(0 <= x < 127 for x in values))
    branch = one(loop[-1])
    check(branch[0] == "if")
    guard, ops = branch[1:]
    check(len(ops) >= 2 and ops[0][0] == "store" and ops[0][1] == "=" and ops[0][3] == v)
    check(len({v, buf, i, init[2], f.input}) == 5)
    add = ("write", "+=", init[2], ("child", ("+", i, "1")))
    if len(body) == 4:
        check(field["type"] == "string" and not field.get("offset"))
        length = test[2]
        check(length == f.input + "." + field["length"])
        n = s.fields[field["length"]]["max"]
        check(ops[0][2] == ("at", buf, i))
        local = cell_guard(guard, ("at", src, i), v)
        gate, width, limit, projection = window(s, f, ops[1:], add, i, buf, v)
        setup = f"int n2_steps={length},n2_width={width};"
        read = f"char n2_cell={src}[{i}];"
        live = power(len(values), limit)
        work = n * live * len(values) * (limit + 2)
    else:
        check(
            field.get("element", {}).get("type") == "string"
            and not field.get("offset")
            and not field["element"].get("offset")
        )
        h, w = field["length"], field["element"]["length"]
        height, width = f.input + "." + h, f.input + "." + w
        check(h != w and test[2] == ("*", height, width))
        pair = body[1]
        check(pair[0] == "pair")
        _, r, div, c, rem = pair
        check(
            div == ("/", i, width)
            and rem == ("%", i, width)
            and len({r, c, v, i, buf, init[2], f.input}) == 7
        )
        check(ops[0][2] == ("at", ("at", buf, r), c) and ops[1:] == (add,))
        local, gate, distinct = neighbors(guard, r, c, src, buf, v)
        # Equality constraints on both axes are invariant under transpose.
        a, b = s.fields[h], s.fields[w]
        check(min(a["min"], b["min"]) >= 1)
        n = a["max"] * b["max"]
        for dims, cap in s.domain.bounds.products.items():
            if set(dims) == {h, w}:
                n = min(n, cap)
        limit = min(a["max"], b["max"], isqrt(n))
        check(n < 2**30)
        setup = f"""int n2_steps={height}*{width},n2_width=min({height},{width});
        bool n2_transpose={width}>{height};"""
        read = f"""int {r}={i}/n2_width,{c}={i}%n2_width;
        char n2_cell=n2_transpose?{src}[{c}][{r}]:{src}[{r}][{c}];"""
        # A cut crosses at most two horizontally constrained intervals.
        q = len(values)
        live = power(q, limit)
        if distinct:
            live = min(live, q * q * (q - 1) ** max(0, limit - 2))
        work = n * live * q * 3
        projection = f"[&](){{string n2_s;for(int n2_j=max(0,{i}-{width});n2_j<{i};++n2_j)n2_s+={buf}[n2_j/{width}][n2_j%{width}];return n2_s;}}()"
    q = len(values)
    cells = power(q, limit)
    alphabet = ",".join(map(str, values))
    code = f"""
    {setup}
    // 最後の n2_width 個の記号を基数 {q} で符号化する。
    constexpr array<char,{q}> n2_chars={{{alphabet}}};
    int n2_size=1;
    for(int n2_j=0;n2_j<n2_width;++n2_j)n2_size*={q};
    vector<int> n2_dp(n2_size,-1),n2_next(n2_size,-1),n2_active{{0}},n2_new;
    n2_dp[0]=1;
    for(int {i}=0;{i}<n2_steps;++{i}){{
        {read}
        n2_new.clear();
        for(int n2_key:n2_active){{
            auto n2_prev=[&](int d){{
                int n2_x=n2_key;
                while(--d>0)n2_x/={q};
                return n2_chars[n2_x%{q}];
            }};
            for(int n2_t=0;n2_t<{q};++n2_t){{
                char {v}=n2_chars[n2_t];
                if(!({local})) continue;
                {gate}
                int n2_id=(1LL*n2_key*{q}+n2_t)%n2_size;
                auto& n2_val=n2_next[n2_id];
                if(n2_val<0){{n2_val=0;n2_new.push_back(n2_id);}}
                n2_val=(n2_val+0LL+n2_dp[n2_key])%{mod};
            }}
            n2_dp[n2_key]=-1;
        }}
        // 未到達と、到達したが剰余が 0 の場合を区別する。
        n2_dp.swap(n2_next);
        n2_active.swap(n2_new);
    }}
    long long n2_answer=0;
    for(int n2_key:n2_active)n2_answer+=n2_dp[n2_key];
    return n2_answer%{mod};
    """
    return Frontier(
        f,
        "live-suffix",
        f"{buf}: at most {limit} symbols",
        cells,
        work,
        code,
        projection,
    )


def cell_guard(e, cell, v):
    check(isinstance(e, tuple) and len(e) == 3)
    if e[0] in ("||", "&&"):
        return f"({cell_guard(e[1], cell, v)} {e[0]} {cell_guard(e[2], cell, v)})"
    check(e[0] in ("==", "!=") and e[1] == cell and (literal(e[2]) or e[2] == v))
    return f"n2_cell {e[0]} {e[2]}"


def neighbors(guard, r, c, src, buf, v):
    parts = list(conjunction(guard))
    check(len(parts) == 3)
    for op in ("!=", "=="):
        up = ("||", ("u!", r), (op, ("at", ("at", buf, ("-", r, "1")), c), v))
        left = ("||", ("u!", c), (op, ("at", ("at", buf, r), ("-", c, "1")), v))
        if up in parts and left in parts:
            break
    else:
        check(False)
    parts.remove(up)
    parts.remove(left)
    local = cell_guard(one(parts), ("at", ("at", src, r), c), v)
    return (
        local,
        f"if(!((!{r} || n2_prev(n2_width){op}{v}) && (!{c} || n2_prev(1){op}{v}))) continue;",
        op == "!=",
    )


def window(s, f, ops, add, i, buf, v):
    """Bound both forward and reverse iterators of a finite comparison window."""
    check(len(ops) == 3)
    init, loop, end = ops
    check(init[:2] == ("let", "bool") and loop[0] == "range" and loop[2] == "0")
    ok = init[2]
    j = loop[1]
    check(len({ok, j, i, v, buf, f.input}) == 6)
    guard = init[3]
    check(isinstance(guard, tuple) and guard[:2] == ("<", ("+", i, "1")))
    span = guard[2]
    low, high = (number(span),) * 2 if literal(span) else bounds(field_ref(s, f, span))
    check(1 <= low <= high <= 31)
    check(loop[3] == ("&&", ("u!", ok), ("<", j, span)))
    update = one(loop[4])
    check(update[:3] == ("write", "|=", ok) and end == ("if", ok, (add,)))

    def access(expr):
        if expr == ("at", buf, ("-", i, j)):
            return f"n2_at({j})"
        if expr == ("at", buf, ("+", ("-", ("+", i, "1"), span), j)):
            return f"n2_at({span}-1-{j})"
        if expr == v or literal(expr):
            return expr
        check(isinstance(expr, tuple) and expr[0] in ("==", "!=", "<", ">", "&&", "||"))
        return f"({access(expr[1])} {expr[0]} {access(expr[2])})"

    code = f"""auto n2_at=[&](int d){{return d?n2_prev(d):{v};}};
    bool {ok}={cpp(guard)};
    for(int {j}=0;!{ok}&&{j}<{span};++{j}){ok}|={access(update[3])};
    if(!{ok})continue;"""
    return (
        code,
        f"{span}-1",
        high - 1,
        f"{buf}.substr(max(0,{i}-{span}+1),min({i},{span}-1))",
    )


def conserved(s, f, i, n, base, body, finish):
    """A reversible assignment of one weight to one bucket preserves the prefix total."""
    mat = re.fullmatch(rf"array < int , (\d+) > ({NAME}) \{{ \}} ;", f.prefix)
    check(mat and len(body) == 4 and f.result == "int")
    d, buf = int(mat[1]), mat[2]
    check(2 <= d <= 8 and isinstance(base, tuple) and base[0] == "?:" and base[2] == "0")
    inf = number(base[3])
    check(inf < 2**30)
    groups = list(range(d))
    for cond in conjunction(base[1]):
        check(isinstance(cond, tuple) and cond[0] == "==")

        def slot(x):
            check(isinstance(x, tuple) and x[:2] == ("at", buf) and number(x[2]) < d)
            return number(x[2])

        a, b = groups[slot(cond[1])], groups[slot(cond[2])]
        groups = [a if v == b else v for v in groups]
    check(len(set(groups)) == 1)
    init, loop, ret = body[1:]
    check(init[:2] == ("let", "int") and init[3] == str(inf) and ret == ("return", init[2]))
    z = init[2]
    check(loop[0] == "range" and loop[2] == "0" and loop[3] == ("<", loop[1], str(d)) and len(loop[4]) == 3)
    j = loop[1]
    check(len({buf, i, z, j, f.input}) == 5)
    push, relax, pop = loop[4]
    check(push[:3] == ("store", "+=", ("at", buf, j)) and pop == ("store", "-=", push[2], push[3]))
    weight = push[3]
    check(
        isinstance(weight, tuple)
        and weight[0] == "field"
        and isinstance(weight[1], tuple)
        and weight[1][0] == "at"
        and weight[1][2] == i
    )
    col = weight[1][1]
    a = field_ref(s, f, col)
    check(a["type"] == "array" and n == f.input + "." + a["length"] and not a.get("offset"))
    fields = a["element"].get("fields", {})
    check(weight[2] in fields)
    low, high = bounds(fields[weight[2]])
    check(low >= 0)
    check(relax[:3] == ("write", "=", z))
    e = relax[3]
    check(isinstance(e, tuple) and e[:2] == ("min", z))
    plus = e[2]
    check(isinstance(plus, tuple) and plus[0] == "+" and plus[2] == ("child", ("+", i, "1")))
    cost = plus[1]
    check(isinstance(cost, tuple) and cost[0] in ("!=", "==", "<", ">"))
    for x in cost[1:]:
        check(
            x in (j, ("+", j, "1"))
            or literal(x)
            or isinstance(x, tuple)
            and x[:2] == ("field", weight[1])
            and x[2] in fields
        )
    count = s.fields[a["length"]]["max"]
    cap = count * high
    for rule in s.domain.constraints:
        if (
            rule["kind"] == "column_cap"
            and rule["array"] == col.split(".")[1]
            and weight[2] in rule["members"]
        ):
            cap = min(cap, rule["max"])
    size = (cap // d + 1) ** (d - 1)
    check(cap < 2**30 and size < 2**30 and count < inf)
    code = f"""
    int n2_total=0;
    for(auto& n2_row:{col})n2_total+=n2_row.{weight[2]};
    auto n2_run=[&](){{
        if(n2_total%{d})return {inf};
        int n2_goal=n2_total/{d},n2_size=1;
        array<int,{d}> n2_stride{{}};
        for(int n2_k=0;n2_k<{d - 1};++n2_k){{
            n2_stride[n2_k]=n2_size;
            n2_size*=n2_goal+1;
        }}
        // 最後のグループの和は、処理した重みの合計から復元する。
        vector<int> n2_dp(n2_size,{inf}),n2_next(n2_size,{inf});
        int n2_used=0;
        n2_dp[0]=0;
        for(int {i}=0;{i}<{n};++{i}){{
            int n2_w={cpp(weight)};
            fill(n2_next.begin(),n2_next.end(),{inf});
            for(int n2_id=0;n2_id<n2_size;++n2_id){{
                if(n2_dp[n2_id]=={inf})continue;
                array<int,{d}> n2_sum{{}};
                n2_sum.back()=n2_used;
                for(int n2_k=0;n2_k<{d - 1};++n2_k){{
                    n2_sum[n2_k]=n2_id/n2_stride[n2_k]%(n2_goal+1);
                    n2_sum.back()-=n2_sum[n2_k];
                }}
                for(int {j}=0;{j}<{d};++{j}){{
                    if(n2_sum[{j}]+n2_w>n2_goal)continue;
                    int& n2_v=n2_next[n2_id+n2_stride[{j}]*n2_w];
                    n2_v=min(n2_v,n2_dp[n2_id]+({cpp(cost)}));
                }}
            }}
            n2_used+=n2_w;
            n2_dp.swap(n2_next);
        }}
        return n2_dp.back();
    }};
    int n2_answer=n2_run();
    {finish}
    """
    projection = "make_tuple(" + ",".join(f"{buf}[{k}]" for k in range(d - 1)) + ")"
    return Frontier(
        f,
        "conserved-sum",
        f"{buf}: {d - 1} of {d} sums",
        size,
        count * size * (2 * d + 1),
        code,
        projection,
    )


def observe_projection(model, schema, oracle, compile_unit, seed):
    """Try to refute both the position-only key and the inferred key on full call trees."""
    from random import Random

    from contract import Failure

    f = model.f
    i = f.params[0][1]
    body = f.body.replace("| =", "|=")
    unit = (
        schema.header()
        + f"""
    int main(){{
        if(cin.peek()==EOF)return 0;
        const auto {f.input}=read_input();
        {f.prefix}
        int {i}=0;
        using Key=pair<int,decltype({model.projection})>;
        using Trace=pair<{f.result},vector<Key>>;
        map<Key,Trace> n2_seen;
        vector<vector<Key>> n2_stack(1);
        map<int,{f.result}> n2_weak;
        int n2_calls=0;
        bool n2_bad=false,n2_coarse=false;
        auto {f.name}=[&](auto&& {f.self_name}, int {i})->{f.result}{{{body}}};
        auto n2_probe=[&](auto&& n2_self,int {i})->{f.result}{{
            if(++n2_calls>50000)return 0;
            Key n2_key={{{i},{model.projection}}};
            n2_stack.back().push_back(n2_key);
            n2_stack.emplace_back();
            auto n2_v={f.name}(n2_self,{i});
            Trace n2_trace={{n2_v,move(n2_stack.back())}};
            n2_stack.pop_back();
            n2_bad|=n2_seen.emplace(n2_key,n2_trace).first->second!=n2_trace;
            n2_coarse|=n2_weak.emplace({i},n2_v).first->second!=n2_v;
            return n2_v;
        }};
        n2_probe(n2_probe,0);
        cout<<n2_calls<<" "<<n2_bad<<" "<<n2_coarse;
    }}
    """
    )
    binary = compile_unit(unit, "continuation")
    rng = Random(seed ^ 0xAFFE)
    calls = checked = 0
    example = None
    probes = set()
    for trial in range(12):
        x = schema.draw(rng, trial, size=2 + trial % 5)
        text = schema.encode(x)
        probes.add(text)
        raw, _ = oracle.budget.execute([binary], text, oracle.timeout, oracle.memory, "Probe")
        count, bad, coarse = map(int, raw.split())
        if count > 50000:
            continue
        if bad:
            raise Failure(
                "VerificationFailed",
                "different continuation values share the inferred state",
            )
        if coarse and example is None:
            example = text
        checked += 1
        calls += count
    if not checked:
        raise Failure("InsufficientObservations", "no complete continuation trace")
    return {
        "calls": calls,
        "inputs": checked,
        "position_only_counterexample": example,
    }, probes
