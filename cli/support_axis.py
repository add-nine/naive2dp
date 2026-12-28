"""Bound a numeric register by its last reset and elapsed transitions."""

import re
from dataclasses import dataclass

from continuations import NAME, check
from indexed import Plan
from layer_ir import Step, bounds, contains, field_ref, parse_block, tail
from recursive_ir import cpp, literal, number, render


@dataclass(frozen=True)
class Support:
    f: object
    length: str
    body: tuple
    keys: tuple
    fanout: int
    jump: int
    work: int

    def describe(self):
        return {
            "topology": "layered-recurrence",
            "rank": self.f.params[0][1],
            "state": [self.f.params[1][1]],
            "support": "input-dependent reset + common translation",
            "sites": len(self.keys),
            "translation_bound": self.jump,
        }

    def plan(self, s):
        n = s.fields[self.length]["max"]
        # The last reset occurred at some j<i. At most i-j-1
        # transitions followed it. The seed itself contributes i+1.
        sizes = [i + 1 + len(self.keys) * i * (i + 1) // 2 for i in range(n + 1)]
        visits = sum(min(self.fanout, n - i) * sizes[i] for i in range(n))
        cells = sum(sizes)
        return Plan(
            "reset-support",
            "O(N³ K log N)",
            visits * (self.work + sizes[-1].bit_length()) + cells,
            cells,
            s.input_bytes() + 80 * cells + 2048 * (n + 1) + 65536,
            "int64",
            ("defined arithmetic in the supplied recurrence", "each call strictly advances the cursor"),
        )

    def cpp(self):
        f = self.f
        (_, i), (_, v) = f.params
        init, finish = tail(f)
        body = []
        for stmt in self.body:
            if stmt[0] == "range":
                _, j, a, cond, inner = stmt
                body.append(f"for(int {j}={cpp(a)};{cpp(cond)};++{j}){{")
                body.extend(render(inner, [0, 1], True))
                body.append("}")
            else:
                body.extend(render([stmt], [0, 1], True))
        return f"""
        Answer solve(const Input& {f.input}){{
            {f.prefix}
            // 値の範囲が広くても、直前の代入位置とそこからの更新回数で候補を絞れる。
            vector<map<long long,{f.result}>> n2_rows({f.input}.{self.length}+1);
            auto n2_visit=[&](auto&& n2_self,int {i},long long {v})->{f.result}{{
                auto& n2_row=n2_rows[{i}];
                if(auto n2_it=n2_row.find({v});n2_it!=n2_row.end())return n2_it->second;
                auto n2_store=[&]({f.result} n2_value){{
                    n2_row.emplace({v},n2_value);
                    return n2_value;
                }};
                {" ".join(body)}
            }};
            auto n2_answer=n2_visit(n2_visit,{cpp(init[0])},{cpp(init[1])});
            {finish}
        }}"""


def support_axis(s, f):
    check(
        s.kind == "int64"
        and f.result == "long long"
        and tuple(t for t, k in f.params) == ("int", "long long")
    )
    (_, i), (_, v) = f.params
    initial, _ = tail(f)
    check(initial[0] == "0" and len(initial) == 2 and len(parse_block(f.tail, f)) == 1)
    alias = ""
    if f.prefix:
        match = re.fullmatch(
            rf"auto ({NAME}) = {f.input} \. ({NAME}) ; (?:std :: )?ranges :: sort \( \1 \) ;", f.prefix
        )
        check(match and match[1] not in (i, v, f.input, f.name, f.self_name))
        alias, field = match.groups()
        check(field in s.fields and s.fields[field]["type"] == "array")
    body = parse_block(f.body, f)
    check(
        body[0][0] == "if"
        and len(body[0][2]) == 1
        and body[0][2][0][0] == "return"
        and not contains(body[0], "child")
    )
    cond = body[0][1]
    check(isinstance(cond, tuple) and cond[:2] in (("==", i), (">=", i)))
    n = cond[2]
    lo, hi = bounds(field_ref(s, f, n))
    check(1 <= lo <= hi <= 250)
    loops = [node for node in body if node[0] == "range"]
    check(len(loops) == 1)
    loop = loops[0]
    _, j, start, test, inner = loop
    check(start == i and isinstance(test, tuple) and test[:2] == ("<", j))
    end = test[2]
    cap = hi
    if end != n:
        check(isinstance(end, tuple) and end[0] == "min" and n in end[1:])
        span = end[1] if end[2] == n else end[2]
        check(isinstance(span, tuple) and span[:2] == ("+", i))
        low, cap = bounds(field_ref(s, f, span[2]))
        check(low > 0 and cap + hi < 2**31)
    check(all(t[0] in ("let", "write", "if") for t in inner))
    check(all(t[0] in ("let", "return") for t in body[1:] if t != loop))
    check(not any(contains(t, "child") for t in body if t != loop))

    # Treat immutable locals as aliases only in the dependency analysis.
    def written(block):
        for node in block:
            if node[0] == "write":
                yield node[2]
            if node[0] == "if":
                yield from written(node[2])

    mutable = set(written(inner))
    probe = tuple(
        ("let", "auto", k[2], k[3]) if k[:2] == ("let", "long long") and k[2] not in mutable else k
        for k in inner
    )
    flat = tuple(("bucket", j, i, (), probe) if t == loop else t for t in body)
    step = Step(s, f, {alias, "LLONG_MAX", "LLONG_MIN"}, flat, positive_array=alias or "_")
    check(len(step.edges) == 1)
    args = step.edges[0].args
    check(args[0] == ("+", j, "1") and len(args) == 2)
    arrays = {}
    for name, idx in step.reads:
        spec = s.fields[field] if alias and name == alias else field_ref(s, f, name)
        check(
            spec["type"] == "array"
            and spec["length"] == n.split(".")[1]
            and spec.get("offset", 0) == 0
            and not spec.get("power_of_two")
            and idx in (j, i)
        )
        arrays[name] = bounds(spec["element"])
    check(not any(contains(t, j) or contains(t, "at") for t in body if t != loop))

    # A reset site may depend on the new cursor, never on the old cursor.
    # Min/max selects one operand exactly. Adding a common scalar after
    # such a selection preserves the finite union of translated supports.
    def magnitude(e):
        if literal(e):
            return abs(number(e))
        return max(map(abs, bounds(field_ref(s, f, e))))

    seed = magnitude(initial[1])
    sources = set()

    def inspect(e):
        if e == v:
            return seed
        if isinstance(e, tuple) and e[0] in ("min", "max"):
            return max(inspect(e[1]), inspect(e[2]))
        if isinstance(e, tuple) and e[0] == "at" and e[2] == j:
            sources.add(e)
            return max(map(abs, arrays[e[1]]))
        sources.add(e)
        return magnitude(e)

    update = args[1]
    shift = 0
    if isinstance(update, tuple) and update[0] in ("+", "-"):
        shift = magnitude(update[2])
        update = update[1]
    top = inspect(update)
    check(contains(update, v) and seed < 2**61 and top + hi * shift < 2**61)
    return Support(f, n.split(".")[1], body, tuple(sources), cap, shift, step.work)
