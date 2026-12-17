"""Prove a layer order and bounds on the remaining coordinates of a pure recurrence."""

from dataclasses import dataclass
from math import prod

from continuations import Unsupported, check
from indexed import Plan
from layer_ir import (
    Step,
    bounds,
    constant_prefix,
    contains,
    entry,
    field_ref,
    has_child,
    parse_block,
    tail,
)
from recursive_ir import cpp, literal, number, render


@dataclass(frozen=True)
class Axis:
    key: str
    low: int
    high: int
    kind: str
    left: str
    right: str
    choices: tuple = ()
    divisors: tuple = ()

    @property
    def size(self):
        return self.high - self.low + 1

    def slot(self):
        if self.divisors:
            return f"n2_id_{self.key}.at({self.key})"
        if self.choices:
            return "".join(f"{self.key}=={cpp(e)} ? {i} : " for i, e in enumerate(self.choices[:-1])) + str(
                len(self.choices) - 1
            )
        if self.low == 0:
            return self.key
        return f"({self.key} - ({self.low}))"


def flat(axes, *, write=False):
    offset = "0"
    for a in axes:
        slot = "n2_slot_" + a.key if write and a.choices else a.slot()
        offset = f"({slot})" if offset == "0" else f"({offset} * {a.size} + ({slot}))"
    return offset


def interval(s, f, e):
    if literal(e):
        return (number(e),) * 2
    if e in ("true", "false"):
        return (int(e == "true"),) * 2
    if isinstance(e, str):
        return bounds(field_ref(s, f, e))
    if e[0] == "u!" or e[0] in ("==", "!=", "<", ">", "<=", ">="):
        return 0, 1
    if e[0] == "u-":
        lo, hi = interval(s, f, e[1])
        return -hi, -lo
    if e[0] == "field":
        check(e[1][0] == "at")
        fields = field_ref(s, f, e[1][1]).get("element", {}).get("fields", {})
        check(e[2] in fields)
        return bounds(fields[e[2]])
    if e[0] == "at":
        field = field_ref(s, f, e[1])
        if field["type"] == "string":
            codes = list(map(ord, field["alphabet"]))
            return min(codes), max(codes)
        return bounds(field.get("element", {"type": None}))
    raise Unsupported


def positive(guards, key, dec):
    """Check whether subtracting dec can cross zero from a nonnegative state."""
    for g in guards:
        if g in (
            key,
            (">", key, "0"),
            (">=", key, "1"),
            (">=", key, dec),
            ("u!", ("u!", key)),
        ):
            return True
        if isinstance(dec, tuple) and dec[0] == "u!" and g in (("||", key, dec[1]), ("||", dec[1], key)):
            return True
    return False


def divisor_axis(key, high, moves):
    # Only prime exponents of the observed factors can decrease. Bound the
    # coordinate count without factoring the (possibly very large) initial value.
    factors = set()
    primes = set()
    for e in moves:
        if e == key:
            continue
        check(
            isinstance(e, tuple)
            and e[:2] == ("/", key)
            and isinstance(e[2], tuple)
            and e[2][:2] == ("gcd", key)
        )
        v = number(e[2][2])
        check(1 <= v <= 64)
        factors.add(v)
        for p in range(2, v + 1):
            while v % p == 0:
                primes.add(p)
                v //= p
    size = 1
    for p in primes:
        power, count = p, 1
        while power <= high:
            power *= p
            count += 1
        size *= count
    return Axis(key, 0, size - 1, "divisor", "", "", divisors=tuple(sorted(factors)))


def infer_axis(step, j, seed, pos, depth):
    f, s = step.f, step.schema
    typ, key = f.params[j]
    check(not has_child(seed))
    values = [(e.args[j], e.guards) for e in step.edges]
    lo, hi = interval(s, f, seed)
    if any(contains(e, "gcd") for e, _ in values):
        check(typ in ("int", "long long") and lo > 0 and hi < 2 ** (31 if typ == "int" else 63))
        return divisor_axis(key, hi, [e for e, _ in values])
    if typ == "bool":
        check(0 <= lo <= hi <= 1)
        return Axis(key, 0, 1, "boolean", "0", "1")
    origins = [seed]
    inc = dec = 0
    bounded_decrement = False
    toggle = False
    for e, guards in values:
        if e == key:
            continue
        if e in step.buckets:
            a, b = step.buckets[e]
            lo, hi = min(lo, a), max(hi, b)
            continue
        if isinstance(e, tuple) and e[:2] == ("^", key) and interval(s, f, e[2]) == (0, 1):
            check(0 <= lo <= hi <= 1 and not inc and not dec)
            lo, hi = 0, 1
            toggle = True
            continue
        if isinstance(e, tuple) and e[0] in ("+", "-") and e[1] == key:
            a, b = interval(s, f, e[2])
            check(a >= 0 and b <= 10**6)
            if e[0] == "+":
                inc = max(inc, b)
            elif b == 1 and positive(guards, key, e[2]):
                bounded_decrement = True
            else:
                dec = max(dec, b)
        else:
            origins.append(e)
            a, b = interval(s, f, e)
            lo, hi = min(lo, a), max(hi, b)
    if toggle:
        check(0 <= lo <= hi <= 1 and not inc and not dec)
    first = step.body[0]
    if inc == 1 and not dec and not bounded_decrement and first[0] == "if" and isinstance(first[1], tuple):
        test = first[1]
        if (
            test[:2] == ("==", key)
            and literal(test[2])
            and hi <= number(test[2])
            and len(first[2]) == 1
            and first[2][0][0] == "return"
            and not has_child(first[2][0][1])
        ):
            hi = number(test[2])
            inc = 0
    if bounded_decrement:
        check(lo >= 0 and dec == 0)
        lo = 0
    if (
        hi - lo > depth
        and all(isinstance(e, tuple) and e[0] == "at" and e[2] == pos for e in origins[1:])
        and len(origins) > 1
        and not inc
        and not dec
    ):
        # A key reset to one of the current input columns never needs the full value domain.
        check(
            all(e in origins[1:] for e, _ in values)
            and len(origins) <= 17
            and typ == "int"
            and -(2**31) <= lo <= hi < 2**31
        )
        return Axis(
            key,
            0,
            len(origins) - 2,
            "previous column",
            "0",
            str(len(origins) - 2),
            tuple(origins[1:]),
        )
    check(-(2**30) <= lo - dec * depth <= hi + inc * depth < 2**30)
    left = str(lo) if not dec else f"{lo} - n2_depth * {dec}"
    right = str(hi) if not inc else f"{hi} + n2_depth * {inc}"
    if (
        lo >= 0
        and dec == 1
        and step.body[0][:2] == ("if", ("<", key, "0"))
        and len(step.body[0][2]) == 1
        and step.body[0][2][0][0] == "return"
    ):
        left = "-1"
        dec = 0
        lo = -1
    return Axis(
        key,
        lo - dec * depth,
        hi + inc * depth,
        "affine" if inc or dec else "finite",
        left,
        right,
    )


@dataclass(frozen=True)
class Layers:
    f: object
    step: object
    layer: int
    initial: tuple
    finish: str
    end: str
    direction: int
    depth: int
    axes: tuple
    prelude: str = ""
    extra_cost: int = 0
    extra_bytes: int = 0
    transform: str = ""

    def describe(self):
        return {
            "topology": "layered-recurrence",
            "rank": cpp(self.initial[self.layer]) + " → " + self.end,
            "state": [{"name": a.key, "kind": a.kind, "lower": a.low, "upper": a.high} for a in self.axes],
            "transitions": len(self.step.edges),
            "rewrite": self.transform,
        }

    def plan(self, schema):
        width = prod(a.size for a in self.axes)
        visits = (self.depth + 1) * width
        for axis in self.axes:
            if (
                axis.kind == "affine"
                and axis.low <= 0
                and axis.high >= 0
                and axis.left.startswith("0 -")
                and axis.right.startswith("0 +")
            ):
                visits = (self.depth + 1) * (axis.size + 1) // 2 * (width // axis.size)
                break
        return Plan(
            "rolling-recurrence",
            "O(layers × states × work per step)",
            visits * (1 + len(self.step.edges)) + self.extra_cost,
            2 * width,
            schema.input_bytes() + self.extra_bytes + (32 if self.f.result == "long double" else 16) * width,
            self.f.result,
            ("one layer per recursive call",),
        )

    def cpp(self):
        f = self.f
        pos = f.params[self.layer][1]
        params = ", ".join(t + " " + k for t, k in f.params)
        args = ", ".join(k for t, k in f.params)
        width = prod(a.size for a in self.axes)
        start = cpp(self.initial[self.layer])
        sign = "-" if self.direction == 1 else "+"
        begin = []
        closure = ""
        storage = str(width)
        for a in self.axes:
            if a.divisors:
                k = a.key
                if len(self.axes) == 1:
                    storage = f"n2_domain_{k}.size()"
                seed = cpp(self.initial[self.step.keys.index(k)])
                closure += f"""
                // 到達できる約数を列挙し、連続した添字を割り当てる。
                vector<long long> n2_domain_{k}{{{seed}}};
                map<long long,int> n2_id_{k}{{{{{seed},0}}}};
                for(size_t i=0;i<n2_domain_{k}.size();++i){{
                    auto v=n2_domain_{k}[i];
                    for(int t:{{{",".join(map(str, a.divisors))}}}){{
                        auto u=v/gcd(v,t);
                        if(n2_id_{k}.emplace(u,n2_domain_{k}.size()).second)n2_domain_{k}.push_back(u);
                    }}
                }}"""
                begin.append(f"for(auto {k}:n2_domain_{k}){{")
            elif a.choices:
                seed = cpp(self.initial[self.step.keys.index(a.key)])
                # On row zero only the seed exists. Read no column before index zero.
                prev = ", ".join(cpp(("at", e[1], ("-", pos, "1"))) for e in a.choices)
                begin.append(f"""array<int,{a.size}> n2_values_{a.key}{{}};
                if ({pos}) n2_values_{a.key}={{{prev}}}; else n2_values_{a.key}[0]={seed};
                for(int n2_slot_{a.key}=0;n2_slot_{a.key}<({pos}?{a.size}:1);++n2_slot_{a.key}){{
                int {a.key}=n2_values_{a.key}[n2_slot_{a.key}];""")
            elif a.kind == "cursor":
                begin.append(f"for(int {a.key}={a.right}; {a.key}>=0; --{a.key}){{")
            else:
                begin.append(f"for(int {a.key}={a.left}; {a.key}<={a.right}; ++{a.key}){{")
        # The lookup in row i+1 decodes values using the columns of row i.
        # Keep the reader outside the per-state loop to avoid parameter shadowing.
        cursor = any(a.kind == "cursor" for a in self.axes)
        outer = "n2_outer" if cursor else ""
        child_params = ", ".join(t + " " + (k if k != pos else outer) for t, k in f.params)
        row = f"(n2_outer == {pos} ? n2_row : n2_next_row)" if cursor else "n2_next_row"
        inner = "\n".join(render(self.step.body, tuple(range(len(f.params))), False))
        end_index = flat(self.axes)
        write = flat(self.axes, write=True)
        initial_slot = "0"
        for a in self.axes:
            value = cpp(self.initial[self.step.keys.index(a.key)])
            slot = "0" if a.choices or a.divisors else (value if not a.low else f"({value} - ({a.low}))")
            initial_slot = slot if initial_slot == "0" else f"({initial_slot} * {a.size} + {slot})"
        depth_expr = (
            f"int n2_depth=({pos} - ({start}))*({self.direction});"
            if any("n2_depth" in a.left + a.right for a in self.axes)
            else ""
        )
        return f"""
        Answer solve(const Input& {f.input}) {{
            {f.prefix}
            {self.prelude}
            {closure}
            // 再帰の終了位置から逆順に、隣り合う 2 層だけを保持する。
            vector<{f.result}> n2_row({storage}), n2_next_row({storage});
            for (int {pos}={self.end}; ; {pos}{sign}=1) {{
                {depth_expr}
                auto n2_next=[&]({child_params})->{f.result}{{
                    return {row}[{end_index}];
                }};
                // 子の呼び出しを計算済みの行の参照に置き換える。
                auto n2_value=[&]({params}) -> {f.result} {{
                    {inner}
                }};
                {" ".join(begin)}
                n2_row[{write}]=n2_value({args});
                {"}" * len(begin)}
                n2_row.swap(n2_next_row);
                if({pos}=={start})break;
            }}
            {f.result} n2_answer=n2_next_row[{initial_slot}];
            {self.finish}
        }}
        """


def rank(step, initial):
    f = step.f
    for j, (typ, key) in enumerate(f.params):
        if typ != "int":
            continue
        for direction, op in [(1, "+"), (-1, "-")]:
            if not all(e.args[j] == (op, key, "1") for e in step.edges):
                continue
            begin = initial[j]
            for node in step.body:
                if (
                    node[0] != "if"
                    or len(node[2]) != 1
                    or node[2][0][0] != "return"
                    or has_child(node[2][0][1])
                ):
                    break
                check(not has_child(node[1]))
                cond = node[1]
                if cond == ("u!", key):
                    cond = ("==", key, "0")
                if not (
                    isinstance(cond, tuple)
                    and cond[:2] in (("==", key), (">=" if direction == 1 else "<=", key))
                ):
                    continue
                end = cond[2]
                adjusted = isinstance(end, tuple) and end[0] == "-" and literal(end[2])
                bound = end[1] if adjusted else end
                correction = number(end[2]) if adjusted else 0
                check(isinstance(bound, str))
                lo, hi = interval(step.schema, f, bound)
                a, b = interval(step.schema, f, begin)
                if direction == 1:
                    check(0 <= a <= b <= lo - correction and hi < 2**30)
                    depth = hi - correction - a
                else:
                    check(0 <= lo <= hi <= a <= b < 2**30 and not adjusted)
                    depth = b - lo
                if not correction:
                    check(not contains(step.body[: step.body.index(node) + 1], "at"))
                return j, cpp(end), direction, depth, bound
    raise Unsupported


def cursors(step, initial, finish):
    """Prove that every edge advances a nonempty subset of bounded input cursors."""
    f = step.f
    check(len(initial) >= 2 and all(v == "0" for v in initial))
    check(all(t == "int" for t, _ in f.params) and not step.buckets)
    limits = {}
    for arr, key, guards in step.accesses:
        spec = field_ref(step.schema, f, arr)
        check(key in step.keys and spec["type"] in ("array", "string") and not spec.get("offset"))
        end = f.input + "." + spec["length"]
        check(limits.setdefault(key, end) == end and ("<", key, end) in guards)
    check(set(limits) == set(step.keys))
    for edge in step.edges:
        check(edge.args != step.keys)
        for key, value in zip(step.keys, edge.args, strict=True):
            if value != key:
                check(value == ("+", key, "1") and ("<", key, limits[key]) in edge.guards)
    axes = []
    for key in step.keys:
        lo, hi = interval(step.schema, f, limits[key])
        check(0 <= lo <= hi < 2**30)
        axes.append(Axis(key, 0, hi, "cursor", "0", limits[key]))
    # Roll the longest dimension. All other coordinates decrease within the row.
    j = max(range(len(axes)), key=lambda i: axes[i].size)
    outer = axes.pop(j)
    return Layers(
        f, step, j, initial, finish, outer.right, 1, outer.high, tuple(axes), transform="monotone cursors"
    )


def layered(schema, source):
    f = entry(schema, source)
    from layer_ir import uncached
    from layer_rules import index_scan, range_plan

    if schema.kind == "real":
        check(not f.prefix and len(f.params) > 1)
    if len(f.params) == 1 and " / " in f.body and not f.prefix.startswith(("array ", "string ", "auto ")):
        from division import division

        return division(schema, f)
    f = uncached(f)
    if f.prefix.startswith(("array ", "string ", "auto ")):
        from frontier import frontier

        return frontier(schema, f)
    constants = constant_prefix(f)
    initial, finish = tail(f)
    check(all(isinstance(e, str) for e in initial))
    body = parse_block(f.body, f)
    starts = set()
    if any(stmt[0] == "range" for stmt in body):
        if schema.kind == "modular":
            return range_plan(schema, f, body, initial, finish)
        if len(f.params) == 2 and any(node[0] == "range" and not literal(node[3][-1]) for node in body):
            from layer_rules import extrema_plan

            return extrema_plan(schema, f, body, initial, finish)
        expanded = []
        for stmt in body:
            if stmt[0] == "range":
                _, var, lo, test, inner = stmt
                check(isinstance(test, tuple) and test[:2] == ("<=", var) and number(test[2]) < 16)
                if literal(lo):
                    start = number(lo)
                else:
                    check(lo in {key for _, key in f.params})
                    start = 0
                    starts.add(lo)
                    inner = (("if", (">=", var, lo), inner),)
                check(start <= number(test[2]))
                stmt = (
                    "each",
                    var,
                    tuple(map(str, range(start, number(test[2]) + 1))),
                    inner,
                )
            expanded.append(stmt)
        body = tuple(expanded)
    body, pre, transform, space, work = index_scan(schema, f, body)
    step = Step(schema, f, constants, body)
    check(step.edges)
    try:
        j, end, direction, depth, bound = rank(step, initial)
    except Unsupported:
        check(not pre and not starts)
        return cursors(step, initial, finish)
    for arr, index in step.reads:
        if arr.startswith('"'):
            check(
                step.body[0][:2] == ("if", ("==", index, str(len(arr) - 2)))
                and index in step.keys
                and index != step.keys[j]
            )
            continue
        field = field_ref(schema, f, arr)
        check(index == step.keys[j] and field["type"] in ("array", "string") and not field.get("offset"))
        length = bound if direction == 1 else initial[j]
        check(f.input + "." + field["length"] == length)
        check(direction == 1)
    axes = tuple(infer_axis(step, k, v, step.keys[j], depth) for k, v in enumerate(initial) if k != j)
    for a in axes:
        if a.divisors:
            work += a.size * len(a.divisors)
            space += 96 * a.size
            transform = "divisor closure"
    if any(a.choices for a in axes):
        check(direction == 1 and initial[j] == "0")
    check(
        all(
            key == step.keys[j] or any(a.key == key and a.low >= 0 and not a.choices for a in axes)
            for key in starts
        )
    )
    for arr, index in step.reads:
        if arr.startswith('"'):
            check(any(a.key == index and 0 <= a.low <= a.high <= len(arr) - 2 for a in axes))
    for stmt in body:
        if stmt[0] == "bucket":
            a = next((a for a in axes if a.key == stmt[2]), None)
            check(a and (a.low, a.high) == stmt[3])
            work *= 1 + 2 * depth * prod(b.size for b in axes if b != a) * len(step.edges)
    return Layers(
        f,
        step,
        j,
        initial,
        finish,
        end,
        direction,
        depth,
        axes,
        pre,
        work,
        space,
        transform,
    )


def detect(schema, source):
    try:
        return layered(schema, source)
    except (Unsupported, RecursionError):
        return None
