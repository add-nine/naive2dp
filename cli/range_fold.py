"""Compile a normalized sum of recursive calls over a contiguous integer range.

First isolate the common fold and eliminate aliases. Each schedule must show
how the loop index maps to children, the terminal values, and progress.
"""

import re
from dataclasses import dataclass, replace
from math import isqrt, prod

from continuations import NAME, check
from indexed import Plan
from layer_ir import bounds, field_ref, parse_block, replace_names, tail
from layer_rules import one
from recursive_ir import cpp, extract, literal, memo_map, number
from series_product import prime


@dataclass(frozen=True)
class FoldPlan:
    frame: object
    axes: tuple
    schedule: str
    complexity: str
    work: int
    cells: int
    code: str
    mod: int

    def plan(self, s):
        return Plan(
            self.schedule,
            self.complexity,
            self.work,
            self.cells,
            s.input_bytes() + 8 * self.cells + 65536,
            "modint",
            ("invertible divisor",),
        )

    def describe(self):
        return {
            "topology": "layered-recurrence",
            "rewrite": self.schedule,
            "state": self.axes,
            "rank": self.axes[0],
            "operator": "normalized range sum",
        }

    def cpp(self):
        return f"""#include <atcoder/modint>
        Answer solve(const Input& {self.frame.input}){{
            using n2_mint=atcoder::static_modint<{self.mod}>;
            {self.code}
        }}"""


def reciprocal(f, mod):
    """Recognize binary powering with exponent p-2. Never run helper text."""
    helper = re.match(
        rf"auto ({NAME}) = \[ \] \( long long ({NAME}) \) \{{ long long ({NAME}) = 1 ; "
        rf"for \( int ({NAME}) = {mod - 2} ; \4 ; \4 >> = 1 , \2 = \2 \* \2 % {mod} \) "
        rf"if \( \4 & 1 \) \3 = \3 \* \2 % {mod} ; return \3 ; \}} ;",
        f.prefix,
    )
    check(helper and len(set(helper.groups()[1:])) == 3)

    def normalize(t):
        return re.sub(rf"\b{helper[1]} \( ", "n2_inverse ( ", t)

    return replace(f, prefix=normalize(f.prefix[helper.end() :].strip()), body=normalize(f.body))


def array_memo(f):
    """Drop a dense memo only if every lookup and store uses the complete key."""
    if not f.prefix.startswith("vector "):
        return f
    arg = f.input
    dim = rf"{arg} \. {NAME}(?: \+ 1)?"
    pattern = rf"vector < {f.result} > ({NAME}) \( {dim} , - 1 \) ;"
    if len(f.params) == 2:
        pattern = rf"vector ({NAME}) \( {dim} , vector < {f.result} > \( {dim} , - 1 \) \) ;"
    m = re.fullmatch(pattern, f.prefix)
    check(m and len(f.params) <= 2)
    ref = m[1] + "".join(f" [ {v} ]" for _, v in f.params)
    alias = re.search(rf"auto & ({NAME}) = {re.escape(ref)} ; ", f.body)
    key = alias[1] if alias else ref
    guard = (alias[0] if alias else "") + f"if ( {key} != - 1 ) return {key} ;"
    store = f"return {key} = "
    check(f.body.count(guard) == 1 and f.body.count(store) == 1 and f.body.index(guard) < f.body.index(store))
    body = f.body.replace(guard, "").replace(store, "return ")
    for v in (m[1], alias[1]) if alias else (m[1],):
        check(not re.search(rf"\b{v}\b", body + " " + f.tail))
    return replace(f, prefix="", body=body)


@dataclass(frozen=True)
class Sum:
    guards: tuple
    start: int
    stop: object
    var: str
    child: tuple
    bias: object
    divisor: object


def read_sum(f, mod):
    names = {f.input, f.name, f.self_name, *(v for _, v in f.params)}
    aliases = {}

    def bind(name, expr):
        check(name not in names)
        names.add(name)
        aliases[name] = replace_names(expr, aliases)

    def alias(node):
        check(node[0] == "let" and node[1] in ("int", "auto", "long long"))
        bind(node[2], node[3])

    for node in parse_block(f.prefix, f):
        alias(node)
    guards = []
    body = parse_block(f.body, f)
    while body and body[0][0] == "if":
        head, *body = body
        stmt = one(head[2])
        check(stmt[0] == "return" and number(stmt[1]) < mod)
        guards.append((head[1], number(stmt[1])))
    check(len(body) >= 3)
    loop, end = body[-2:]
    check(loop[0] == "range" and end[0] == "return")
    _, j, start, test, block = loop
    check(isinstance(test, tuple) and test[:2] == ("<=", j))
    op = one(block)
    check(op[:2] == ("write", "+="))
    acc = op[2]
    bias = None
    for node in body[:-2]:
        check(node[0] == "let")
        if node[2] == acc:
            check(node[1] == "long long" and acc not in names)
            names.add(acc)
            bias = replace_names(node[3], aliases)
        else:
            alias(node)
    check(bias is not None and j not in names)
    add = replace_names(op[3], aliases)
    check(isinstance(add, tuple) and add[0] == "child")
    out = replace_names(end[1], aliases)
    check(isinstance(out, tuple) and out[0] == "%" and out[2] == str(mod))
    term = out[1]
    divisor = "1"
    if term != acc:
        check(isinstance(term, tuple) and term[0] == "*" and term[1] in (acc, ("%", acc, str(mod))))
        d = term[2]
        check(isinstance(d, tuple) and d[0] == "n2_inverse" and term[1] != acc)
        divisor = d[1]
    return Sum(tuple(guards), number(start), replace_names(test[2], aliases), j, add[1:], bias, divisor)


def extent(s, f, e):
    if literal(e):
        return (number(e),) * 2
    return bounds(field_ref(s, f, e))


def ordered(s, f, a, b):
    if a == b or extent(s, f, a)[1] <= extent(s, f, b)[0]:
        return True
    return any(
        f.input + "." + rule.right == b and (rule.a, rule.b, rule.c, rule.d) == (0, 1, 0, 1)
        for rule in s.domain.bounds.parents.get(a.split(".")[-1], ())
    )


def quotient(s, f, fold, seed, mod):
    """For v -> v*i and a threshold B, floor(B/v) is a sufficient state."""
    ((typ, k),) = f.params
    check(len(fold.guards) == 1)
    cond, y = fold.guards[0]
    check(isinstance(cond, tuple) and cond[:2] == (">", k))
    end = cond[2]
    check(fold.child[0] in (("*", k, fold.var), ("*", fold.var, k)) and fold.start >= 2)
    lo, cap = extent(s, f, end)
    a, b = extent(s, f, fold.stop)
    check(
        1 <= lo
        and 0 < cap < 2**31
        and fold.start <= a <= b < mod
        and b * cap < 2 ** (31 if typ == "int" else 63)
    )
    check(
        extent(s, f, seed[0])[0] > 0 and 0 <= extent(s, f, fold.bias)[0] <= extent(s, f, fold.bias)[1] < mod
    )
    check(fold.divisor in ("1", fold.stop, ("-", fold.stop, str(fold.start - 1))))
    m = cpp(fold.stop)
    code = f"""
    const int n2_cap={cpp(end)}/{cpp(seed[0])},n2_stop={m};
    const auto n2_inv=n2_mint({cpp(fold.divisor)}).inv();
    if(!n2_cap)return {y};
    // 到達可能な商は小さい整数か、上限を小さい整数で割った商になる。
    int n2_root=0;
    while(1LL*(n2_root+1)*(n2_root+1)<=n2_cap)++n2_root;
    vector<n2_mint> n2_table(2*n2_root+1);
    auto n2_slot=[&](int q){{return q<=n2_root?q:2*n2_root+1-n2_cap/q;}};
    n2_table[0]={y};
    auto n2_fill=[&](int q){{
        n2_mint sum={cpp(fold.bias)};
        // q / i が一定の区間では、遷移先の値に区間の長さを掛ける。
        for(int i={fold.start};i<=n2_stop;){{
            int to=q/i;
            int r=to?min(n2_stop,q/to):n2_stop;
            sum+=n2_table[n2_slot(to)]*(r-i+1);
            i=r+1;
        }}
        n2_table[n2_slot(q)]=sum*n2_inv;
    }};
    for(int i=1;i<=n2_root;++i)n2_fill(i);
    for(int i=n2_cap/(n2_root+1);i>0;--i)n2_fill(n2_cap/i);
    return n2_table[n2_slot(n2_cap)].val();
    """
    r = isqrt(cap)
    # For each quotient q, at most 2 sqrt(q)+1 distinct next quotients.
    work = sum(2 * isqrt(q) + 1 + 2 * isqrt(cap // q) + 1 for q in range(1, r + 1))
    return FoldPlan(f, (k,), "range-quotient", "O(B^(3/4))", work * 9, 2 * r + 1, code, mod)


def simplify(e, phase, value):
    if isinstance(e, str):
        return e
    if e[0] == "?:" and e[1] == phase:
        return simplify(e[2] if value else e[3], phase, value)
    op = e[0]
    args = tuple(simplify(v, phase, value) for v in e[1:])
    if op == "+" and args[1] == "0":
        return args[0]
    return (op, *args)


def width(s, f, stop, axis, end, mod):
    """Upper bound, positivity and array safety throughout the sweep."""
    if isinstance(stop, tuple) and stop[0] == "min":
        e, limit = stop[1:]
        if isinstance(end, tuple) and end[0] == "-" and limit == ("-", ("-", end[1], axis), end[2]):
            limit = ("-", end, axis)
        check(isinstance(e, tuple) and e[0] == "at" and e[2] == axis and limit == ("-", end, axis))
        col = field_ref(s, f, e[1])
        check(col["type"] == "array" and not col.get("power_of_two"))
        parent = f.input + "." + col["length"]
        check(
            end == parent
            and col.get("offset", 0) >= 0
            or isinstance(end, tuple)
            and end == ("-", parent, "1")
            and col.get("offset", 0) >= -1
        )
        low, high = bounds(col["element"])
    else:
        low, high = extent(s, f, stop)
    check(1 <= low <= high < mod)
    return high


def box(s, f, fold, seed, mod):
    """Each phase selects a positive translation of one axis. Store only
    the suffix in the direction queried by the predecessor phase.
    """
    keys = tuple(k for _, k in f.params)
    check(all(t == "int" for t, k in f.params) and fold.start == 1 and len(fold.guards) >= 1)
    ends = {}
    base = {}
    sizes = []
    early = []
    for cond, y in fold.guards:
        check(isinstance(cond, tuple) and cond[0] in (">=", "=="))
        _, key, end = cond
        check(key in keys and key not in ends)
        init = seed[keys.index(key)]
        lo, hi = extent(s, f, init)
        if isinstance(end, tuple):
            check(end[0] == "-" and end[2] == "1")
            left, right = extent(s, f, end[1])
            minimum, maximum = left - 1, right - 1
        else:
            minimum, maximum = extent(s, f, end)
        check(0 <= lo <= hi < 2**30 and 1 <= minimum <= maximum < 2**30)
        check(cond[0] == ">=" or hi <= minimum)
        ends[key] = end
        base[key] = y
        sizes.append(maximum + 1)
        if hi >= minimum:
            early.append(f"if({cpp(init)}>={cpp(end)})return {y};")
    inactive = set(keys) - ends.keys()
    check(len(inactive) <= 1)
    phase = next(iter(inactive), None)
    phases = 1 + bool(phase)
    first = 0
    if phase:
        j = keys.index(phase)
        check(fold.child[j] == ("-", "1", phase))
        first = number(seed[j])
        check(first in (0, 1))
    axes = tuple(ends)

    def width_of(k):
        end = ends[k]
        return cpp(end[1]) if isinstance(end, tuple) else f"({cpp(end)}+1)"

    def flat(changes):
        idx = ""
        for k in axes:
            v = changes.get(k, k)
            if not idx:
                idx = v
            else:
                # A moved coordinate can itself be a sum, e.g. i+width+1.
                idx = f"(({idx})*{width_of(k)}+{v})"
        return idx

    code = []
    strides = []
    init = []
    for p in range(phases):
        moves = [(k, simplify(e, phase, p)) for k, e in zip(keys, fold.child) if k != phase]
        advancing = [(k, e) for k, e in moves if k != e]
        check(len(advancing) == 1)
        k, next_value = advancing[0]
        check(next_value in (("+", k, fold.var), ("+", fold.var, k)))
        end = ends[k]
        stop = simplify(fold.stop, phase, p)
        bias = simplify(fold.bias, phase, p)
        divisor = simplify(fold.divisor, phase, p)
        top = width(s, f, stop, k, end, mod)
        check(top + max(sizes) < 2**31 and divisor in (stop, "1"))
        if bias == stop:
            term = "n2_width"
        elif isinstance(bias, tuple) and bias[:2] == ("+", stop):
            check(number(bias[2]) + top < 2**31)
            term = f"n2_width+{cpp(bias[2])}"
        else:
            check(0 <= extent(s, f, bias)[0] <= extent(s, f, bias)[1] < mod)
            term = cpp(bias)
        inv = "1"
        if divisor != "1":
            inv = "n2_mint(n2_width).inv()"
            if isinstance(stop, str):
                inv = f"n2_inv{p}"
                init.append(f"const auto {inv}=n2_mint({cpp(stop)}).inv();")
        if fold.guards[axes.index(k)][0][0] == "==":
            check(top == 1 or isinstance(stop, tuple) and stop[0] == "min")
        q = phases - 1 - p
        strides.append(flat({k: k + "+1"}))
        terms = ["n2_sum"]
        if term != "0":
            terms.append("(" + term + ")")
        if base[k]:
            terms.append(f"n2_mint({base[k]})*(n2_width-n2_inside)")
        value = "+".join(terms)
        if inv != "1":
            value = f"({value})*{inv}"
        code.append(f"""
        {{
            const int n2_width={cpp(stop)};
            const int n2_inside=min(n2_width,int({cpp(end)}-{k}-1));
            auto n2_sum=n2_s{q}[{strides[-1]}]-n2_s{q}[{flat({k: k + "+n2_inside+1"})}];
            n2_val{p}={value};
        }}""")
    start = flat({k: cpp(seed[keys.index(k)]) for k in axes})
    table = " * ".join(map(width_of, axes))
    allocation = ", ".join(f"n2_s{p}(n2_size)" for p in range(phases))
    loops = "".join(f"for(int {k}={cpp(ends[k])}-1;{k}>={cpp(seed[keys.index(k)])};--{k})" for k in axes)
    values = ",".join(f"n2_val{p}" for p in range(phases))
    update = "".join(f"n2_s{p}[n2_id]=n2_val{p}+n2_s{p}[{strides[phases - 1 - p]}];" for p in range(phases))
    text = f"""
        {"".join(early)}
        {"".join(init)}
        const int n2_size={table};
        vector<n2_mint> {allocation};
        // 進行先から逆順に走査し、各軸の区間和を累積和の差で取り出す。
        {loops}{{
            int n2_id={flat({})};
            n2_mint {values};
            {"".join(code)}
            if(n2_id=={start})return n2_val{first}.val();
            {update}
        }}
        return 0;
    """
    size = prod(sizes) * phases
    check(size < 2**31)
    return FoldPlan(
        f,
        axes,
        "range-suffix",
        "O(states × log(mod))",
        size * (9 if len(init) == phases else 9 + mod.bit_length()),
        size,
        text,
        mod,
    )


def timed(s, f, fold, seed, mod):
    """In a previous layer, a reflected interval splits into at most two runs."""
    check(len(f.params) == 2 and len(fold.guards) == 2 and fold.start == 1)
    check(all(t == "int" for t, k in f.params))
    keys = tuple(k for _, k in f.params)
    (cond, y), (done, z) = fold.guards
    check(isinstance(cond, tuple) and cond[0] == "==" and cond[1] in keys)
    k, end = cond[1:]
    i = keys.index(k)
    tick = keys[1 - i]
    check(done in (("u!", tick), ("==", tick, "0")) and fold.child[1 - i] == ("-", tick, "1"))
    check(fold.child[i] == ("-", end, ("abs", ("-", ("-", end, k), fold.var))))
    check(fold.divisor in ("1", fold.stop) and ordered(s, f, fold.stop, end))
    top = width(s, f, fold.stop, k, end, mod)
    low, n = extent(s, f, end)
    left, right = extent(s, f, seed[1 - i])
    check(0 <= left <= right < 2**30 and 1 <= low <= n < 2**30 and n + top < 2**31)
    check(0 <= extent(s, f, seed[i])[0] and ordered(s, f, seed[i], end))
    check(0 <= extent(s, f, fold.bias)[0] <= extent(s, f, fold.bias)[1] < mod)
    code = f"""
    const int n2_end={cpp(end)},n2_width={cpp(fold.stop)};
    const auto n2_inv=n2_mint({cpp(fold.divisor)}).inv();
    vector<n2_mint> n2_row(n2_end+1,{z}),n2_prefix(n2_end+n2_width+1);
    n2_row.back()={y};
    for(int t=0;t<{cpp(seed[1 - i])};++t){{
        // 境界で折り返す範囲まで前の層を延長し、累積和を作る。
        for(int j=1;j<n2_prefix.size();++j)
            n2_prefix[j]=n2_prefix[j-1]+n2_row[n2_end-abs(n2_end-j)];
        for(int j=0;j<n2_end;++j)
            n2_row[j]=(n2_prefix[j+n2_width]-n2_prefix[j]+{cpp(fold.bias)})*n2_inv;
    }}
    return n2_row[{cpp(seed[i])}].val();
    """
    return FoldPlan(
        f,
        (tick, k),
        "range-layer",
        "O(layers × states)",
        (right + 1) * (6 * n + 2 * top),
        2 * n + top + 2,
        code,
        mod,
    )


def normalized_sum(s, source):
    check(not s.exponential)
    f = extract(s, source, offsets=True)
    check(f.result == "long long" and all(t in ("int", "long long") for t, k in f.params))
    mod = s.output["modulus"]
    check(2 < mod < 2**31 and prime(mod))
    if f.prefix.startswith("auto "):
        f = reciprocal(f, mod)
    f, _ = memo_map(f)
    f = array_memo(f)
    initial, finish = tail(f)
    check(finish == "return n2_answer;" and all(isinstance(v, str) for v in initial))
    fold = read_sum(f, mod)
    if len(f.params) == 1 and fold.start >= 2:
        return quotient(s, f, fold, initial, mod)
    if any(e == ("-", k, "1") for (_, k), e in zip(f.params, fold.child)):
        return timed(s, f, fold, initial, mod)
    return box(s, f, fold, initial, mod)


@dataclass(frozen=True)
class Blocks:
    length: str
    bound: str
    inclusive: bool
    mod: str | int
    runs: tuple
    axes: tuple

    def describe(self):
        return {
            "topology": "layered-recurrence",
            "operator": "constant shift intervals",
            "state": self.axes,
            "runs": self.runs,
        }

    def plan(self, s):
        n = s.fields[self.length]["max"]
        k = s.fields[self.bound]["max"] + self.inclusive
        cells = (n + 1) * k
        return Plan(
            "shift-intervals",
            "O(N K R)",
            cells * (len(self.runs) * 6 + 2),
            cells,
            4 * cells + 128 * n + 65536,
            "modint",
        )

    def cpp(self):
        init = (
            f"using Mint=atcoder::modint;Mint::set_mod(x.{self.mod});"
            if isinstance(self.mod, str)
            else f"using Mint=atcoder::static_modint<{self.mod}>;"
        )
        blocks = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in self.runs)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            {init}
            int n=x.{self.length},k=x.{self.bound}{"+1" if self.inclusive else ""};
            // コストと重みが一定の長さを区間にまとめる。
            constexpr int blocks[][5]={{{blocks}}};
            vector prefix(n+1,vector<Mint>(k));
            prefix[0][0]=1;
            for(int i=1;i<=n;++i){{
                auto& row=prefix[i];
                row=prefix[i-1];
                for(auto [l,r,c,first,next]:blocks){{
                    if(l>i)break;
                    // 末尾に長さ l 以上 r 以下を追加する遷移を、累積和の差で求める。
                    for(int j=c;j<k;++j){{
                        Mint ways=prefix[i-l][j-c];
                        if(i>r)ways-=prefix[i-r-1][j-c];
                        row[j]+=ways*next;
                    }}
                    if(i<=r&&c<k)row[c]+=first-next;
                }}
            }}
            Mint ans=0;
            for(int j=0;j<k;++j)ans+=prefix[n][j]-prefix[n-1][j];
            return ans.val();
        }}"""


def interval_value(e, env):
    """Evaluate a pure integer expression on the complete, bounded step domain."""
    if isinstance(e, str):
        if e in env:
            return env[e]
        check(literal(e) and number(e) < 2**31)
        return number(e)
    op = e[0]
    if op == "?:":
        return interval_value(e[2] if interval_value(e[1], env) else e[3], env)
    a = interval_value(e[1], env)
    if op == "int":
        return a
    b = interval_value(e[2], env)
    if op == "+":
        v = a + b
    elif op == "-":
        v = a - b
    elif op == "*":
        v = a * b
    elif op == "<":
        v = int(a < b)
    elif op == "<=":
        v = int(a <= b)
    elif op == ">":
        v = int(a > b)
    elif op == ">=":
        v = int(a >= b)
    elif op == "==":
        v = int(a == b)
    elif op == "!=":
        v = int(a != b)
    elif op == "/" and b > 0 and a >= 0:
        v = a // b
    elif op == "%" and b > 0 and a >= 0:
        v = a % b
    else:
        check(False)
    check(-(2**31) < v < 2**31)
    return v


def interval_blocks(s, source):
    from layer_ir import entry

    check(
        s.kind in ("int", "int64", "modular")
        and not s.lengths
        and not s.domain.constraints
        and 1 <= len(s.fields) <= 3
    )
    f = entry(s, source)
    check(
        not f.prefix
        and len(f.params) == 2
        and f.result == "long long"
        and all(t == "int" for t, k in f.params)
    )
    rest, total = (k for t, k in f.params)
    (length, start), finish = tail(f)
    check(start == "0" and finish == "return n2_answer;")
    lo, high = bounds(field_ref(s, f, length))
    check(1 <= lo <= high <= 10000)
    # Resolve length primitives only on a positive induction variable.
    ids = set()

    def digit(m):
        ids.add(m[1])
        return "n2_digits"

    code = re.sub(rf"int \( (?:std :: )?to_string \( ({NAME}) \) \. size \( \) \)", digit, f.body)
    guard, init, loop, end = parse_block(code, f)
    check(loop[0] == "range" and loop[-1])
    check(guard[:2] in (("if", ("u!", rest)), ("if", ("==", rest, "0"))) and len(guard) == 3)
    terminal = one(guard[2])
    check(terminal[0] == "return" and isinstance(terminal[1], tuple))
    op, axis, bound = terminal[1]
    check(axis == total and op in ("<", "<="))
    a, b = bounds(field_ref(s, f, bound))
    check(1 <= a <= b <= 100000)
    check(init[:2] == ("let", "long long") and init[3] == "0" and end == ("return", init[2]))
    var = loop[1]
    check(loop[:4] == ("range", var, "1", ("<=", var, rest)) and ids <= {var})
    check(len({rest, total, var, init[2], f.input, f.name, f.self_name}) == 7)
    aliases = {}
    for stmt in loop[4][:-1]:
        check(
            stmt[:2] == ("let", "int")
            and stmt[2] not in {rest, total, var, init[2], f.input, f.name, f.self_name}
            and stmt[2] not in aliases
        )
        aliases[stmt[2]] = replace_names(stmt[3], aliases)
    put = loop[4][-1]
    check(put[:3] == ("write", "=", init[2]))
    update = replace_names(put[3], aliases)
    check(isinstance(update, tuple) and update[0] == "%")
    modulus = update[2]
    if literal(modulus):
        mod = number(modulus)
        check(1 < mod <= 2_000_000_000 and (s.kind != "modular" or mod == s.output["modulus"]))
        max_mod = mod
    else:
        low, max_mod = bounds(field_ref(s, f, modulus))
        check(s.kind != "modular" and 2 <= low <= max_mod <= 2_000_000_000)
        mod = modulus.split(".")[1]
    term = update[1]
    check(isinstance(term, tuple) and term[:2] == ("+", init[2]))
    item = term[2]
    check(isinstance(item, tuple))
    if item[0] == "*":
        weight, child = item[1:]
        if isinstance(weight, tuple) and weight[0] == "child":
            child, weight = weight, child
    else:
        child, weight = item, "1"
    check(isinstance(child, tuple) and child[:2] == ("child", ("-", rest, var)))
    check(isinstance(child[2], tuple) and child[2][:2] == ("+", total))
    cost = child[2][2]

    # The remaining length may be inspected only by the initial-state test.
    def mark(e):
        if not isinstance(e, tuple):
            return e
        if e in (("==", rest, length), ("==", length, rest)):
            return "n2_first"
        return (e[0], *(mark(t) for t in e[1:]))

    weight = mark(weight)
    runs = []
    for i in range(1, high + 1):
        env = {var: i, "n2_digits": len(str(i))}
        c = interval_value(cost, env)
        first, regular = (interval_value(weight, {**env, "n2_first": flag}) for flag in (1, 0))
        check(
            0 <= c
            and c * high < 2**31
            and min(first, regular) >= 0
            and (1 + max(first, regular)) * max_mod < 2**63
        )
        if not runs or runs[-1][2:] != (c, first, regular):
            check(len(runs) < 128)
            runs.append((i, i, c, first, regular))
        else:
            runs[-1] = (runs[-1][0], i, c, first, regular)
    return Blocks(length.split(".")[1], bound.split(".")[1], op == "<=", mod, tuple(runs), (rest, total))
