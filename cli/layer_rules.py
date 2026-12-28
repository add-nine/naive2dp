"""Index a scan or factor a sum of child values before scheduling a layer."""

from dataclasses import dataclass

from continuations import check
from indexed import Plan
from layer_ir import bounds, contains, field_ref, has_child
from recursive_ir import cpp, literal, number


def index_join(s, f, body, scan):
    """Index equality conjuncts on record fields without commuting other effects."""
    from math import prod

    _, names, col, block = scan
    spec = field_ref(s, f, col)
    fields = spec["element"]["fields"]
    keys = {k for _, k in f.params}
    check(len(set(names)) == len(names) == len(fields) and not keys.intersection(names))
    check(not spec.get("power_of_two") and all(v["type"] in ("int", "int64") for v in fields.values()))
    check(len(block) == 1 and block[0][0] == "if")

    def terms(x):
        if isinstance(x, tuple) and x[0] == "&&":
            yield from terms(x[1])
            yield from terms(x[2])
        else:
            yield x

    tests = list(terms(block[0][1]))
    indices = []
    # Only a leading equality may bypass evaluation of later conditions.
    for term in tests:
        if not isinstance(term, tuple) or term[0] != "==":
            break
        a, b = term[1:]
        if a in keys:
            a, b = b, a
        if a not in names or b not in keys:
            break
        name = tuple(fields)[names.index(a)]
        lo, hi = bounds(fields[name])
        check(-(2**30) <= lo <= hi < 2**30 and b not in {k for k, *_ in indices})
        indices.append((b, name, lo, hi))
    check(len(indices) >= 2)
    size = prod(hi - lo + 1 for _, _, lo, hi in indices)
    n = s.fields[spec["length"]]["max"] + spec.get("offset", 0)
    check(0 < n < 2**30 and 0 < size < 2**30)

    def number(values):
        code = "0"
        for (_, _, lo, hi), v in zip(indices, values, strict=True):
            code = f"(({code})*{hi - lo + 1}+({v}-({lo})))"
        return code

    code = number(f"n2_e.{name}" for _, name, _, _ in indices)
    args = ", ".join("long long " + key for key, *_ in indices)
    inside = " && ".join(f"({lo}<={k} && {k}<={hi})" for k, _, lo, hi in indices)
    which = tuple(k for k, *_ in indices)
    pre = f"""
        // 複数の値が一致する入力をまとめ、元の順番でたどれるようにする。
        vector<int> n2_first({size},-1),n2_link({col}.size());
        for(int n2_i=int({col}.size())-1;n2_i>=0;--n2_i){{
            const auto& n2_e={col}[n2_i];
            int n2_id={code};
            n2_link[n2_i]=n2_first[n2_id];
            n2_first[n2_id]=n2_i;
        }}
        auto n2_find=[&]({args}){{return {inside}?n2_first[{number(which)}]:-1;}};
    """
    inner = block[0][2]
    for test in reversed(tests[len(indices) :]):
        inner = (("if", test, inner),)
    result = ("join", names, col, which, inner)
    return tuple(result if stmt == scan else stmt for stmt in body), pre, "equality index", 4 * (size + n), n


def index_scan(s, f, body):
    scans = [t for t in body if t[0] == "scan"]
    if not scans:
        return body, "", "", 0, 0
    check(len(scans) == 1)
    scan = scans[0]
    _, names, col, block = scan
    field = field_ref(s, f, col)
    elem = field.get("element", {})
    if elem.get("type") == "record" and len(names) > 2:
        return index_join(s, f, body, scan)
    check(elem.get("type") == "record" and len(names) == len(elem["fields"]) == 2)
    check(len(set(names)) == 2 and not set(names) & {k for _, k in f.params})
    x, y = names
    (a, b), (c, d) = map(bounds, elem["fields"].values())
    n = s.fields[field["length"]]["max"] + field.get("offset", 0)
    check(len(block) == 1 and block[0][0] == "if")
    _, cond, inner = block[0]
    check(isinstance(cond, tuple))
    if cond[:2] == ("==", x):
        # Hoist sum over a partition. Do not move the recursive call itself.
        check(len(inner) == 1 and inner[0][:2] == ("write", "+=") and inner[0][3] == y)
        dest = inner[0][2]
        check(any(stmt[:3] == ("let", "long long", dest) for stmt in body[: body.index(scan)]))
        check(not has_child(cond[2]) and not any(contains(cond[2], v) for v in (dest, x, y)))
        check(0 <= a <= b < 2**30 and n * max(abs(c), abs(d)) < 2**62)
        pre = f"""
        // 同じキーへの寄与を先に集める。該当しないキーの和は 0。
        vector<long long> n2_group({b + 1});
        for(auto [n2_key,n2_v]:{col}) n2_group[n2_key]+=n2_v;
        auto n2_sum=[&](long long n2_k){{return 0<=n2_k && n2_k<={b}?n2_group[n2_k]:0LL;}};
        """
        result = ("write", "+=", dest, ("lookup", cond[2]))
        label, space = "equality sum", 8 * (b + 1)
    else:
        check(cond[0] == "||" and isinstance(cond[1], tuple) and len(cond[1]) == 3)
        v = cond[1][2]
        check(cond == ("||", ("==", x, v), ("==", y, v)) and v in {k for _, k in f.params})
        check(len(inner) >= 2 and inner[0][:2] == ("let", "int"))
        j = inner[0][2]
        check(inner[0][3] == ("-", ("+", x, y), v) and not any(contains(inner[1:], k) for k in names))
        low, high = min(a, c), max(b, d)
        check(0 <= low <= high < 2**30)
        pre = f"""
        // 端点で索引を作り、自己ループは元の走査と同じく 1 回だけ数える。
        vector<vector<int>> n2_adj({high + 1});
        for(auto [n2_u,n2_v]:{col}){{
            n2_adj[n2_u].push_back(n2_v);
            if(n2_u!=n2_v)n2_adj[n2_v].push_back(n2_u);
        }}
        """
        result = ("bucket", j, v, (low, high), inner[1:])
        label, space = "incidence index", 64 * (high + 1) + 16 * n
    return (
        tuple(result if stmt == scan else stmt for stmt in body),
        pre,
        label,
        space,
        n,
    )


def one(block):
    check(len(block) == 1)
    return block[0]


def bound(s, f, e, idx, length):
    if literal(e):
        return (number(e),) * 2
    if isinstance(e, str):
        return bounds(field_ref(s, f, e))
    check(e[0] == "at" and e[2] == idx)
    a = field_ref(s, f, e[1])
    check(a["type"] == "array" and not a.get("offset") and f.input + "." + a["length"] == length)
    return bounds(a["element"])


@dataclass(frozen=True)
class Reduction:
    key: str
    lower: object
    upper: tuple
    guard: object
    call: tuple


def reductions(body, mod):
    check(len(body) >= 4 and body[0][0] == "if")
    init = body[1]
    check(init[:2] == ("let", "long long") and init[3] == "0")
    acc = init[2]
    final = body[-1]
    check(final in (("return", acc), ("return", ("%", acc, mod))))
    for stmt in body[2:-1]:
        check(stmt[0] == "range")
        _, key, lo, cond, block = stmt
        check(isinstance(cond, tuple))
        parts = cond[1:] if cond[0] == "&&" else (cond,)
        check(all(isinstance(c, tuple) and c[:2] == ("<=", key) for c in parts))
        op = one(block)
        guard = None
        if op[0] == "if":
            guard = op[1]
            op = one(op[2])
        check(op[0] == "write" and op[2] == acc)
        add = op[3]
        if op[1] == "=":
            check(isinstance(add, tuple) and add[0] == "%" and add[2] == mod)
            check(isinstance(add[1], tuple) and add[1][:2] == ("+", acc))
            add = add[1][2]
        else:
            check(op[1] == "+=" and final[1] != acc)
        check(isinstance(add, tuple) and add[0] == "child")
        yield Reduction(key, lo, tuple(c[2] for c in parts), guard, add[1:])


@dataclass(frozen=True)
class RangePlan:
    f: object
    rank: str
    steps: int
    size: int
    mod: int
    code: str
    operation: str
    axes: tuple

    def plan(self, schema):
        return Plan(
            self.operation,
            "O(layers × states × reductions)",
            (self.steps + 1) * self.size * (len(self.axes) + 4),
            3 * self.size + 1,
            schema.input_bytes() + 24 * self.size + 8,
            "long long",
            ("modular addition",) if self.mod else ("min/max over nested ranges",),
        )

    def describe(self):
        return {
            "topology": "layered-recurrence",
            "rank": self.rank,
            "rewrite": self.operation,
            "state": self.axes,
        }

    def cpp(self):
        return f"Answer solve(const Input& {self.f.input}){{\n{self.code}\n}}"


def range_plan(s, f, body, initial, finish):
    check(
        s.kind == "modular"
        and f.result == "long long"
        and not f.prefix
        and all(t == "int" for t, k in f.params)
    )
    mod = s.output["modulus"]
    terms = tuple(reductions(body, str(mod)))
    keys = tuple(k for _, k in f.params)
    for term in terms:
        check(term.key not in keys and term.key != f.input)
    _, end, base = body[0]
    node = one(base)
    check(node[0] == "return" and not has_child(node[1]))
    for j, pos in enumerate(keys):
        for sign in ("+", "-"):
            if all(t.call[j] == (sign, pos, "1") for t in terms):
                break
        else:
            continue
        break
    else:
        check(False)
    if sign == "+":
        check(isinstance(end, tuple) and end[:2] == ("==", pos) and initial[j] == "0")
        length = end[2]
    else:
        check(end in (("u!", pos), ("==", pos, "0")))
        length = initial[j]
    low, steps = bounds(field_ref(s, f, length))
    check(0 <= low <= steps < 2**30)
    if len(keys) == 2 and len(terms) == 1 and node[1] == "1":
        return prefix_plan(s, f, keys, j, terms[0], initial, finish, length, steps, sign, mod)
    check(sign == "-")
    return quotient_plan(s, f, keys, j, terms, initial, finish, length, steps, node[1], mod)


def prefix_plan(s, f, keys, j, t, initial, finish, length, steps, sign, mod):
    pos, p = keys[j], keys[1 - j]
    seed = initial[1 - j]
    lo, hi = bound(s, f, seed, None, None)
    check(lo >= 0 and isinstance(seed, str))

    def extent(v):
        a, b = bound(s, f, v, pos, length)
        check(0 <= a <= b < 2**30 and (sign == "+" or isinstance(v, str)))
        return b

    lower = t.lower
    if isinstance(lower, tuple) and lower[0] == "max" and lower[2] == p:
        extent(lower[1])
    elif lower != p:
        extent(lower)
    child = t.call[1 - j]
    if child == t.key:
        high = one(t.upper)
        hi = max(hi, extent(high))
        left, right = cpp(lower), cpp(high)
    else:
        check(
            child == ("-", p, t.key)
            and p in t.upper
            and t.guard is None
            and isinstance(lower, str)
            and lower != p
        )
        upper = one(tuple(u for u in t.upper if u != p))
        extent(upper)
        left, right = f"max(0,{p}-{cpp(upper)})", f"{p}-{cpp(lower)}"
    if t.guard is None:
        expr = "n2_sum(n2_l,n2_r)"
    else:
        guard = t.guard
        optional = isinstance(guard, tuple) and guard[:2] == ("||", ("u!", p))
        cond = guard[2] if optional else guard
        check(isinstance(cond, tuple) and cond[:2] == (">=", ("abs", ("-", t.key, p))))
        extent(cond[2])
        gap = cpp(cond[2])
        # Subtract the forbidden open interval. This includes the K=0 case.
        expr = f"n2_sum(n2_l,n2_r)-n2_sum(max(n2_l,{p}-{gap}+1),min(n2_r,{p}+{gap}-1))"
        if optional:
            expr = f"!{p}?n2_sum(n2_l,n2_r):({expr})"
    check(hi < 2**30)
    order = f"{pos}={length}-1;{pos}>=0;--{pos}" if sign == "+" else f"{pos}=1;{pos}<={length};++{pos}"
    code = f"""
    vector<long long> n2_row({hi + 1},1), n2_prefix({hi + 2});
    for(int {order}){{
        // 次の層の累積和を作り、空区間も含めて和を定数時間で求める。
        for(int n2_i=0;n2_i<={hi};++n2_i)n2_prefix[n2_i+1]=n2_prefix[n2_i]+n2_row[n2_i];
        auto n2_sum=[&](int l,int r){{return l>r?0LL:n2_prefix[r+1]-n2_prefix[l];}};
        for(int {p}=0;{p}<={hi};++{p}){{
            int n2_l={left},n2_r={right};
            n2_row[{p}]=({expr})%{mod};
        }}
    }}
    auto n2_answer=n2_row[{seed}];
    {finish}
    """
    return RangePlan(f, pos, steps, hi + 1, mod, code, "prefix-reduction", (p,))


def quotient_plan(s, f, keys, j, terms, initial, finish, length, steps, base, mod):
    """Partition each coordinate by equality to the only value tested at termination."""
    refs = {}

    def terminal(e):
        check(isinstance(e, tuple) and len(e) == 3)
        op, a, b = e
        if op in ("&&", "||"):
            return f"({terminal(a)} {op} {terminal(b)})"
        check(op in ("==", "!=") and a in keys and a != keys[j] and refs.setdefault(a, b) == b)
        return ("" if op == "==" else "!") + f"(n2_mask & {1 << axes.index(a)})"

    axes = tuple(k for k in keys if k != keys[j])
    check(axes)
    test = terminal(base)
    check(set(refs) == set(axes))
    body = []
    work = 0
    sizes = {}
    for t in terms:
        changed = [i for i, k in enumerate(keys) if i != j and t.call[i] != k]
        i = one(changed)
        key = keys[i]
        check(
            t.call[i] == t.key
            and t.lower == "1"
            and t.guard in (None, ("!=", t.key, key), ("!=", key, t.key))
        )
        size = one(t.upper)
        a, b = bounds(field_ref(s, f, size))
        check(1 <= a <= b < 2**31 - 1 and sizes.setdefault(key, size) == size)
        for v in (initial[i], refs[key]):
            low, high = bound(s, f, v, None, None)
            check(isinstance(v, str) and low >= 1)
            check(
                high <= a
                or any(
                    rule
                    == {
                        "kind": "bound",
                        "left": v.split(".")[-1],
                        "right": size.split(".")[-1],
                    }
                    for rule in s.domain.constraints
                )
            )
        bit = 1 << axes.index(key)
        work += b
        exclude = "-n2_row[n2_mask]" if t.guard else ""
        body.append(f"n2_v += n2_row[n2_mask|{bit}] + ({size}-1LL)*n2_row[n2_mask&~{bit}]{exclude};")
    check(set(sizes) == set(axes) and work * mod < 2**63)
    seed = " + ".join(f"({initial[keys.index(k)]}=={refs[k]})*{1 << i}" for i, k in enumerate(axes))
    count = 1 << len(axes)
    code = f"""
    // 各座標は目標と一致するかだけを残し、同じ遷移の個数を掛ける。
    array<long long,{count}> n2_row{{}}, n2_next{{}};
    for(int n2_mask=0;n2_mask<{count};++n2_mask)n2_row[n2_mask]=bool({test});
    for(int n2_i=0;n2_i<{length};++n2_i){{
        for(int n2_mask=0;n2_mask<{count};++n2_mask){{
            long long n2_v=0;
            {" ".join(body)}
            n2_next[n2_mask]=n2_v%{mod};
        }}
        n2_row.swap(n2_next);
    }}
    auto n2_answer=n2_row[{seed}];
    {finish}
    """
    return RangePlan(f, keys[j], steps, count, mod, code, "equality-quotient", axes)


def extrema_plan(s, f, body, initial, finish):
    """Factor min/max over a moving cutoff out of the per-state search."""
    from recursive_ir import render

    check(not f.prefix and f.result == "long long" and initial == ("0", "0"))
    check(all(t == "int" for t, _ in f.params) and len(body) >= 4)
    (_, pos), (_, cut) = f.params
    start, *decl, loop, end = body
    check(start[0] == "if" and isinstance(start[1], tuple) and start[1][:2] == ("==", pos))
    n = start[1][2]
    low, steps = bounds(field_ref(s, f, n))
    check(1 <= low <= steps < 2**30 and loop[0] == "range")
    _, key, lo, test, block = loop
    check(lo in (pos, "0") and test == ("<", key, n) and block)
    check(len({key, pos, cut, f.input}) == 4 and end[0] == "return")
    acc = end[1]
    check(decl and decl[0][:3] == ("let", "long long", acc))
    guard = block[-1]
    check(guard[0] == "if" and guard[1] in ((">=", key, cut), ("<=", key, cut)))
    update = one(guard[2])
    check(update[:3] == ("write", "=", acc))
    expr = update[3]
    check(isinstance(expr, tuple) and expr[0] in ("min", "max") and expr[1] == acc)
    op, _, score = expr
    child = ("child", ("+", pos, "1"), key)
    check(contains(score, child))
    # The scan and each score must be independent of both the cutoff and the
    # running optimum. Each cell read must be inside the declared rectangle.
    local = set()

    def valid(e, allow_child=False):
        if e == child:
            return allow_child
        if isinstance(e, str):
            return bool(literal(e) or e in local or e in (key, pos))
        if e[0] == "at":
            col = e[1]
            if isinstance(col, tuple):
                if col[0] != "at" or col[2] not in (pos, key):
                    return False
                field = field_ref(s, f, col[1])
                item = field.get("element", {})
                if item.get("type") != "row" or item.get("length") != field.get("length"):
                    return False
            else:
                field = field_ref(s, f, col)
            return (
                field["type"] == "array"
                and not field.get("offset")
                and f.input + "." + field["length"] == n
                and e[2] in (pos, key)
            )
        return e[0] in ("+", "-", "*", "u-", "abs", "min", "max", "==", "!=", ">", "<", ">=", "<=") and all(
            valid(arg, allow_child) for arg in e[1:]
        )

    base = one(start[2])
    check(base[0] == "return")
    for e in (base[1], decl[0][3]):
        check(literal(e) or isinstance(e, tuple) and e[0] == "u-" and literal(e[1]))
    for node in decl[1:]:
        check(node[0] == "let" and node[2] not in {pos, cut, key, acc, f.input} and literal(node[3]))
        local.add(node[2])
    for node in block[:-1]:
        if node[0] == "if":
            check(valid(node[1]))
            node = one(node[2])
        check(node[0] == "write" and node[2] in local and valid(node[3]))
    check(valid(score, allow_child=True))
    suffix = guard[1][0] == ">="
    walk = f"{n}-1;{cut}>=0;--{cut}" if suffix else f"0;{cut}<{n};++{cut}"
    code = f"""
    vector<long long> n2_row({n},{cpp(base[1])}), n2_values({n});
    for(int {pos}={n}-1;{pos}>=0;--{pos}){{
        {" ".join(render(decl, (0, 1), False))}
        fill(n2_values.begin(),n2_values.end(),{acc});
        auto n2_next=[&](int,int j){{return n2_row[j];}};
        // 各候補の値を一度だけ計算し、境界を動かして最適値を更新する。
        for(int {key}={lo};{key}<{n};++{key}){{
            {" ".join(render(block[:-1], (0, 1), False))}
            n2_values[{key}]={cpp(score)};
        }}
        for(int {cut}={walk}){{
            {acc}={op}({acc},n2_values[{cut}]);
            n2_row[{cut}]={acc};
        }}
    }}
    auto n2_answer=n2_row[0];
    {finish}
    """
    return RangePlan(f, pos, steps, steps, 0, code, "range-extremum", (cut,))


@dataclass(frozen=True)
class ReflectedCounter:
    axes: tuple
    wall: bool
    limits: tuple
    mod: int

    def plan(self, s):
        (h, *_), (w, *_) = self.axes
        m, n = (s.fields[t]["max"] for t in (h, w))
        rows = s.domain.total.get(h, m * (s.domain.cases["max"] if s.domain.cases else 1))
        return Plan(
            "reflected-counter",
            "O(H W)",
            (rows + 1) * (n + 1) * 12,
            2 * n + 3,
            s.input_bytes() + 24 * n + 65536,
            "modint",
            (
                "increments depend on one cursor",
                "each decreasing step clamps to zero",
                "path endpoint fixed by cursor guards",
            ),
        )

    def describe(self):
        return {
            "topology": "interleaving",
            "operator": "minimum of partial sums",
            "increments": self.axes,
            "diagonal": self.wall,
            "terminal": self.limits,
        }

    def cpp(self):
        (n, a, sa), (m, b, sb) = self.axes
        lower, upper = self.limits
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int h=x.{n},w=x.{m};
            vector<long long> col(w+1);
            for(int j=0;j<w;++j)col[j+1]=col[j]+{sb}LL*x.{b}[j];
            long long end=col[w]+{sa}LL*accumulate(x.{a}.begin(),x.{a}.end(),0LL);
            // 残量は現在の累積和から、それまでの最小値を引いたもの。
            // 最後に limit 以下にするには、全ての位置で累積和が end-limit 以上ならよい。
            auto count_paths=[&](long long limit){{
                if(limit<0)return Mint(0);
                vector<Mint> dp(w+1);
                dp[0]=1;
                long long row=0;
                for(int i=0;i<=h;++i){{
                    if(i)row+={sa}LL*x.{a}[i-1];
                    for(int j=0;j<={"i" if self.wall else "w"};++j){{
                        if(row+col[j]<end-limit)dp[j]=0;
                        else if(j)dp[j]+=dp[j-1];
                    }}
                }}
                return dp[w];
            }};
            long long lo={lower},hi={upper};
            if(lo>hi)return 0;
            return (count_paths(hi)-count_paths(lo-1)).val();
        }}"""


def reflected_counter(s, f, initial, finish, body):
    """Eliminate one path-dependent register by the running-minimum identity."""
    check(initial == ("0", "0", "0") and finish == "return n2_answer;" and len(body) == 5)
    i, j, v = (p[1] for p in f.params)
    test, init, first, second, out = body
    mod = s.output["modulus"]
    check(test[0] == "if" and len(test[2]) == 1 and test[2][0][0] == "return")
    check(init[0] == "let" and init[1] in ("long long", "int") and init[3] == "0")
    check(init[1] == "long long" or mod < 1 << 30)
    acc = init[2]
    check(out == ("return", ("%", acc, str(mod))))

    def axis(stmt, key, index):
        tag, guard, block = stmt
        check(tag == "if" and len(block) == 1 and block[0][:3] == ("write", "+=", acc))
        call = block[0][3]
        target = [i, j]
        target[index] = ("+", key, "1")
        check(call[:3] == ("child", *target) and len(call) == 4)
        value = call[3]
        clipped = value[0] == "max" and "0" in value[1:]
        if clipped:
            value = value[2] if value[1] == "0" else value[1]
        op, old, data = value
        check(op in ("+", "-") and old == v and data[0] == "at" and data[2] == key)
        col = field_ref(s, f, data[1])
        check(
            col["type"] == "array"
            and not col.get("offset")
            and not col.get("scale")
            and not col.get("power_of_two")
        )
        lo, hi = bounds(col["element"])
        check(clipped or (lo >= 0 if op == "+" else hi <= 0))
        n = col["length"]
        m = s.fields[n]["max"]
        check(m < 1 << 29)
        return (n, data[1].split(".")[1], 1 if op == "+" else -1), guard, m * max(abs(lo), abs(hi))

    a, g, u = axis(first, i, 0)
    b, h, w = axis(second, j, 1)
    check(u + w < (1 << (30 if f.params[2][0] == "int" else 58)))
    x, y = f.input + "." + a[0], f.input + "." + b[0]
    wall = h == ("<", j, i)
    check(g == ("<", i, x))
    if wall:
        check(x == y and test[1] == ("==", j, y))
    else:
        check(h == ("<", j, y) and test[1] == ("&&", ("==", i, x), ("==", j, y)))

    def endpoint(t):
        if literal(t):
            value = number(t)
            check(abs(value) < 1 << 60)
            return f"{value}LL"
        lo, hi = bounds(field_ref(s, f, t))
        check(max(abs(lo), abs(hi)) < 1 << 60)
        return "1LL*x." + t.split(".")[1]

    result = test[2][0][1]
    lower = upper = None
    for op, left, right in result[1:] if result[0] == "&&" else (result,):
        if op in (">", ">="):
            left, right = right, left
            op = "<" if op == ">" else "<="
        check(op in ("<", "<=", "==") and (left == v) != (right == v))
        value = endpoint(right if left == v else left)
        if left == v or op == "==":
            check(upper is None)
            upper = value + ("-1" if op == "<" else "")
        if right == v or op == "==":
            check(lower is None)
            lower = value + ("+1" if op == "<" else "")
    return ReflectedCounter((a, b), wall, (lower or "0", upper or str(u + w) + "LL"), mod)
