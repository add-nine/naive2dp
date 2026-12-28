"""Propagate an exchangeable distribution on subsets, retaining forced labels."""

from collections import Counter
from dataclasses import dataclass
from math import comb

from choice_ir import op, subst, value, walk
from continuations import check
from flow_ir import Machine
from flow_plan import order
from indexed import Plan
from series_product import prime
from transducers import packed, table_cpp


def local_rows(ir, s, tick):
    """Enumerate the finite control, one candidate label and one membership bit."""
    check(ir.plain and not ir.preconditions and not ir.excluded_constant_paths)
    check(ir.reduction == "count" and not ir.default and ir.controller is None and len(ir.initial) >= 2)
    check(all(isinstance(k, int) for k in ir.initial))
    layer = order(ir, s)
    check(layer.pos == "i" and op(layer.size) == "field")
    names = [
        name
        for name, spec in s.fields.items()
        if spec["type"] == "string" and spec["length"] == layer.size[1] and not spec.get("offset")
    ]
    check(len(names) == 1)
    key = names[0]
    letters = s.fields[key]["alphabet"]
    check(1 <= len(letters) <= 96 and all(0 < ord(c) < 128 for c in letters))
    masks = [j for j, k in enumerate(ir.keys) if any(e.dest[j] == ("|", k, ("<<", 1, "u")) for e in ir.edges)]
    check(len(masks) == 1 and ir.initial[masks[0]] == 0)
    mask = ir.keys[masks[0]]
    clock = ir.keys[layer.clock]
    controls = [j for j in range(len(ir.keys)) if j not in (masks[0], layer.clock)]
    params = [ir.keys[j] for j in controls]
    table = {("item", key, clock): "symbol", ("&", (">>", mask, "u"), 1): "seen"}

    def local(e, fields):
        expr = subst(e, table)
        for a in walk(expr):
            check(
                isinstance(a, int)
                or a in fields
                or op(a) in ("|", "&", "^", "+", "-", "==", "!=", "<", "<=", ">", ">=", "?", "!", "&&", "||")
            )
        return expr

    payoff = local(ir.payoff, params)
    rules = []
    width = 0
    for e in ir.edges:
        dom = e.domain
        check(dom and dom.start == 0 and dom.step == 1 and isinstance(dom.stop, int) and not e.weight)
        d = dom.stop + int(dom.inclusive)
        check(1 <= d <= 31 and width in (0, d))
        width = d
        update = e.dest[masks[0]]
        check(update in (mask, ("|", mask, ("<<", 1, "u"))))
        fields = [*params, "u", "seen", "symbol"]
        rules.append(
            (
                [local(t, fields) for t in e.guards],
                [local(e.dest[j], fields) for j in controls],
                update != mask,
            )
        )
    check(width and len(rules) <= 12)
    ids = {tuple(ir.initial[j] for j in controls): 0}
    queue = list(ids)
    outputs = []
    rows = {a: {} for a in letters}
    for i, q in enumerate(queue):
        tick()
        env = dict(zip(params, q, strict=True))
        outputs.append(value(payoff, {}, env))
        for a in letters:
            env["symbol"] = ord(a)
            row = rows[a][i] = {}
            for j in range(width):
                env["u"] = j
                for seen in (0, 1):
                    env["seen"] = seen
                    for guards, target, add in rules:
                        if all(value(test, {}, env) for test in guards):
                            nxt = tuple(value(t, {}, env) for t in target)
                            if nxt not in ids:
                                check(len(ids) < 16 and all(-(1 << 30) < v < 1 << 30 for v in nxt))
                                ids[nxt] = len(queue)
                                queue.append(nxt)
                            # Absent without insert, absent and inserted, already present.
                            counts = row.setdefault(ids[nxt], Counter())
                            counts[j, 2 if seen else int(add)] += 1
    return layer.n, key, width, rows, tuple(outputs)


def forgettable(rows, width, states):
    """Greatest closed control region whose next-control counts ignore the set."""
    dead = set(range(states))
    while True:
        later = {
            i
            for i in dead
            if all(
                t in dead and all(c[j, 0] + c[j, 1] == c[j, 2] for j in range(width))
                for table in rows.values()
                for t, c in table[i].items()
            )
        }
        if later == dead:
            return dead
        dead = later


def compress(table, width, dead):
    # Keep total mass per cardinality. Rule kinds are constant, any absent,
    # any present, named absent, named present. A named branch can preserve
    # exchangeability only if every surviving path contains the named label.
    result = []
    marked = set()
    updates = set()
    for i, row in table.items():
        for t, c in row.items():

            def emit(kind, move, count, i=i, t=t):
                if count:
                    result.append((i, t, kind, move, count))
                    if t not in dead:
                        updates.add(kind >= 3)

            if i in dead:
                emit(0, 0, sum(c[j, 2] for j in range(width)))
                continue
            hold, add, old = ([c[j, k] for j in range(width)] for k in range(3))
            if t in dead:
                hold = [a + b for a, b in zip(hold, add, strict=True)]
                add = [0] * width
            copies = 0
            for j in range(width):
                common = min(hold[j], old[j])
                hold[j] -= common
                old[j] -= common
                copies += common
            emit(0, 0, copies)
            if all(len(set(x)) == 1 for x in (hold, add, old)):
                emit(1, 0, hold[0])
                emit(1, 1, add[0])
                emit(2, 0, old[0])
            else:
                marked.update(j for j in range(width) if hold[j] or add[j] or old[j])
                check(len(marked) == 1)
                j = next(iter(marked))
                check(not hold[j] or t in dead)
                emit(3, 0, hold[j])
                emit(3, 1, add[j])
                emit(4, 0, old[j])
    check(len(updates) <= 1)
    return next(iter(marked), -1), True in updates, tuple(result)


@dataclass(frozen=True)
class Exchangeable(Machine):
    columns: object = None

    def evaluate(self, x):
        # Reference in a different basis: each coefficient is the number
        # of paths PER subset, counting old and new subsets over the integers.
        key, width, tables, payoff, dead, rows = self.columns
        dp = {(0, 0): 1}
        forced = set()
        for a in x[key]:
            mark, remember, _ = rows[a]
            nxt = Counter()
            r = len(forced)
            for (i, h), v in dp.items():
                total = 1 if i in dead else comb(width - r, h - r)
                for t, c in tables[a][i].items():
                    for (j, kind), count in c.items():
                        if i in dead:
                            present = 0
                        elif j in forced:
                            present = total
                        else:
                            present = comb(width - r - 1, h - r - 1) if h > r else 0
                        ways = present if kind == 2 else total - present
                        if ways:
                            nxt[t, 0 if t in dead else h + int(kind == 1)] += v * ways * count
            if remember:
                forced.add(mark)
            r = len(forced)
            dp = {}
            for (i, h), v in nxt.items():
                parts = 1 if i in dead else comb(width - r, h - r)
                if not parts or v % parts:
                    return None
                dp[i, h] = v // parts % self.mod
        r = len(forced)
        return (
            sum(payoff[i] * v * (1 if i in dead else comb(width - r, h - r)) for (i, h), v in dp.items())
            % self.mod
        )


def exchangeable(ir, s, tick):
    mod = s.output.get("modulus", 0)
    check(mod and any(op(t) == "|" for e in ir.edges for t in e.dest))
    n, key, width, tables, payoff = local_rows(ir, s, tick)
    check(mod > width and prime(mod))
    dead = forgettable(tables, width, len(payoff))
    check(0 not in dead)
    rows = {a: compress(table, width, dead) for a, table in tables.items()}
    patterns = {}
    codes = [0] * 128
    labels = [-1] * 128
    for a, row in rows.items():
        labels[ord(a)] = row[0]
        codes[ord(a)] = patterns.setdefault(row[1:], len(patterns))
    flat = []
    spans = []
    work = 0
    for remember, edges in patterns:
        spans.append((int(remember), len(flat), len(flat) + len(edges)))
        flat.extend(edges)
        work = max(work, sum(1 if i in dead else width + 1 for i, *_ in edges))
    check(flat and len(flat) < 2000)

    def pack(items):
        return ", ".join(map(str, items))

    count = len(payoff)
    cells = 2 * count * (width + 1)
    plan = Plan(
        "flow-exchangeable",
        "O(N D E)",
        n * (cells + 5 * work + width),
        cells,
        s.input_bytes() + 4 * cells + 32 * len(flat) + 65536,
        "modint",
    )
    code = f"""
    #include <atcoder/modint>
    Answer solve(const Input& x){{
        using Mint=atcoder::static_modint<{mod}>;
        constexpr int D={width}, Q={count};
        struct Rule{{int from,to,kind,move,count;}};
        struct Group{{int remember,begin,end;}};
        // clang-format off
        static constexpr int id[]={{
            {packed(codes)}
        }};
        static constexpr int labels[]={{
            {packed(labels)}
        }};
        static constexpr Group groups[]={{
            {table_cpp(spans)}
        }};
        static constexpr Rule rules[]={{
            {table_cpp(flat)}
        }};
        constexpr bool forget[]={{{pack(int(q in dead) for q in range(count))}}};
        constexpr int value[]={{{pack(v % mod for v in payoff)}}};
        // clang-format on
        array<Mint,D+1> inv{{}};
        for(int i=1;i<=D;++i)inv[i]=Mint(i).inv();
        using Table=array<array<Mint,D+1>,Q>;
        Table dp{{}};
        dp[0][0]=1;
        bitset<D> known;
        for(unsigned char c:x.{key}){{
            int label=labels[c];
            auto [remember,begin,end]=groups[id[c]];
            Table next{{}};
            int r=known.count();
            bool fixed=label>=0 && known[label];
            // 必ず選ばれたラベル以外は対称なので、集合の大きさだけを保持する。
            for(int j=begin;j<end;++j){{
                auto [from,to,kind,move,count]=rules[j];
                for(int h=forget[from]?0:r;h<=(forget[from]?0:D-move);++h){{
                    // 未確定の特定のラベルが含まれる割合は (h-r)/(D-r)。
                    Mint p=fixed?Mint(1):inv[D-r]*(h-r);
                    Mint factor=1;
                    if(kind==1)factor=D-h;
                    if(kind==2)factor=h;
                    if(kind==3)factor=1-p;
                    if(kind==4)factor=p;
                    next[to][forget[to]?0:h+move]+=dp[from][h]*factor*count;
                }}
            }}
            if(remember)known.set(label);
            dp=next;
        }}
        Mint ans=0;
        for(int q=0;q<Q;++q)for(Mint v:dp[q])ans+=v*value[q];
        return ans.val();
    }}
    """
    return Exchangeable(
        ir,
        plan,
        ("closed mask-independent controls", "uniform distribution on supersets of forced labels"),
        ("制御状態", "集合の大きさ", "確定したラベル"),
        code,
        mod,
        columns=(key, width, tables, payoff, dead, rows),
    )
