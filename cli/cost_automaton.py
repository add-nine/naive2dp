"""Compile a regular language of cost masks to a sparse min-plus scan."""

from collections import deque
from dataclasses import asdict, dataclass, field

from choices import make_rows
from indexed import Column, Plan
from residual import Control, Unsupported


@dataclass(frozen=True)
class Costs:
    length: str
    cols: tuple[Column, ...]
    offsets: tuple[int, ...]
    tag: str
    alphabet: str
    direction: int
    complement: int

    @property
    def masks(self):
        return 1 << len(self.cols)

    def pack(self, tags, rows):
        obj = {self.length: len(rows), **make_rows(self.cols, rows)}
        for name in {c.array for c, d in zip(self.cols, self.offsets, strict=True) if d}:
            obj[name].pop()
        if self.tag:
            obj[self.tag] = "".join(self.alphabet[t] for t in tags)
        return obj

    def unpack(self, x):
        n = x[self.length]
        tags = tuple(self.alphabet.index(c) for c in x[self.tag]) if self.tag else (0,) * n
        rows = [
            [c.value(x, i) if i < n + d else 0 for c, d in zip(self.cols, self.offsets, strict=True)]
            for i in range(n)
        ]
        return tags, rows

    def bias(self, rows):
        return sum(v for row in rows for j, v in enumerate(row) if self.complement >> j & 1)

    def optimum(self, machine, tags, rows):
        # The checker keeps a complete optimum word so that a discrepancy can
        # identify the missing distinction between prefixes.
        dp = {0: (0, ())}
        for t, row in zip(tags, rows, strict=True):
            costs = [0]
            for v in row:
                costs += [a + v for a in costs]
            nxt = {}
            for src, (prev, path) in dp.items():
                for mask, price in enumerate(costs):
                    label = t * self.masks + mask
                    edge = machine.edges[src][label]
                    if edge is not None:
                        q = edge[0]
                        if q not in nxt or prev + price < nxt[q][0]:
                            nxt[q] = (prev + price, path + (label,))
            dp = nxt
        return min((v for q, v in dp.items() if machine.final[q] is not None), default=(None, None))


def separating_tails(machine):
    """Shortest suffixes witnessing failure of residual language inclusion."""
    # The extra sink is needed after removal of dead states.
    sink = len(machine.edges)
    rows = [[sink if e is None else e[0] for e in row] for row in machine.edges]
    rows.append([sink] * len(rows[0]))
    final = (*machine.final, None)
    tails = {
        (p, q): () for p, x in enumerate(final) for q, y in enumerate(final) if x is not None and y is None
    }
    while True:
        extra = {}
        for p, left in enumerate(rows):
            for q, right in enumerate(rows):
                if (p, q) in tails:
                    continue
                for v, pair in enumerate(zip(left, right, strict=True)):
                    if pair in tails:
                        extra[p, q] = (v, *tails[pair])
                        break
        if not extra:
            return tails
        tails.update(extra)


def residual_basis(machine):
    # Try splitting a state into smaller residuals. An incomplete search
    # simply retains the original state. The compiled result is checked again.
    tails = separating_tails(machine)
    states = range(len(machine.edges))
    smaller = [{p for p in states if (p, q) not in tails and (q, p) in tails} for q in states]
    final = {p for p, v in enumerate(machine.final) if v is not None}

    def covered(q, children):
        start = (q, frozenset(children))
        seen = {start}
        queue = deque([start])
        while queue:
            p, others = queue.popleft()
            if p in final and final.isdisjoint(others):
                return False
            for a, e in enumerate(machine.edges[p]):
                if e is None:
                    continue
                dest = frozenset(row[0] for r in others if (row := machine.edges[r][a]))
                pair = e[0], dest
                if e[0] not in dest and pair not in seen:
                    if len(seen) >= 512:
                        return False
                    seen.add(pair)
                    queue.append(pair)
        return True

    basis = {}
    for q in sorted(states, key=lambda p: len(smaller[p])):
        children = set().union(*(basis[p] for p in smaller[q]))
        children = {p for p in children if not any(p in smaller[r] for r in children)}
        basis[q] = children if children and covered(q, children) else {q}
    return basis, smaller


def check_schedule(costs, machine, low, high, arcs, final):
    # For every input mask, the scan may choose a subset of the allowed
    # prices. The resulting NFA must accept exactly the original DFA language.
    width = costs.masks
    start = (0, 1)
    seen = {start}
    queue = deque([start])
    while queue:
        p, active = queue.popleft()
        if (machine.final[p] is not None) != any(active >> q & 1 for q in final):
            raise Unsupported("changed accepting suffixes")
        for a, edge in enumerate(machine.edges[p]):
            nxt = 0
            for t, src, mask, dest in arcs:
                if t == a // width and mask & a == mask and active >> src & 1:
                    nxt |= 1 << dest
            if not edge:
                if nxt:
                    raise Unsupported("transition to dead language")
                continue
            pair = edge[0], nxt
            if pair not in seen:
                if len(seen) >= 4096:
                    raise Unsupported("mask equivalence budget")
                seen.add(pair)
                queue.append(pair)

    # Every admissible input tag sequence must have a solution when all
    # prices are allowed. Beyond the minimum length only the state matters.
    queue = deque([(0, 0)])
    known = {(0, 0)}
    while queue:
        n, p = queue.popleft()
        if n >= low and machine.final[p] is None:
            raise Unsupported("incomplete input projection")
        if n >= high:
            continue
        for edge in machine.edges[p][width - 1 :: width]:
            if not edge:
                raise Unsupported("incomplete input projection")
            key = min(low, n + 1), edge[0]
            if key not in known:
                known.add(key)
                queue.append((n + 1, edge[0]))
    return len(seen)


def schedule(costs, machine, low, high):
    basis, smaller = residual_basis(machine)
    width = costs.masks
    live = [0]
    arcs = []
    for p in live:
        for t in range(len(costs.alphabet)):
            row = machine.edges[p][t * width : (t + 1) * width]
            keep = []
            for mask, edge in enumerate(row):
                if edge is None:
                    continue
                for q in sorted(basis[edge[0]]):
                    # A cheaper subset wins if its target admits all the same suffixes.
                    if any(k & mask == k and (q == r or q in smaller[r]) for k, r in keep):
                        continue
                    keep.append((mask, q))
                    if q not in live:
                        live.append(q)
                    arcs.append((t, live.index(p), mask, live.index(q)))
    final = tuple(i for i, q in enumerate(live) if machine.final[q] is not None)
    pairs = check_schedule(costs, machine, low, high, arcs, final)
    return tuple(live), tuple(arcs), final, pairs


@dataclass(frozen=True)
class CostScan:
    costs: Costs
    machine: Control
    states: tuple
    arcs: tuple
    final: tuple
    equivalence_pairs: int
    discovery: dict = field(compare=False)

    def describe(self):
        return {
            "topology": "scan",
            "operator": "regular-cost",
            "finite_states": len(self.states),
            "arcs_before": sum(e is not None for row in self.machine.edges for e in row),
            **asdict(self),
        }

    def evaluate(self, x):
        tags, rows = self.costs.unpack(x)
        val, _ = self.costs.optimum(self.machine, tags, rows)
        if val is None:
            return None
        return self.costs.direction * (val - self.costs.bias(rows))

    def plans(self, schema):
        c = self.costs
        n = schema.fields[c.length]["max"]
        if n >= 2**31 or n * sum(col.maximum for col in c.cols) >= (
            2**31 if schema.kind == "int" else 2**63 - 1
        ):
            return
        work = n
        if schema.domain.cases:
            work = schema.domain.total.get(c.length, n * schema.domain.cases["max"])
        q = len(self.states)
        a = len(self.arcs)
        ops = work * (4 * a + 2 * q + c.masks + len(c.cols))
        yield Plan(
            "cost-automaton",
            "O(N (states + arcs + masks))",
            ops,
            2 * q + c.masks,
            schema.input_bytes() + 16 * a + 8 * (2 * q + c.masks) + 65536,
            "int64",
            ("nonnegative per-position prices", "regular language of normalized cost masks"),
        )

    def cpp(self, plan):
        c = self.costs
        items = []
        for col, d in zip(c.cols, c.offsets, strict=True):
            v = col.cpp()
            items.append(f"i+1<n?{v}:0" if d else v)
        masks = ["0"]
        for j in range(len(items)):
            masks += [(s + "+" if s != "0" else "") + f"v{j}" for s in masks]
        declarations = "".join(f"const long long v{j}={v};" for j, v in enumerate(items))
        packed = [f"{{{t}, {p}, {m}, {q}}}" for t, p, m, q in self.arcs]
        edges = ",\n        ".join(", ".join(packed[j : j + 6]) for j in range(0, len(packed), 6))
        tags = "".join(
            f"if(x.{c.tag}[i]=={repr(s) if s.isascii() and s.isalnum() else ord(s)})tag={t};"
            for t, s in enumerate(c.alphabet)
            if t
        )
        return f"""
        Answer solve(const Input& x){{
            constexpr int states={len(self.states)};
            constexpr long long inf=LLONG_MAX;
            // 入力の種類、遷移元、加算する費用の集合、遷移先を並べる。
            struct Edge{{int tag,from,mask,to;}};
            // clang-format off
    constexpr Edge edges[]={{
        {edges}
    }};
            // clang-format on
            const int n=x.{c.length};
            array<long long,states> dp,next;
            dp.fill(inf);
            dp[0]=0;
            {"long long base=0;" if c.complement else ""}
            for(int i=0;i<n;++i){{
                {declarations}
                const long long cost[]={{{", ".join(masks)}}};
                {"base+=cost[" + str(c.complement) + "];" if c.complement else ""}
                {"int tag=0;" + tags if c.tag else ""}
                // 同じ続きを選べる履歴のうち、費用が最小のものを残す。
                next.fill(inf);
                for(auto e:edges){{
                    if({"e.tag!=tag||" if c.tag else ""}dp[e.from]==inf)continue;
                    next[e.to]=min(next[e.to],dp[e.from]+cost[e.mask]);
                }}
                dp=next;
            }}
            long long best=min({{{", ".join(f"dp[{q}]" for q in self.final)}}});
            {"// 常に含めた費用を差し引き、元の目的関数に戻す。" if c.complement else ""}
            return {("best-base" if c.direction == 1 else "base-best") if c.complement else ("best" if c.direction == 1 else "-best")};
        }}"""
