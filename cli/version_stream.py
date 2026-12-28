"""Infer point effects and transfers independently, then schedule the version tree offline."""

from dataclasses import asdict, dataclass
from functools import reduce
from itertools import product
from operator import add, xor
from random import Random

from identify import consistent, valid_probe
from indexed import Plan

OPS = {"sum": add, "xor": xor, "min": min, "max": max}
CPP = {"sum": "a+b", "xor": "a^b", "min": "min(a,b)", "max": "max(a,b)", "set": "b"}
IDENTITY = {"sum": "0", "xor": "0", "min": "LLONG_MAX", "max": "LLONG_MIN"}


@dataclass(frozen=True)
class Layout:
    ops: str
    count: str
    owners: str
    width: str
    tag: str
    index: str
    read: int
    left: str
    right: str
    writes: tuple
    transfers: tuple

    def query(self, steps):
        fields = [self.tag, self.index, self.left, self.right]
        for _, pos, value in self.writes:
            fields.extend((pos, value))
        fields.extend(y for _, y in self.transfers)
        rows = []
        for code, x, y, z in steps:
            row = dict.fromkeys(fields, 0)
            row.update({self.tag: code, self.index: x})
            if code == self.read:
                row.update({self.left: y, self.right: z})
            for t, pos, value in self.writes:
                if code == t:
                    row.update({pos: y, value: z})
            for t, other in self.transfers:
                if code == t:
                    row[other] = y
            rows.append(row)
        return {self.count: len(rows), self.owners: 2, self.width: 3, self.ops: rows}


def layout(s):
    if (
        not s.filtered
        or s.output.get("modulus")
        or s.output.get("modulus_field")
        or len(s.fields) != 4
        or s.domain.structural
        or s.domain.cases
    ):
        return
    f = s.filtered
    ops, tag, read = f["array"], f["field"], f["value"]
    count = s.fields[ops]["length"]
    fields = s.fields[ops]["element"]["fields"]
    if (
        not 2 <= fields[tag]["max"] - fields[tag]["min"] <= 10
        or not -(1 << 30) <= fields[tag]["min"] <= fields[tag]["max"] < 1 << 30
    ):
        return
    groups = {k: [] for k in range(fields[tag]["min"], fields[tag]["max"] + 1)}
    fixed = []
    targets = {}
    prefix = ops + "[*]."
    for b in s.domain.constraints:
        if b["kind"] != "bound" or "coeff" in b or not b["left"].startswith(prefix):
            return
        targets.setdefault(b["left"][len(prefix) :], []).append(b["right"])
    for key, spec in fields.items():
        if spec["type"] not in ("int", "int64"):
            return
        if key == tag:
            continue
        if key in targets and spec["min"] != 1:
            return
        if g := spec.get("when"):
            if g["field"] != tag:
                return
            groups[g["value"]].append(key)
        else:
            fixed.append(key)
    if len(fixed) != 1 or len(groups[read]) != 2:
        return
    index = fixed[0]
    left, right = groups.pop(read)
    if targets.get(right) == [prefix + left]:
        left, right = right, left
    if (
        targets.get(left) != [prefix + right]
        or len(targets.get(right, [])) != 1
        or len(targets.get(index, [])) != 1
    ):
        return
    owners, width = targets[index][0], targets[right][0]
    if {count, ops, owners, width} != set(s.fields):
        return
    writes, transfers = [], []
    for t, group in groups.items():
        if len(group) == 1 and targets.get(group[0]) == [owners]:
            transfers.append((t, group[0]))
        elif len(group) == 2:
            p, v = group
            if p not in targets:
                p, v = v, p
            if targets.get(p) != [width] or v in targets:
                return
            writes.append((t, p, v))
        else:
            return
    if writes and transfers and s.small_bounds(count)[1] >= 5:
        return Layout(
            ops, count, owners, width, tag, index, read, left, right, tuple(writes), tuple(transfers)
        )


@dataclass(frozen=True)
class Versions:
    stream: Layout
    fold: str
    writes: tuple
    transfers: tuple

    def describe(self):
        return dict(topology="version tree", operator="range fold with rollback", **asdict(self))

    def evaluate(self, x):
        b = self.stream
        # Sparse immutable snapshots avoid allocating the Cartesian product.
        data = {}
        out = []
        for row in x[b.ops]:
            tag, i = row[b.tag], row[b.index]
            a = data.get(i, {})
            if tag == b.read:
                l, r = row[b.left], row[b.right]
                values = [v for j, v in a.items() if l <= j <= r]
                if len(values) < r - l + 1:
                    values.append(0)
                out.append(reduce(OPS[self.fold], values))
            for t, key, field, op in self.writes:
                if tag == t:
                    j, v = row[key], row[field]
                    data[i] = {**a, j: v if op == "set" else OPS[op](a.get(j, 0), v)}
            for t, key, op in self.transfers:
                if tag == t:
                    j = row[key]
                    other = data.get(j, {})
                    if op != "reverse":
                        data[i] = other
                    if op != "copy":
                        data[j] = a
        return out

    def bounded_evaluate(self, x):
        if x[self.stream.count] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        b = self.stream
        n, m, q = (s.fields[k]["max"] for k in (b.owners, b.width, b.count))
        fields = s.fields[b.ops]["element"]["fields"]
        cap = max(max(abs(fields[v]["min"]), abs(fields[v]["max"])) for _, _, v, _ in self.writes)
        if max(n, m, q) >= 1 << 28 or cap * q >= 1 << 61:
            return
        if any(op == "xor" for *_, op in self.writes) and any(op == "sum" for *_, op in self.writes):
            return
        if any(op == "xor" for *_, op in self.writes) and any(
            fields[v]["min"] < 0 for _, _, v, _ in self.writes
        ):
            return
        yield Plan(
            "version-fold",
            "O(N + M + Q log(M+1))",
            n + 4 * m + q * (24 + 10 * m.bit_length()),
            n + 4 * m + 10 * q,
            s.input_bytes() + 8 * n + 48 * m + 192 * q + 65536,
            "int64",
            ("zero initial arrays", "point effects", "snapshot or swap", "associative range fold"),
        )

    def cpp(self, plan):
        b = self.stream
        handlers = []
        for t, key, op in self.transfers:
            v = f"root[e.{key}-1]"
            expr = {"copy": f"id={v}", "reverse": f"{v}=id", "swap": f"swap(id,{v})"}[op]
            handlers.append(f"if(e.{b.tag}=={t}){{{expr};continue;}}")
        effects = []
        for t, key, value, op in self.writes:
            effects.append(f"""if(e.{b.tag}=={t}){{
                child[id].push_back(++size);
                id=size;
                writes[id]={{int(e.{key}-1),e.{value},int(e.{b.tag})}};
            }}""")
        assignments = "".join(f"if(t=={t})return {CPP[op]};" for t, _, _, op in self.writes)
        return f"""#include <atcoder/segtree>
        long long combine(long long a,long long b){{return {CPP[self.fold]};}}
        long long range_unit(){{return {IDENTITY[self.fold]};}}
        Answer solve(const Input& x){{
            int q=x.{b.count},size=0;
            struct Update{{int pos; long long value; int type;}};
            struct Query{{int l,r,id;}};
            vector<Update> writes(q+1);
            vector<vector<Query>> queries(q+1);
            vector<vector<int>> child(q+1);
            vector<int> root(x.{b.owners});
            Answer ans;
            // 各配列がどの版を指すかを管理し、要素を更新したときだけ新しい版を作る。
            for(const auto& e:x.{b.ops}){{
                int& id=root[e.{b.index}-1];
                if(e.{b.tag}=={b.read}){{
                    queries[id].push_back({{int(e.{b.left}-1),int(e.{b.right}),int(ans.size())}});
                    ans.push_back(0);
                    continue;
                }}
                {"".join(handlers)}
                {"".join(effects)}
            }}
            auto apply=[](long long a,long long b,int t)->long long{{{assignments}return a;}};
            atcoder::segtree<long long,combine,range_unit> seg(vector<long long>(x.{b.width},0));
            // 版の木を深さ優先でたどり、子から戻るときに更新した位置を元に戻す。
            vector<int> stack={{0}};
            while(!stack.empty()){{
                int v=stack.back();
                stack.pop_back();
                if(v<0){{
                    auto u=writes[~v];
                    seg.set(u.pos,u.value);
                    continue;
                }}
                if(v){{
                    auto& u=writes[v];
                    long long old=seg.get(u.pos);
                    seg.set(u.pos,apply(old,u.value,u.type));
                    u.value=old;
                    stack.push_back(~v);
                }}
                for(auto [l,r,id]:queries[v])ans[id]=seg.prod(l,r);
                for(int w:child[v])stack.push_back(w);
            }}
            return ans;
        }}"""


def infer_versions(s, oracle, seed, log):
    b = layout(s)
    if not b:
        return []

    def refine(pool, steps):
        x = b.query(steps)
        if not valid_probe(s, x):
            return []
        y = oracle.ask(x)
        return [m for m in pool if m.evaluate(x) == y]

    # Isolate each point operation on one array. A singleton exposes its
    # action; a wider interval distinguishes the reduction independently.
    read = b.read
    writes = []
    folds = set(OPS)
    for code, pos, name in b.writes:
        pool = [Versions(b, f, ((code, pos, name, op),), ()) for f, op in product(sorted(folds), CPP)]
        for p, q in ((5, 3), (3, 6), (-2, 4)):
            if not all(
                s.small_bounds(b.ops + "[$i]." + name)[0] <= v <= s.small_bounds(b.ops + "[$i]." + name)[1]
                for v in (p, q)
            ):
                continue
            pool = refine(
                pool, [(code, 1, 1, p), (code, 1, 1, q), (read, 1, 1, 1), (code, 1, 2, p), (read, 1, 1, 2)]
            )
            if len(pool) == 1:
                break
        if len(pool) != 1:
            return []
        writes.extend(pool[0].writes)
        folds = {pool[0].fold}
    fold = next(iter(folds))
    transfers = []
    write = writes[0][0]
    for t, field in b.transfers:
        pool = [Versions(b, fold, tuple(writes), ((t, field, op),)) for op in ("copy", "reverse", "swap")]
        for value in (3, -2):
            example = [(write, 1, 1, value), (t, 1, 2, 0), (read, 1, 1, 1), (read, 2, 1, 1), (read, 1, 1, 2)]
            if not valid_probe(s, b.query(example)):
                continue
            pool = refine(pool, example)
            if len(pool) == 1:
                break
        if len(pool) != 1:
            return []
        transfers.extend(pool[0].transfers)
    model = Versions(b, fold, tuple(writes), tuple(transfers))
    rng = Random(seed)
    # Reuse the source after a transfer to distinguish snapshots from aliases.
    for t, _, op in transfers:
        src, dst = (1, 2) if op == "reverse" else (2, 1)
        example = [(write, src, 1, 3), (t, 1, 2, 0), (write, src, 1, 5), (read, dst, 1, 1), (read, src, 1, 1)]
        if not refine([model], example):
            return []
    for i in range(12):
        x = s.draw(rng, i + 2)
        if oracle.ask(x) != model.evaluate(x):
            return []
    log("version-fold", **model.describe())
    return consistent(s, oracle, [model])
