"""Infer nearest-selected-ancestor compatibility and compile a capacity transformer."""

from dataclasses import asdict, dataclass
from itertools import permutations, product
from random import Random

from identify import identify, valid_probe
from indexed import Plan
from tree_series import Rooted


def invocations(n, d):
    # A heavy child transforms the common incoming row once. A light
    # child may see d distinct rows. Maximize over integer partitions of
    # the light forest, constraining each part by the largest child.
    forest = [[0] * (n + 1) for _ in range(n + 1)]
    cost = [0]
    for i in range(1, n + 1):
        cost.append(1 + max((cost[h] + d * forest[h][i - 1 - h] for h in range(1, i)), default=0))
        for j in range(1, n + 1):
            forest[i][j] = max(forest[i - 1][j], forest[i][j - i] + cost[i] if j >= i else 0)
    # Each light component is also solved once from the zero row.
    return cost[n] + (cost[n] - n) // (d - 1)


@dataclass(frozen=True)
class TreeResource:
    tree: Rooted
    cap: str
    items: str
    value: str
    cost: str
    color: str
    start: int
    edge: tuple
    transparent: bool

    def describe(self):
        return dict(topology="rooted tree", operator="resource transfer", **asdict(self))

    def evaluate(self, x):
        # A sparse max-plus convolution interpreter is independent of
        # the dense heavy-child schedule used in the emitted program.
        children = self.tree.children(x)
        k = x[self.cap]
        d = len(self.edge)
        result = [0] * len(children)

        def visit(i):
            it = x[self.items][i]
            score, weight, c = it[self.value], it[self.cost], it[self.color] - self.start
            rows = [{0: 0} for _ in range(d)]
            for j in children[i]:
                branch = visit(j)
                for z in range(d):
                    combined = {}
                    for a, b in rows[z].items():
                        for u, v in branch[z].items():
                            if a + u <= k:
                                combined[a + u] = max(combined.get(a + u, 0), b + v)
                    rows[z] = combined
            keep = {a + weight: b + score for a, b in rows[c].items() if a + weight <= k}
            result[i] = max(keep.values())
            if not self.transparent:
                rows = [{0: 0} for _ in range(d)]
            for z, row in enumerate(rows):
                if self.edge[z][c]:
                    for a, b in keep.items():
                        row[a] = max(row.get(a, 0), b)
            return rows

        visit(0)
        return result

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        k = s.fields[self.cap]["max"] + 1
        d = len(self.edge)
        r = max(sum(col) for col in zip(*self.edge))
        cost = invocations(n, d)
        cells = k * (d * (n.bit_length() + 2) + 1)
        yield Plan(
            "resource-transform",
            "O(X N^log2(D+1))",
            (1 + r) * cost * k,
            cells,
            8 * cells + 512 * n + 65536,
            "int64",
            (
                "each subtree root is required in its own answer",
                "compatibility depends only on the colors at both ends of a retained edge",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        flags = ", ".join("{" + ", ".join(str(int(v)) for v in row) + "}" for row in self.edge)
        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            TREE=self.tree.traversal(),
            X=self.cap,
            D=len(self.edge),
            TABLE=flags,
            ITEMS=self.items,
            WEIGHT=self.cost,
            COLOR=self.color,
            START=self.start,
            VALUE=self.value,
            PRUNE=str(not self.transparent).lower(),
        )


def infer_tree_resources(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or len(s.fields) != 4
        or s.domain.cases
        or set(s.output) - {"type", "length", "line"}
        or len(s.domain.constraints) != 2
    ):
        return []
    n = s.output["length"]
    if n not in s.fields or not 1 <= s.fields[n].get("min", 0) <= 2 or s.fields[n]["max"] > 512:
        return []
    r = next((r for r in s.domain.constraints if r["kind"] == "parents"), None)
    if not r or s.fields[r["array"]]["length"] != n:
        return []
    tree = Rooted(n, r["array"], r["base"], True)
    if not s.small_bounds(n)[0] <= 2 or not 4 <= s.small_bounds(n)[1] <= 20:
        return []
    for a, cap in permutations(set(s.fields) - {tree.field, n}):
        arr = s.fields[a]
        fields = arr.get("element", {}).get("fields", {})
        if len(fields) != 3 or arr.get("length") != n or arr.get("offset"):
            continue
        for val, w, col in permutations(fields):
            if {"kind": "bound", "left": a + "[*]." + w, "right": cap} not in s.domain.constraints:
                continue
            if any(
                t["type"] not in ("int", "int64") or t["min"] < 0
                for t in (fields[val], fields[w], fields[col], s.fields[cap])
            ):
                continue
            if fields[val]["max"] * s.fields[n]["max"] >= 1 << 63 or s.fields[cap]["max"] >= 1 << 31:
                continue
            base = fields[col]["min"]
            d = fields[col]["max"] - base + 1
            if not 2 <= d <= 6 or base >= 1 << 30:
                continue

            if hit := recover(s, oracle, seed, log, tree, cap, a, val, w, col, base, d):
                return hit
    return []


def recover(s, oracle, seed, log, tree, cap, a, val, w, col, base, d):
    def point(colors, scores, costs, chain=True):
        parents = [i if chain else 0 for i in range(len(colors) - 1)]
        items = [{val: b, w: u, col: c + base} for c, b, u in zip(colors, scores, costs)]
        return {**tree.plant(parents), cap: 2, a: items}

    table = []
    for u, v in product(range(d), repeat=2):
        x = point([u, v], [2, 3], [1, 1])
        if not valid_probe(s, x):
            break
        y = oracle.ask(x)
        if y not in ([2, 3], [5, 3]):
            break
        table.append(y[0] == 5)
    if len(table) != d * d or not any(table):
        return []
    edge = tuple(tuple(table[i : i + d]) for i in range(0, len(table), d))
    models = [TreeResource(tree, cap, a, val, w, col, base, edge, b) for b in (True, False)]

    def probes():
        for u, v in product(range(d), repeat=2):
            if edge[u][v]:
                yield point([u, u, v], [2, 3, 3], [1, 2, 1])
        rng = Random(seed)
        for _ in range(20):
            yield point(
                [rng.randrange(d) for _ in range(4)],
                [2, 3, 2, 3],
                [rng.randrange(3) for _ in range(4)],
                rng.randrange(2),
            )

    return identify(s, oracle, models, (x for x in probes() if valid_probe(s, x)), log)
