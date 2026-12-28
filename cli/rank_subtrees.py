"""Infer equal ranks at both ends of selected edges from paired rooted contexts."""

from dataclasses import asdict, dataclass
from pathlib import Path
from string import Template

from identify import identify
from indexed import Plan
from series_product import prime
from tree_factors import TreeFactors


def witness(r):
    # A root with one child of each lower rank. Joining identical
    # roots forces rank r on one edge, with no smaller witness.
    edges = []
    for _ in range(r):
        n = len(edges) + 1
        edges += [(u + n, v + n) for u, v in edges] + [(0, n)]
    return edges


@dataclass(frozen=True)
class RankSubtrees:
    tree: object
    mod: int
    singleton: int
    first: int
    ratio: int

    def describe(self):
        return dict(topology="tree", operator="incident ranks", **asdict(self))

    def evaluate(self, x):
        graph = self.tree.graph(x)
        ans = 0

        # Sparse subset product. Each vertex supplies an interval of
        # ranks with one hole for its parent, or a full interval at the top.
        def visit(i, parent):
            nonlocal ans
            dp = {0: 1}
            for j in graph[i]:
                if j == parent:
                    continue
                child = visit(j, i)
                nxt = dp.copy()
                for mask, v in dp.items():
                    for k, w in child.items():
                        if not mask & k:
                            nxt[mask | k] = (nxt.get(mask | k, 0) + v * w) % self.mod
                dp = nxt
            ret = {}
            for mask, v in dp.items():
                if not mask & (mask + 1):
                    ans += v if mask else self.singleton
                gap = (2 << mask.bit_count()) - 1 - mask
                if gap > 0 and not gap & (gap - 1) and not gap & mask:
                    ret[gap] = (
                        ret.get(gap, 0) + v * self.first * pow(self.ratio, gap.bit_length() - 1, self.mod)
                    ) % self.mod
            return ret

        visit(0, -1)
        return ans % self.mod

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        if n >= 1 << 28:
            return
        d = n.bit_length()
        cells = n * (d + 4)
        yield Plan(
            "rank-subtrees",
            "O(N log²(N+1))",
            n * (3 * d * d + 10 * d + 30),
            cells,
            s.input_bytes() + 4 * cells + 160 * n + 65536,
            "modint",
            (
                "incident ranks are a permutation of 1 through the selected degree",
                "the two endpoints agree on the rank of each edge",
                "edge weights form a geometric progression in rank",
            ),
        )

    def cpp(self, plan):
        t = self.tree
        return Template(Path(__file__).with_suffix(".cpp.in").read_text()).substitute(
            TREE=TreeFactors(t.edges, t.n, t.base, "", "").traversal(),
            MOD=self.mod,
            SINGLE=self.singleton,
            FIRST=self.first,
            RATIO=self.ratio,
        )


def infer_ranks(s, oracle, log):
    from branch_series import probes
    from reroot import Tree

    if s.kind != "modular" or len(s.fields) != 2 or len(s.graphs) != 1 or s.missing is not None:
        return []
    name, spec = next(iter(s.graphs.items()))
    n = spec["vertices"]
    if spec["type"] != "tree" or any(r["kind"] != "sum" for r in s.domain.constraints):
        return []
    lo, hi = s.small_bounds(n)
    p = s.output["modulus"]
    if lo > 2 or not 8 <= hi <= 24 or not prime(p):
        return []
    tree = Tree(n, name, spec.get("base", 1))
    two = oracle.ask(tree.make(witness(1)))
    three = oracle.ask(tree.make([(0, 1), (1, 2)]))
    single = (2 * two - three) % p
    first = (two - 2 * single) % p
    if not first:
        return []
    # The path with four vertices is the smallest rank-two context.
    # Subtract all proper connected subtrees before reading its weight.
    delta = (oracle.ask(tree.make(witness(2))) - 4 * single - 3 * first) % p
    if not delta:
        return []
    model = RankSubtrees(tree, p, single, first, delta * pow(first, -3, p) % p)
    x = tree.make(witness(3))
    if model.evaluate(x) != oracle.ask(x):
        return []
    return identify(s, oracle, [model], probes(tree, lo, hi), log)
