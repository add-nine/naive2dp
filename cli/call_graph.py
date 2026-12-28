"""Explore raw states reached by prefixes and compare continuations under state projections."""

from dataclasses import dataclass, field

from call_models import recover
from call_trace import decode, instrument, sequence
from continuations import Unsupported, check
from contract import Failure
from experiments import Observations, distinguish, priority, select
from identify import observations


@dataclass
class Graph:
    seed: tuple | None = None
    edges: dict = field(default_factory=dict)
    terminal: dict = field(default_factory=dict)
    branches: dict = field(default_factory=dict)
    # Keys include the actual suffix. Different remaining inputs cannot witness
    # a failure of a proposed state equivalence.
    returns: dict = field(default_factory=dict)

    def add(self, word, root, frames, query):
        if self.seed is None:
            self.seed = root
        check(root == self.seed)
        for (i, q), row in frames.items():
            key = q, word[i:]
            if self.returns.setdefault(key, (row.value, query))[0] != row.value:
                raise ValueError("nonstationary return")
            if i == len(word):
                check(self.terminal.setdefault(q, row.value) == row.value)
            else:
                pair = q, word[i]
                if self.edges.setdefault(pair, row.children) != row.children:
                    raise ValueError("nonstationary calls")
                tests = row.yes, row.no
                if self.branches.setdefault(pair, tests) != tests:
                    raise ValueError("nonstationary branch")

    def advance(self, states, a):
        return frozenset(t for q in states for t in self.edges[q, a])

    def missing(self, states, a):
        return sum((q, a) not in self.edges for q in states)


def cover(graph, probe, letters, low, high, budget):
    """One prefix can exercise a whole set of states. Drop dominated prefixes."""
    probe((letters[0],) * low)
    level = [((), frozenset([graph.seed]))]
    done = set()
    required = set()
    for depth in range(min(8, high) + 1):
        budget.remaining()
        if depth >= low:
            for prefix, states in level:
                if not states.issubset(graph.terminal):
                    probe(prefix)
                required.update(states)
            if required <= done:
                return
        if depth >= high or depth >= 8:
            raise ValueError("incomplete transition cover")
        frontier = [(p, states, a) for p, states in level for a in letters]
        check(len(frontier) <= 4096)
        while frontier:
            budget.remaining()
            best, useful = select(frontier, lambda t: priority(missing=graph.missing(t[1], t[2])))
            if not useful:
                break
            p, states, a = best
            probe(p + (a,) + (letters[0],) * max(0, low - depth - 1))
            check(not graph.missing(states, a))
            frontier.remove(best)
        # For the minimum-length prefix we may have skipped terminal values.
        # Explore its reachable states again after crossing that boundary.
        if depth >= low:
            done.update(required)
        candidates = {}
        for prefix, states in level:
            for a in letters:
                reached = graph.advance(states, a)
                if reached and not reached <= done:
                    candidates.setdefault(reached, prefix + (a,))
        if not candidates:
            return
        level = []
        covered = set()
        for states in sorted(candidates, key=len, reverse=True):
            if states <= covered:
                continue
            level.append((candidates[states], states))
            covered.update(states)
        check(len(covered) <= 2048 and len(level) <= 256)
    raise ValueError("incomplete transition cover")


def challenge(trace, model, schema, oracle):
    """A one-symbol edit can affect a branch without affecting the final answer.
    Ask whether the same edit is visible after a common continuation.
    """
    n, key, letters, _ = model.layout
    high = schema.small_bounds(n)[1]
    pairs = [p["queries"] for p in trace["comparisons"] if not p["delta"] and p["branches"]]
    for left, right in pairs[:4]:
        a, b = (trace["queries"][j]["input"] for j in (left, right))
        if a[n] >= high:
            continue

        def extend(x, c):
            return {**x, n: x[n] + 1, key: x[key] + (c if isinstance(c, str) else [c])}

        options = ((extend(a, c), extend(b, c)) for c in letters)
        test = distinguish(options, model.evaluate, oracle.budget)
        if test:
            u, v, predicted = test
            actual = oracle.ask(u), oracle.ask(v)
            trace["continuation"] = {
                "queries": [left, right],
                "suffix": [u[key][-1]],
                "values": actual,
                "predicted": predicted,
                "delta": (actual[1] - actual[0]) % model.mod,
            }
            if actual != predicted:
                raise ValueError("continuation refuted")
            return


def discover(schema, oracle, source, compile_unit, make_source, report):
    if "&&" not in source or "auto" not in source:
        return []
    try:
        layout = sequence(schema)
        n, key, letters, param = layout
        low, high = schema.small_bounds(n)
        values = [None]
        if param:
            l, r = schema.small_bounds(param)
            check(l == schema.fields[param]["min"] and l + 3 <= min(r, 6))
            values = range(l, min(l + 4, r) + 1)
        code, names, tests, memo = instrument(schema, source, layout)
    except (Unsupported, ValueError, RecursionError):
        return []
    trace = report["call_trace"] = {
        "arguments": names,
        "conditions": tests,
        "queries": [],
        "calls": 0,
        "memo_hits": 0,
        "comparisons": [],
        "coverage": [0, 0],
        "slices": [],
        "hypotheses": [],
    }
    mod = schema.output["modulus"]
    try:
        binary = compile_unit(make_source(schema, code), "calls")
        graphs = {v: Graph() for v in values}
        pairs = {}

        def collect(x, lines, y):
            index = len(trace["queries"])
            m = x[param] if param else None
            word = tuple(x[key])
            root, frames, hits, coverage = decode(lines, y, len(word), len(names), mod, memo)
            for j, bits in enumerate(coverage):
                trace["coverage"][j] |= bits
            trace["calls"] += len(lines)
            trace["memo_hits"] += hits
            check(trace["calls"] <= 180000)
            entry = {"input": x, "value": y, "calls": len(lines), "hits": hits}
            trace["queries"].append(entry)
            graph = graphs[m]
            graph.add(word, root, frames, index)
            if word:
                prefix = m, word[:-1]
                other = pairs.setdefault(prefix, (index, word[-1], y))
                if other[0] != index:
                    # Align frames before the edited symbol. Different branches
                    # can separate states even when the final sum is unchanged.
                    changes = 0
                    for i, q in frames:
                        if i == len(word) - 1:
                            if (q, other[1]) not in graph.branches:
                                raise ValueError("unaligned prefix")
                            a, b = graph.branches[q, other[1]]
                            c, d = graph.branches[q, word[-1]]
                            changes |= (a ^ c) | (b ^ d)
                    trace["comparisons"].append(
                        {"queries": [other[0], index], "delta": (y - other[2]) % mod, "branches": changes}
                    )
            return index

        observe = Observations(schema, oracle, binary, "Calls", 2 << 20, collect)
        for m, g in graphs.items():

            def probe(word, m=m):
                if len(observe.cache) >= 160:
                    raise ValueError("query limit")
                x = {n: len(word), key: "".join(word) if isinstance(letters[0], str) else list(word)}
                if param:
                    x[param] = m
                observe(x)

            cover(g, probe, letters, low, high, oracle.budget)
            trace["slices"].append(
                {"parameter": m, "states": len({q for q, a in g.edges}), "rows": len(g.edges)}
            )
        if param and schema.fields[param]["max"] > max(values):
            yes, no = trace["coverage"]
            unseen = ((1 << len(tests)) - 1) & ~(yes & no) & ~memo
            if unseen:
                trace["uncovered"] = [i for i in range(len(tests)) if unseen >> i & 1]
                raise ValueError("unobserved branch")
        model = recover(layout, graphs, mod, trace, oracle.budget)
        if model:
            challenge(trace, model, schema, oracle)
            for x, y in observations(schema, oracle):
                if not schema.same(model.evaluate(x), y):
                    trace["conflict"] = x
                    raise ValueError("inconsistent prediction")
            trace["status"] = "consistent"
            return [model]
        trace["status"] = "no unique quotient"
    except Failure as e:
        if not (e.kind.startswith("Calls") or e.kind == "CompileError"):
            raise
        trace["status"] = e.kind
    except (Unsupported, ValueError, StopIteration, RecursionError) as e:
        trace["status"] = str(e) or "insufficient evidence"
    return []
