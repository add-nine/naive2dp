"""Compile closed call graphs and affine multiplicity laws over their quotients."""

import json
from collections import Counter
from dataclasses import dataclass
from functools import cached_property

from continuations import check
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from sparse_rows import SparseRows
from transducers import packed, partition


def symbol(key, letters):
    if isinstance(letters[0], str):
        return f"string_view({json.dumps(''.join(letters))}).find(x.{key}[i])"
    return f"x.{key}[i]-({letters[0]})" if letters[0] else f"x.{key}[i]"


@dataclass
class Table:
    layout: tuple
    mod: int
    terminal: tuple
    rows: tuple

    def describe(self):
        return {
            "topology": "call-graph",
            "states": len(self.rows),
            "transitions": sum(len(e) for row in self.rows for e in row),
        }

    def evaluate(self, x):
        _, key, letters, _ = self.layout
        dp = {0: 1}
        for a in x[key]:
            j = letters.index(a)
            nxt = Counter()
            for q, w in dp.items():
                for t, count in self.rows[q][j]:
                    nxt[t] = (nxt[t] + w * count) % self.mod
            dp = nxt
        return sum(w * self.terminal[q] for q, w in dp.items()) % self.mod

    @cached_property
    def maps(self):
        return SparseRows(tuple(zip(*self.rows, strict=True)), self.mod)

    def plans(self, s):
        n, _, letters, _ = self.layout
        q = len(self.rows)
        for shared in (False, True):
            work, cells = self.maps.cost(shared)
            if cells + q <= 65000:
                yield Plan(
                    "shared-sums" if shared else "call-table",
                    "O(N (Q + E))",
                    s.fields[n]["max"] * (work + len(letters)),
                    cells + 3 * q,
                    s.input_bytes() + 4 * (cells + 3 * q) + 65536,
                    "modint",
                    ("stationary additive calls on each reachable state and symbol",),
                )

    def cpp(self, plan):
        n, key, letters, _ = self.layout
        arrays, update = self.maps.cpp(plan.schedule == "shared-sums")
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int Q={len(self.rows)};
            {arrays}
            // clang-format off
            array<Mint,Q> dp={{
                {packed(self.terminal)}
            }};
            // clang-format on
            // 後ろから一文字ずつ加え、各状態から残りを作る方法を数える。
            array<Mint,Q> next;
            for(int i=x.{n};i-->0;){{
                int a={symbol(key, letters)};
                {update}
                dp.swap(next);
            }}
            return dp[0].val();
        }}
        """


def finite(layout, g, mod, budget):
    letters = layout[2]
    states = [g.seed, *sorted({q for q, a in g.edges} - {g.seed})]
    ids = {q: i for i, q in enumerate(states)}
    check(len(states) <= 2048)

    def refine(i, classes):
        if not i:
            budget.remaining()
        q = states[i]
        row = []
        for a in letters:
            counts = Counter()
            for t, c in g.edges[q, a].items():
                counts[classes[ids[t]]] += c
            row.append(tuple(sorted(counts.items())))
        return tuple(row)

    # A state that occurs only below the minimum input length has no required
    # terminal response. Keep it distinct from an observed zero during refinement.
    terminal, rows = partition([g.terminal.get(q) for q in states], refine)
    return Table(layout, mod, tuple(v or 0 for v in terminal), rows)


@dataclass
class CounterModel:
    layout: tuple
    mod: int
    offset: int
    reward: int
    rules: tuple

    def describe(self):
        return {"topology": "call-counter", "offset": self.offset, "reward": self.reward, "rules": self.rules}

    def evaluate(self, x):
        _, key, letters, param = self.layout
        m = x[param]
        dp = {0: 1}
        for a in x[key]:
            nxt = Counter()
            for h, w in dp.items():
                for d, (b, u, v) in self.rules[letters.index(a)]:
                    if 0 <= h + d <= m + self.offset:
                        nxt[h + d] = (nxt[h + d] + w * (b + u * h + v * m)) % self.mod
            dp = nxt
        return sum(dp.values()) * self.reward % self.mod

    def width(self):
        return max(d for row in self.rules for d, _ in row)

    def plans(self, s):
        n, _, letters, m = self.layout
        length = s.fields[n]["max"]
        cap = min(length * self.width(), s.fields[m]["max"] + self.offset)
        cells = 2 * (cap + 1)
        work = length * ((cap + 1) * (2 + 5 * max(map(len, self.rules))) + len(letters))
        if cap < 2**30:
            yield Plan(
                "call-counter",
                "O(N min(N, M + 1))",
                work,
                cells,
                s.input_bytes() + 4 * cells + 65536,
                "modint",
                (
                    "stationary additive calls",
                    "counter bound M + constant",
                    "affine multiplicities within the bound",
                ),
            )

    def cpp(self, plan):
        n, key, letters, param = self.layout
        operations = []
        for j, row in enumerate(self.rules):
            updates = []
            for delta, w in row:
                t = "h" if not delta else f"h{delta:+}"
                guard = "if(" + t + (">=0" if delta < 0 else "<=limit") + ")" if delta else ""
                count = linear_cpp(w, ("1", "h", "m"))
                factor = "" if count == "1LL" else f"*({count})"
                updates.append(f"{guard}next[{t}]+=dp[h]{factor};")
            operations.append(f"case {j}: {' '.join(updates)} break;")
        width = self.width()
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const long long m=x.{param};
            const int limit=min({self.width()}LL*x.{n},m{self.offset:+});
            vector<Mint> dp(limit+1),next(limit+1);
            dp[0]=1;
            // 同じ添字に移る選択肢の個数を掛けて、次の層に足す。
            for(int i=0;i<x.{n};++i){{
                int a={symbol(key, letters)};
                fill(next.begin(),next.end(),0);
                for(int h=0;h<=min(limit,{"i" if width == 1 else f"i*{width}"});++h){{
                    switch(a){{{" ".join(operations)}}}
                }}
                dp.swap(next);
            }}
            Mint ans=0;
            for(auto v:dp)ans+=v;
            return {"ans" if self.reward == 1 else f"(ans*{self.reward})"}.val();
        }}
        """


def compare_returns(graph, project, report):
    seen = {}
    for (q, suffix), (y, index) in graph.returns.items():
        key = project(q), suffix
        r, z, j = seen.setdefault(key, (q, y, index))
        if z != y:
            report.update(
                status="different returns", states=[r, q], suffix=suffix, values=[z, y], queries=[j, index]
            )
            return False
    return True


def quotient(graph, project, report):
    """Check terminal values and total multiplicity to each destination class."""
    if not compare_returns(graph, project, report):
        return
    rows = {}
    origins = {}
    for (q, a), edges in graph.edges.items():
        key = project(q), a
        counts = Counter()
        for t, c in edges.items():
            counts[project(t)] += c
        if rows.setdefault(key, counts) != counts:
            report.update(
                status="different successors",
                states=[origins[key], q],
                symbol=a,
                counts=[sorted(rows[key].items()), sorted(counts.items())],
            )
            return
        origins[key] = q
    return rows


def counter(layout, graphs, mod, project, info):
    letters = layout[2]
    samples = {a: {} for a in letters}
    offsets = set()
    for m, g in graphs.items():
        info["parameter"] = m
        rows = quotient(g, project, info)
        if not rows or project(g.seed) != 0:
            return
        domain = {h for h, a in rows}
        if min(domain) != 0 or max(domain) != len(domain) - 1:
            info["status"] = "noncontiguous"
            return
        offsets.add(max(domain) - m)
        for (h, a), counts in rows.items():
            samples[a][m, h] = counts
    if len(offsets) != 1:
        info["status"] = "inconsistent bound"
        return
    offset = offsets.pop()
    rules = []
    for a, rows in samples.items():
        deltas = sorted({t - h for (m, h), counts in rows.items() for t in counts})
        rule = []
        for d in deltas:
            if abs(d) > 2:
                info["status"] = "unsupported move"
                return
            fit = [((1, h, m), counts[h + d]) for (m, h), counts in rows.items() if 0 <= h + d <= m + offset]
            evidence = {"symbol": a, "move": d}
            weights = fit_integer(fit, unique=True, evidence=evidence)
            info.setdefault("systems", []).append(evidence)
            if weights is None or max(map(abs, weights)) > 4096:
                info["status"] = evidence["status"] if weights is None else "coefficient limit"
                return
            # On 0 <= h,h+d <= m+offset the extrema are on these two
            # boundary lines. Both slopes must stay nonnegative as m grows.
            _, u, v = weights
            if min(v, u + v) < 0:
                info["status"] = "negative extrapolation"
                return
            rule.append((d, weights))
        rules.append(tuple(rule))
    rewards = {y for g in graphs.values() for y in g.terminal.values()}
    if len(rewards) != 1 or not any(rules):
        return
    info["status"] = "consistent"
    return CounterModel(layout, mod, offset, rewards.pop(), tuple(rules))


def recover(layout, graphs, mod, trace, budget):
    if not layout[3]:
        table = finite(layout, graphs[None], mod, budget)
        trace["hypotheses"].append(
            {"projection": "stable partition", "classes": len(table.rows), "status": "consistent"}
        )
        return table
    check(all(len(g.seed) == 1 and all(q[0] >= 0 for q, a in g.edges) for g in graphs.values()))
    candidates = []
    for name, project in [
        ("constant", lambda q: 0),
        ("nonzero", lambda q: int(bool(q[0]))),
        ("identity", lambda q: q[0]),
        ("population", lambda q: q[0].bit_count()),
    ]:
        budget.remaining()
        info = {"projection": name, "status": "unsupported"}
        trace["hypotheses"].append(info)
        model = counter(layout, graphs, mod, project, info)
        if model and model not in candidates:
            # Reserve the last parameter slice to check the extrapolation.
            last = max(graphs)
            earlier = {k: g for k, g in graphs.items() if k != last}
            previous = counter(layout, earlier, mod, project, {})
            if previous == model:
                info["checked_parameter"] = last
                candidates.append(model)
            else:
                info["status"] = "insufficient parameter evidence"
    if len(candidates) == 1:
        return candidates[0]
