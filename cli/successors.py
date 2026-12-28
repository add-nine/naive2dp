"""Infer a deterministic successor and the readout on a partially completed transition."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify, valid_probe
from indexed import Plan


@dataclass(frozen=True)
class Successors:
    states: str
    events: str
    queries: str
    transition: tuple
    query: tuple
    earliest_finish: bool
    strict_start: bool
    strict_transfer: bool
    include_begin: bool
    include_end: bool
    reverse_output: bool

    def describe(self):
        return dict(topology="ordered events", operator="successor", **asdict(self))

    def evaluate(self, x):
        edges = [tuple(r[j] for j in self.transition) for r in x[self.events]]
        answer = []
        for row in x[self.queries]:
            at, state, end = (row[j] for j in self.query)
            strict = self.strict_start
            while True:
                options = [e for e in edges if e[0] == state and (e[2] > at or (not strict and e[2] == at))]
                if not options:
                    answer.extend((1, state))
                    break
                a, b, s, t = min(options, key=lambda e: (e[3], e[2]) if self.earliest_finish else e[2])
                if s > end or s == end and not self.include_begin:
                    answer.extend((1, state))
                    break
                if t > end or t == end and not self.include_end:
                    answer.extend((2, b, a) if self.reverse_output else (2, a, b))
                    break
                state, at, strict = b, t, self.strict_transfer
        return answer

    def bounded_evaluate(self, x):
        if len(x[self.events]) ** 2 * len(x[self.queries]) <= 1500000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.states]["max"]
        m, q = (s.fields[s.fields[k]["length"]]["max"] for k in (self.events, self.queries))
        log = max(1, m.bit_length())
        yield Plan(
            "event-successors",
            "O(N + (M+Q) log(M+1))",
            n + 12 * (m + q) * (log + 1),
            m * log,
            s.input_bytes() + 32 * (n + 1) + m * (64 + log * 4) + 64 * q + 65536,
            "integer",
            (
                "events have positive duration",
                "local choices do not depend on the final time",
                "the current state and time determine all later transitions",
            ),
        )

    def cpp(self, plan):
        a, b, s, t = self.transition
        x, y, z = self.query

        def lookup(strict):
            return "upper_bound" if strict else "lower_bound"

        reduce = (
            ""
            if not self.earliest_finish
            else f"""
        // 出発時刻の条件を満たす候補のうち、終了が最も早いものを残す。
        for(int i=int(row.size())-2;i>=0;--i){{
            if(e[row[i+1].second].{t}<e[row[i].second].{t})
                row[i].second=row[i+1].second;
        }}
        """
        )
        pair = f"e[i].{b},e[i].{a}" if self.reverse_output else f"e[i].{a},e[i].{b}"
        return f"""
        Answer solve(const Input& data){{
            const auto& e=data.{self.events};
            int m=e.size();
            vector<vector<pair<long long,int>>> orders(data.{self.states}+1);
            for(int i=0;i<m;++i)orders[e[i].{a}].emplace_back(e[i].{s},i);
            for(auto& row:orders){{
                sort(row.begin(),row.end());
                {reduce}
            }}
            // 時刻の境界が異なる場合に備え、開始時と遷移後を別々に扱う。
            auto next_event=[&](int v,long long time,bool first){{
                const auto& row=orders[v];
                auto it=first ? {lookup(self.strict_start)}(row.begin(),row.end(),pair{{time,{"m" if self.strict_start else "-1"}}})
                              : {lookup(self.strict_transfer)}(row.begin(),row.end(),pair{{time,{"m" if self.strict_transfer else "-1"}}});
                return it==row.end() ? m : it->second;
            }};
            // jump[k][i] は i から 2^k 回進んだ先。m は遷移がないことを表す。
            int levels=1;
            while((1LL<<levels)<=m)++levels;
            vector jump(levels,vector<int>(m+1,m));
            for(int i=0;i<m;++i)jump[0][i]=next_event(e[i].{b},e[i].{t},false);
            for(int k=1;k<levels;++k)for(int i=0;i<m;++i)
                jump[k][i]=jump[k-1][jump[k-1][i]];
            Answer ans;
            for(const auto& q:data.{self.queries}){{
                int state=q.{y};
                int i=next_event(state,q.{x},true);
                // 指定時刻までに完了した遷移をまとめて進める。
                auto done=[&](int j){{return j!=m && e[j].{t}{"<=" if self.include_end else "<"}q.{z};}};
                if(done(i)){{
                    for(int k=levels-1;k>=0;--k)if(done(jump[k][i]))i=jump[k][i];
                    state=e[i].{b};
                    i=jump[0][i];
                }}
                if(i!=m && e[i].{s}{"<=" if self.include_begin else "<"}q.{z})ans.push_back({{{pair}}});
                else ans.push_back({{state}});
            }}
            return ans;
        }}
        """


def infer_successors(s, oracle, seed, log):
    if s.kind != "rows" or s.output.get("min_width") != 1 or s.output["width"] != 2 or len(s.fields) != 5:
        return []
    rows = {
        len(spec["element"].get("fields", {})): k for k, spec in s.fields.items() if spec["type"] == "array"
    }
    if set(rows) != {3, 4}:
        return []
    edge, ask = rows[4], rows[3]
    m, q = (s.fields[k]["length"] for k in (edge, ask))
    other = set(s.fields) - {edge, ask, m, q}
    if q != s.output["height"] or len(other) != 1:
        return []
    n = other.pop()
    if s.fields[n].get("min", 0) < 1 or any(s.fields[k]["type"] != "int" for k in (n, m, q)):
        return []

    def fields(key):
        refs = s.fields[key]["element"]["fields"]
        states = []
        times = None
        for col, spec in refs.items():
            if spec["type"] not in ("int", "int64"):
                return [], None
            ref = key + "[*]." + col
            for e in s.domain.bounds.parents.get(ref, ()):
                if e.right == n and e.upper(0) == 0 and (e.a, e.b, e.d) == (0, 1, 1) and spec["min"] >= 1:
                    states.append(col)
                if e.right.startswith(key + "[*].") and (e.a, e.b, e.c, e.d) == (0, 1, -1, 1):
                    times = (col, e.right.split(".")[-1])
        return states, times

    ab, st = fields(edge)
    yy, xz = fields(ask)
    if (
        not st
        or not xz
        or len(ab) != 2
        or len(yy) != 1
        or len({*ab, *st}) != 4
        or len({*yy, *xz}) != 3
        or not any(
            r["kind"] == "distinct" and r["array"] == edge and r.get("member") == st[0]
            for r in s.domain.constraints
        )
    ):
        return []
    query = (xz[0], yy[0], xz[1])
    models = [
        Successors(n, edge, ask, (*order, *st), query, *p)
        for order in (ab, ab[::-1])
        for p in product((False, True), repeat=6)
    ]

    def probes():
        # Coinciding start, transfer and observation times identify the four
        # comparisons. Nested durations separate first start from first finish.
        rows = [(1, 2, 3, 7), (2, 3, 7, 9), (1, 3, 4, 5)]
        for size in (1, 2, 3):
            for start in (1, 3, 4):
                for state in (1, 2, 3):
                    queries = [(start, state, end) for end in (3, 4, 5, 7, 8, 9, 10) if end > start]
                    x = {
                        n: 3,
                        m: size,
                        q: len(queries),
                        edge: [dict(zip((*ab, *st), v)) for v in rows[:size]],
                        ask: [dict(zip(query, v)) for v in queries],
                    }
                    if valid_probe(s, x):
                        yield x
        rng = Random(seed)
        for i in range(30):
            if any(s.small_bounds(k)[1] > 200 for k in (n, m, q)):
                return
            yield s.draw(rng, i + 2)

    return identify(s, oracle, models, probes(), log)
