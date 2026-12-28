"""Infer the two reductions of a walk recurrence from edge and path experiments."""

from dataclasses import asdict, dataclass
from itertools import permutations, product

from history import matches_observations
from identify import identify
from indexed import Plan

INF = 1 << 62


def repeat_cpp(power):
    """Repeat one edge relaxation over the caller’s semiring."""
    if not power:
        return """
            // 各ステップで全ての辺をたどり、終点ごとにまとめる。
            while(steps--){
                vector<V> next(n,zero);
                edges([&](int a,int b,V w){
                    if(dp[a]!=zero)next[b]=combine(next[b],extend(dp[a],w));
                });
                dp.swap(next);
            }
        """
    return """
            // 同じ始点と終点を持つ辺をまとめて、長さ 1 の遷移を作る。
            using Matrix=vector<vector<V>>;
            Matrix power(n,vector<V>(n,zero));
            edges([&](int a,int b,V w){power[a][b]=combine(power[a][b],w);});
            auto apply_row=[&](const vector<V>& row){
                vector<V> next(n,zero);
                for(int i=0;i<n;++i)if(row[i]!=zero)
                    for(int j=0;j<n;++j)if(power[i][j]!=zero)
                        next[j]=combine(next[j],extend(row[i],power[i][j]));
                return next;
            };
            // 必要な長さのビットだけを使い、遷移の長さを倍にする。
            while(steps){
                if(steps&1)dp=apply_row(dp);
                steps>>=1;
                if(!steps)break;
                Matrix next;
                next.reserve(n);
                for(const auto& row:power)next.push_back(apply_row(row));
                power.swap(next);
            }
            """


@dataclass(frozen=True)
class Walk:
    vertices: str
    steps: str
    edges: str
    src: str
    dst: str
    base: int
    start: int
    undirected: bool
    weight: str
    merge: str
    extend: str
    missing: int
    mod: int
    # A common row, a translated diagonal and corrections supplied as records.
    # None denotes the ordinary edge list over an arbitrary semiring.
    background: tuple | None = None
    output: str = "vector"
    stream: str = ""

    def describe(self):
        return {"topology": "walk-algebra", **asdict(self)}

    def initial(self):
        return {"max": -INF, "min": INF, "+": 0, "*": 1}[self.extend]

    def evaluate(self, x):
        n = x[self.vertices]
        dp = [None] * n
        dp[self.start] = self.initial()
        edges = []
        for i, e in enumerate(x[self.edges], 1):
            a, b = e[self.src] - self.base, e[self.dst] - self.base
            if not 0 <= a < n or not 0 <= b < n:
                continue
            cost = i if self.weight == "#index" else 1 if self.weight == "#one" else e[self.weight]
            edges.append((a, b, cost))
            if self.undirected and a != b:
                edges.append((b, a, cost))

        if self.background:
            # Literal expansion, independent of the sum and circular-buffer schedules.
            uniform, shift, sign = self.background
            implicit = [
                (a, b, 1)
                for a in range(n)
                for b in range(n)
                if uniform != (shift is not None and (a + shift) % n == b)
            ]
            if sign > 0:
                edges.extend(implicit)
            else:
                forbidden = set(edges)
                edges = [e for e in implicit if e not in forbidden]

        def op(code, a, b):
            if code == "min":
                return min(a, b)
            if code == "max":
                return max(a, b)
            if code == "*":
                return a * b % self.mod
            return (a + b) % self.mod if self.mod else a + b

        for j in range(x[self.steps]):
            nxt = dp.copy() if self.stream else [None] * n
            selected = edges
            if self.stream:
                r = x[self.stream][j] - self.base
                selected = edges[r : r + 1]
            for u, v, c in selected:
                if dp[u] is None:
                    continue
                w = op(self.extend, dp[u], c)
                nxt[v] = w if nxt[v] is None else op(self.merge, nxt[v], w)
            dp = nxt
        values = [self.missing if v is None else v for v in dp]
        if self.output == "total":
            return sum(values) % self.mod
        if self.output != "vector":
            return values[int(self.output)]
        return values

    def plans(self, schema):
        n = schema.fields[self.vertices]["max"]
        steps = schema.fields[self.steps]["max"]
        records = schema.fields[self.edges]
        size = schema.fields[records["length"]]["max"]
        bound = size if self.weight == "#index" else 1
        if self.weight not in ("#index", "#one"):
            w = records["element"]["fields"][self.weight]
            bound = max(abs(w["min"]), abs(w["max"]))
        if not self.mod and bound * (steps if self.extend == "+" else 1) >= INF:
            return
        if max(n, size) >= 2**31:
            return
        assumptions = ("one edge per step", "stationary path and alternative reductions")
        e = size * (1 + self.undirected)
        memory = schema.input_bytes() + n * 16
        if self.stream:
            if max(abs(self.missing), bound * (steps if self.extend == "+" else 1)) >= 2 ** (
                31 if schema.kind == "int" else 62
            ):
                return
            yield Plan(
                "edge-stream",
                "O(N+E+L)",
                n + size + 6 * steps,
                n,
                memory,
                "int64",
                ("optional transitions in input order",),
            )
            return
        if self.background:
            uniform, shift, sign = self.background
            assumptions += (
                "translation invariant background",
                "set subtraction" if sign < 0 else "edge multiplicity",
            )
            # Sort once before removing duplicates. A missing diagonal does not
            # get subtracted twice, even for a loop on a singleton domain.
            setup = e * (2 * e.bit_length() + 4) if sign < 0 else e
            cells = 2 * n + 4 * e
            peak = memory + 32 * e + 65536
            if not uniform and shift is not None:
                yield Plan(
                    "translated-edges",
                    "O(N + L (1 + E))",
                    n + steps * (8 * e + 4) + setup,
                    cells,
                    peak,
                    "modint",
                    assumptions,
                )
            yield Plan(
                "residual-edges",
                "O(E log(E+1) + L (N + E))",
                steps * (5 * n + 3 * e) + setup,
                cells,
                peak,
                "modint",
                assumptions,
            )
            return
        yield Plan("edge-scan", "O(L(N+E))", steps * (n + 5 * e), 2 * n, memory, "int64", assumptions)
        bits = steps.bit_length()
        cells = 2 * n * n + 2 * n
        yield Plan(
            "semiring-power",
            "O(E + N³ log L)",
            5 * (e + (bits - 1) * n**3 + bits * n * n),
            cells,
            memory + 16 * n * n + 64 * n,
            "int64",
            assumptions,
        )

    def cpp(self, plan):
        if self.background:
            return self.linear_cpp(plan)

        def op(code):
            if code in ("min", "max"):
                return code + "(a,b)"
            expression = f"a {code} b"
            return f"({expression})%{self.mod}" if self.mod else expression

        missing = "0LL" if self.mod else ("inf" if self.merge == "min" else "-inf")
        seed = {"min": "inf", "max": "-inf", "*": "1", "+": "0"}[self.extend]
        label = {"#index": "i+1", "#one": "1"}.get(self.weight, "edge." + self.weight)
        if self.mod:
            label = f"(({label})%{self.mod}+{self.mod}LL)%{self.mod}"
        if self.stream:
            return f"""
            Answer solve(const Input& x){{
                using V=long long;
                constexpr V inf=1LL<<62,zero={missing};
                vector<V> dp(x.{self.vertices},zero);
                dp.front()={seed};
                auto combine=[](V a,V b){{return {op(self.merge)};}};
                auto extend=[](V a,V b){{return {op(self.extend)};}};
                // 辺を使わない場合の値を残し、指定順に一度ずつ緩和する。
                for(int id:x.{self.stream}){{
                    const auto& edge=x.{self.edges}[id-{self.base}];
                    int u=edge.{self.src}-{self.base},v=edge.{self.dst}-{self.base};
                    if(dp[u]!=zero)dp[v]=combine(dp[v],extend(dp[u],{label}));
                }}
                return dp.back()==zero?{self.missing}LL:dp.back();
            }}"""
        run = repeat_cpp(plan.schedule == "semiring-power")
        return f"""
        Answer solve(const Input& x){{
            using V=long long;
            const int n=x.{self.vertices};
            long long steps=x.{self.steps};
            constexpr V inf=1LL<<62,zero={missing};
            auto combine=[](V a,V b){{return {op(self.merge)};}};
            auto extend=[](V a,V b){{return {op(self.extend)};}};
            auto edges=[&](auto add){{
                for(int i=0;i<ssize(x.{self.edges});++i){{
                    const auto& edge=x.{self.edges}[i];
                    long long a=edge.{self.src}-{self.base},b=edge.{self.dst}-{self.base};
                    if(a<0||b<0||a>=n||b>=n)continue;
                    V w={label};
                    add(a,b,w);
                    {"if(a!=b)add(b,a,w);" if self.undirected else ""}
                }}
            }};
            Answer dp(n,zero);
            dp[{"0" if self.start == 0 else "n-1"}]={seed};
            {run}
            for(auto& v:dp)if(v==zero)v={self.missing}LL;
            return dp;
        }}
        """

    def linear_cpp(self, plan):
        uniform, shift, sign = self.background
        column = "a" if shift == 0 else f"(a+n{shift:+d})%n" if shift is not None else ""
        filter_arc = ""
        if sign < 0 and column:
            filter_arc = f"if(b{'==' if uniform else '!='}{column})return;"
        dedup = (
            """
            // 同じ禁止条件が重なっても、引く寄与は一度だけ。
            sort(edges.begin(),edges.end());
            edges.erase(unique(edges.begin(),edges.end()),edges.end());
        """
            if sign < 0
            else ""
        )
        op = "+=" if sign > 0 else "-="
        total = "accumulate(dp.begin(),dp.end(),Mint(0))" if uniform else "Mint(0)"
        diagonal = ""
        if column:
            diagonal = f"for(int a=0;a<n;++a) next[{column}]{'-' if uniform else '+'}=dp[a];"
        run = f"""
            vector<Mint> next(n);
            while(steps--){{
                // 共通の寄与をまとめて求め、移動先ごとの差分だけを反映する。
                fill(next.begin(),next.end(),{total});
                {diagonal}
                for(auto [a,b]:edges)next[b]{op}dp[a];
                dp.swap(next);
            }}
        """
        index = lambda i: i
        if plan.schedule == "translated-edges":
            # All reads must precede the rotation, including repeated destinations.
            index = lambda i: f"pos({i})"
            run = f"""
            int first=0;
            auto pos=[&](int v){{return first+v<n ? first+v : first+v-n;}};
            vector<Mint> delta(edges.size());
            while(steps--){{
                // 移動前の値を退避し、全体の平行移動は先頭の位置だけで表す。
                for(int j=0;j<ssize(edges);++j)delta[j]=dp[pos(edges[j].first)];
                first=(first+n-({shift}))%n;
                // 追加の遷移を、新しい座標で反映する。
                for(int j=0;j<ssize(edges);++j)dp[pos(edges[j].second)]{op}delta[j];
            }}
            """
        if self.output == "vector":
            readout = f"Answer ans(n); for(int i=0;i<n;++i)ans[i]=dp[{index('i')}].val(); return ans;"
        elif self.output == "total":
            readout = "return accumulate(dp.begin(),dp.end(),Mint(0)).val();"
        else:
            readout = f"return dp[{index('0' if self.output == '0' else 'n-1')}].val();"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.vertices};
            long long steps=x.{self.steps};
            vector<pair<int,int>> edges;
            auto add=[&](int a,int b){{
                {filter_arc}
                edges.emplace_back(a,b);
            }};
            for(const auto& e:x.{self.edges}){{
                long long a=e.{self.src}-{self.base}, b=e.{self.dst}-{self.base};
                if(a<0||b<0||a>=n||b>=n)continue;
                add(a,b);
                {"if(a!=b)add(b,a);" if self.undirected else ""}
            }}
            {dedup}
            vector<Mint> dp(n);
            dp[{"0" if self.start == 0 else "n-1"}]=1;
            {run}
            {readout}
        }}
        """


def background_walks(schema, oracle, log, n, count, edge, steps, cols, mod):
    # Both columns must range over the same axis. In particular, do not treat
    # arbitrary costs or a second independent dimension as vertex indices.
    if len(cols) != 2 or not 1 < mod < 2**31 or schema.fields[edge].get("offset"):
        return []
    u, v = cols
    base = cols[u]["min"]
    if (
        base not in (0, 1)
        or base != cols[v]["min"]
        or schema.fields[n]["min"] < 1
        or schema.fields[n]["max"] >= 2**30
    ):
        return []
    if any(
        c["type"] not in ("int", "int64") or c["min"] < 0 for c in (schema.fields[steps], schema.fields[n])
    ):
        return []
    low, high = schema.small_bounds(n)
    a, b = schema.small_bounds(count)
    lo, hi = schema.small_bounds(steps)
    if not (
        1 <= low <= 4 and 5 <= high <= 32 and a == 0 and 4 <= b <= 64 and 1 <= lo <= 2 and lo + 2 <= hi <= 48
    ):
        return []
    if any(schema.small_bounds(edge + "[$i]." + j)[1] < base + 4 for j in cols):
        return []
    if any(r["kind"] != "bound" for r in schema.domain.constraints):
        return []
    ends = ("vector",) if schema.vector else ("total", "0", "-1")
    candidates = []
    for uniform, shift, sign in product((False, True), (None, 0, 1, -1), (1, -1)):
        if not uniform and shift is None and sign < 0:
            continue
        for start, output, (src, dst, both) in product(
            (0, -1), ends, ((u, v, False), (v, u, False), (u, v, True))
        ):
            # A closed walk gives identical diagonal entries under transposition.
            if not both and src == v and output == str(start) and shift in (None, 0):
                continue
            candidates.append(
                Walk(
                    n,
                    steps,
                    edge,
                    src,
                    dst,
                    base,
                    start,
                    both,
                    "#one",
                    "+",
                    "*",
                    0,
                    mod,
                    (uniform, shift, sign),
                    output,
                )
            )

    def probes():
        # Hold the other coordinates fixed while inserting, reversing or
        # repeating one edge. Loops and parallel edges separate set and bag laws.
        edits = [
            (),
            ((0, 1),),
            ((1, 0),),
            ((0, 0),),
            ((0, 1), (0, 1)),
            ((0, 1), (1, 0)),
            ((0, 2), (2, 3)),
            ((3, 0), (0, 2), (2, 1)),
            ((1, 3), (0, 3), (3, 2), (3, 3)),
        ]
        for size, k, pairs in product((4, 5), range(lo, min(hi, lo + 4) + 1), edits):
            x = {n: size, count: len(pairs), steps: k, edge: [{u: i + base, v: j + base} for i, j in pairs]}
            if schema.domain.legal(x) and schema.within_small(x):
                yield x

    return identify(schema, oracle, candidates, probes(), log)


def infer_stream(s, oracle, log):
    from random import Random

    from route_fold import network, valid

    if s.kind not in ("int", "int64") or not (spec := network(s)):
        return []
    g, other, links = spec
    if not (
        g.column
        and len(other) == 1
        and links.get(g.column + "[*]") == g.m
        and s.fields[g.column]["element"]["min"] == 1
        and s.fields[g.n]["min"] >= 2
        and g.length not in (g.n, g.m)
    ):
        return []
    low, high = s.small_bounds(g.edges + "[$i]." + other[0])
    if high - low < 3:
        return []

    def sample(rows, order):
        x = g.example(4, [row[:2] for row in rows], order)
        for e, (_, _, w) in zip(x[g.edges], rows):
            e[other[0]] = low + w
        return x

    empty = sample([(2, 3, 0)], [1])
    if not valid(s, empty):
        return []
    missing = oracle.ask(empty)
    if abs(missing) >= INF:
        return []
    models = []
    for a, b in permutations(g.ends):
        for merge, extend in (("min", "+"), ("max", "+"), ("min", "max"), ("max", "min")):
            models.append(
                Walk(
                    g.n,
                    g.length,
                    g.edges,
                    a,
                    b,
                    1,
                    0,
                    False,
                    other[0],
                    merge,
                    extend,
                    missing,
                    0,
                    output="-1",
                    stream=g.column,
                )
            )

    def probes():
        for order in ([1, 2], [2, 1], [1, 3, 2], [1, 2, 3, 1], [2, 3, 1, 2]):
            for rows in ([(1, 2, 2), (2, 4, 3), (1, 4, 0)], [(2, 1, 1), (4, 2, 0), (4, 1, 3)]):
                x = sample(rows, order)
                if valid(s, x):
                    yield x
        rng = Random(6742)
        for i in range(16):
            yield s.draw(rng, i + 2, size=3 + i % 5)

    return identify(s, oracle, models, probes(), log)


def infer_walks(schema, oracle, log, seed=12345):
    if schema.kind == "bool" and len(schema.fields) == 5:
        from path_extrema import infer_horizon

        return infer_horizon(schema, oracle, log)
    if schema.kind in ("int", "int64") and schema.missing is not None:
        from route_fold import infer_controlled

        if models := infer_controlled(schema, oracle, seed, log):
            return models
    if len(schema.fields) == 5 and any(
        len(v.get("element", {}).get("fields", {})) == 3 for v in schema.fields.values()
    ):
        from route_fold import infer_regular_route

        return infer_regular_route(schema, oracle, log) or infer_stream(schema, oracle, log)
    if len(schema.fields) in (3, 5) or (len(schema.fields) == 4 and schema.kind in ("int", "int64")):
        from route_fold import infer_routes

        return infer_routes(schema, oracle, log)
    if (
        schema.kind not in ("vector", "modular")
        or schema.shifted
        or len(schema.fields) != 4
        or len(schema.lengths) != 1
    ):
        return []
    count = next(iter(schema.lengths))
    arrays = [k for k, v in schema.fields.items() if v["type"] == "array"]
    if len(arrays) != 1:
        return []
    edge = arrays[0]
    cols = schema.fields[edge]["element"].get("fields", {})
    if len(cols) not in (2, 3) or any(s["type"] not in ("int", "int64") for s in cols.values()):
        return []
    axes = [k for k in schema.fields if k not in (count, edge)]
    if len(axes) != 2 or any(schema.fields[k]["type"] not in ("int", "int64") for k in axes):
        return []
    mod = schema.output.get("modulus", 0)
    if mod and not schema.fields[edge].get("power_of_two"):
        for n, steps in permutations(axes):
            if schema.vector and n != schema.output["length"]:
                continue
            if models := background_walks(schema, oracle, log, n, count, edge, steps, cols, mod):
                return models
    if not schema.vector or schema.domain.constraints:
        return []
    n = schema.output["length"]
    if n not in axes or schema.fields[n]["type"] != "int":
        return []
    steps = next(k for k in axes if k != n)
    if (
        schema.fields[steps]["type"] not in ("int", "int64")
        or schema.fields[steps]["min"] < 1
        or schema.fields[n]["min"] < 1
    ):
        return []
    mod = schema.output.get("modulus", 0)
    if mod and not 1 < mod < 2**31:
        return []
    low, high = schema.small_bounds(n)
    a, b = schema.small_bounds(count)
    lo, hi = schema.small_bounds(steps)
    if not (low <= 4 <= high <= 32 and a <= 1 and 5 <= b <= 64 and lo == 1 and 3 <= hi <= 32):
        return []
    bounds = {attr: schema.small_bounds(edge + "[$i]." + attr) for attr in cols}
    algebras = [("+", "*")] if mod else [("min", "+"), ("max", "+"), ("min", "max"), ("max", "min")]
    candidates = []
    probes = {}
    for u, v in permutations(cols, 2):
        base = cols[u]["min"]
        if base not in (0, 1) or base != cols[v]["min"]:
            continue
        if any(bounds[key][0] != base or bounds[key][1] < base + 3 for key in (u, v)):
            continue
        weights = [k for k in cols if k not in (u, v)]

        def example(pairs, length, u=u, v=v, base=base, weights=weights):
            records = []
            for i, (x, y) in enumerate(pairs):
                values = {u: x + base, v: y + base}
                for w in weights:
                    l, r = bounds[w]
                    values[w] = l + (i * 3 + 1) % (r - l + 1)
                records.append(values)
            return {n: 4, count: len(pairs), edge: records, steps: length}

        empty = oracle.ask(example([(1, 1)], 1))
        if len(set(empty)) != 1 or (mod and empty[0] != 0) or abs(empty[0]) >= INF:
            continue
        for arcs in (
            [(0, 1), (3, 2), (1, 2), (0, 1), (2, 0)],
            [(2, 3), (1, 2), (1, 0), (2, 1), (0, 2)],
            [(3, 1), (1, 0), (0, 3), (3, 3), (0, 0)],
        ):
            for k in (1, 2, 3):
                obj = example(arcs, k)
                probes[schema.encode(obj)] = obj
        for start in (0, -1):
            for undirected in (False, True):
                if undirected and u > v:
                    continue
                for weight in (*weights, "#index", "#one"):
                    for merge, extend in algebras:
                        candidates.append(
                            Walk(
                                n,
                                steps,
                                edge,
                                u,
                                v,
                                base,
                                start,
                                undirected,
                                weight,
                                merge,
                                extend,
                                empty[0],
                                mod,
                            )
                        )
    for x in probes.values():
        if not candidates:
            break
        expected = oracle.ask(x)
        candidates = [m for m in candidates if m.evaluate(x) == expected]
    candidates = [m for m in candidates if matches_observations(schema, m, oracle)]
    if candidates:
        log("walks", consistent=len(candidates), probes=len(probes))
    return candidates


@dataclass(frozen=True)
class MatchingKernel:
    """Lift a two-point response by expanding on the partner of the first point."""

    n: str
    field: str
    steps: str
    mod: int
    moves: tuple
    ratio: int

    def describe(self):
        return {"topology": "pair expansion", "operator": "distance recurrence", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        a = sorted(x[self.field])
        t = x[self.steps]
        row = [0] + [1] * (t + 1)
        for i in range(1, t + 1):
            row = (
                [0]
                + [
                    sum(w * v for w, v in zip(self.moves, row[j - 1 : j + 2], strict=True)) % self.mod
                    for j in range(1, i + 1)
                ]
                + [1] * (t + 1 - i)
            )

        @cache
        def expand(points):
            if not points:
                return 1
            return (
                sum(
                    self.ratio ** (j - 1)
                    * (1 if v is None else row[min(t + 1, v - points[0])])
                    * expand(points[1:j] + points[j + 1 :])
                    for j, v in enumerate(points)
                    if j
                )
                % self.mod
            )

        return expand(tuple(a + ([None] if len(a) % 2 else [])))

    def bounded_evaluate(self, x):
        if x[self.steps] <= 36 and x[self.n] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        t = s.fields[self.steps]["max"]
        k = s.fields[self.n]["max"]
        if k > 20:
            return
        k += k % 2
        cells = 2 * t + 6 + (1 << k)
        yield Plan(
            "matching-kernel",
            "O(T² + K 2^K)",
            4 * t * t + 3 * k * (1 << k),
            cells,
            s.input_bytes() + cells * 4 + 65536,
            "modint",
        )

    def cpp(self, plan):
        from recurrence import residue_cpp

        a, b, c = [residue_cpp(z, self.mod) for z in self.moves]
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto p=x.{self.field};
            sort(p.begin(),p.end());
            int n=x.{self.n},t=x.{self.steps};
            // 2 点の間隔ごとの値を更新する。残り回数より遠ければ境界に届かない。
            vector<Mint> f(t+2,1),next(t+2,1);
            f[0]=next[0]=0;
            for(int i=1;i<=t;++i){{
                for(int j=1;j<=i;++j)next[j]=Mint({a})*f[j-1]+Mint({b})*f[j]+Mint({c})*f[j+1];
                f.swap(next);
            }}
            // 最初の点の相手を決める。奇数個なら重み 1 の仮の点を末尾に置く。
            vector<Mint> dp(1<<(n+n%2));
            dp[0]=1;
            for(unsigned mask=1;mask<dp.size();++mask)if(popcount(mask)%2==0){{
                int i=countr_zero(mask);
                unsigned rest=mask&(mask-1);
                Mint mult=1;
                for(unsigned r=rest;r;r&=r-1){{
                    int j=countr_zero(r);
                    Mint w=j==n?Mint(1):f[min(t+1,p[j]-p[i])];
                    dp[mask]+=mult*w*dp[rest^(1u<<j)];
                    mult*=Mint({self.ratio});
                }}
            }}
            return dp.back().val();
        }}"""


def infer_kernel(s, oracle, seed, log):
    from random import Random

    from series_product import prime

    if (
        s.kind != "modular"
        or s.domain.cases
        or s.shifted
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 1
    ):
        return []
    (c,) = s.domain.constraints
    if c["kind"] != "distinct" or c.get("member"):
        return []
    (n,) = s.lengths
    p = c["array"]
    (t,) = s.fields.keys() - {p, n}
    f = s.fields[p]["element"]
    if (
        s.fields[t]["type"] != "int"
        or s.fields[t]["min"] < 0
        or f["type"] != "int"
        or f["min"] < 0
        or s.fields[n]["min"] < 1
    ):
        return []
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(p + "[$i]")
    u, v = s.small_bounds(t)
    mod = s.output["modulus"]
    if not (lo <= 2 and 4 <= hi <= 10 and u <= 1 and 3 <= v <= 30 and b - a >= 6 and mod > 17 and prime(mod)):
        return []

    def point(data, m):
        return {n: len(data), p: [a + i for i in data], t: m}

    # At distance 1 only one move is lost in the first step. The second
    # observation determines the holding weight by the same boundary.
    if oracle.ask(point([0, 2], 1)) != 1:
        return []
    down = (1 - oracle.ask(point([0, 1], 1))) % mod
    if not down:
        return []
    hold = (1 - down - oracle.ask(point([0, 1], 2))) * pow(down, -1, mod) % mod
    moves = down, hold, (1 - down - hold) % mod
    candidates = [MatchingKernel(n, p, t, mod, moves, r) for r in (-1, 0, 1)]
    rng = Random(seed)
    probes = [point([0, 1, 2, 3], i) for i in range(1, 4)]
    for _ in range(30):
        size = rng.randint(2, 4)
        probes.append(point(sorted(rng.sample(range(7), size)), rng.randint(1, 3)))
    return identify(s, oracle, candidates, probes, log)


@dataclass(frozen=True)
class TimedWalk:
    n: str
    m: str
    edges: str
    ends: tuple
    delay: str
    time: str
    mod: int
    undirected: bool
    origin: int
    destination: int

    def describe(self):
        return {"topology": "walk", "operator": "edge-series", **asdict(self)}

    def evaluate(self, x):
        n, t = x[self.n], x[self.time]
        dp = [[0] * n for _ in range(t + 1)]
        dp[0][self.origin] = 1
        for i in range(1, t + 1):
            for e in x[self.edges]:
                a, b = (e[k] - 1 for k in self.ends)
                for j in range(1, i + 1):
                    dp[i][b] += dp[i - j][a] * e[self.delay][j - 1]
                    if self.undirected:
                        dp[i][a] += dp[i - j][b] * e[self.delay][j - 1]
            dp[i] = [v % self.mod for v in dp[i]]
        return (dp[t][self.destination] if self.destination != 1 else sum(dp[t])) % self.mod

    def bounded_evaluate(self, x):
        if x[self.time] <= 40:
            return self.evaluate(x)

    def plans(self, s):
        from series_product import prime

        n, m, t = (s.fields[k]["max"] for k in (self.n, self.m, self.time))
        if t >= 2**24 or not prime(self.mod) or (self.mod - 1) % (1 << (2 * t).bit_length()):
            return
        cells = (n + m + 20) * (t + 1)
        yield Plan(
            "edge-series",
            "O(N T + M T log² T)",
            n * t + (1 + self.undirected) * m * t * t.bit_length() ** 2 * 2,
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "modint",
            ("positive integral delays", "convolution length supported"),
        )

    def cpp(self, plan):
        a, b = self.ends
        answer = {0: "dp[0][t]", -1: "dp[n-1][t]", 1: "ans"}[self.destination]
        return f"""
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            using mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},m=x.{self.m},t=x.{self.time};
            vector dp(n,vector<mint>(t+1));
            dp[{"0" if not self.origin else "n-1"}][0]=1;
            vector<vector<mint>> kernel(m);
            for(int i=0;i<m;++i)kernel[i].assign(x.{self.edges}[i].{self.delay}.begin(),x.{self.edges}[i].{self.delay}.end());
            auto build=[&](auto&& self,int l,int r)->void{{
                if(r-l<=1)return;
                int mid=(l+r)/2;
                self(self,l,mid);
                // 前半から出発して後半に到着する遷移を、この分割で一度だけ加える。
                for(int i=0;i<m;++i){{
                    int a=x.{self.edges}[i].{a}-1,b=x.{self.edges}[i].{b}-1;
                    auto add=[&](int u,int v){{
                        if(r-l<=80){{
                            for(int j=l;j<mid;++j)for(int k=mid;k<r;++k)
                                dp[v][k]+=dp[u][j]*kernel[i][k-j-1];
                            return;
                        }}
                        // 辺の所要時間ごとの重みを畳み込む。
                        vector<mint> p(dp[u].begin()+l,dp[u].begin()+mid);
                        vector<mint> q(kernel[i].begin(),kernel[i].begin()+r-l-1);
                        auto ways=atcoder::convolution(move(p),move(q));
                        for(int k=mid;k<r;++k)dp[v][k]+=ways[k-l-1];
                    }};
                    add(a,b);
                    {"add(b,a);" if self.undirected else ""}
                }}
                self(self,mid,r);
            }};
            build(build,0,t+1);
            {"mint ans=0;for(auto& row:dp)ans+=row[t];" if self.destination == 1 else ""}
            return {answer}.val();
        }}"""


def infer_edge_series(s, oracle, seed, log):
    from random import Random

    from route_fold import valid

    if s.domain.cases or s.kind != "modular" or s.missing is not None or len(s.fields) != 4 or s.shifted:
        return []
    records = [e for e, t in s.fields.items() if t.get("element", {}).get("fields")]
    if len(records) != 1 or len(s.domain.constraints) != 2:
        return []
    (e,) = records
    m = s.fields[e]["length"]
    attrs = s.fields[e]["element"]["fields"]
    names = [a for a, q in attrs.items() if q["type"] == "row" and q.get("length")]
    if len(names) != 1 or len(attrs) != 3:
        return []
    (d,) = names
    t = attrs[d]["length"]
    axes = s.fields.keys() - {m, e, t}
    if len(axes) != 1:
        return []
    (n,) = axes
    ends = tuple(a for a in attrs if a != d)
    if (
        any(s.fields[key]["type"] != "int" for key in (m, t, n))
        or s.fields[n]["min"] < 1
        or s.fields[t]["min"] < 1
        or s.small_bounds(n)[0] > 3
        or s.small_bounds(n)[1] < 4
        or s.small_bounds(m)[0] > 1
        or s.small_bounds(m)[1] < 3
        or s.small_bounds(t)[0] != 1
        or not 4 <= s.small_bounds(t)[1] <= 40
        or any({"kind": "bound", "left": f"{e}[*].{v}", "right": n} not in s.domain.constraints for v in ends)
    ):
        return []
    rng = Random(seed)
    lo, hi = s.small_bounds(f"{e}[$i].{d}")
    if lo != 0 or hi < 2:
        return []

    def probes():
        for i in range(30):
            q = 1 + i % 4
            count = 3 + i // 4 % 2
            edges = [
                {ends[0]: a, ends[1]: b, d: [rng.randint(0, min(5, hi)) for _ in range(q)]}
                for a, b in (rng.sample(range(1, count + 1), 2) for j in range(1 + i % 3))
            ]
            point = {n: count, t: q, e: edges, m: len(edges)}
            if valid(s, point):
                yield point

    models = [
        TimedWalk(n, m, e, ends[::direction], d, t, s.output["modulus"], undirected, u, v)
        for direction, undirected in ((1, True), (1, False), (-1, False))
        for u, v in product((0, -1), (0, -1, 1))
    ]
    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class FeedbackScan:
    n: str
    horizon: str
    cols: tuple
    backward: bool
    jumps: tuple
    loop: tuple
    reset: tuple
    mod: int

    def describe(self):
        return {"topology": "walk", "operator": "band with feedback", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]

        def weights(i):
            vals = [c.value(x, n - 1 - i if self.backward else i) for c in self.cols]
            return [
                sum(a * b for a, b in zip(vals, row, strict=True)) % self.mod
                for row in (self.loop, *self.jumps, self.reset)
            ]

        table = [weights(i) for i in range(n)]
        dp = [1] + [0] * (n - 1)
        for _ in range(x[self.horizon]):
            out = [0] * n
            for i, w in enumerate(table):
                for j, t in enumerate(w[:-1]):
                    if i + j < n:
                        out[i + j] += dp[i] * t
                if i:
                    out[0] += dp[i] * w[-1]
            dp = [v % self.mod for v in out]
        return dp[-1]

    def bounded_evaluate(self, x):
        if x[self.n] * x[self.horizon] <= 10000:
            return self.evaluate(x)

    def plans(self, s):
        from series_product import prime

        n = s.fields[self.n]["max"]
        bits = s.fields[self.horizon]["max"].bit_length()
        d = len(self.jumps)
        r = d + 1
        b = n.bit_length()
        width = 1 << (2 * n + 2).bit_length()
        if n >= 1 << 26 or (self.mod - 1) % width or not prime(self.mod):
            return
        # The last row is diagonal. Only d^3+d^2+d+1 scalar products remain.
        work = n * (d**3 + d * d + d + 1) * b * b + 4 * bits * width * b
        cells = 16 * width + 6 * n * r * r
        yield Plan(
            "series-feedback",
            "O(d³ N log² N + N log N log K)",
            work,
            cells,
            4 * cells + s.input_bytes() + 65536,
            "modint",
            (
                "linear local transition weights",
                "one return destination",
                "length counted by a formal variable",
            ),
        )

    def cpp(self, plan):
        from series_product import matrix_product, rational_halving

        d = len(self.jumps)

        def linear(row):
            return (
                "+".join(f"Mint({v})*Mint({c.cpp()})" for v, c in zip(row, self.cols, strict=True) if v)
                or "Mint(0)"
            )

        jump = "".join(
            f"if(auto w={linear(row)};w.val())a[0][{j}]={{0,w}};" for j, row in enumerate(self.jumps)
        )
        leaf = f"""
                    int i={"n-1-l" if self.backward else "l"};
                    // 1 歩を z とし、自己ループを移項した分母を各行に掛けておく。
                    Poly den={{1,-({linear(self.loop)})}};
                    if(!den.back().val())den.pop_back();
                    a[d][d]=den;
                    if(l==n-1)a[0][0]={{1}};
                    else{{
                        {jump}
                        for(int j=1;j<d;j++)a[j][j-1]=den;
                    }}
                    if(l>0)a[0][d]={{0,{linear(self.reset)}}};
        """
        return f"""
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            using Poly=vector<Mint>;
            constexpr int d={d};
            int n=x.{self.n};
            long long k=x.{self.horizon};
            {matrix_product(leaf, d + 1, "n")}
            // 始点に戻る項を左辺に移して、一つの有理関数にする。
            Poly p=a[0][0],q=a[d][d];
            if(p.empty())return 0;
            if(q.size()<a[0][d].size())q.resize(a[0][d].size());
            for(int i=0;i<(int)a[0][d].size();i++)q[i]-=a[0][d][i];
            {rational_halving()}
            return (p[0]/q[0]).val();
        }}
        """


def infer_feedback(s, oracle, seed, log):
    from random import Random

    from choices import columns, make_rows, ref
    from series_product import prime

    if (
        s.kind != "modular"
        or s.shifted
        or s.domain.constraints
        or s.domain.cases
        or s.missing is not None
        or len(s.lengths) != 1
    ):
        return []
    (n,) = s.lengths
    cols = columns(s)
    params = s.fields.keys() - {n, *(c.array for c in cols)}
    if not 2 <= len(cols) <= 8 or len(params) != 1:
        return []
    (k,) = params
    if s.fields[k]["type"] not in ("int", "int64") or s.fields[k]["min"] < 0:
        return []
    low, high = s.small_bounds(n)
    first, last = s.small_bounds(k)
    mod = s.output["modulus"]
    if (
        s.fields[n]["min"] < 1
        or low > 2
        or not 5 <= high <= 30
        or first > 1
        or not 4 <= last <= 200
        or not prime(mod)
        or any(s.small_bounds(ref(c))[0] > 0 or s.small_bounds(ref(c))[1] < 1 for c in cols)
    ):
        return []
    blank = (0,) * len(cols)
    axes = [tuple(int(i == j) for j in range(len(cols))) for i in range(len(cols))]
    for back in (False, True):

        def pack(w, t, back=back):
            return {n: len(w), k: t, **make_rows(cols, w[::-1] if back else w)}

        def ask(w, t, pack=pack):
            return oracle.ask(pack(w, t))

        # One-step responses from isolated features are the forward entries.
        jumps = [tuple(ask([a, blank], 1) for a in axes)]
        if not any(jumps[0]):
            continue
        for d in range(2, 5):
            jumps.append(tuple(ask([a] + [blank] * d, 1) for a in axes))
        while not any(jumps[-1]):
            jumps.pop()
        if len(jumps) > 3:
            continue
        base = next(i for i, w in enumerate(jumps[0]) if w)
        anchor = axes[base]
        inv = pow(jumps[0][base], -1, mod)
        src = ask([anchor, blank], 2) * inv % mod
        loop = tuple((ask([anchor, a], 2) * inv - src) % mod for a in axes)
        if loop[base] != src:
            continue
        # At time three, remove all choices of two local stays. The sole
        # remaining path on two sites is forward, reset, forward.
        reset = tuple(
            ((ask([anchor, a], 3) * inv - src**2 - src * v - v**2) * inv) % mod
            for a, v in zip(axes, loop, strict=True)
        )
        model = FeedbackScan(n, k, cols, back, tuple(jumps), loop, reset, mod)
        rng = Random(seed)
        probes = [
            pack(
                [rng.choices([0, 1], k=len(cols)) for _ in range(rng.randint(2, min(high, 8)))],
                rng.randint(1, min(last, 10)),
            )
            for _ in range(40)
        ]
        if pool := identify(s, oracle, [model], probes, log):
            return pool
    return []


@dataclass(frozen=True)
class ReflectedWalk:
    steps: str
    width: str
    starts: str
    targets: str
    mod: int
    offset: int
    center: int
    side: int
    boundary: str

    def describe(self):
        return dict(topology="walk", operator="symmetric stencil", **asdict(self))

    def evaluate(self, x):
        m = x[self.width]
        row = [0] * m
        for v in x[self.starts]:
            row[v - 1] += 1
        for _ in range(x[self.steps] + self.offset):
            l, r = {"wrap": (row[-1], row[0]), "reflect": (row[0], row[-1]), "discard": (0, 0)}[self.boundary]
            a = [l, *row, r]
            row = [
                (self.center * a[i] + self.side * (a[i - 1] + a[i + 1])) % self.mod for i in range(1, m + 1)
            ]
        return sum(row[v - 1] for v in x[self.targets]) % self.mod

    def bounded_evaluate(self, x):
        if x[self.width] * x[self.steps] <= 200000:
            return self.evaluate(x)

    def plans(self, s):
        from series_product import prime

        m = s.fields[self.width]["max"]
        t = s.fields[self.steps]["max"] + self.offset
        size = sum(s.fields[s.fields[col]["length"]]["max"] for col in (self.starts, self.targets))
        ops = 5 * m * t + size
        if ops <= 500000000 and m < 1 << 28:
            yield Plan("walk-stencil", "O(TM + K + L)", ops, 2 * m, s.input_bytes() + 8 * m + 65536, "modint")
        period = {"wrap": m, "reflect": 2 * m, "discard": 2 * m + 2}[self.boundary]
        width = 1 << (2 * period - 2).bit_length()
        if not 2 < self.mod < 1 << 31 or (self.mod - 1) % width or not prime(self.mod):
            return
        # Short prefixes of the exponent only need a short polynomial.
        cost = width * 3 * width.bit_length() // 2
        for j in range(t.bit_length() - 1, -1, -1):
            degree = min(period - 1, 2 * (t >> (j + 1)))
            cells = 1 << (2 * degree).bit_length()
            cost += cells * 3 * cells.bit_length() // 2 + 6 * min(period, 2 * degree + 3)
        if cost < ops:
            yield Plan(
                "walk-images",
                "O(M log(M+1) log(T+1) + K + L)",
                cost + size,
                10 * width,
                s.input_bytes() + 40 * width + 65536,
                "modint",
                (
                    "symmetric nearest-neighbor step on a finite line",
                    "the two endpoints obey the same boundary rule",
                ),
            )

    def cpp(self, plan):
        intro = f"""
        using Mint=atcoder::static_modint<{self.mod}>;
        using Poly=vector<Mint>;
        int m=x.{self.width};
        long long steps=x.{self.steps}{self.offset:+d};
        """
        if plan.schedule == "walk-stencil":
            left, right = {"wrap": ("p[m]", "p[1]"), "reflect": ("p[1]", "p[m]"), "discard": ("0", "0")}[
                self.boundary
            ]
            return f"""
            #include <atcoder/modint>
            Answer solve(const Input& x){{
                {intro}
                Poly p(m+2),q(m+2);
                for(auto i:x.{self.starts})++p[i];
                // 端の外側に置く値を決め、左右から来る寄与を合わせる。
                while(steps--){{
                    p[0]={left}; p[m+1]={right};
                    for(int i=1;i<=m;++i)q[i]=p[i]*{self.center}+(p[i-1]+p[i+1])*{self.side};
                    p.swap(q);
                }}
                Mint ans=0;
                for(auto i:x.{self.targets})ans+=p[i];
                return ans.val();
            }}
            """
        length, init, pos = {
            "wrap": ("m", "++a[v-1];", "v-1"),
            "reflect": ("2*m", "++a[v-1];++a[len-v];", "v-1"),
            "discard": ("2*m+2", "++a[v];--a[len-v];", "v"),
        }[self.boundary]
        return f"""
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            {intro}
            // 境界条件を満たすように初期値を周期列に拡張する。
            int len={length};
            Poly a(len);
            for(auto v:x.{self.starts}){{{init}}}
            auto fold=[&](Poly p){{
                for(int i=len;i<int(p.size());++i)p[i%len]+=p[i];
                if(int(p.size())>len)p.resize(len);
                return p;
            }};
            // 左・中央・右への移動を次数 0, 1, 2 の項に置き換えて累乗する。
            Poly p{{1}};
            for(int j=int(bit_width((unsigned long long)steps))-1;j>=0;--j){{
                p=fold(atcoder::convolution(p,p));
                if(steps>>j&1){{
                    Poly q(p.size()+2);
                    for(int i=0;i<int(p.size());++i){{
                        q[i]+=p[i]*{self.side};
                        q[i+1]+=p[i]*{self.center};
                        q[i+2]+=p[i]*{self.side};
                    }}
                    p=fold(move(q));
                }}
            }}
            Poly result=fold(atcoder::convolution(move(a),move(p)));
            // 毎回次数を 1 ずらした分を戻して、各終点の値を足す。
            Mint ans=0;
            for(auto v:x.{self.targets})ans+=result[({pos}+steps%len)%len];
            return ans.val();
        }}
        """


def infer_reflected_walk(s, oracle, seed, log):
    from random import Random

    from identify import valid_probe

    if len(s.fields) != 6 or s.kind != "modular" or s.domain.cases or s.shifted:
        return []
    a = [
        v
        for v, f in s.fields.items()
        if f["type"] == "array" and f["element"]["type"] == "int" and f["element"]["min"] == 1
    ]
    rules = s.domain.constraints
    if (
        len(a) != 2
        or len(rules) != 2
        or any(t["kind"] != "bound" or t.get("coeff") for t in rules)
        or len({t["right"] for t in rules}) != 1
        or {t["left"] for t in rules} != {v + "[*]" for v in a}
    ):
        return []
    w = rules[0]["right"]
    g, h = (s.fields[v]["length"] for v in a)
    other = set(s.fields) - {*a, w, g, h}
    if len(other) != 1:
        return []
    t = other.pop()
    if (
        s.fields[t]["type"] not in ("int", "int64")
        or s.fields[t]["min"] < 0
        or s.fields[w]["min"] < 1
        or s.small_bounds(t)[1] * s.small_bounds(w)[1] > 10000
        or max(s.small_bounds(z)[1] for z in (g, h)) > 256
    ):
        return []

    def probe(steps, left, right):
        return {w: 4, g: 1, h: 1, t: steps, a[0]: [left], a[1]: [right]}

    models = []
    for offset in (0, -1):
        if s.fields[t]["min"] + offset < 0:
            continue
        xs = [probe(1 - offset, 2, i) for i in (2, 1, 3, 4)]
        if not all(valid_probe(s, x) for x in xs):
            continue
        center, left, right, far = map(oracle.ask, xs)
        if left and left == right and not far:
            models.extend(
                ReflectedWalk(t, w, *a, s.output["modulus"], offset, center, left, end)
                for end in ("wrap", "discard", "reflect")
            )

    def probes():
        for steps in range(1, 5):
            for start, finish in ((1, 1), (1, 4), (1, 2), (4, 2)):
                x = probe(steps, start, finish)
                if valid_probe(s, x):
                    yield x
        rng = Random(seed)
        for j in range(32):
            yield s.draw(rng, j + 2)

    return identify(s, oracle, models, probes(), log) if models else []
