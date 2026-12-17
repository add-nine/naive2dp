"""Learn a shared linear realization for all components of a modular output."""

import json
from dataclasses import asdict, dataclass
from functools import cache, cached_property
from itertools import product
from math import prod
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from indexed import Column, Plan
from residual import Unsupported
from weighted_history import basis, inverse, multiply


@dataclass(frozen=True)
class Letters:
    length: str
    cols: tuple[Column, ...]
    tag: str
    alphabet: str

    @property
    def size(self):
        return len(self.alphabet) * prod(c.maximum - c.minimum + 1 for c in self.cols)

    def read(self, x):
        for i in range(x[self.length]):
            a = self.alphabet.index(x[self.tag][i]) if self.tag else 0
            for c in self.cols:
                a = a * (c.maximum - c.minimum + 1) + c.value(x, i) - c.minimum
            yield a

    def pack(self, word):
        rows = []
        symbols = []
        for a in word:
            row = []
            for c in reversed(self.cols):
                a, b = divmod(a, c.maximum - c.minimum + 1)
                row.append(b + c.minimum)
            rows.append(row[::-1])
            symbols.append(self.alphabet[a])
        obj = {self.length: len(word), **make_rows(self.cols, rows)}
        if self.tag:
            obj[self.tag] = "".join(symbols)
        return obj

    def cpp(self):
        value = f"int(string_view({json.dumps(self.alphabet)}).find(x.{self.tag}[i]))" if self.tag else ""
        for c in self.cols:
            term = c.cpp() if not c.minimum else f"int({c.cpp()}-({c.minimum}LL))"
            value = f"({value})*{c.maximum - c.minimum + 1}+{term}" if value else term
        return value


def identity(table):
    return len(table) == len(table[0]) and all(
        v == int(i == j) for i, row in enumerate(table) for j, v in enumerate(row)
    )


def shorten(start, depth, mats, mod):
    # Reconstruct a predecessor without ever querying an invalid short word.
    # A solution must generate every known first block, including non-pivot columns.
    width = len(mats)
    flat = tuple(tuple(v for m in mats for v in m[i]) for i in range(len(mats[0])))
    try:
        rows, cols = basis(flat, mod, limit=16)
    except Unsupported:
        return depth, start
    inv = inverse([[flat[i][j] for j in cols] for i in rows], mod)
    while depth:
        prev = []
        for i in range(0, len(start), width):
            target = tuple(v for s in start[i : i + width] for v in s)
            state = [0] * len(flat)
            for j, v in zip(rows, multiply([target[j] for j in cols], inv, mod), strict=True):
                state[j] = v
            if multiply(state, flat, mod) != target:
                return depth, start
            prev.append(tuple(state))
        depth -= 1
        start = tuple(prev)
    return depth, start


def destinations(matrices):
    """Factor small integral multiplicities into unordered polynomial maps.

    Four grid values uniquely determine c0+c1*j+c2*a+c3*j*a modulo q,
    even when q is composite. Subtract a map only after checking every cell.
    """
    q = len(matrices[0])
    m = len(matrices)
    degree = sum(matrices[0][0])
    if min(q, m) < 2 or not 1 <= degree <= 4 or any(sum(row) != degree for mat in matrices for row in mat):
        return ()
    left = [[list(row) for row in mat] for mat in matrices]

    def options(a, j):
        return [i for i, w in enumerate(left[a][j]) if w]

    def peel(k):
        if k == 0:
            return ()
        # The labels of the maps are interchangeable at the origin.
        u = options(0, 0)[0]
        for x, y, z in product(options(0, 1), options(1, 0), options(1, 1)):
            b, c, d = (x - u) % q, (y - u) % q, (z - x - y + u) % q
            cells = [
                (row, (u + b * j + c * a + d * j * a) % q)
                for a, mat in enumerate(left)
                for j, row in enumerate(mat)
            ]
            if not all(row[i] for row, i in cells):
                continue
            for row, i in cells:
                row[i] -= 1
            rest = peel(k - 1)
            if rest is not None:
                return ((u, b, c, d), *rest)
            for row, i in cells:
                row[i] += 1
        return None

    return peel(degree) or ()


def mapped_update(forms):
    moves = []
    for form in forms:
        terms = []
        for c, v in zip(form, ("1", "j", "a", "j*a"), strict=True):
            if c:
                terms.append(str(c) if v == "1" else v if c == 1 else f"{c}*{v}")
        index = "+".join(terms) or "0"
        moves.append(f"next[({index})%d]+=dp[j];")
    return "for(int j=0;j<d;++j){" + "".join(moves) + "}"


@dataclass(frozen=True)
class VectorSeries:
    letters: Letters
    mod: int
    depth: int
    initial: tuple
    matrices: tuple
    output: tuple
    coordinates: str
    prefixes: tuple
    observables: tuple
    refinements: tuple

    @cached_property
    def forms(self):
        return destinations(self.matrices)

    def describe(self):
        return {
            "topology": "scan",
            "operator": "vector-series",
            "dimension": len(self.output),
            "transition_polynomials": self.forms,
            **asdict(self),
        }

    def predict(self, word):
        idx = 0
        for a in word[: self.depth]:
            idx = idx * len(self.matrices) + a
        row = self.initial[idx]
        for a in word[self.depth :]:
            row = multiply(row, self.matrices[a], self.mod)
        return multiply(row, self.output, self.mod)

    def evaluate(self, x):
        return list(self.predict(tuple(self.letters.read(x))))

    def plans(self, schema):
        n = schema.fields[self.letters.length]["max"]
        if n >= 2**31:
            return
        q = len(self.output)
        edges = [sum(bool(v) for row in m for v in row) for m in self.matrices]
        terminal = 0 if identity(self.output) else q * len(self.output[0])
        cells = q * (len(self.initial) + 2) + sum(edges) * 3 + terminal
        steps = n
        if schema.domain.cases:
            steps = schema.domain.total.get(self.letters.length, n * schema.domain.cases["max"])
        yield Plan(
            "vector-series",
            "O(N (rank + nonzeros per letter) + output size × rank)",
            steps * (q + 3 * max(edges) + len(self.letters.cols))
            + terminal * (schema.domain.cases or {}).get("max", 1),
            cells,
            schema.input_bytes() + 8 * cells + 65536,
            "modint",
            ("one shared transition space for all output components",),
        )

        if self.forms:
            compact = cells - sum(edges) * 3 + len(self.forms) * 4
            yield Plan(
                "vector-maps",
                "O(N × rank × maps + output size × rank)",
                steps * (q + 2 * len(self.forms) * q + len(self.letters.cols))
                + terminal * (schema.domain.cases or {}).get("max", 1),
                compact,
                schema.input_bytes() + compact * 8 + 65536,
                "modint",
                ("polynomial destinations agree with every transition multiplicity",),
            )

    def cpp(self, plan):
        def literals(table):
            return ",\n".join("{" + ", ".join(map(str, row)) + "}" for row in table)

        q = len(self.output)
        if self.depth == 1 and identity(self.initial):
            first = "dp[letter(0)]=1;"
        else:
            first = f"""
            constexpr int initial[][{q}]={{
            {literals(self.initial)}
            }};
            int head=0;
            for(int i=0;i<{self.depth};++i)head=head*{len(self.matrices)}+letter(i);
            for(int j=0;j<d;++j)dp[j]=initial[head][j];"""
        ends = [0]
        lines = []
        for m in self.matrices:
            edges = [f"{{{i}, {j}, {v}}}" for i, row in enumerate(m) for j, v in enumerate(row) if v]
            if edges:
                lines.extend(", ".join(edges[j : j + 7]) for j in range(0, len(edges), 7))
            ends.append(ends[-1] + len(edges))
        last = "for(auto v:dp)ans.push_back(v.val());"
        if not identity(self.output):
            last = f"""
            // 共通の状態を出力の各成分に写す。
            constexpr int output[][d]={{
            {literals(zip(*self.output, strict=True))}
            }};
            for(auto& row:output){{
                Mint value=0;
                for(int i=0;i<d;++i)value+=dp[i]*row[i];
                ans.push_back(value.val());
            }}"""
        if plan.schedule == "vector-maps":
            table = ""
            update = mapped_update(self.forms)
        else:
            body = ",\n        ".join(lines) or "{0, 0, 0}"
            table = f"""
            // 記号ごとに非零の遷移をまとめる。
            struct Edge{{int from,to,weight;}};
            constexpr int offset[]={{{", ".join(map(str, ends))}}};
            // clang-format off
    constexpr Edge edges[]={{
        {body}
    }};
            // clang-format on
            """
            update = """for(int j=offset[a];j<offset[a+1];++j){
                    auto e=edges[j];
                    next[e.to]+=dp[e.from]*e.weight;
                }"""
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int d={q};
            auto letter=[&](int i){{return {self.letters.cpp()};}};
            {table}
            array<Mint,d> dp{{}};
            {first}
            // 全出力に共通する状態を、入力の順に更新する。
            for(int i={self.depth};i<x.{self.letters.length};++i){{
                {"[[maybe_unused]]" if plan.schedule == "vector-maps" and not any(f[2] or f[3] for f in self.forms) else ""}int a=letter(i);
                array<Mint,d> next{{}};
                {update}
                dp=next;
            }}
            Answer ans;
            {last}
            return ans;
        }}"""


def recover(schema, oracle, letters, seed):
    low, high = schema.small_bounds(letters.length)
    mod = schema.output["modulus"]
    count = schema.output["length"]
    symbols = range(letters.size)

    @cache
    def ask(w):
        if len(w) > high or ask.cache_info().currsize >= 1600:
            raise Unsupported("vector observation budget")
        return tuple(oracle.ask(letters.pack(w)))

    shortest = tuple(product(symbols, repeat=low))
    tests = dict.fromkeys(shortest)
    rng = Random(seed ^ 0x3B42)
    for k in range(low + 1, min(high, low + 6) + 1):
        for i in range(8):
            tests[tuple(rng.choices(symbols, k=k))] = None
    rows = list(shortest)
    if not any(any(ask(p)) for p in rows):
        witness = next((w for w in tests if any(ask(w))), None)
        if witness is None:
            return []
        rows.append(witness)
    columns = [((), i) for i in range(count)]
    history = []
    while True:
        table = [[ask(p + s)[j] for s, j in columns] for p in rows]
        selected, axes = basis(table, mod, limit=16)
        if history and len(selected) <= history[-1]["rank"]:
            raise Unsupported("non-increasing observation rank")
        access = tuple(rows[i] for i in selected)
        # Unit pivots need a particular elimination order. Restore the
        # original component order afterwards to expose arithmetic on indices.
        minor = tuple(tuple(table[i][j] for j in axes) for i in selected)
        pivot_inverse = inverse(minor, mod)
        order = sorted(range(len(axes)), key=axes.__getitem__)
        coords = tuple(columns[axes[j]] for j in order)
        inv = tuple(pivot_inverse[j] for j in order)

        def project(p, coords=coords):
            return tuple(ask(p + s)[j] for s, j in coords)

        def transform(m, inv=inv):
            return tuple(multiply(r, m, mod) for r in inv)

        shifts = tuple(tuple(project(p + (a,)) for p in access) for a in symbols)
        mats = tuple(transform(m) for m in shifts)
        terminal = tuple(ask(p) for p in access)
        out = transform(terminal)
        start = tuple(project(p) for p in shortest)
        model = VectorSeries(
            letters, mod, low, start, mats, out, "observation", access, coords, tuple(history)
        )
        for text in sorted(oracle.observed.intersection(oracle.cache)):
            tests[tuple(letters.read(schema.parse(text)))] = None
        witness = next((w for w in list(tests) if model.predict(w) != ask(w)), None)
        if witness is None:
            candidates = []
            # Compare transition sparsity in the observation and prefix bases.
            for name, init, edges, final in (
                ("observation", start, mats, out),
                (
                    "prefix",
                    tuple(multiply(r, inv, mod) for r in start),
                    tuple(tuple(multiply(r, inv, mod) for r in m) for m in shifts),
                    terminal,
                ),
            ):
                depth, initial = shorten(init, low, edges, mod)
                result = VectorSeries(
                    letters, mod, depth, initial, edges, final, name, access, coords, tuple(history)
                )
                if matches_observations(schema, result, oracle):
                    candidates.append(result)
            return candidates

        # Find the first wrong observable. Appending the offending letter to
        # the front of its suffix yields a new independent Hankel column.
        event = {"rank": len(axes), "word": witness}
        history.append(event)
        p = witness[:low]
        for a in witness[low:]:
            predicted = multiply(project(p), mats[a], mod)
            actual = project(p + (a,))
            if predicted != actual:
                j = next(i for i in range(len(axes)) if predicted[i] != actual[i])
                suffix, component = coords[j]
                event["observable"] = ((a,) + suffix, component)
                columns.append(event["observable"])
                break
            p = p + (a,)
        if p not in rows:
            rows.append(p)


def infer_vector_series(schema, oracle, seed, log):
    if (
        schema.kind != "vector"
        or "modulus" not in schema.output
        or type(schema.output["length"]) is not int
        or not 1 <= schema.output["length"] <= 32
        or len(schema.lengths) != 1
        or any(r["kind"] != "sum" for r in schema.domain.constraints)
    ):
        return []
    n = next(iter(schema.lengths))
    cols = columns(schema)
    extra = set(schema.fields) - {n} - {c.array for c in cols}
    if len(extra) > 1 or any(s.get("offset") for s in schema.fields.values()):
        return []
    tag = next(iter(extra), "")
    if tag and (schema.fields[tag]["type"] != "string" or schema.fields[tag].get("spaced")):
        return []
    letters = Letters(n, cols, tag, schema.fields[tag]["alphabet"] if tag else " ")
    low, high = schema.small_bounds(n)
    if (
        not 1 <= low <= 4
        or low != schema.fields[n]["min"]
        or high < low + 2
        or letters.size > 16
        or letters.size**low > 128
        or any(abs(c.minimum) >= 2**62 or schema.small_bounds(ref(c)) != (c.minimum, c.maximum) for c in cols)
    ):
        return []
    try:
        models = recover(schema, oracle, letters, seed)
    except Unsupported as error:
        log("vector-series", declined=str(error))
        return []
    if models:
        log("vector-series", rank=len(models[0].output), splits=len(models[0].refinements))
    return models
