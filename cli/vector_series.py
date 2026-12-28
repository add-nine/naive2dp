"""Learn a shared linear realization for all components of a modular output."""

import json
from dataclasses import asdict, dataclass, replace
from functools import cache, cached_property
from itertools import pairwise, product
from math import prod
from random import Random

from choices import columns, make_rows, ref
from history import matches_observations
from identify import observations
from indexed import Column, Plan
from residual import Unsupported
from sparse_rows import SparseRows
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
    scalar: bool = False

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
        values = self.predict(tuple(self.letters.read(x)))
        return values[0] if self.scalar else list(values)

    @cached_property
    def maps(self):
        # The inferred realization multiplies row vectors on the right.
        return SparseRows(
            tuple(
                tuple(tuple((j, v) for j, v in enumerate(col) if v) for col in zip(*m, strict=True))
                for m in self.matrices
            ),
            self.mod,
        )

    def plans(self, schema):
        n = schema.fields[self.letters.length]["max"]
        if n >= 2**31:
            return
        q = len(self.output)
        terminal = 0 if identity(self.output) else q * len(self.output[0])
        cells = q * (len(self.initial) + 2) + terminal
        steps = n
        if schema.domain.cases:
            steps = schema.domain.total.get(self.letters.length, n * schema.domain.cases["max"])
        for shared in (False, True):
            work, extra = self.maps.cost(shared)
            yield Plan(
                "shared-sums" if shared else "vector-series",
                "O(N (rank + nonzeros per letter) + output size × rank)",
                steps * (work + len(self.letters.cols))
                + terminal * (schema.domain.cases or {}).get("max", 1),
                cells + extra,
                schema.input_bytes() + 8 * (cells + extra) + 65536,
                "modint",
                ("one shared transition space for all output components",),
            )
        if self.forms:
            compact = cells + len(self.forms) * 4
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
        if self.scalar:
            last = f"""
            // 最後に状態の線形結合を求める。
            constexpr int output[d]={{{", ".join(str(r[0]) for r in self.output)}}};
            Mint value=0;
            for(int i=0;i<d;++i)value+=dp[i]*output[i];
            return value.val();"""
        else:
            last = "Answer ans;" + last + "return ans;"
        if plan.schedule == "vector-maps":
            table = ""
            update = mapped_update(self.forms)
        else:
            table, update = self.maps.cpp(plan.schedule == "shared-sums")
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
            {last}
        }}"""


def recover(schema, oracle, letters, seed):
    low, high = schema.small_bounds(letters.length)
    mod = schema.output["modulus"]
    count = schema.output.get("length", 1)

    def evidence():
        for obj, _ in observations(schema, oracle):
            yield tuple(letters.read(obj))

    def query(w):
        y = oracle.ask(letters.pack(w))
        return (y,) if schema.kind == "modular" else y

    models = reconstruct(letters, seed, low, high, mod, count, query, evidence)
    if schema.kind == "modular":
        models = [replace(m, scalar=True) for m in models]
    return [model for model in models if matches_observations(schema, model, oracle)]


def reconstruct(letters, seed, low, high, mod, count, query, evidence, *, block=0, anchor=None):
    """Recover transition maps from a word response, independent of the way it was isolated."""
    symbols = range(letters.size)
    cap = 1600
    if block:
        # Sparse event predicates can agree on every random word. Observe a
        # short two-sided block before extending the standard counterexample loop.
        if low or block > 3 or letters.size ** (2 * block) > 4096:
            raise Unsupported("observation block too large")
        cap = 9216

    @cache
    def ask(w):
        if not low <= len(w) <= high or ask.cache_info().currsize >= cap:
            raise Unsupported("word observation budget")
        return tuple(query(w))

    shortest = tuple(product(symbols, repeat=low))
    tests = dict.fromkeys(shortest)
    rng = Random(seed ^ 0x3B42)
    for k in range(low + 1, min(high, low + 6) + 1):
        for i in range(8):
            tests[tuple(rng.choices(symbols, k=k))] = None
    rows = list(shortest)
    if block:
        rows = [w for k in range(block + 1) for w in product(symbols, repeat=k)]
    if anchor:
        # The language of legal queries can exclude the empty word and all
        # words without a mark. Use an ideal of legal contexts on both sides
        # so the start and end vectors also need only legal observations.
        if low or not block:
            raise Unsupported("anchored basis needs two-sided observations")
        rows = [w for w in rows if anchor(w)]
        tests = dict.fromkeys(w for w in tests if anchor(w))
    if not block and not any(any(ask(p)) for p in rows):
        witness = next((w for w in tests if any(ask(w))), None)
        if witness is None:
            return []
        rows.append(witness)
    columns = [(w, i) for w in (rows if block else [()]) for i in range(count)]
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
        for word in evidence():
            tests[word] = None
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
        if anchor and not anchor(p):
            raise Unsupported("missing prefix outside the legal context ideal")
        if p not in rows:
            rows.append(p)


def infer_vector_series(schema, oracle, seed, log):
    if (
        schema.kind not in ("vector", "modular")
        or "modulus" not in schema.output
        or type(schema.output.get("length", 1)) is not int
        or not 1 <= schema.output.get("length", 1) <= 32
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
    if (
        not tag
        and len(cols) == 1
        and len(schema.fields) == 2
        and schema.fields[cols[0].array]["element"]["type"] in ("int", "int64")
    ) and (models := infer_polynomial_series(schema, n, cols[0], oracle, seed, log)):
        return models
    letters = Letters(n, cols, tag, schema.fields[tag]["alphabet"] if tag else " ")
    low, high = schema.small_bounds(n)
    if (
        not 1 <= low <= 4
        or (schema.kind == "modular" and (low < 2 or not tag))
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


def tensor_coefficients(table, width, univariate, mod):
    """Change the sampling basis on each Cartesian axis, leaving the output tuple intact."""
    d = len(univariate)
    stride = 1
    for _ in range(width):
        values = list(table)
        for i in range(len(table)):
            axis = i // stride % d
            base = i - axis * stride
            values[i] = multiply(univariate[axis], table[base : base + stride * d : stride], mod)
        table = values
        stride *= d
    return tuple(table)


@dataclass(frozen=True)
class PolynomialSeries:
    length: str
    field: str
    mod: int
    origin: int
    head: int
    tail: int
    components: int
    scalar: bool
    initial: tuple
    edges: tuple
    terminal: tuple
    access: tuple
    contexts: tuple

    def describe(self):
        return {
            "topology": "scan",
            "operator": "polynomial realization",
            "dimension": len(self.access),
            "degree": len(self.edges) - 1,
            **asdict(self),
        }

    def evaluate(self, x):
        data = x[self.field]
        dim = len(self.access)

        def weights(word):
            return tuple(
                prod(pow(v - self.origin, k, self.mod) for v, k in zip(word, powers, strict=True)) % self.mod
                for powers in product(range(len(self.edges)), repeat=len(word))
            )

        end = len(data) - self.tail
        row = multiply(weights(data[: self.head]), self.initial, self.mod)
        for symbol in data[self.head : end]:
            m = multiply(weights((symbol,)), self.edges, self.mod)
            row = multiply(row, [m[i : i + dim] for i in range(0, len(m), dim)], self.mod)
        out = multiply(weights(data[end:]), self.terminal, self.mod)
        k = self.components
        result = multiply(row, [out[i : i + k] for i in range(0, len(out), k)], self.mod)
        return result[0] if self.scalar else list(result)

    def bounded_evaluate(self, x):
        if x[self.length] <= 32:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        r = len(self.access)
        d = len(self.edges)
        k = self.components
        total = s.domain.total.get(self.length, n * (s.domain.cases["max"] if s.domain.cases else 1))
        work = (r * r * (2 * d + 3) + 2 * r) * total
        cells = d * r * r + len(self.initial) * r + len(self.terminal) * r * k
        if n >= 1 << 30 or cells > 12000:
            return
        yield Plan(
            "polynomial-series",
            "O(N rank² degree)",
            work + cells * 4,
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "modint",
            (
                "one common Hankel basis for all values",
                "separate degree bound on each coordinate",
                "fixed prefix and suffix lengths cover the minimum input length",
            ),
        )

    def cpp(self, plan):
        r = len(self.access)

        def literal(rows):
            return ",\n".join(
                "{" + ", ".join(str(v if v <= self.mod // 2 else v - self.mod) for v in t) + "}" for t in rows
            )

        edges = [row[i : i + r] for row in self.edges for i in range(0, len(row), r)]
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int rank={r},terms={len(self.edges)},outputs={self.components};
            constexpr int initial[][rank]={{
                {literal(self.initial)}
            }};
            constexpr int step[][rank]={{
                {literal(edges)}
            }};
            constexpr int finish[][rank*outputs]={{
                {literal(self.terminal)}
            }};
            auto& a=x.{self.field};
            int end=(int)a.size()-{self.tail};
            // 境界の各変数について単項式を並べ、短い列の値がなくても状態を作る。
            auto monomial=[&](int i,int len,int term){{
                Mint value=1;
                while(len>0){{
                    Mint v=Mint(a[i+--len])-Mint({self.origin}LL);
                    for(int j=term%terms;j>0;--j)value*=v;
                    term/=terms;
                }}
                return value;
            }};
            array<Mint,rank> dp{{}};
            for(int t=0;t<{len(self.initial)};++t){{
                Mint w=monomial(0,{self.head},t);
                for(int j=0;j<rank;++j)dp[j]+=w*initial[t][j];
            }}
            // 遷移行列を同じ基底で評価し、行ベクトルに右から掛ける。
            for(int i={self.head};i<end;++i){{
                Mint v=Mint(a[i])-Mint({self.origin}LL);
                array<Mint,rank> next{{}};
                for(int u=0;u<rank;++u)for(int j=0;j<rank;++j){{
                    Mint entry=step[(terms-1)*rank+u][j];
                    for(int t=terms-2;t>=0;--t)entry=entry*v+step[t*rank+u][j];
                    next[j]+=dp[u]*entry;
                }}
                dp=next;
            }}
            // 末尾の変数に応じた重みを掛けて答えを取り出す。
            array<Mint,outputs> out{{}};
            for(int t=0;t<{len(self.terminal)};++t){{
                Mint w=monomial(end,{self.tail},t);
                for(int j=0;j<rank;++j)for(int k=0;k<outputs;++k)
                    out[k]+=w*dp[j]*finish[t][j*outputs+k];
            }}
            {"return out[0].val();" if self.scalar else "Answer ans;for(auto v:out)ans.push_back(v.val());return ans;"}
        }}"""


def fit_polynomial_series(query, width, lo, hi, count, mod, rng, *, probe_symbols=None):
    """Split the unavailable short inputs between two nonempty boundaries.

    A prefix of length i may be tested against a suffix of length j iff
    lo <= i+j and i+j+1 <= hi. Symmetric squares can miss a reachable
    direction or needlessly require an extra oracle symbol.
    """
    size = width + 1
    power = inverse([[pow(v, i, mod) for i in range(size)] for v in range(size)], mod)
    head = lo // 2
    tail = lo - head
    if max(size**head, size**tail) > 64:
        raise Unsupported("boundary tensor too large")

    def frontier(k, extra):
        seeds = list(product(range(size), repeat=k))
        more = []
        for t in range(1, extra + 1):
            # Expensive inverse encodings can use smaller symbols for basis
            # discovery. Interpolation still uses the complete grid below.
            layer = list(product(range(probe_symbols or size), repeat=k + t))
            if probe_symbols is None:
                rng.shuffle(layer)
            else:
                layer.sort(key=sum)
            more.extend(layer[:12])
        rng.shuffle(seeds)
        return seeds[:18] + more

    extra = min(4, hi - lo - 1)
    rows = frontier(head, (extra + 1) // 2)
    axes = [(w, c) for w in frontier(tail, extra // 2) for c in range(count)]
    # Obtain one minor before interpolation. Changing the minor per value
    # would learn entries in unrelated coordinates.
    table = [[query(p + s)[c] for s, c in axes] for p in rows]
    ixs, jxs = basis(table, mod, limit=12)
    access = tuple(rows[i] for i in ixs)
    contexts = tuple(axes[j] for j in jxs)
    inv = inverse([[table[i][j] for j in jxs] for i in ixs], mod)

    def coordinates(p):
        return multiply([query(p + s)[c] for s, c in contexts], inv, mod)

    symbols = range(size)
    first = [coordinates(w) for w in product(symbols, repeat=head)]
    steps = [tuple(v for p in access for v in coordinates(p + (a,))) for a in symbols]
    last = [tuple(v for p in access for v in query(p + w)) for w in product(symbols, repeat=tail)]
    return (
        tensor_coefficients(first, head, power, mod),
        tensor_coefficients(steps, 1, power, mod),
        tensor_coefficients(last, tail, power, mod),
        access,
        contexts,
    )


def infer_polynomial_series(s, n, col, oracle, seed, log):
    from series_product import prime

    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(ref(col))
    mod = s.output["modulus"]
    count = s.output.get("length", 1)
    if (
        lo != s.fields[n]["min"]
        or not 1 <= lo <= 4
        or not lo + 3 <= hi <= 16
        or b - a < 2
        or col.maximum - col.minimum <= b - a
        or abs(a) >= 1 << 62
        or s.exponential
        or s.fields[col.array].get("scale")
        or s.fields[col.array].get("offset")
        or s.output.get("offset")
        or count > 4
        or not prime(mod)
    ):
        return []
    rng = Random(seed ^ 0x7134)

    @cache
    def ask(w):
        y = oracle.ask({n: len(w), col.array: [a + t for t in w]})
        return (y,) if s.kind == "modular" else tuple(y)

    # Keep the last grid point for checking extrapolation. A nonzero
    # difference at the highest tested order has no independent support.
    top = min(b - a, 6, mod - 1)
    if top < 2:
        return []
    degree = 0
    for size in (lo, lo + 1, lo + 2):
        for i in sorted({0, size // 2, size - 1}):
            w = tuple(rng.randint(0, top) for _ in range(size))
            values = [ask(w[:i] + (v,) + w[i + 1 :]) for v in range(top + 1)]
            for t in range(1, top + 1):
                values = [
                    tuple((y - x) % mod for x, y in zip(u, v, strict=True)) for u, v in pairwise(values)
                ]
                if any(any(row) for row in values):
                    degree = max(degree, t)
            if degree == top:
                return []
    if not degree:
        return []
    try:
        fitted = fit_polynomial_series(ask, degree, lo, hi, count, mod, rng)
    except Unsupported as exc:
        log("polynomial-series", declined=str(exc))
        return []
    model = PolynomialSeries(n, col.array, mod, a, lo // 2, lo - lo // 2, count, s.kind == "modular", *fitted)
    for size in range(lo, min(hi, lo + 6) + 1):
        for _ in range(6):
            w = tuple(rng.randint(0, b - a) for _ in range(size))
            if model.evaluate({n: size, col.array: [a + t for t in w]}) != (
                ask(w)[0] if model.scalar else list(ask(w))
            ):
                return []
    if not matches_observations(s, model, oracle):
        return []
    log("polynomial-series", degree=degree, rank=len(model.access), queries=ask.cache_info().currsize)
    return [model]


@dataclass(frozen=True)
class SparseSeries:
    horizon: str
    marks: str
    offset: int
    series: VectorSeries

    def describe(self):
        return {"topology": "sparse timeline", "rank": len(self.series.output), **asdict(self)}

    @cached_property
    def squares(self):
        p = [self.series.matrices[0]]
        for _ in range(62):
            p.append(tuple(multiply(row, p[-1], self.series.mod) for row in p[-1]))
        return p

    def evaluate(self, x):
        m = self.series
        row = m.initial[0]
        pos = 0
        for v in (*x[self.marks], x[self.horizon] + self.offset + 1):
            gap = v - pos - 1
            while gap:
                k = gap.bit_length() - 1
                row = multiply(row, self.squares[k], m.mod)
                gap -= 1 << k
            pos = v
            if v <= x[self.horizon] + self.offset:
                row = multiply(row, m.matrices[1], m.mod)
        return multiply(row, m.output, m.mod)[0]

    def bounded_evaluate(self, x):
        if len(x[self.marks]) <= 64:
            return self.evaluate(x)

    def plans(self, s):
        d = len(self.series.output)
        lim = s.fields[self.horizon]["max"] + self.offset
        b = lim.bit_length()
        n = s.fields[s.fields[self.marks]["length"]]["max"]
        cells = (b + 3) * d * d
        yield Plan(
            "event-powers",
            "O(d^3 log T + N d^2 log T)",
            b * d**3 + (n + 1) * (b + 2) * d * d,
            cells,
            s.input_bytes() + 16 * n + 8 * cells,
            "modint",
            ("sorted distinct event positions",),
        )

    def cpp(self, plan):
        m = self.series

        def init(seq):
            return "{" + ", ".join(map(str, seq)) + "}"

        def matrix(tab):
            return "{{" + ", ".join(init(r) for r in tab) + "}}"

        return f"""
        Answer solve(const Input& x){{
            constexpr int d={len(m.output)};
            constexpr long long mod={m.mod};
            using Row=array<long long,d>;
            using Matrix=array<Row,d>;
            constexpr Matrix mark={matrix(m.matrices[1])};
            constexpr Row last={init(r[0] for r in m.output)};
            Row dp={init(m.initial[0])};
            auto step=[](const Row& v,const Matrix& a){{
                Row r{{}};
                for(int i=0;i<d;i++)for(int j=0;j<d;j++)r[j]=(r[j]+v[i]*a[i][j])%mod;
                return r;
            }};
            // 指定のない区間を 1, 2, 4, ... 歩で進む遷移を共有する。
            long long end=x.{self.horizon}{self.offset:+d};
            vector<Matrix> p(bit_width((unsigned long long)end));
            p[0]={matrix(m.matrices[0])};
            for(int i=1;i<(int)p.size();i++)
                for(int j=0;j<d;j++)p[i][j]=step(p[i-1][j],p[i-1]);
            long long pos=0;
            auto advance=[&](long long gap){{
                for(;gap;gap&=gap-1)dp=step(dp,p[countr_zero((unsigned long long)gap)]);
            }};
            for(auto t:x.{self.marks}){{
                advance(t-pos-1);
                dp=step(dp,mark);
                pos=t;
            }}
            advance(end-pos);
            long long ans=0;
            for(int i=0;i<d;i++)ans=(ans+dp[i]*last[i])%mod;
            return ans;
        }}
        """


def infer_sparse_series(s, oracle, seed, log):
    if s.shifted or len(s.lengths) != 1 or len(s.domain.structural) != 1:
        return []
    (n,) = s.lengths
    rule = s.domain.structural[0]
    if rule["kind"] != "increasing" or rule.get("member"):
        return []
    a = rule["array"]
    (t,) = s.fields.keys() - {n, a}
    if s.fields[t]["type"] not in ("int", "int64") or s.fields[n]["min"] != 1:
        return []
    ref = a + "[*]"
    edges = s.domain.bounds.parents.get(ref, [])
    if len(edges) != 1 or edges[0].right != t or (edges[0].a, edges[0].b, edges[0].d) != (0, 1, 1):
        return []
    shift = edges[0].c
    lo, hi = s.small_bounds(t)
    cap = min(hi + shift, s.small_bounds(n)[1], s.small_bounds(a + "[$i]")[1], 14)
    if (
        lo + shift != 1
        or cap < 7
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(a + "[$i]")[0] != 1
        or s.fields[a]["element"]["min"] != 1
        or shift not in (0, -1)
        or s.fields[t]["min"] + shift < 1
        or s.fields[t]["max"] >= 1 << 63
    ):
        return []
    letters = Letters(t, (), "", "01")
    mod = s.output["modulus"]

    def pack(w):
        marks = [i + 1 for i, v in enumerate(w) if v]
        return {t: len(w) - shift, a: marks, n: len(marks)}

    def query(w):
        if not any(w):
            return (0,)
        x = pack(w)
        if not s.domain.legal(x):
            raise Unsupported("incomplete marked word domain")
        return (oracle.ask(x),)

    def evidence():
        for x, _ in observations(s, oracle):
            length = x[t] + shift
            if length <= cap:
                marked = set(x[a])
                yield tuple(int(j + 1 in marked) for j in range(length))

    for anchor in (any, None):
        try:
            series = reconstruct(
                letters, seed, 0, cap, mod, 1, query, evidence, block=2 if anchor else 0, anchor=anchor
            )
        except Unsupported:
            continue
        for m in series:
            model = SparseSeries(t, a, shift, m)
            if matches_observations(s, model, oracle):
                log("sparse-series", rank=len(m.output), anchored=bool(anchor))
                return [model]
    return []
