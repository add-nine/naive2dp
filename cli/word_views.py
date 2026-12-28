"""Expose static subproblems inside streams, then schedule their min-plus products."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from choices import columns, ref
from identify import identify, observations, valid_probe
from indexed import Plan
from linear_fit import linear_cpp
from occurrence import fit_envelope
from residual import Unsupported, discover
from updates import Stream


@dataclass(frozen=True)
class View:
    n: str
    a: str
    stream: Stream
    update: bool

    def words(self, x):
        a = list(x[self.a])
        for i, v in self.stream.operations(x):
            if self.update:
                a[i - 1] = v
                yield tuple(a)
            else:
                yield tuple(a[i - 1 : v])

    def observe(self, s, oracle):
        seen = {}

        def record(x, answers):
            for w, y in zip(self.words(x), answers, strict=True):
                if seen.setdefault(w, y) != y:
                    raise Unsupported("the answer depends on its context")

        for x, y in observations(s, oracle):
            record(x, y)

        def ask(w):
            if w not in seen:
                op = (1, w[0] if self.update else len(w))
                obj = {self.n: len(w), self.a: list(w), **self.stream.rows([op])}
                if not valid_probe(s, obj):
                    raise Unsupported("unobservable word")
                record(obj, oracle.ask(obj))
            return seen[w]

        return ask


def view(s):
    if (
        s.kind != "vector"
        or s.domain.cases
        or len(s.fields) != 4
        or len(s.lengths) != 2
        or set(s.output) - {"type", "line", "length"}
        or s.missing is not None
    ):
        return
    q = s.output["length"]
    if q not in s.lengths or s.small_bounds(q)[0] != 1:
        return
    n = next(k for k in s.lengths if k != q)
    a, b = columns(s, n), columns(s, q)
    if (
        len(a) != 1
        or a[0].attr
        or len(b) != 2
        or not all(c.attr for c in b)
        or b[0].array != b[1].array
        or s.shifted
        or s.small_bounds(n)[0] != 1
        or not 5 <= s.small_bounds(n)[1] <= 24
        or s.small_bounds(ref(a[0]))[0] != 0
        or s.small_bounds(ref(a[0]))[1] < 2
        or a[0].minimum != 0
    ):
        return
    for i, v in (b, b[::-1]):
        if i.minimum != 1:
            continue
        x, y = (ref(c).replace("$i", "*") for c in (i, v))
        stream = Stream(q, i.array, i.attr, v.attr, "", 0)
        if s.domain.constraints == [{"kind": "bound", "left": x, "right": n}] and v.minimum == 0:
            return View(n, a[0].array, stream, True)
        if (
            s.domain.constraints
            == [{"kind": "bound", "left": x, "right": y}, {"kind": "bound", "left": y, "right": n}]
            and v.minimum == 1
        ):
            return View(n, a[0].array, stream, False)


@dataclass(frozen=True)
class MinProduct:
    view: View
    final: tuple
    # For each parity, arcs carry a linear combination of v, [v>0], [v=0], floor(v/2) and 1.
    arcs: tuple
    origin: str

    def describe(self):
        return dict(topology="word view", operator="min-plus", **asdict(self))

    def value(self, w):
        dp = {0: 0}
        for v in w:
            out = {}
            for i, j, terms in self.arcs[v % 2]:
                if i in dp:
                    cost = dp[i] + sum(
                        a * b for a, b in zip(terms, (v, int(v > 0), int(v == 0), v // 2, 1), strict=True)
                    )
                    out[j] = min(cost, out.get(j, cost))
            dp = out
        return min(dp[i] for i, f in enumerate(self.final) if f and i in dp)

    def evaluate(self, x):
        return [self.value(w) for w in self.view.words(x)]

    def bounded_evaluate(self, x):
        if x[self.view.n] * x[self.view.stream.length] <= 2500:
            return self.evaluate(x)

    def plans(self, s):
        v = self.view
        n, q = (s.fields[k]["max"] for k in (v.n, v.stream.length))
        high = s.fields[v.a]["element"]["max"]
        if v.update:
            high = max(high, s.fields[v.stream.field]["element"]["fields"][v.stream.letter]["max"])
        top = max(
            sum(abs(a) * b for a, b in zip(row, (high, 1, 1, high // 2, 1), strict=True))
            for arcs in self.arcs
            for _, _, row in arcs
        )
        if n * top >= 1 << 59 or max(n, q) >= 1 << 28:
            return
        d = len(self.final)
        h = (n - 1).bit_length()
        if v.update:
            cells = (n + 2 * (1 << h)) * d * d
            work = 3 * ((1 << h) + q * h) * d**3
            name, order = "min-product-updates", "O((N+Q log N) D³)"
        else:
            cells = n * d + 8 * q + 4 * d * d
            work = n * h * max(map(len, self.arcs)) * d + q * (2 * d + h)
            name, order = "min-product-ranges", "O(N log N D E + Q(log N + D))"
        yield Plan(
            name,
            order,
            work,
            cells,
            s.input_bytes() + 8 * cells + 16 * q + 65536,
            "int64",
            (
                self.origin,
                "each answer is a function of the extracted word",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        def rules(rows):
            out = []
            for i, j, w in rows:
                weight = linear_cpp(w, ("v", "(v>0)", "(v==0)", "(v/2)", "1"))
                out.append(f"edge({i},{j},{weight});")
            return "".join(out)

        even, odd = map(rules, self.arcs)
        body = even if even == odd else f"if(v%2){{{odd}}}else{{{even}}}"
        st = self.view.stream
        src = "min_updates" if self.view.update else "min_ranges"
        header = """constexpr int dim=$D;
        constexpr long long inf=1LL<<60;
        using Row=array<long long,dim>;
        using Matrix=array<Row,dim>;
        constexpr Row finish={$FINAL};
        Matrix unit_matrix(){
            Matrix a;
            for(int i=0;i<dim;++i){a[i].fill(inf);a[i][i]=0;}
            return a;
        }
        // 値 v を読み、遷移元と遷移先、追加費用を列挙する。
        template<class F> void transitions(long long v,F edge){$BODY}
        """
        text = Path(__file__).with_name(src + ".cpp.in").read_text().replace("@HEADER", header)
        return Template(text).substitute(
            D=len(self.final),
            FINAL=", ".join("0" if ok else "inf" for ok in self.final),
            BODY=body,
            ROW=self.view.a,
            OPS=st.field,
            I=st.number,
            V=st.letter,
        )


def cover(machine, values):
    # Pareto-minimal edit histograms: excess value removed, deletions, insertions.
    feasible = set()
    for target in product(range(2), repeat=len(values)):
        if machine.predict(target) is None:
            continue
        removed = [x for x, b in zip(values, target) if x and not b]
        u = sum(b and not x for x, b in zip(values, target))
        feasible.add((sum(removed) - len(removed), len(removed), u))
    return tuple(
        t for t in sorted(feasible) if not any(r != t and all(x <= y for x, y in zip(r, t)) for r in feasible)
    )


def edit_products(v, ask, limit, budget, log):
    # Isolate the regular support before fitting any magnitudes. The empty
    # word can be assigned zero since the view never returns an empty query.
    def zero(w):
        return 0 if not w or ask(w) == 0 else None

    challenge = [w for i in range(1, 6) for w in product(range(2), repeat=i)]
    machine, evidence = discover(zero, challenge, lambda *_: None, max_states=7, max_words=144, arity=2)
    # No missing answers in this output contract, for any legal length.
    states = frozenset([0])
    seen = set()
    while states not in seen:
        seen.add(states)
        states = frozenset(edge[0] for i in states for edge in machine.edges[i] if edge)
        if not any(machine.final[i] is not None for i in states):
            return []
    samples = {}
    for bits in challenge:
        if machine.predict(bits) is not None:
            continue
        for price in range(1, min(limit, 3) + 1):
            x = tuple(price * b for b in bits)
            forms = cover(machine, x)
            if forms not in samples:
                samples[forms] = ask(x)
    if len(samples) < 3:
        return []
    models = []
    for slope, unit, add in set(fit_envelope(list(samples.items()), 3, False, budget)):
        if slope < 0 or unit <= 0 or add <= 0:
            continue
        weights = ((slope, unit - slope, 0, 0, 0), (0, 0, add, 0, 0))
        arcs = tuple(
            (i, e[0], weights[b]) for i, row in enumerate(machine.edges) for b, e in enumerate(row) if e
        )
        models.append(
            MinProduct(
                v, tuple(y is not None for y in machine.final), (arcs, arcs), "regular support distance"
            )
        )
    if models:
        log("support", evidence=evidence, forms=len(samples))
    return models


def infer_products(s, oracle, seed, log):
    if not (v := view(s)):
        return []
    rng = Random(seed)
    try:
        ask = v.observe(s, oracle)
        limit = s.small_bounds(v.a + "[$i]")[1]
        models = pairing_products(v, ask, s.small_bounds(v.n)[1])
        if not models:
            models = edit_products(v, ask, limit, oracle.budget, log)
        if not models:
            return []
        return identify(s, oracle, models, (s.draw(rng, i) for i in range(24)), log)
    except Unsupported:
        return []


def matching_arcs(radius, unit, internal, odd):
    # In the Tutte-Berge minimum a class of interchangeable vertices is
    # either entirely removed or entirely retained. Adding back a vertex
    # of a surviving class changes the odd-component count by at most one.
    states = [None] + [(mode, i) for mode in range(2 if internal else 3) for i in range(radius)]
    rows = []
    for src, state in enumerate(states):
        mode, age = state if state else (0, radius)
        dest = (mode, age + 1) if age + 1 < radius else None
        rows.append((src, states.index(dest), (unit, 0, 0, 0, 0)))
        # An isolated independent class contributes no pairs. Committing
        # to isolation prohibits all other retained sites within reach.
        if not internal and not state:
            rows.append((src, states.index((2, 0)), (0, 0, 0, 0, 0)))
        if mode != 2:
            # A nonsingleton component costs floor(size/2). Track its
            # parity until a long enough gap makes future contact impossible.
            dest = states.index((mode ^ odd, 0))
            rows.append((src, dest, (0, 0, 0, unit, unit * mode * odd)))
    return tuple(rows)


def pairing_products(v, ask, hi):
    if ask((0,)) or ask((1,)):
        return []
    unit = ask((1, 1))
    if unit <= 0 or ask((2,)) not in (0, unit):
        return []
    internal = bool(ask((2,)))
    # Isolate a single pair at each distance. Require an observed cutoff.
    reach = [ask((1,) + (0,) * i + (1,)) for i in range(min(hi - 1, 7))]
    radius = reach.count(unit)
    if radius == len(reach) or reach != [unit] * radius + [0] * (len(reach) - radius):
        return []
    arcs = tuple(matching_arcs(radius, unit, internal, i) for i in range(2))
    dim = 1 + (2 if internal else 3) * radius
    model = MinProduct(v, (True,) * dim, arcs, "local capacitated matching")
    for w in ((2, 1, 2), (1, 0, 1, 2), (2, 2, 2, 1), (1, 1, 2, 1, 2)):
        if model.value(w) != ask(w):
            return []
    return [model]
