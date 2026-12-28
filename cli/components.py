"""Split weighted edge selections at a distinguished connected component."""

from dataclasses import asdict, dataclass, replace
from math import gcd

from choices import columns, make_rows, ref
from identify import identify, valid_probe
from indexed import Plan
from linear_fit import solve_mod
from recurrence import weighted_sum
from scalar_sequence import Kernel, kernels
from series_product import convolution_plan, prime, product_tree
from state_summary import samples


@dataclass(frozen=True)
class Components:
    length: str
    field: str
    endpoints: tuple
    mod: int
    choices: int
    last: bool
    coefficients: tuple = ()

    def describe(self):
        return {
            "topology": "set partition",
            "summary": ["1", "size", "member", "size*member"],
            **asdict(self),
        }

    def rows(self, x):
        n = x[self.length]
        source = n - 1 if self.last else 0
        edges = [(e[self.endpoints[0]] - 1, e[self.endpoints[1]] - 1) for e in x[self.field]]
        rows = [[0] * 4 for _ in range(n)]
        # Enumerate edge sets directly in the interpreter, including loops,
        # parallel edges and out-of-graph endpoints on the small domain.
        for s in range(1 << len(edges)):
            ids = list(range(n))
            for i, (a, b) in enumerate(edges):
                if s >> i & 1 and 0 <= a < n and 0 <= b < n:
                    ids = [ids[a] if v == ids[b] else v for v in ids]
            size = ids.count(ids[source])
            ways = pow(self.choices - 1, s.bit_count(), self.mod)
            for v, row in enumerate(rows):
                row[0] += ways
                row[1] += ways * size
                if ids[v] == ids[source]:
                    row[2] += ways
                    row[3] += ways * size
        return rows[:source] + rows[source + 1 :]

    def evaluate(self, x):
        return [
            sum(w * z for w, z in zip(self.coefficients, row, strict=True)) % self.mod for row in self.rows(x)
        ]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        m = schema.fields[schema.fields[self.field]["length"]]["max"]
        if n > 20 or m >= 2**31:
            return
        cells = 3 * (1 << n)
        yield Plan(
            "component-split",
            "O(3^(N-1) + N 2^N + M)",
            5 * 3 ** (n - 1) + cells * (n + 2) + 4 * m,
            cells,
            4 * cells + 32 * n,
            "modint",
        )

    def cpp(self, plan):
        a, b = self.endpoints
        terms = zip(self.coefficients, ("Mint(1)", "size", "member", "size*member"), strict=True)
        score = weighted_sum([(c, t) for c, t in terms if c], self.mod)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length},root={"n-1" if self.last else "0"},full=(1<<n)-1;
            vector<Mint> ways(full+1,1),connected(full+1),ans(n);
            // 両端が集合内にある辺の選び方を、部分集合ごとの積で集計する。
            for(auto e:x.{self.field}){{
                int mask=0;
                if(1<=e.{a} && e.{a}<=n && 1<=e.{b} && e.{b}<=n)
                    mask=(1<<(e.{a}-1))|(1<<(e.{b}-1));
                ways[mask]*={self.choices};
            }}
            Mint outside=ways[0];
            ways[0]=1;
            for(int i=0;i<n;++i)for(int s=0;s<=full;++s)
                if(s>>i&1)ways[s]*=ways[s^(1<<i)];
            // 根を含む成分が真部分集合になる場合を引き、残りの頂点の選択と組み合わせる。
            for(int s=1;s<=full;++s)if(s>>root&1){{
                connected[s]=ways[s];
                int rest=s^(1<<root);
                for(int t=rest;t;t=(t-1)&rest)connected[s]-=connected[s^t]*ways[t];
                Mint weight=connected[s]*ways[full^s]*outside;
                Mint size=popcount(unsigned(s));
                for(int i=0;i<n;++i){{
                    Mint member=(s>>i)&1;
                    ans[i]+=weight*({score});
                }}
            }}
            Answer result;
            for(int i=0;i<n;++i)if(i!=root)result.push_back(ans[i].val());
            return result;
        }}"""


def infer_components(schema, oracle, seed, log):
    if schema.kind == "vector" and schema.output.get("offset") == -1:
        from forest_rows import infer_forests

        if found := infer_forests(schema, oracle, seed, log):
            return found
    if schema.kind == "modular":
        from component_laws import infer_pairings
        from reductions import infer_cover

        return (
            infer_merge_series(schema, oracle, seed, log)
            or infer_inverse(schema, oracle, seed, log)
            or infer_pairings(schema, oracle, seed, log)
            or infer_cover(schema, oracle, seed, log)
        )
    if schema.kind in ("int", "int64"):
        return infer_transversal(schema, oracle, seed, log)
    if (
        schema.kind != "vector"
        or "modulus" not in schema.output
        or len(schema.fields) != 3
        or any(f.get("offset") for f in schema.fields.values())
    ):
        return []
    if schema.output.get("offset") == 1:
        return component_series(schema, oracle, seed, log)
    if schema.output.get("offset") != -1 or schema.domain.constraints:
        return []
    n = schema.output["length"]
    cols = columns(schema)
    if len(cols) != 2 or not all(c.attr and c.minimum >= 1 for c in cols):
        return []
    (m,) = schema.lengths
    if m == n or schema.fields[n]["min"] < 2 or schema.fields[n]["max"] > 20:
        return []
    if (
        not schema.small_bounds(n)[0] <= 4 <= schema.small_bounds(n)[1]
        or schema.small_bounds(m)[0] > 0
        or not 4 <= schema.small_bounds(m)[1] <= 11
    ):
        return []
    if any(schema.small_bounds(ref(c))[0] > 1 or schema.small_bounds(ref(c))[1] < 4 for c in cols):
        return []
    mod = schema.output["modulus"]

    def point(edges):
        return {n: 4, m: len(edges), **make_rows(cols, edges)}

    # Adding a loop leaves every component unchanged. Its response ratio
    # identifies the total weight of the choices for a single edge.
    data = []
    choices = None
    for edges in ([], [(1, 4)], [(1, 2)], [(4, 2)], [(1, 3), (3, 4)], [(1, 2), (2, 3), (3, 4)]):
        x = point(edges)
        y = oracle.ask(x)
        data.append((x, y))
        if choices is None:
            other = oracle.ask(point(edges + [(2, 2)]))
            choices = next(
                (b * pow(a, -1, mod) % mod for a, b in zip(y, other, strict=True) if gcd(a, mod) == 1), None
            )
    if not choices or choices == 1:
        return []
    models = []
    for last in (False, True):
        model = Components(n, cols[0].array, tuple(c.attr for c in cols), mod, choices, last)
        rows = [[*row, v] for x, y in data for row, v in zip(model.rows(x), y, strict=True)]
        w = solve_mod(rows, mod)
        if w and any(w[2:]):
            models.append(replace(model, coefficients=w))
    return identify(schema, oracle, models, samples(schema, seed), log)


@dataclass(frozen=True)
class ComponentSeries:
    """A disjoint union multiplies series; cycle edges act by a scalar."""

    n: str
    edges: str
    endpoints: tuple
    mod: int
    scale: int
    growth: int
    cycle: int
    kernel: Kernel

    def describe(self):
        return dict(topology="product over connected components", **asdict(self))

    def evaluate(self, x):
        n = x[self.n]
        labels = list(range(n))
        for e in x[self.edges]:
            a, b = (labels[e[k] - 1] for k in self.endpoints)
            labels = [a if i == b else i for i in labels]
        result = [pow(self.cycle, len(x[self.edges]) - n + len(set(labels)), self.mod)]
        for k in set(labels):
            t = labels.count(k)
            scale = self.scale * pow(self.growth, t - 1, self.mod) % self.mod
            row = [v * scale % self.mod for v in self.kernel.values(t, self.mod)]
            tmp = [0] * (t + len(result))
            for i, a in enumerate(row):
                for j, b in enumerate(result):
                    tmp[i + j] = (tmp[i + j] + a * b) % self.mod
            result = tmp
        return result

    def plans(self, schema):
        n = schema.fields[self.n]["max"]
        m = schema.fields[schema.fields[self.edges]["length"]]["max"]
        if n < min(self.mod, 1 << 28) and m < 1 << 30:
            yield from convolution_plan(
                "component-series", self.mod, n, n, 2 * n, 40 * n + 8 * m, schema.input_bytes() + 80 * n
            )

    def cpp(self, plan):
        a, b = self.endpoints
        return f"""#include <atcoder/convolution>
        #include <atcoder/dsu>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            // 連結成分を求め、全域森に入らない辺を数える。
            atcoder::dsu uf(n);
            for(auto e:x.{self.edges})uf.merge(e.{a}-1,e.{b}-1);
            vector<int> sizes;
            for(int i=0;i<n;++i)if(uf.leader(i)==i)sizes.push_back(uf.size(i));
            int c=sizes.size(),extra=ssize(x.{self.edges})-(n-c);
            Mint scale=Mint({self.scale}).pow(c)*Mint({self.growth}).pow(n-c)*Mint({self.cycle}).pow(extra);
            // 添字ごとの重みを漸化式で求め、成分ごとの分布を畳み込む。
            {self.kernel.cpp(self.mod)}
            {product_tree("auto f=polynomial(sizes[l]);")}
            Answer ans;
            for(auto v:product(product,0,c))ans.push_back((v*scale).val());
            return ans;
        }}"""


def component_series(s, oracle, seed, log):
    n = s.output["length"]
    cols = columns(s)
    p = s.output["modulus"]
    if (
        n not in s.fields
        or s.fields[n]["type"] != "int"
        or len(cols) != 2
        or not prime(p)
        or s.domain.cases
        or s.exponential
    ):
        return []
    if not all(c.attr and c.minimum == 1 for c in cols) or s.fields[n]["min"] != 1:
        return []
    (m,) = s.lengths
    if m == n or s.fields[m]["min"] != 0 or s.fields[m]["type"] != "int":
        return []
    if any(
        {"kind": "bound", "left": ref(c).replace("$i", "*"), "right": n} not in s.domain.constraints
        for c in cols
    ):
        return []
    if (
        s.small_bounds(n)[0] != 1
        or not 6 <= s.small_bounds(n)[1] <= 48
        or s.small_bounds(m)[0] != 0
        or s.small_bounds(m)[1] < 5
        or p <= 6
    ):
        return []

    def path(size, closing=False):
        edges = [(i, i + 1) for i in range(1, size)]
        if closing:
            edges.append((size, 1))
        return {n: size, m: len(edges), **make_rows(cols, edges)}

    keys = [path(i) for i in (1, 2, 6, 3)] + [path(3, True)]
    if not all(s.within_small(x) and s.domain.legal(x) for x in keys) or any(
        s.small_bounds(ref(c))[1] < 6 for c in cols
    ):
        return []
    # One more vertex and one redundant edge determine two independent
    # scalings. Reject before attempting a recurrence on a long row.
    c = oracle.ask(keys[0])[0]
    if not c or not (growth := oracle.ask(keys[1])[0] * pow(c, -1, p) % p):
        return []
    y = oracle.ask(keys[2])
    if y[0] != c * pow(growth, 5, p) % p:
        return []
    if oracle.ask(keys[3])[0] != c * growth**2 % p:
        return []
    cycle = oracle.ask(keys[4])[0] * pow(c * growth**2, -1, p) % p
    live = []
    for kernel in kernels([v * pow(y[0], -1, p) % p for v in y], p):
        live.append(
            ComponentSeries(n, cols[0].array, tuple(c.attr for c in cols), p, c, growth, cycle, kernel)
        )
    return identify(s, oracle, live, samples(s, seed), log)


@dataclass(frozen=True)
class Transversal:
    """Maximum size of a set of distinct representatives of two-choice rows."""

    n: str
    cols: tuple
    forms: tuple
    readout: tuple

    def describe(self):
        return dict(topology="incidence", operator="distinct representatives", **asdict(self))

    def evaluate(self, x):
        # Match rows to values by augmenting paths. The submitted program
        # uses the component rank identity instead.
        slots = {}

        def assign(i, seen):
            a, b = (col.value(x, i) for col in self.cols)
            for u, v, c in self.forms:
                key = u * a + v * b + c
                if key in seen:
                    continue
                seen.add(key)
                if key not in slots or assign(slots[key], seen):
                    slots[key] = i
                    return True
            return False

        for i in range(x[self.n]):
            assign(i, set())
        base, slope, gain = self.readout
        return base + slope * x[self.n] + gain * len(slots)

    def bounded_evaluate(self, x):
        if x[self.n] <= 256:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        size = [max(-c.minimum, c.maximum) for c in self.cols] + [1]
        if n >= 2**29 or any(
            sum(abs(w) * a for w, a in zip(row, b, strict=True)) >= 2**62
            for row, b in [(f, size) for f in self.forms] + [(self.readout, [1, n, n])]
        ):
            return
        yield Plan(
            "incidence-rank",
            "O(N log N)",
            n * (5 * n.bit_length() + 30),
            12 * n,
            65536 + s.input_bytes() + 80 * n,
            "int64",
            ("one selectable endpoint per edge",),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        terms = tuple(f"(long long){col.cpp()}" for col in self.cols) + ("1",)
        p, q = (linear_cpp(row, terms) for row in self.forms)
        answer = linear_cpp(self.readout, ("1", "(long long)n", "rank"))
        return f"""#include <atcoder/dsu>
        Answer solve(const Input& x){{
            int n=x.{self.n};
            // 各行の選択肢を頂点として圧縮し、2 点間に辺を張る。
            vector<long long> key;
            key.reserve(2*n);
            for(int i=0;i<n;++i){{
                key.push_back({p});
                key.push_back({q});
            }}
            auto values=key;
            ranges::sort(values);
            values.erase(unique(values.begin(),values.end()),values.end());
            auto id=[&](long long x){{return int(lower_bound(values.begin(),values.end(),x)-values.begin());}};
            int m=values.size();
            atcoder::dsu dsu(m);
            for(int i=0;i<n;++i)dsu.merge(id(key[2*i]),id(key[2*i+1]));
            vector<int> edges(m);
            for(int i=0;i<n;++i)++edges[dsu.leader(id(key[2*i]))];
            // 木では根以外の全頂点を、閉路があれば全頂点を選べる。
            long long rank=0;
            for(int i=0;i<m;++i)if(edges[i])rank+=min(edges[i],dsu.size(i));
            return {answer};
        }}"""


def infer_keys(bounds, overlap, *, complete=False):
    """Recover two affine keys up to a common renaming of their values.

    A translation along the kernel of either linear part preserves an
    endpoint at *every* anchor. For another translation, the two cross
    equalities hold on at most two lines (independent linear parts).
    A 3 by 3 grid cannot be covered by those lines.
    """
    from fractions import Fraction
    from itertools import product

    # Small primitive translations bound the cost. Centers and radii of
    # the tested grid are chosen from the declared input domain.
    center = [max(a + 3, min(0, b - 3)) for a, b in bounds]
    offsets = sorted(
        ((a, b) for a, b in product(range(-3, 4), repeat=2) if (a, b) > (0, 0) and gcd(a, b) == 1),
        key=lambda d: abs(d[0]) + abs(d[1]),
    )
    normals = []
    pairs = {}

    def collide(x, y):
        if (x, y) not in pairs:
            pairs[x, y] = overlap(x, y)
        return pairs[x, y]

    for u, v in offsets:
        grid = []
        for (a, b), o, d in zip(bounds, center, (u, v), strict=True):
            z = min(b - max(d, 0) - 2, max(a - min(d, 0), o - 1))
            grid.append((z, z + 1, z + 2))
        if all(collide((a, b), (a + u, b + v)) > 0 for a, b in product(*grid)):
            normals.append((v, -u))
            if len(normals) == 2:
                break
    if len(normals) != 2:
        return []
    p, q = normals

    def form(x, row):
        return x[0] * row[0] + x[1] * row[1]

    # Each collision away from both kernels gives one of two points on
    # the same line: P(x)=s Q(y)+t or P(y)=s Q(x)+t. Two such observations
    # with disjoint abscissas leave at most four possible affine maps.
    anchors = list(product(*(range(c - 3, c + 4) for c in center)))
    from itertools import combinations
    from random import Random

    tests = list(combinations(anchors, 2))
    Random(137).shuffle(tests)
    found = []
    excluded = set()
    options = set()
    for x, y in tests:
        if len(pairs) >= 144:
            break
        if any(form(x, h) == form(y, h) for h in normals):
            continue
        points = {(form(x, q), form(y, p)), (form(y, q), form(x, p))}
        if not points - excluded:
            continue
        if not collide(x, y):
            excluded.update(points)
            continue
        points -= excluded
        previous = next(
            (row for row in found if all(a != c for (a, b), (c, d) in product(row, points))), None
        )
        if previous:
            for (a, b), (c, d) in product(previous, points):
                if b == d:
                    continue
                slope = Fraction(d - b, c - a)
                t = b - slope * a
                k = slope.denominator
                options.add(
                    ((k * p[0], k * p[1], 0), (slope.numerator * q[0], slope.numerator * q[1], int(t * k)))
                )
            break
        found.append(points)

    if complete and not found and not options:
        # A lack of observed cross-collisions is inconclusive. When every
        # input row is queryable, check one witness per pair of projected
        # values. Coincident rows test whether both endpoints coincide.
        span = [1 + sum(abs(c) * (b - a) for c, (a, b) in zip(h, bounds, strict=True)) for h in normals]
        if span[0] * span[1] <= 192:
            points_by_key = {
                (form(x, p), form(x, q)): x for x in product(*(range(a, b + 1) for a, b in bounds))
            }
            left = {a: x for (a, b), x in points_by_key.items()}
            right = {b: x for (a, b), x in points_by_key.items()}
            for a, b in product(left, right):
                if (a, b) in points_by_key:
                    x = points_by_key[a, b]
                    if collide(x, x) != 2:
                        return []
                elif (a, b) not in excluded and collide(left[a], right[b]):
                    return []
            # The two images are disjoint, so encode their keys by parity.
            options.add(((2 * p[0], 2 * p[1], 0), (2 * q[0], 2 * q[1], 1)))

    def keys(x, fs):
        return {form(x, f) + f[2] for f in fs}

    def predict(x, y, fs):
        return len(keys(x, fs) & keys(y, fs))

    live = [fs for fs in sorted(options) if all(predict(x, y, fs) == v for (x, y), v in pairs.items())]
    for x, y in tests:
        if len(live) <= 1:
            break
        if len({predict(x, y, fs) for fs in live}) > 1:
            value = collide(x, y)
            live = [fs for fs in live if predict(x, y, fs) == value]
    return live


def infer_transversal(s, oracle, seed, log):
    from functools import cache
    from itertools import product
    from random import Random

    cols = columns(s)
    if len(cols) != 2 or s.domain.constraints or s.domain.cases or s.shifted:
        return []
    (n,) = s.lengths
    if {n, *(c.array for c in cols)} != s.fields.keys():
        return []
    lo, hi = s.small_bounds(n)
    bounds = [s.small_bounds(ref(c)) for c in cols]
    if lo > 1 or not 5 <= hi <= 16 or any(b - a < 6 for a, b in bounds):
        return []

    def obj(rows):
        return {n: len(rows), **make_rows(cols, rows)}

    @cache
    def ask(rows):
        return oracle.ask(obj(rows))

    # Extract the affine readout, including an optional price per row.
    # A single row has at most two endpoints. From the third copy on,
    # further copies cannot increase the matching rank.
    for x in product(*((a, b) for a, b in bounds)):
        first, second, third = (ask((x,) * i) for i in range(1, 4))
        slope = third - second
        gain = second - first - slope
        if gain:
            base = first - slope - gain
            break
    else:
        return []
    if ask((x,) * 4) != base + 4 * slope + 2 * gain:
        return []

    def size(rows):
        rank, rem = divmod(ask(rows) - base - slope * len(rows), gain)
        return rank if not rem and 0 <= rank <= len(rows) else -100

    def overlap(a, b):
        # Two copies of every row make every value simultaneously
        # selectable. Inclusion-exclusion then gives intersection size.
        if a == b:
            return size((a, a))
        union = size((a, a, b, b))
        if union == 4:
            return 0
        return size((a, a)) + size((b, b)) - union

    options = infer_keys(bounds, overlap, complete=bounds == [(c.minimum, c.maximum) for c in cols])
    if not options:
        return []
    rng = Random(seed ^ 0xAD86)

    def probes():
        for _ in range(24):
            pair = [tuple(rng.randint(a, b) for a, b in bounds) for _ in range(3)]
            yield obj(rng.choices(pair, k=min(hi, 6)))

    return identify(s, oracle, [Transversal(n, cols, f, (base, slope, gain)) for f in options], probes(), log)


@dataclass(frozen=True)
class SubsetInverse:
    n: str
    m: str
    ends: tuple
    unit: int
    ratio: int
    mod: int

    def describe(self):
        return {"topology": "graph", "operator": "inverse of multiplicative set function", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        edges = [tuple(c.value(x, i) - 1 for c in self.ends) for i in range(x[self.m])]
        size = 1 << n
        f = [1] * size
        h = [1] * size
        for s in range(1, size):
            # Independently compute the rank of the graphic matroid by unions.
            parts = list(range(n))
            rank = 0
            for a, b in edges:
                if s >> a & 1 and s >> b & 1 and parts[a] != parts[b]:
                    v = parts[b]
                    parts = [parts[a] if t == v else t for t in parts]
                    rank += 1
            h[s] = pow(self.unit, s.bit_count() - rank, self.mod) * pow(self.ratio, rank, self.mod) % self.mod
            val = 0
            t = s
            while t:
                val -= h[t] * f[s ^ t]
                t = (t - 1) & s
            f[s] = val % self.mod
        return f[-1]

    def bounded_evaluate(self, x):
        if x[self.n] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        m = s.fields[self.m]["max"]
        if n > 20 or m >= 1 << 28:
            return
        yield Plan(
            "component-inverse",
            "O(3^N + M)",
            3 * 3**n + 3 * n * (1 << n) + m,
            2 << n,
            (8 << n) + s.input_bytes() + 65536,
            "modint",
            ("subset inverse factors over connected components", "geometric weights by component size"),
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},size=1<<n;
            vector<int> adj(n);
            for(int i=0;i<x.{self.m};i++){{
                int a={self.ends[0].cpp()}-1,b={self.ends[1].cpp()}-1;
                adj[a]|=1<<b;
                adj[b]|=1<<a;
            }}
            vector<Mint> connected(n+1),g(size),f(size);
            connected[1]={self.unit};
            for(int i=2;i<=n;i++)connected[i]=connected[i-1]*{self.ratio};
            g[0]=f[0]=1;
            for(int s=1;s<size;s++){{
                // 集合の先頭の頂点から到達できる成分を取り出し、残りの成分の重みを掛ける。
                int c=s&-s,q=c;
                while(q){{
                    int i=countr_zero(unsigned(q));
                    q^=1<<i;
                    q|=adj[i]&s&~c;
                    c|=q;
                }}
                g[s]=g[s^c]*connected[popcount(unsigned(c))];
                // 空でない集合で畳み込みが 0 になる条件から、未知の f[s] を取り出す。
                Mint sum=0;
                for(int t=s;t;t=(t-1)&s)sum-=g[t]*f[s^t];
                f[s]=sum;
            }}
            return f.back().val();
        }}
        """


def infer_inverse(s, oracle, seed, log):
    from itertools import combinations
    from random import Random

    if (
        s.kind != "modular"
        or s.domain.cases
        or s.shifted
        or len(s.fields) != 3
        or any(r["kind"] != "bound" for r in s.domain.constraints)
    ):
        return []
    cols = columns(s)
    if len(cols) != 2 or any(not c.attr or c.minimum != 1 for c in cols):
        return []
    (m,) = s.lengths
    (n,) = s.fields.keys() - {m, cols[0].array}
    if (
        s.fields[n]["type"] != "int"
        or not 4 <= s.fields[n]["max"] <= 20
        or s.fields[n]["min"] < 1
        or s.fields[m]["max"] >= 2**28
        or any(
            c.maximum > s.fields[n]["min"]
            and not any(e["left"] == ref(c).replace("$i", "*") for e in s.domain.constraints)
            for c in cols
        )
        or any(
            e["right"] != n or e.get("coeff") or e["left"] not in {ref(c).replace("$i", "*") for c in cols}
            for e in s.domain.constraints
        )
        or any(s.small_bounds(ref(c))[0] != 1 or s.small_bounds(ref(c))[1] < 4 for c in cols)
    ):
        return []
    l, h = s.small_bounds(n)
    a, b = s.small_bounds(m)
    p = s.output["modulus"]
    if l > 2 or not 4 <= h <= 8 or a > 1 or not 6 <= b <= 60 or not prime(p):
        return []

    def graph(k, edges):
        if not edges and a:
            edges = [(1, 1)]
        return {n: k, m: len(edges), **make_rows(cols, edges)}

    # Recover the singleton even when a one-vertex observation is illegal.
    # An empty edge set can be represented by a self comparison.
    z = oracle.ask(graph(2, []))
    if not z:
        return []
    value = oracle.ask(graph(3, [])) * pow(z, -1, p) % p
    if value * value % p != z:
        return []
    unit = (-value) % p
    ratio = (2 * z - oracle.ask(graph(2, [(1, 2)]))) * pow(unit, -1, p) % p
    model = SubsetInverse(n, m, cols, unit, ratio, p)
    # Isolated vertices and a path alone do not distinguish forest weights
    # from component weights. Include a triangle, a chord and a disjoint pair.
    edges = list(combinations(range(1, 5), 2))
    probes = [
        graph(4, z) for z in (edges[:3], edges[:2] + [edges[3]], edges[:1] + edges[-1:], edges, edges[1:])
    ]
    rng = Random(seed)
    for _ in range(50):
        probes.append(graph(4, rng.choices(edges, k=rng.randint(1, 6))))
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class MergeSeries:
    """A multiplicative statistic with a sparse correction at each merge."""

    n: str
    budget: str
    edges: str
    fields: tuple
    mod: int
    prefix: bool
    reverse: bool
    leaf: int
    gain: int
    correction: int
    by_size: bool

    def describe(self):
        return dict(
            topology="nested components", operator="polynomial product with correction", **asdict(self)
        )

    def evaluate(self, x):
        from itertools import groupby

        a, b, w = self.fields
        parts = {frozenset([i]): [1, self.leaf] for i in range(1, x[self.n] + 1)}

        def mul(rows):
            t = [1]
            for row in rows:
                f = [0] * (len(row) + len(t) - 1)
                for i, p in enumerate(t):
                    for j, q in enumerate(row):
                        f[i + j] = (f[i + j] + p * q) % self.mod
                t = f
            return t

        for _, group in groupby(
            sorted(x[self.edges], key=lambda e: e[w], reverse=self.reverse), key=lambda e: e[w]
        ):
            labels = {i: p for p in parts for i in p}
            for e in group:
                both = labels[e[a]] | labels[e[b]]
                for i in both:
                    labels[i] = both
            for p in set(labels.values()) - parts.keys():
                children = [q for q in parts if q <= p]
                t = mul(parts.pop(q) for q in children)
                d = len(p) if self.by_size else len(children)
                t[1] = (t[1] + self.gain) % self.mod
                t[d] = (t[d] + self.correction) % self.mod
                parts[p] = t
        row = mul(parts.values())
        k = x[self.budget]
        return sum(row[: k + 1]) % self.mod if self.prefix else row[k] if k < len(row) else 0

    def bounded_evaluate(self, x):
        if x[self.n] <= 48 and len(x[self.edges]) <= 160:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        k = min(n, s.fields[self.budget]["max"])
        m = s.fields[s.fields[self.edges]["length"]]["max"]
        if max(n, m) < 1 << 27:
            # Merge work telescopes with potential a^2 up to k, then 2ka-k^2.
            yield Plan(
                "merge-series",
                "O(M log M + N K)",
                m * (m.bit_length() + 9) + 6 * n * (k + 1),
                14 * n + 6 * m,
                144 * n + 48 * m + s.input_bytes() + 65536,
                "modint",
                ("equal edge weights merge simultaneously",),
            )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        a, b, w = self.fields
        answer = (
            "return accumulate(ans.begin(),ans.end(),Mint(0)).val();"
            if self.prefix
            else f"return x.{self.budget}<=n?ans[k].val():0;"
        )
        return Template(Path(__file__).with_name("merge_series.cpp.in").read_text()).substitute(
            mod=self.mod,
            n=self.n,
            k=self.budget,
            edges=self.edges,
            a=a,
            b=b,
            w=w,
            cmp=">" if self.reverse else "<",
            leaf=self.leaf,
            gain=self.gain,
            correction=self.correction,
            degree="uf.size(v)" if self.by_size else "arity[v]",
            answer=answer,
        )


def infer_merge_series(s, oracle, seed, log):
    cols = columns(s)
    if len(s.fields) != 4 or len(cols) != 3 or len({c.array for c in cols}) != 1:
        return []
    (m,) = s.lengths
    if s.fields[m]["min"] != 0:
        return []
    endpoints = {}
    for c in cols:
        for rule in s.domain.constraints:
            if (
                rule["kind"] == "bound"
                and rule["left"] == ref(c).replace("$i", "*")
                and not rule.get("coeff")
            ):
                endpoints[c] = rule["right"]
    if len(endpoints) != 2 or len(set(endpoints.values())) != 1 or any(c.minimum != 1 for c in endpoints):
        return []
    n = next(iter(endpoints.values()))
    if n == m or n not in s.fields or s.fields[n].get("min", 0) < 1:
        return []
    (k,) = s.fields.keys() - {n, m, cols[0].array}
    if s.fields[k]["type"] not in ("int", "int64") or s.fields[k]["min"] < 1:
        return []
    (w,) = set(cols) - endpoints.keys()
    lo, hi = s.small_bounds(ref(w))
    if hi <= lo or s.output.get("modulus", 1 << 31) >= 1 << 31 or s.fields[cols[0].array].get("offset"):
        return []
    a, b = endpoints
    mod = s.output["modulus"]

    def point(size, limit, edges):
        return {n: size, k: limit, m: len(edges), **make_rows((a, b, w), edges)}

    def valid(x):
        return valid_probe(s, x)

    # Isolated vertices calibrate the leaf polynomial. An isolated
    # two-vertex merge exposes both coefficients of the correction.
    tests = [
        point(size, d, e)
        for size, d, e in ((2, 1, []), (3, 1, []), (2, 2, []), (2, 1, [(1, 2, lo)]), (2, 2, [(1, 2, lo)]))
    ]
    if not all(map(valid, tests)):
        return []
    u, v = map(oracle.ask, tests[:2])
    leaf = (v - u) % mod
    constant = (u - 2 * leaf) % mod
    if not leaf or constant not in (0, 1):
        return []
    base = oracle.ask(tests[2])
    if base != (leaf**2 + constant * (1 + 2 * leaf)) % mod:
        return []
    gain = (oracle.ask(tests[3]) - u) % mod
    correction = (oracle.ask(tests[4]) - base - constant * gain) % mod
    if not gain:
        return []
    models = [
        MergeSeries(
            n, k, a.array, (a.attr, b.attr, w.attr), mod, bool(constant), rev, leaf, gain, correction, by_size
        )
        for rev in (False, True)
        for by_size in ((False, True) if correction else (False,))
    ]

    def probes():
        for z in (lo, lo + 1):
            for d in range(1, 5):
                for e in ([(1, 2, lo), (2, 3, z)], [(1, 2, lo), (2, 3, z), (3, 4, z), (1, 4, z)]):
                    x = point(4, d, e)
                    if valid(x):
                        yield x
        yield from samples(s, seed)

    return identify(s, oracle, models, probes(), log)
