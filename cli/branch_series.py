"""Infer which arms may stop, which may branch, and how to read their product."""

from dataclasses import asdict, dataclass
from itertools import product
from math import comb
from random import Random

from identify import identify, observations
from indexed import Plan


@dataclass(frozen=True)
class BranchSeries:
    tree: object
    leaf: int
    inner: int
    arity: int
    read: str
    skip_neighbours: bool = False

    def describe(self):
        return dict(topology="reroot", learner="branch polynomial", **asdict(self))

    def evaluate(self, x):
        adj = self.tree.graph(x)
        n = len(adj)
        maximum = self.read == "maximum"

        def allowed(v, d):
            return not d or len(adj[v]) == d

        def select(values, k):
            if maximum:
                return sum(sorted(values, reverse=True)[:k]) if len(values) >= k else 0
            a = [1] + [0] * k
            for v in values:
                for i in range(k, 0, -1):
                    a[i] += a[i - 1] * v
            return a[k]

        def send(v, p):
            y = int(allowed(v, self.leaf))
            if not allowed(v, self.inner):
                return y
            other = [send(u, v) for u in adj[v] if u != p]
            if maximum:
                size = select([w for w in other if w], self.arity - 1)
                return size + 1 if size else y
            return y + sum(other)

        result = []
        for v, row in enumerate(adj):
            arms = [send(u, v) for u in row]
            if self.read in ("peak", "complement"):
                best = max(arms, default=0)
                return best if self.read == "peak" else n - best
            if self.read == "pair":
                if allowed(v, self.leaf):
                    result.append(sum(arms) - self.skip_neighbours * sum(allowed(u, self.leaf) for u in row))
            elif allowed(v, self.inner):
                y = select([w for w in arms if w], self.arity)
                result.append((y + 1 if y else -1) if maximum else y)
        if maximum:
            return max(result, default=-1)
        return sum(result) // (2 if self.read == "pair" else 1)

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        k = self.arity
        top = n
        if self.read == "pair":
            top = n * n
        elif self.read == "sum":
            # Three or more selected arms have a unique common centre.
            top = comb(n, k) * (n if k == 2 else 1)
        if top >= 2 ** (31 if s.kind == "int" else 63) or n >= 2**30:
            return
        yield Plan(
            "branch-series",
            "O(N D²)",
            12 * n * (k + 1) ** 2,
            n * (3 * k + 6),
            s.input_bytes() + n * (144 + 24 * (k + 1)) + 65536,
        )

    def cpp(self, plan):
        k = self.arity
        maximum = self.read == "maximum"

        def test(key, d):
            return f"{key}=={d}" if d else "true"

        combine = "c[i+j]+=a[i]*b[j];"
        extend = "if(inside)t[1]+=a[1];"
        if maximum:
            combine = "if(a[i] && b[j])c[i+j]=max(c[i+j],a[i]+b[j]);"
            extend = f"if(inside && a[{k - 1}])t[1]=a[{k - 1}]+1;"
        rule = f"""
        // 係数 i は異なる i 本の枝を選んだときの{"最大頂点数" if maximum else "組合せの数"}。
        using State=array<long long,{k + 1}>;
        auto join=[](State a,State b){{
            State c{{}};
            for(int i=1;i<={k};++i){{
                c[i]{"=max(c[i],max(a[i], b[i]))" if maximum else "+=a[i]+b[i]"};
                for(int j=1;j+i<={k};++j){{{combine}}}
            }}
            return c;
        }};
        auto send=[](State a,int other){{
            State t{{}};
            bool inside={test("other+1", self.inner)};
            t[1]={test("other+1", self.leaf)};
            {extend}
            return t;
        }};
        """
        answer = "long long ans=0;"
        if self.read == "pair":
            fewer = ""
            if self.skip_neighbours:
                fewer = f"for(int u:g[v])if({test('int(g[u].size())', self.leaf)})--ans;"
            read = f"if({test('d', self.leaf)}){{ans+=pref[d][1];{fewer}}}"
        elif self.read in ("peak", "complement"):
            read = "if(v==0){for(int i=0;i<d;++i)ans=max(ans,incoming(i)[1]);"
            read += "return " + ("n-ans" if self.read == "complement" else "ans") + ";}"
        elif maximum:
            answer = "long long ans=-1;"
            read = f"if({test('d', self.inner)} && pref[d][{k}])ans=max(ans,pref[d][{k}]+1);"
        else:
            read = f"if({test('d', self.inner)})ans+=pref[d][{k}];"
        return self.tree.generate(rule, read, answer, result="ans/2" if self.read == "pair" else "ans")


def probes(tree, lo, hi):
    # Control endpoint degrees independently of the degrees along the spine.
    for n in range(max(4, lo), min(hi, 8) + 1):
        for root in range(2):
            yield tree.make([(root if j > 1 else 0, j) for j in range(1, n)])
        yield tree.make([(j - 1, j) for j in range(1, n)])
    for length in range(1, 5):
        for a, b in product(range(1, 5), range(2, 6)):
            edges = [(j - 1, j) for j in range(1, length + 1)]
            for j in range(length + 1):
                for _ in range(a - 1 if j in (0, length) else b - 2):
                    edges.append((j, len(edges) + 1))
            if lo <= len(edges) + 1 <= hi:
                yield tree.make(edges)
    rng = Random(182943)
    for _ in range(22):
        n = rng.randint(max(lo, 5), hi)
        yield tree.make([(rng.randrange(j), j) for j in range(1, n)])


def branch_series(tree, lo, hi, s, oracle, log):
    family = []
    for a, b in product((0, 1, 2, 3, 4), (0, 2, 3, 4, 5)):
        for skip in (False, True):
            family.append(BranchSeries(tree, a, b, 1, "pair", skip))
        for k in (2, 3, 4):
            if not b or b >= k:
                family.append(BranchSeries(tree, a, b, k, "sum"))
    for k in range(2, min(7, hi)):
        family.append(BranchSeries(tree, 0, 0, k, "maximum"))
    for mode in ("peak", "complement"):
        family.append(BranchSeries(tree, 0, 0, 1, mode))
    models = identify(s, oracle, family, probes(tree, lo, hi), log)
    if models and len({v for _, v in observations(s, oracle)}) >= 2:
        return models
    return []


@dataclass(frozen=True)
class BranchCover:
    tree: object
    degree: int
    fee: int | None
    base: int
    unit: int
    penalty: int = 1

    def describe(self):
        return dict(topology="reroot", operator="branch cover", **asdict(self))

    def uncovered(self, x):
        g = self.tree.graph(x)

        def visit(v, p):
            child = [visit(u, v) for u in g[v] if u != p]
            height = 1 + max((h for h, _, _ in child), default=0)
            total = sum(b for _, b, _ in child)
            branch = height if self.fee is None else max(height, total - self.fee)
            gain = sorted([c - b for _, b, c in child if c > b], reverse=True)
            return height, branch, total + int(p >= 0) + sum(gain[: self.degree - int(p >= 0)])

        return len(g) - 1 - max(visit(i, -1)[2] for i in range(len(g)))

    def evaluate(self, x):
        return self.base + (x[self.tree.n] - 1) * self.unit + self.penalty * self.uncovered(x)

    def bounded_evaluate(self, x):
        if x[self.tree.n] <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.n]["max"]
        total = s.domain.total.get(self.tree.n, n * (s.domain.cases or {}).get("max", 1))
        if n >= 1 << 29 or abs(self.base) + n * (abs(self.unit) + abs(self.penalty)) >= 2 ** (
            31 if s.kind == "int" else 62
        ):
            return
        yield Plan(
            "branch-cover",
            "O(N D)",
            total * (30 + 15 * self.degree),
            n * (self.degree + 2) * 3,
            n * (176 + 16 * self.degree) + s.input_bytes() + 65536,
            "int64",
            (
                "connected core with a degree bound",
                "independent branch scores",
            ),
        )

    def cpp(self, plan):
        rule = f"""
        constexpr int degree={self.degree};
        struct State{{
            int height=0,total=0;
            array<int,degree> gain{{}};
        }};
        // 各枝の得点の和と、中心側に取り込んだときの増分の上位だけを残す。
        auto join=[](const State& a,const State& b){{
            State c;
            c.height=max(a.height,b.height);
            c.total=a.total+b.total;
            int i=0,j=0;
            for(int& v:c.gain)v=a.gain[i]>b.gain[j]?a.gain[i++]:b.gain[j++];
            return c;
        }};
        auto send=[](const State& a,int){{
            State b;
            b.height=a.height+1;
            b.total={"b.height" if self.fee is None else f"max(b.height,a.total-{self.fee})"};
            // 親に接続する場合、使える次数が一つ減る。
            int through=1+accumulate(a.gain.begin(),a.gain.end()-1,a.total);
            b.gain[0]=max(0,through-b.total);
            return b;
        }};"""
        return self.tree.generate(
            rule,
            "ans=max(ans,accumulate(pref[d].gain.begin(),pref[d].gain.end(),pref[d].total));",
            "int ans=0;",
            result=f"({self.base}LL)+({self.unit}LL)*(n-1)+({self.penalty}LL)*(n-1-ans)",
        )


def forks(tree, limit):
    # Several simultaneous hubs distinguish a degree constraint from a
    # constraint on the lengths of individual arms.
    for degree, leaves in product(range(2, 6), range(2, 6)):
        if 1 + degree * (1 + leaves) > limit:
            continue
        links = [(0, i + 1) for i in range(degree)]
        for i in range(degree * leaves):
            links.append((1 + i % degree, 1 + len(links)))
        yield tree.make(links)


def branch_cover(tree, lo, hi, s, oracle, log):
    from dataclasses import replace

    from identify import consistent, separate_boundary

    if lo > 2 or hi < 7:
        return []

    def path(n):
        return oracle.ask(tree.make([(i, i + 1) for i in range(n - 1)]))

    unit = path(3) - path(2)
    base = path(2) - unit
    if any(path(n) != base + (n - 1) * unit for n in (4, hi)):
        return []
    bound = min(20, getattr(s, "checked_boundary", s.small).get(tree.n, [lo, hi])[1])
    shapes = list(forks(tree, bound))
    data = []
    for x in shapes:
        if x[tree.n] <= hi:
            y = oracle.ask(x) - base - (x[tree.n] - 1) * unit
            if y:
                data.append((x, y))
                break
    if not data:
        return []
    x, y = data[0]
    family = []
    for degree, fee in product(range(1, 5), (None, 0, 1, 2)):
        m = BranchCover(tree, degree, fee, base, unit)
        delta = m.uncovered(x)
        if delta and y % delta == 0:
            family.append(replace(m, penalty=y // delta))
    models = consistent(s, oracle, family)
    models = separate_boundary(s, oracle, models, shapes, log)
    if len(models) != 1:
        return []
    return identify(s, oracle, models, probes(tree, lo, hi), log)
