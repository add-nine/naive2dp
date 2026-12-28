"""Learn local tree messages, feed their states to a second learner and reroot."""

from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import combinations_with_replacement, product
from pathlib import Path
from random import Random

from history import matches_observations
from identify import observations
from indexed import Plan
from linear_fit import fit_integer
from residual import Unobservable, Unsupported, discover


def initializer(xs):
    return "{" + ", ".join(initializer(x) if isinstance(x, tuple) else str(x) for x in xs) + "}"


@dataclass(frozen=True)
class Tree:
    n: str
    edges: str
    base: int

    def make(self, links):
        return {self.n: len(links) + 1, self.edges: [(u + self.base, v + self.base) for u, v in links]}

    def graph(self, x):
        g = [[] for _ in range(x[self.n])]
        for a, b in x[self.edges]:
            g[a - self.base].append(b - self.base)
            g[b - self.base].append(a - self.base)
        return g

    def generate(self, rule, read, answer="long long ans = 0;", *, result="ans"):
        text = Path(__file__).with_suffix(".cpp.in").read_text()
        return (
            text.replace("@RULE", rule)
            .replace("@READ", read)
            .replace("@ANSWER", answer)
            .replace("@RESULT", result)
            .replace("@N", self.n)
            .replace("@EDGES", self.edges)
            .replace("@BASE", str(self.base))
        )


@dataclass(frozen=True)
class Automaton:
    edges: tuple
    final: tuple

    def follow(self, state, word):
        for a in word:
            state = self.edges[state][a]
        return state

    def products(self):
        # Access words represent elements of a commutative monoid only when
        # every two generators commute on every reachable control state.
        access = {0: ()}
        queue = [0]
        for q in queue:
            for a, child in enumerate(self.edges[q]):
                if child not in access:
                    access[child] = access[q] + (a,)
                    queue.append(child)
                for b, other in enumerate(self.edges[q]):
                    if self.edges[child][b] != self.edges[other][a]:
                        raise Unsupported("order-sensitive neighborhood")
        if len(queue) != len(self.edges):
            raise Unsupported("unreachable control state")
        return tuple(tuple(self.follow(q, access[r]) for r in range(len(queue))) for q in range(len(queue)))


def language(query, arity, depth):
    """Learn from virtual words. Each letter stands for a class of raw subtrees."""

    def ask(word):
        return 0 if query(word) else None

    challenges = [w for n in range(1, depth + 1) for w in product(range(arity), repeat=n)]
    control, _ = discover(ask, challenges, lambda *_: None, arity=arity, max_states=8, max_words=180)
    sink = len(control.edges)
    edges = tuple(tuple(e[0] if e else sink for e in row) for row in control.edges)
    final = tuple(int(y is not None) for y in control.final)
    if any(sink in row for row in edges):
        edges += ((sink,) * arity,)
        final += (0,)
    return Automaton(edges, final)


@dataclass(frozen=True)
class BranchFold:
    tree: Tree
    context: str
    single: int
    machine: Automaton
    join: tuple
    weights: tuple

    def describe(self):
        return {
            "topology": "reroot",
            "learner": "branch-fold",
            "stages": ["context", "child language", "linear readout"],
            **asdict(self),
        }

    def histogram(self, x):
        g = self.tree.graph(x)
        counts = [0] * len(self.machine.edges)

        # Interpret separately at each root, without relying on the compiled join table.
        def visit(v, parent):
            letters = (self.machine.final[visit(u, v)] for u in g[v] if u != parent)
            return self.machine.follow(0, letters)

        for root in range(len(g)):
            counts[visit(root, -1)] += 1
        return counts

    def evaluate(self, x):
        return sum(w * c for w, c in zip(self.weights, self.histogram(x), strict=True))

    def plans(self, schema):
        n = schema.fields[self.tree.n]["max"]
        bound = 1 << (31 if schema.kind == "int" else 63)
        if n < 2**31 and n * max(map(abs, self.weights)) < bound:
            yield Plan("branch-reroot", "O(N)", 16 * n, 6 * n, 128 * n + 4096)

    def cpp(self, plan):
        tips = tuple(self.machine.edges[0][b] for b in self.machine.final)
        rule = f"""
            // 子の状態を順序に依存しない表でまとめ、次の枝へ渡す状態に変換する。
            using State = int;
            constexpr int combine[][{len(tips)}] = {initializer(self.join)};
            constexpr int edge[] = {initializer(tips)};
            constexpr long long score[] = {initializer(self.weights)};
            auto join = [&](int a,int b) {{return combine[a][b];}};
            auto send = [&](int s,int) {{return edge[s];}};
        """
        return self.tree.generate(rule, "ans += score[pref[d]];")


def small_roots():
    # Canonical representatives of unordered rooted trees by child multisets.
    sizes = {(): 1}
    for n in range(2, 6):
        for arity in range(1, n):
            for children in combinations_with_replacement(tuple(sizes), arity):
                if sum(sizes[t] for t in children) == n - 1:
                    sizes[children] = n
    return sorted(sizes, key=sizes.get)


def rooted(t):
    edges = []

    def dfs(children, v):
        for child in children:
            u = len(edges) + 1
            edges.append((v, u))
            dfs(child, u)

    dfs(t, 0)
    return edges


def learn_branches(tree, schema, oracle):
    lo, hi = schema.small_bounds(tree.n)
    if lo > 2:
        return

    @cache
    def delta(t):
        # One-hole context: attach a fresh leaf to the exposed root.
        links = rooted(t)
        if len(links) + 2 > hi:
            raise Unobservable("context too large")
        return oracle.ask(tree.make(links + [(0, len(links) + 1)])) - oracle.ask(tree.make(links))

    roots = small_roots()
    for test, predicate in (
        ("delta < 0", lambda x: x < 0),
        ("delta > 0", lambda x: x > 0),
        ("delta == 0", lambda x: x == 0),
    ):
        for leaf in (0, 1):

            def state(t, predicate=predicate, leaf=leaf):
                return leaf if not t and lo > 1 else int(predicate(delta(t)))

            by_state = {}
            observed = {}
            for t in roots:
                output = state(t)
                by_state.setdefault(output, t)
                row = tuple(sorted(state(c) for c in t))
                if observed.setdefault(row, output) != output:
                    break
            else:
                if len(by_state) != 2:
                    continue

                def query(word, by_state=by_state, state=state):
                    return state(tuple(by_state[b] for b in sorted(word)))

                try:
                    machine = language(query, 2, 4)
                    if any(machine.final[machine.follow(0, row)] != y for row, y in observed.items()):
                        continue
                    model = BranchFold(tree, test, state(()), machine, machine.products(), ())
                except Unsupported:
                    continue
                # Learn the last reduction on the states at all possible roots.
                fit = fit_integer((model.histogram(x), y) for x, y in observations(schema, oracle))
                if fit and any(fit):
                    yield replace(model, weights=fit)


@dataclass(frozen=True)
class CountClasses:
    prefix: tuple
    cycle: tuple

    def index(self, k):
        if k < len(self.prefix):
            return self.prefix[k]
        return self.cycle[(k - len(self.prefix)) % len(self.cycle)]


def classify(rows):
    # A unary automaton on the number of branches outside a path.
    ids = {}
    outputs = tuple(ids.setdefault(r, len(ids)) for r in rows)
    if not 2 <= len(ids) <= 3:
        raise Unsupported("no small branch alphabet")
    for width in range(1, len(outputs)):
        for start in range(width):
            if 2 * width - start > len(outputs):
                continue
            classes = CountClasses(outputs[:start], outputs[start:width])
            if all(classes.index(k) == y for k, y in enumerate(outputs)):
                return classes
    raise Unsupported("unconfirmed count cycle")


@dataclass(frozen=True)
class Spine:
    tree: Tree
    counts: CountClasses
    machine: Automaton

    def describe(self):
        return {
            "topology": "reroot",
            "learner": "path-language",
            "stages": ["off-path degree classes", "path automaton", "max length"],
            **asdict(self),
        }

    def evaluate(self, x):
        # Try each oriented simple path and read the actual off-path degrees.
        g = self.tree.graph(x)
        best = 0

        def dfs(v, parent, q, length):
            nonlocal best
            d = len(g[v]) - int(parent >= 0)
            if self.machine.final[self.machine.edges[q][self.counts.index(d)]]:
                best = max(best, length)
            if d:
                after = self.machine.edges[q][self.counts.index(d - 1)]
                for u in g[v]:
                    if u != parent:
                        dfs(u, v, after, length + 1)

        for v in range(len(g)):
            dfs(v, -1, 0, 1)
        return best

    def plans(self, schema):
        n = schema.fields[self.tree.n]["max"]
        q = len(self.machine.edges)
        if n < 2**31:
            yield Plan("path-reroot", "O(N q)", 20 * q * n, 3 * q * n, (128 + 12 * q) * n + 4096)

    def cpp(self, plan):
        m = self.machine
        pre, period = self.counts.prefix, self.counts.cycle
        rule = f"""
            // 経路から外れる枝数を記号に変え、経路の先頭から状態を進める。
            constexpr int states={len(m.final)};
            constexpr int group[]={initializer(pre + period)};
            auto symbol=[&](int d){{
                return group[d<{len(pre)} ? d : {len(pre)}+(d-{len(pre)})%{len(period)}];
            }};
            constexpr int go[][{len(m.edges[0])}]={initializer(m.edges)};
            constexpr bool accept[]={initializer(m.final)};
            using State=array<int,states>;
            auto join=[](State a,const State& b){{
                for(int q=0;q<states;++q) a[q]=max(a[q],b[q]);
                return a;
            }};
            // 各開始状態について、この頂点で止まる場合と隣へ進む場合を比べる。
            auto send=[&](const State& best,int d){{
                State res{{}};
                for(int q=0;q<states;++q){{
                    res[q]=accept[go[q][symbol(d)]];
                    if(d>0){{
                        int more=best[go[q][symbol(d-1)]];
                        if(more) res[q]=1+more;
                    }}
                }}
                return res;
            }};
        """
        return self.tree.generate(rule, "ans=max<long long>(ans,send(pref[d],d)[0]);")


def learn_spines(tree, schema, oracle):
    lo, hi = schema.small_bounds(tree.n)
    cap = min(5, (hi - 2) // 2)

    @cache
    def full(word):
        size = sum(word) + len(word)
        if not lo <= size <= hi:
            raise Unobservable("decorated path length")
        links = [(i - 1, i) for i in range(1, len(word))]
        for i, k in enumerate(word):
            for _ in range(k):
                links.append((i, len(links) + 1))
        answer = oracle.ask(tree.make(links))
        if not 0 <= answer <= len(word):
            raise Unsupported("not a spine length")
        return answer == len(word)

    try:
        # Identify equivalent symbols using both terminal and interior contexts.
        profiles = []
        for k in range(cap + 1):
            ends = tuple(full((k, b)) for b in range(max(0, lo - 2), cap + 1))
            mid = tuple(full((b, k, b)) for b in range((hi - cap - 3) // 2 + 1))
            profiles.append(ends + mid)
        classes = classify(profiles)
    except Unsupported:
        return
    reps = {}
    for k in range(cap + 1):
        reps.setdefault(classes.index(k), k)

    # The contract can exclude short paths. Complete only those missing
    # singleton observations explicitly and validate against complete trees.
    for singleton in (False, True):

        def query(word, singleton=singleton):
            if not word:
                return False
            raw = tuple(reps[a] for a in word)
            if sum(raw) + len(raw) < lo:
                for k in range(lo - len(raw), cap + 1):
                    if classes.index(k) == word[0]:
                        return full((k, *raw[1:]))
                if len(word) == 1:
                    return singleton
                raise Unobservable("short path")
            return full(raw)

        try:
            machine = language(query, len(reps), 4)
        except Unsupported:
            continue
        yield Spine(tree, classes, machine)


def layout(schema):
    if len(schema.fields) != 2 or schema.kind not in ("int", "int64"):
        return
    if any(c["kind"] != "sum" for c in schema.domain.constraints):
        return
    for field, f in schema.fields.items():
        if f["type"] != "tree":
            continue
        tree = Tree(f["vertices"], field, f.get("base", 1))
        lo, hi = schema.small_bounds(tree.n)
        if lo <= 3 and 8 <= hi <= 32:
            return tree, lo, hi


def probe_contexts(schema, oracle):
    # Paths and stars can agree on a constant answer. Expose adjacent hubs
    # before a simpler model is allowed to consume the validation stream.
    if spec := layout(schema):
        tree, _, hi = spec
        for k in range(1, min(5, (hi - 2) // 2) + 1):
            links = [(0, 1)] + [(i % 2, i + 2) for i in range(2 * k)]
            oracle.ask(tree.make(links))


def infer_reroot(schema, oracle, log):
    if "modulus" in schema.output and len(schema.fields) == 2 and len(schema.graphs) == 1:
        from rank_subtrees import infer_ranks
        from tree_algebra import infer_algebra

        return (
            infer_shuffles(schema, oracle, log)
            or infer_ranks(schema, oracle, log)
            or infer_algebra(schema, oracle, log)
        )
    if spec := layout(schema):
        tree, lo, hi = spec
        rng = Random(2921)
        for n in range(lo, hi + 1):
            oracle.ask(tree.make([(i - 1, i) for i in range(1, n)]))
            oracle.ask(tree.make([(0, i) for i in range(1, n)]))
        for _ in range(18):
            n = rng.randint(max(4, lo), hi)
            oracle.ask(tree.make([(rng.randrange(i), i) for i in range(1, n)]))
        from branch_series import branch_cover, branch_series

        if models := branch_cover(tree, lo, hi, schema, oracle, log):
            return models

        if models := branch_series(tree, lo, hi, schema, oracle, log):
            return models
        for learner in (learn_branches, learn_spines):
            for model in learner(tree, schema, oracle):
                if matches_observations(schema, model, oracle):
                    log("reroot", stages=model.describe()["stages"], states=len(model.machine.edges))
                    return [model]
    return []


@dataclass(frozen=True)
class Shuffles:
    tree: Tree
    mod: int
    readout: str
    scale: int = 1

    def describe(self):
        return dict(topology="reroot", operator="shuffle", **asdict(self))

    def evaluate(self, x):
        from math import comb

        g = self.tree.graph(x)

        def visit(u, parent):
            size, ways = 0, 1
            for v in g[u]:
                if v != parent:
                    k, y = visit(v, u)
                    size += k
                    ways = ways * y * comb(size, k) % self.mod
            return size + 1, ways

        a = [visit(i, -1)[1] * self.scale % self.mod for i in range(len(g))]
        return a if self.readout == "vector" else a[0] if self.readout == "first" else sum(a) % self.mod

    def plans(self, schema):
        n = schema.fields[self.tree.n]["max"]
        yield Plan("reroot-shuffle", "O(N)", 40 * n, 10 * n, schema.input_bytes() + 160 * n, "modint")

    def cpp(self, plan):
        rule = f"""
        using Mint=atcoder::static_modint<{self.mod}>;
        vector<Mint> fac(n+1,1),inv(n+1);
        for(int i=1;i<=n;++i)fac[i]=fac[i-1]*i;
        inv[n]=fac[n].inv();
        for(int i=n;i>0;--i)inv[i-1]=inv[i]*i;
        // 子の順序を保って二つの列を混ぜる方法は、片方の位置を選ぶ組合せになる。
        struct State{{int size=0; Mint ways=1;}};
        auto join=[&](State a,State b){{
            int s=a.size+b.size;
            return State{{s,a.ways*b.ways*fac[s]*inv[a.size]*inv[b.size]}};
        }};
        auto send=[](State a,int){{++a.size;return a;}};"""
        value = f"(pref[d].ways*{self.scale}).val()"
        if self.readout == "vector":
            body = self.tree.generate(rule, f"ans[v]={value};", "Answer ans(n);")
        else:
            guard = "if(!v)" if self.readout == "first" else ""
            body = self.tree.generate(rule, f"{guard} ans=(ans+{value})%{self.mod};")
        return "#include <atcoder/modint>\n" + body


def infer_shuffles(s, oracle, log):
    from math import gcd, isqrt

    key, spec = next(iter(s.graphs.items()))
    n = spec["vertices"]
    tree = Tree(n, key, spec.get("base", 1))
    low, high = s.small_bounds(n)
    mod = s.output["modulus"]
    size = s.fields[n]["max"]
    if spec["type"] != "tree" or s.domain.constraints or not 1 <= low <= 4 <= high <= 32:
        return []
    if size >= mod or any(mod % v == 0 for v in range(2, min(size, isqrt(mod)) + 1)):
        return []
    modes = ("sum", "first")
    if s.kind == "vector":
        if s.output["length"] != n or s.output.get("offset"):
            return []
        modes = ("vector",)
    # Calibrate a scale on a path and reject accidental equalities by changing the root.
    path = tree.make([(i - 1, i) for i in range(1, 4)])
    y = oracle.ask(path)
    models = []
    for read in modes:
        m = Shuffles(tree, mod, read)
        v = m.evaluate(path)
        a, b = (y[0], v[0]) if read == "vector" else (y, v)
        if a and gcd(b, mod) == 1:
            models.append(replace(m, scale=a * pow(b, -1, mod) % mod))
    if not models:
        return []
    rng = Random(5821)
    for i in range(12):
        t = s.draw(rng, i, size=min(8, high))
        y = oracle.ask(t)
        models = [m for m in models if m.evaluate(t) == y]
        if not models:
            return []
    if len(models) == 1 and matches_observations(s, models[0], oracle):
        log("shuffle", readout=models[0].readout, scale=models[0].scale)
        return models
    return []
