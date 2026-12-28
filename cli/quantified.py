"""Infer local conditions given only a Boolean observation of a collection.

An example labels the whole collection. There is no annotation saying which
row, if any, witnesses the answer. Negative collections constrain every row.
"""

from dataclasses import asdict, dataclass, replace
from itertools import chain, permutations, product
from random import Random

from identify import identify, observations, valid_probe
from indexed import Plan
from tree_series import Rooted


@dataclass(frozen=True)
class Test:
    left: str
    right: int | str
    positive: bool

    def holds(self, row):
        bound = self.right if isinstance(self.right, int) else row[self.right]
        return (row[self.left] <= bound) == self.positive

    def cpp(self):
        return f"{self.left} {'<=' if self.positive else '>'} {self.right}"


def normalize_counts(tests):
    # All counts are nonnegative. Propagate x <= y <= 0 before comparing
    # candidates, or equivalent presentations can never be distinguished.
    zero = {0}
    while True:
        size = len(zero)
        zero.update(t.left for t in tests if t.positive and t.right in zero)
        if len(zero) == size:
            break
    normalized = {replace(t, right=0) if t.right in zero else t for t in tests}
    return tuple(sorted(normalized, key=Test.cpp))


def clauses(examples, tests, budget):
    """Find shortest conjunctions by branching on a surviving negative row.

    One bit per potential witness. An inequality keeps a subset of those
    bits. At least one bit per positive collection must survive.
    """
    groups = []
    data = []
    for rows, result in examples:
        groups.append((((1 << len(rows)) - 1) << len(data), result))
        data.extend(rows)
    full = (1 << len(data)) - 1
    masks = [sum(1 << i for i, row in enumerate(data) if cond.holds(row)) for cond in tests]
    best = len(tests) + 1
    results = []
    visits = 0
    for target in (True, False):
        positive = [bits for bits, y in groups if y == target]
        negative = full ^ sum(positive)
        if not positive or not negative:
            continue
        usable = [
            j
            for j, mask in enumerate(masks)
            if mask & negative != negative and all(mask & g for g in positive)
        ]
        usable.sort(key=lambda j: (masks[j] & negative).bit_count())

        def visit(live, options, picked, target=target, negative=negative, positive=positive):
            nonlocal best, visits
            visits += 1
            if visits % 128 == 0:
                budget.remaining()
            if visits > 60000:
                return
            bad = live & negative
            if not bad:
                if len(picked) < best:
                    best = len(picked)
                    results.clear()
                if len(results) < 129:
                    results.append((target, tuple(tests[j] for j in picked)))
                return
            if len(picked) >= best:
                return
            witness = bad & -bad
            # Each solution has a first test excluding this witness. Keep
            # tests which did not exclude it available for a later witness.
            choices = list(options)
            for j in options:
                if masks[j] & witness:
                    continue
                choices.remove(j)
                after = live & masks[j]
                if all(after & g for g in positive):
                    visit(after, choices, picked + (j,))

        visit(full, usable, ())
    if visits <= 60000 and len(results) <= 128:
        return results
    return []


def audit_refinements(s, oracle, model, tests, probes, log):
    """Challenge the shortest explanation with each missing literal.

    A strictly stronger condition may agree on every observed input. Try
    to remove all witnesses of the stronger condition without removing
    all witnesses of the current one. One query can reject many additions.
    """
    pending = [t for t in tests if t not in model.conditions]

    def uncovered(x):
        rows = [r for r in model.rows(x) if all(t.holds(r) for t in model.conditions)]
        if not rows:
            return []
        return [t for t in pending if not any(t.holds(r) for r in rows)]

    for x, y in observations(s, oracle):
        if y == model.target:
            for t in uncovered(x):
                pending.remove(t)
    start = len(pending)
    count = 0
    for i, x in enumerate(probes):
        if not pending:
            break
        if i % 128 == 0:
            oracle.budget.remaining()
        extra = uncovered(x)
        if not extra:
            continue
        count += 1
        if oracle.ask(x) != model.target:
            log("refinement", queries=count, counterexample=True, conditions=[t.cpp() for t in extra])
            return False
        for t in extra:
            pending.remove(t)
    log("refinement", queries=count, rejected=start - len(pending), unseparated=len(pending))
    return True


@dataclass(frozen=True)
class SubtreeTest:
    tree: Rooted
    key: str
    labels: str
    target: bool = True
    conditions: tuple = ()

    def describe(self):
        return dict(topology="rooted tree", operator="quantified predicate", **asdict(self))

    def rows(self, x):
        k = x[self.key]
        g = self.tree.children(x)
        order = [0]
        for v in order:
            order.extend(g[v])
        labels = [[a] for a in x[self.labels]]
        out = []
        for v in reversed(order):
            a = labels[v]
            for u in g[v]:
                a.extend(labels[u])
            low = [z for z in a if 0 <= z < k]
            seen = len(set(low))
            out.append(
                {
                    "missing": k - seen,
                    "distinct": seen,
                    "repeats": len(low) - seen,
                    "negative": sum(z < 0 for z in a),
                    "equal": a.count(k),
                    "above": sum(z > k for z in a),
                }
            )
        return out

    def evaluate(self, x):
        return any(all(t.holds(row) for t in self.conditions) for row in self.rows(x)) == self.target

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 200:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        cases = (s.domain.cases or {}).get("max", 1)
        total = s.domain.total.get(self.tree.size, cases * n)
        h = n.bit_length()
        if n < 1 << 27:
            yield Plan(
                "subtree-test",
                "O(N log² N)",
                total * (14 + h * h + len(self.conditions)),
                9 * n,
                s.input_bytes() + 256 * n + 65536,
                assumptions=("one conjunction at a single witness vertex",),
            )

    def cpp(self, plan):
        cond = " && ".join(t.cpp() for t in self.conditions)
        return f"""
        Answer solve(const Input& x){{
            {self.tree.traversal()}
            int k=x.{self.key};
            struct Stats {{
                int neg=0,eq=0,hi=0,low=0;
                set<int> values;
            }};
            vector<Stats> dp(n);
            for(int i=n-1;i>=0;--i){{
                int v=order[i],a=x.{self.labels}[v];
                auto& s=dp[v];
                if(a<0)++s.neg;
                else if(a==k)++s.eq;
                else if(a>k)++s.hi;
                else ++s.low,s.values.insert(a);
                // 条件を同時に満たす部分木が一つでもあるか調べる。
                int negative=s.neg,equal=s.eq,above=s.hi;
                int distinct=s.values.size(),missing=k-distinct,repeats=s.low-distinct;
                if({cond})return {str(self.target).lower()};
                if(v==0)continue;
                // 親には個数を加え、値の集合は小さい側から大きい側に移す。
                auto& p=dp[parent[v]];
                p.neg+=s.neg;p.eq+=s.eq;p.hi+=s.hi;p.low+=s.low;
                if(p.values.size()<s.values.size())p.values.swap(s.values);
                p.values.merge(s.values);
                s.values.clear();
            }}
            return {str(not self.target).lower()};
        }}"""


def infer_subtree_test(s, oracle, seed, log):
    if s.kind != "bool" or len(s.fields) != 4:
        return []
    tree = None
    for r in s.domain.constraints:
        if r["kind"] == "parents":
            a = r["array"]
            tree = Rooted(s.fields[a]["length"], a, r["base"], True)
    for a, f in s.graphs.items():
        if f["type"] == "tree":
            tree = Rooted(f["vertices"], a, f.get("base", 1), False)
    if not tree:
        return []
    n = tree.size
    cols = s.fields.keys() - {n, tree.field}
    for key in sorted(cols):
        if s.fields[key]["type"] != "int" or s.fields[key]["min"] < 0:
            continue
        (labels,) = cols - {key}
        f = s.fields[labels]
        if f.get("length") == n and f.get("element", {}).get("type") == "int" and not f.get("offset"):
            break
    else:
        return []
    lo, hi = s.small_bounds(n)
    if not max(4, lo) <= hi <= 32:
        return []
    base = SubtreeTest(tree, key, labels)
    counts = ("negative", "equal", "above", "distinct", "missing", "repeats")
    tests = [Test(a, b, sign) for a in counts for b in (0, 1) for sign in (True, False)]
    tests.extend(Test(a, b, True) for a, b in permutations(counts, 2))

    def probes():
        rng = Random(seed)
        for i in range(96):
            size = rng.randint(max(3, lo), min(hi, max(6, lo)))
            k = rng.randint(0, size)
            # Vary deficits, ties and duplicates independently of tree shape.
            choices = [-1, 0, k - 1, k, k + 1, size]
            if i % 2:
                values = [rng.choice(choices) for _ in range(size)]
            else:
                values = list(range(k))
                values.extend([size] * (size - k))
                for _ in range(i % 5):
                    values[rng.randrange(size)] = rng.choice(choices)
                rng.shuffle(values)
            x = tree.plant([rng.randrange(t) for t in range(1, size)]) | {key: k, labels: values}
            if valid_probe(s, x):
                yield x
        for i in range(84):
            yield s.draw(rng, i, size=hi - i % 3)

    def separating(max_size=5):
        # Repeated labels can be too rare under uniform draws. Look for
        # disagreements on short chains and stars before querying a game.
        for length in range(max(2, lo), min(max_size, hi) + 1):
            for k in range(min(3, length) + 1):
                alphabet = sorted({-1, 0, 1, k, k + 1})
                for parents in (list(range(length - 1)), [0] * (length - 1)):
                    shape = tree.plant(parents)
                    for word in product(alphabet, repeat=length):
                        x = shape | {key: k, labels: list(word)}
                        if valid_probe(s, x):
                            yield x

    pool = list(probes())
    for x in pool[:36]:
        oracle.ask(x)
    for _ in range(4):
        examples = [(base.rows(x), y) for x, y in observations(s, oracle)]
        fits = clauses(examples, tests, oracle.budget)
        if not fits:
            return []
        models = list(
            dict.fromkeys(replace(base, target=t, conditions=normalize_counts(cs)) for t, cs in fits)
        )
        original = len(oracle.observed)
        result = identify(s, oracle, models, chain(pool[36:], separating()), log)
        if result and audit_refinements(s, oracle, result[0], tests, chain(pool[36:], separating(4)), log):
            return result
        if len(oracle.observed) == original:
            break
    return []


def quadrants(p):
    """Local order statistics, invariant under relabeling coordinates."""
    for i, v in enumerate(p):
        sw = sum(u < v for u in p[:i])
        se = sum(u < v for u in p[i + 1 :])
        yield {"sw": sw, "nw": i - sw, "se": se, "ne": len(p) - i - 1 - se}


def normalize(p):
    index = {v: i for i, v in enumerate(sorted(p))}
    return tuple(index[v] for v in p)


def split_points(p):
    for j, v in enumerate(p):
        yield normalize([u for u in p[:j] if u < v]), normalize([u for u in p[j + 1 :] if u > v])


@dataclass(frozen=True)
class RectangleChain:
    n: str
    array: str
    axes: tuple
    reverse: bool
    mod: int
    marked: int
    unmarked: int
    conditions: tuple

    def describe(self):
        return dict(topology="ordered points", operator="quantified gap", **asdict(self))

    def evaluate(self, x):
        from functools import cache

        a, b = self.axes
        seq = sorted((p[a], p[b]) for p in x[self.array])
        p = normalize([-v if self.reverse else v for _, v in seq])

        def gap(part):
            if any(all(t.holds(row) for t in self.conditions) for row in quadrants(part)):
                return 0
            return pow(self.unmarked, len(part), self.mod)

        @cache
        def value(part):
            return (
                gap(part) + self.marked * sum(gap(l) * value(r) for l, r in split_points(part))
            ) % self.mod

        return value(p)

    def bounded_evaluate(self, x):
        if x[self.n] <= 25:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n < 1 << 20:
            yield Plan(
                "rectangle-chain",
                "O(N³)",
                (10 + len(self.conditions)) * n**3,
                (n + 3) ** 2 + 6 * n,
                8 * (n + 3) ** 2 + 96 * n + 65536 + s.input_bytes(),
                "modint",
                ("the separating points are ordered on both axes",),
            )

    def cpp(self, plan):
        a, b = self.axes
        guard = " && ".join(t.cpp() for t in self.conditions)
        label = f"n+1-p.{b}" if self.reverse else f"p.{b}"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            vector<int> y(n+2);
            for(auto p:x.{self.array})y[p.{a}]={label};
            y[n+1]=n+1;
            // 横方向の位置と縦方向の順位で二次元累積和を作る。
            vector pref(n+2,vector<int>(n+2));
            vector<Mint> weight(n+1,1);
            for(int i=1;i<=n;++i){{
                weight[i]=weight[i-1]*{self.unmarked};
                for(int r=1;r<=n;++r)pref[i][r]=pref[i-1][r]+(y[i]<=r);
            }}
            auto count=[&](int l,int r,int low,int high){{
                return pref[r-1][high-1]-pref[l][high-1]-pref[r-1][low]+pref[l][low];
            }};
            // 隣り合う二つの代表点の間に、さらに代表となる点が残っていないか調べる。
            auto allowed=[&](int l,int r){{
                for(int i=l+1;i<r;++i)if(y[l]<y[i] && y[i]<y[r]){{
                    int sw=count(l,i,y[l],y[i]),nw=count(l,i,y[i],y[r]);
                    int se=count(i,r,y[l],y[i]),ne=count(i,r,y[i],y[r]);
                    if({guard})return false;
                }}
                return true;
            }};
            vector<Mint> dp(n+2);
            dp[0]=1;
            for(int r=1;r<=n+1;++r){{
                for(int l=0;l<r;++l)if(y[l]<y[r] && allowed(l,r))
                    dp[r]+=dp[l]*weight[count(l,r,y[l],y[r])];
                if(r<=n)dp[r]*={self.marked};
            }}
            return dp[n+1].val();
        }}"""


def infer_rectangle_chain(s, oracle, seed, log):
    from state_summary import samples

    rule = next((r for r in s.domain.constraints if r["kind"] == "permutation_columns"), None)
    if not rule or len(rule["members"]) != 2 or len(s.fields) != 2 or s.domain.cases:
        return []
    key = rule["array"]
    spec = s.fields[key]
    n = spec["length"]
    axes = tuple(rule["members"])
    if (
        len(spec["element"]["fields"]) != 2
        or s.small_bounds(n)[0] != 1
        or not 5 <= s.small_bounds(n)[1] <= 20
    ):
        return []
    mod = s.output["modulus"]

    def point(p):
        return {n: len(p), key: [{axes[0]: i + 1, axes[1]: v + 1} for i, v in enumerate(p)]}

    f = {(): 1}
    # Invert a split at the first marked point. Shorter open rectangles
    # are permutations too, so all their responses are already known.
    for size in range(1, 5):
        for p in permutations(range(size)):
            f[p] = oracle.ask(point(p))
    marker = f[0,]
    if not marker:
        return []
    pool = []
    tests = [Test(a, k, sign) for a in ("sw", "nw", "se", "ne") for k in (0, 1) for sign in (True, False)]
    for rev in (False, True):

        def value(p, rev=rev):
            return f[tuple(len(p) - 1 - v for v in p) if rev else p]

        gaps = {(): 1}
        for p in list(f)[1:]:
            gaps[p] = (value(p) - marker * sum(gaps[l] * value(r) for l, r in split_points(p))) % mod
        for w in dict.fromkeys((1, marker)):
            if any(y and y != pow(w, len(p), mod) for p, y in gaps.items()):
                continue
            examples = [(list(quadrants(p)), bool(y)) for p, y in gaps.items()]
            for target, terms in clauses(examples, tests, oracle.budget):
                if not target:
                    pool.append(RectangleChain(n, key, axes, rev, mod, marker, w, terms))
    return identify(s, oracle, pool, samples(s, seed), log)
