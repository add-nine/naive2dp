"""Learn a binary decomposition, its pivot guard and the mixing of the two children."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import permutations, product
from math import comb
from random import Random

from choices import columns
from contract import cpp_char
from identify import identify, valid_probe
from indexed import Plan
from state_summary import samples


@dataclass(frozen=True)
class Split:
    length: str
    field: str
    mod: int
    shuffle: bool
    # For a sequence the split separates the first rooted block and its
    # siblings. For interval constraints the pivot is removed between children.
    root: str = ""
    compare: str = ""
    guard: tuple = ()
    local: tuple = ()

    def describe(self):
        return {
            "topology": "interval split",
            "operator": "shuffle" if self.shuffle else "product",
            **asdict(self),
        }

    def evaluate(self, x):
        a = x[self.field]
        n = x[self.length]
        if self.local:

            @cache
            def erase(w):
                if not w:
                    return 1
                return sum(self.local[l][r] * erase(t) for l, r, t in deletion_terms(w)) % self.mod

            if n <= 13:
                return erase(tuple(a))

        start = 0
        if self.root:
            if a[0] != (min if self.root == "min" else max)(a):
                return 0
            start = 1

        @cache
        def count(l, r):
            if l == r:
                return 1
            ans = 0
            for i in range(l, r):
                weight = 1
                if self.local:
                    left_start, left_end = l, i
                    weight = self.local[relation(a[l - 1], a[i]) if l else 0][
                        relation(a[r], a[i]) if r < n else 0
                    ]
                elif self.guard:
                    left, right, key = self.guard
                    if any(l < q[left] <= i + 1 == q[key] <= q[right] <= r for q in a):
                        continue
                    left_start = l
                    left_end = i
                else:
                    if i + 1 < r and self.compare and ((a[l] < a[i + 1]) != (self.compare == "<")):
                        continue
                    left_start = l + 1
                    left_end = i + 1
                ways = comb(r - l - 1, i - l) if self.shuffle else 1
                ans += weight * ways * count(left_start, left_end) * count(i + 1, r)
            return ans % self.mod

        return count(start, n)

    def bounded_evaluate(self, x):
        if x[self.length] <= 80:
            return self.evaluate(x)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n > 2000:
            return
        m = schema.fields[schema.fields[self.field]["length"]]["max"] if self.guard else 0
        cells = (n + 1) ** 2 * (1 + self.shuffle + bool(self.guard))
        ops = n * (n + 1) * (n + 2) // 6
        if self.guard:
            yield Plan(
                "interval-direct",
                "O(N³ (M+1))",
                cells + (3 + m) * ops,
                cells,
                4 * cells + 128 * n,
                "modint",
            )
        yield Plan(
            "interval-product",
            "O(N³)" if self.local else "O(N³ + M)",
            cells + 5 * ops + 3 * m,
            cells,
            4 * cells + 128 * n,
            "modint",
        )

    def cpp(self, plan):
        code = f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length};
            const auto& a=x.{self.field};
        """
        if self.root:
            code += f"if(a[0]!=*{self.root}_element(a.begin(),a.end()))return 0;"
        if self.shuffle:
            code += """// 左右の並べ方を保って混ぜる場合の数。
            vector ways(n+1,vector<Mint>(n+1));
            for(int i=0;i<=n;++i){
                ways[i][0]=1;
                for(int j=1;j<=i;++j)ways[i][j]=ways[i-1][j-1]+ways[i-1][j];
            }"""
        condition = ""
        if self.guard:
            u, v, p = self.guard
            if plan.schedule == "interval-direct":
                condition = f"""bool ok=true;
                for(auto q:a)if(l<q.{u} && q.{u}<=i+1 && q.{p}==i+1 && i+1<=q.{v} && q.{v}<=r)ok=false;
                if(!ok)continue;"""
            else:
                code += f"""
                // 左端と分割位置を固定し、禁止条件が成立する最初の右端を集約する。
                vector stop(n+1,vector<int>(n,n+1));
                for(auto q:a){{
                    if(q.{u}<1 || q.{u}>q.{p} || q.{p}>q.{v} || q.{v}>n)continue;
                    int& t=stop[q.{u}-1][q.{p}-1];
                    t=min(t,int(q.{v}));
                }}
                for(int l=n-1;l>=0;--l)for(int i=l;i<n;++i)
                    stop[l][i]=min(stop[l][i],stop[l+1][i]);"""
                condition = "if(stop[l][i]<=r)continue;"
        elif self.compare:
            condition = f"if(i+1<r && !(a[l]{self.compare}a[i+1]))continue;"
        left = "dp[l][i]" if self.guard or self.local else "dp[l+1][i+1]"
        factor = "*ways[r-l-1][i-l]" if self.shuffle else ""
        if self.local:
            define, term = local_cpp(self.local)
            code += define
            condition = "// 最後に消す位置 i の両隣は区間のすぐ外に残っている。"
            factor += "*" + term
        return (
            code
            + f"""
            // 半開区間を短い順に処理し、二つの部分問題の答えを掛ける。
            vector dp(n+1,vector<Mint>(n+1));
            for(int i=0;i<=n;++i)dp[i][i]=1;
            for(int l=n-1;l>={int(bool(self.root))};--l)for(int r=l+1;r<=n;++r){{
                for(int i=l;i<r;++i){{
                    {condition}
                    dp[l][r]+={left}*dp[i+1][r]{factor};
                }}
            }}
            return dp[{int(bool(self.root))}][n].val();
        }}"""
        )


def relation(a, b):
    return 2 + int(a > b) - int(a < b)


def deletion_terms(word):
    for i, v in enumerate(word):
        l = relation(word[i - 1], v) if i else 0
        r = relation(word[i + 1], v) if i + 1 < len(word) else 0
        yield l, r, word[:i] + word[i + 1 :]


@cache
def local_coordinates(symbols, mod):
    """Find the identifiable columns *before* making any oracle calls.

    Deletions at different positions have the same child exactly within a
    constant run. For any two outside neighbours the grouped row for a run
    of length >=2 is affine in its length. Lengths 1, 2 and 3 thus span all
    possibilities. Three ordered letters suffice to realize all comparisons.
    """
    from linear_fit import modular_basis

    labels = range(symbols)
    # Include cheaper one-sided terms first. Choosing pivot columns also
    # chooses a representation, without fixing an arbitrary entry to zero.
    tests = [(i, None) for i in range(4)] + [(None, i) for i in range(4)] + list(product(range(4), repeat=2))

    def matches(test, l, r):
        a, b = test
        return int((a is None or l == a) and (b is None or r == b))

    rows = []
    for c in labels:
        neighbors = [0, *(relation(v, c) for v in labels if v != c)]
        for a, b in product(neighbors, repeat=2):
            for run in (((a, b),), ((a, 2), (2, b)), ((a, 2), (2, 2), (2, b))):
                rows.append([sum(matches(t, l, r) for l, r in run) for t in tests])
    basis = modular_basis(rows, mod)
    if not basis:
        return ()
    ids = tuple(basis[1])
    return tuple(tuple(tuple(matches(tests[j], l, r) for j in ids) for r in range(4)) for l in range(4))


def local_cpp(weights):
    # Remove unused comparisons from the submitted program.
    if all(len(set(row)) == 1 for row in weights):
        side = "l==0", "a[l-1]"
        row = [w[0] for w in weights]
    elif len(set(weights)) == 1:
        side = "r==n", "a[r]"
        row = weights[0]
    else:
        mat = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in weights)
        return (
            f"""constexpr int weight[4][4]={{{mat}}};
                auto cmp=[](auto v,auto x){{return 2+(v>x)-(v<x);}};""",
            "weight[l==0?0:cmp(a[l-1],a[i])][r==n?0:cmp(a[r],a[i])]",
        )
    edge, other = side
    if row[0] == row[1] == row[3] == 1 and row[2] == 0:
        return "", f"({edge} || {other}!=a[i])"
    return (
        f"constexpr int weight[]={{{', '.join(map(str, row))}}};",
        f"weight[{edge}?0:2+({other}>a[i])-({other}<a[i])]",
    )


def infer_elimination(s, oracle, seed, log):
    """Fit a first-deletion rule; execute by conditioning on the last deletion."""
    from linear_fit import ObservedSystem, back_substitute

    (n,) = s.lengths
    (key,) = s.fields.keys() - {n}
    t = s.fields[key]
    lo, hi = s.small_bounds(n)
    if lo > 1 or hi < 5 or s.fields[n]["max"] > 2000 or t.get("offset") or s.exponential:
        return []
    text = t["type"] == "string"
    if text:
        alphabet = sorted(set(t["alphabet"]))
        if not t["alphabet"].isascii():
            return []
    elif t["type"] == "array" and t["element"]["type"] in ("int", "int64"):
        a, b = s.small_bounds(key + "[$i]")
        alphabet = range(a, min(b, a + 2) + 1)
    else:
        return []
    if len(alphabet) < 2:
        return []

    def obj(w):
        return {n: len(w), key: "".join(w) if text else list(w)}

    mod = s.output["modulus"]
    if (lo == 0 and oracle.ask(obj(())) != 1) or not oracle.ask(obj((alphabet[0],))):
        return []
    coordinates = local_coordinates(min(3, len(alphabet)), mod)
    if not coordinates:
        return []
    system = ObservedSystem(len(coordinates[0][0]), mod)
    known = {(): 1}
    implied = 0
    for size in range(1, 6):
        for w in product(alphabet[:3], repeat=size):
            row = [0] * system.width
            for l, r, child in deletion_terms(w):
                for j, coefficient in enumerate(coordinates[l][r]):
                    row[j] += coefficient * known[child]
            pred = system.predict(row)
            x = obj(w)
            if pred is None or s.encode(x) in oracle.observed:
                known[w] = oracle.ask(x)
                system.add(row, known[w], s.encode(x))
                if system.failure:
                    return []
            else:
                known[w] = pred
                implied += 1
            if len(system.pivots) == system.width:
                break
        if len(system.pivots) == system.width:
            break
    if len(system.pivots) < system.width:
        return []
    coeffs = back_substitute(system.pivots, mod)

    def weight(test):
        return sum(a * b for a, b in zip(coeffs, test, strict=True)) % mod

    table = tuple(tuple(weight(test) for test in row) for row in coordinates)
    model = Split(n, key, mod, True, local=table)
    log("linear-probes", method="local deletion", implied=implied, systems=[system.evidence()])
    rng = Random(seed ^ 0xDF27)

    def probes():
        for i in range(28):
            x = s.draw(rng, i + 4, size=min(hi, 5 + i % 5))
            yield x

    return identify(s, oracle, [model], probes(), log)


def infer_split(schema, oracle, seed, log):
    if schema.kind == "bool" and not schema.shifted:
        from impartial import infer_games
        from word_actions import infer_expansion

        return infer_expansion(schema, oracle, seed, log) or infer_games(schema, oracle, seed, log)
    if schema.kind in ("int", "int64"):
        from interval_residuals import infer_blocks, infer_residuals
        from run_cost import infer_runs

        return (
            infer_runs(schema, oracle, seed, log)
            or infer_residuals(schema, oracle, seed, log)
            or infer_blocks(schema, oracle, seed, log)
            or infer_ordered_split(schema, oracle, seed, log)
            or infer_pivot(schema, oracle, seed, log)
            or infer_take(schema, oracle, log)
            or infer_erasures(schema, oracle, log)
        )
    if schema.kind != "modular" or len(schema.lengths) != 1:
        return []
    if len(schema.fields) == 2 and not schema.domain.constraints and not schema.domain.cases:
        return infer_end_peeling(schema, oracle, seed, log) or infer_elimination(schema, oracle, seed, log)
    mod = schema.output["modulus"]
    cols = columns(schema)
    rules = schema.domain.constraints
    if any(r["kind"] == "cover" for r in rules):
        return infer_peeling(schema, oracle, seed, log)
    if images := infer_interval_image(schema, oracle, seed, log, cols):
        return images
    if not cols or len({c.array for c in cols}) != 1:
        return []
    field = cols[0].array
    (count,) = schema.lengths
    if len(schema.fields) == 2 and len(rules) == 1 and rules[0]["kind"] == "permutation":
        lo, hi = schema.small_bounds(count)
        if schema.fields[count]["min"] < 1 or not 4 <= hi <= 10:
            return []
        models = [
            Split(count, field, mod, s, r, op)
            for s, r, op in product((False, True), ("", "min", "max"), ("", "<", ">"))
        ]

        def contexts():
            # Ordinary permutations seldom exercise a prescribed root.
            rng = Random(seed ^ 0xDDA)
            for j in range(36):
                x = schema.draw(rng, j, size=max(lo, 3 + j % 5))
                a = x[field]
                if j % 3:
                    i = a.index(min(a) if j % 3 == 1 else max(a))
                    a[0], a[i] = a[i], a[0]
                yield x

        return identify(schema, oracle, models, contexts(), log)
    if rules or len(schema.fields) != 3 or len(cols) != 3:
        return []
    (n,) = set(schema.fields) - {field, count}
    if schema.fields[n]["type"] not in ("int", "int64") or schema.fields[n]["min"] < 1:
        return []
    if not 4 <= schema.small_bounds(n)[1] <= 12 or schema.small_bounds(count)[1] > 32:
        return []
    models = [
        Split(n, field, mod, s, guard=p) for p in permutations(c.attr for c in cols) for s in (True, False)
    ]
    return identify(schema, oracle, models, samples(schema, seed, 64), log)


@dataclass(frozen=True)
class PairSplit:
    """A first pair encloses a complete interval. Its right sibling is independent."""

    length: str
    field: str
    left: str
    right: str
    shuffle: bool
    mod: int

    def describe(self):
        return dict(topology="paired interval split", **asdict(self))

    def evaluate(self, x):
        # Expand the two children around each possible partner, counting
        # interleavings only when the observed operation is order-sensitive.
        weights = {}
        for rec in x[self.field]:
            key = rec[self.left] - 1, rec[self.right] - 1
            weights[key] = weights.get(key, 0) + 1

        @cache
        def solve(i, pairs):
            if not pairs:
                return 1
            total = 0
            for a in range(pairs):
                j = i + 2 * a + 1
                if (i, j) in weights:
                    total += (
                        weights[i, j]
                        * solve(i + 1, a)
                        * solve(j + 1, pairs - a - 1)
                        * (comb(pairs, a + 1) if self.shuffle else 1)
                    )
            return total % self.mod

        return solve(0, x[self.length])

    def plans(self, s):
        n = s.fields[self.length]["max"]
        m = s.fields[s.fields[self.field]["length"]]["max"]
        size = (2 * n + 1) ** 2
        if size < 2**30:
            yield Plan(
                "paired-interval",
                "O(N³ + M)",
                4 * n**3 + 3 * size + m,
                3 * size,
                s.input_bytes() + 32 * size,
                "modular",
            )

    def cpp(self, plan):
        factor = "*ways[p][a+1]" if self.shuffle else ""
        counts = (
            """
        // 内側の操作と外側の操作を並べる位置を選ぶ。
        vector ways(n+1,vector<long long>(n+1));
        ways[0][0]=1;
        for(int i=1;i<=n;++i){
            ways[i][0]=1;
            for(int j=1;j<=i;++j)ways[i][j]=(ways[i-1][j]+ways[i-1][j-1])%mod;
        }
        """
            if self.shuffle
            else ""
        )
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.length};
            constexpr long long mod={self.mod};
            vector weight(2*n,vector<int>(2*n));
            for(auto e:x.{self.field})++weight[e.{self.left}-1][e.{self.right}-1];
            {counts}
            // 左端の相手を固定し、その内側と右側を独立に計算する。
            vector dp(2*n+1,vector<long long>(n+1));
            for(auto& row:dp)row[0]=1;
            for(int p=1;p<=n;++p)for(int i=0;i+2*p<=2*n;++i){{
                for(int a=0;a<p;++a){{
                    int j=i+2*a+1;
                    long long v=dp[i+1][a]*dp[j+1][p-a-1]%mod;
                    dp[i][p]=(dp[i][p]+v*weight[i][j]%mod{factor})%mod;
                }}
            }}
            return dp[0][n];
        }}
        """


def infer_pairs_split(schema, oracle, seed, log):
    if schema.kind != "modular" or len(schema.fields) != 3 or len(schema.lengths) != 1:
        return []
    cols = columns(schema)
    if len(cols) != 2 or not all(c.attr and c.minimum >= 1 for c in cols):
        return []
    (m,) = schema.lengths
    array = cols[0].array
    if cols[1].array != array:
        return []
    (n,) = set(schema.fields) - {array, m}
    if schema.fields[n]["type"] != "int" or schema.fields[n]["min"] < 1:
        return []
    if not 2 <= schema.small_bounds(n)[1] <= 12 or schema.small_bounds(m)[1] > 64:
        return []
    for c in cols:
        if not any(
            r
            == {
                "kind": "bound",
                "left": array + "[*]." + c.attr,
                "right": n,
                "coeff": [0, 2, 0, 1],
            }
            for r in schema.domain.constraints
        ):
            return []
    models = [
        PairSplit(n, array, a, b, shuffle, schema.output["modulus"])
        for a, b in permutations(c.attr for c in cols)
        for shuffle in (True, False)
    ]

    def contexts():
        rng = Random(seed ^ 0x52D)
        # Avoid a corpus of empty supports. Both nested and disjoint
        # pairs are necessary to distinguish the two composition laws.
        for count in range(2, min(6, schema.small_bounds(n)[1]) + 1):
            for nested, reverse in product((False, True), repeat=2):
                a, b = (c.attr for c in cols)
                if reverse:
                    a, b = b, a
                edges = [(i + 1, 2 * count - i) if nested else (2 * i + 1, 2 * i + 2) for i in range(count)]
                x = {n: count, m: count, array: [{a: u, b: v} for u, v in edges]}
                if schema.within_small(x) and schema.domain.legal(x):
                    yield x
        for trial in range(16):
            yield schema.draw(rng, trial + 2)

    return identify(schema, oracle, models, contexts(), log)


@dataclass(frozen=True)
class Erasures:
    field: str
    rules: tuple

    allowance: str = ""
    reverse: bool = False
    residual: bool = False

    def describe(self):
        return dict(topology="weighted reductions", **asdict(self))

    def evaluate(self, x):
        s = x[self.field]

        if any(len(t) > 3 for t, _ in self.rules):

            @cache
            def remove(u):
                return max(
                    (
                        w + remove(u[:i] + u[i + len(t) :])
                        for t, w in self.rules
                        for i in range(len(u) - len(t) + 1)
                        if u.startswith(t, i)
                    ),
                    default=0,
                )

            return remove(s)

        if self.allowance:
            s = s[::-1] if self.reverse else s
            words = {w for w, _ in self.rules}

            # Direct deletion, independent of the order imposed by the interval DP.
            @cache
            def reduce(t):
                best = len(t)
                for i in range(len(t) - 1):
                    if t[i : i + 2] in words:
                        for k in range(min(len(t) - i - 2, x[self.allowance]) + 1):
                            best = min(best, reduce(t[:i] + t[i + 2 + k :]))
                return best

            left = reduce(s)
            return left if self.residual else len(s) - left

        @cache
        def interval(l, r):
            if l == r:
                return 0, 0
            best, full = 0, -1
            for i in range(l + 1, r):
                a, b = interval(l, i)
                c, d = interval(i, r)
                best = max(best, a + c)
                if min(b, d) >= 0:
                    full = max(full, b + d)
            for word, w in self.rules:
                if r - l < len(word) or s[l] != word[0] or s[r - 1] != word[-1]:
                    continue
                if len(word) == 2:
                    v = interval(l + 1, r - 1)[1]
                    if v >= 0:
                        full = max(full, w + v)
                else:
                    for i in range(l + 1, r - 1):
                        if s[i] == word[1]:
                            a, b = interval(l + 1, i)[1], interval(i + 1, r - 1)[1]
                            if min(a, b) >= 0:
                                full = max(full, w + a + b)
            return max(best, full), full

        return interval(0, len(s))[0]

    def merge(self):
        if self.allowance or len({w for _, w in self.rules}) != 1:
            return None
        words = {t for t, _ in self.rules}
        d = len(self.rules[0][0]) - 1
        for a in sorted(set(self.rules[0][0])):
            markers = {t[-1] for t in words if t.startswith(a * d) and t[-1] != a}
            if words == {t for b in markers for t in (a * d + b, b + a * d)}:
                return a, markers, d
        return None

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        if n * max(v for _, v in self.rules) >= 2 ** (31 if schema.kind == "int" else 63):
            return
        total = n * (schema.domain.cases or {}).get("max", 1)
        total = min(total, schema.domain.string_total.get(self.field, total))
        if groups := self.merge():
            width = groups[2] * (n + 1) + 1
            if width < 1 << 28:
                yield Plan(
                    "pivot-merge",
                    "O(N log N)",
                    total * (8 * width.bit_length() + 12),
                    8 * width,
                    32 * width + schema.input_bytes() + 65536,
                    "int64",
                    ("equal scores for both orders of each deletion",),
                )
        if any(len(t) > 3 for t, _ in self.rules):
            return
        cells = 2 * (n + 1) ** 2
        yield Plan(
            "interval-reduction",
            "O(N³ × rules)",
            (6 + len(self.rules)) * ((total + n - 1) // n) * comb(n + 2, 3),
            cells,
            8 * cells + 128 * (n + 1),
        )

    def cpp(self, plan):
        if plan.schedule == "pivot-merge":
            from pathlib import Path

            unit, markers, d = self.merge()
            tests = "||".join(f"c=={cpp_char(t)}" for t in sorted(markers))
            return (
                Path(__file__)
                .with_name("pivot_merge.cpp.in")
                .read_text()
                .replace("@FIELD", self.field)
                .replace("@UNIT", cpp_char(unit))
                .replace("@MARKER", tests)
                .replace("@WIDTH", str(d))
                .replace("@GAIN", str(self.rules[0][1]) + "LL")
            )
        if self.allowance:
            tests = "||".join(f"(s[l]=={cpp_char(w[0])} && s[j]=={cpp_char(w[1])})" for w, _ in self.rules)
            return f"""
            Answer solve(const Input& x){{
                auto s=x.{self.field};
                {"reverse(s.begin(),s.end());" if self.reverse else ""}
                const int n=s.size(),extra=x.{self.allowance};
                // 区間に残る文字数の最小値を、短い区間から求める。
                vector dp(n+1,vector<int>(n+1));
                for(int l=n-1;l>=0;--l)for(int r=l+1;r<=n;++r){{
                    int best=1+dp[l+1][r];
                    for(int j=l+1;j<r;++j){{
                        // 間を空にして両端を消し、続く区間の残りも上限まで消す。
                        if(dp[l+1][j]==0 && ({tests}))
                            best=min(best,max(0,dp[j+1][r]-extra));
                    }}
                    dp[l][r]=best;
                }}
                return {"" if self.residual else "n-"}dp[0][n];
            }}"""
        rules = ""

        for word, v in self.rules:
            rules += f"if(s[l]=={cpp_char(word[0])} && s[r-1]=={cpp_char(word[-1])}){{"
            if len(word) == 2:
                rules += f"join(full[l+1][r-1],0,{v}LL);"
            else:
                rules += f"""for(int i=l+1;i<r-1;++i)if(s[i]=={cpp_char(word[1])})
                            join(full[l+1][i],full[i+1][r-1],{v}LL);"""
            rules += "}"
        return f"""Answer solve(const Input& x){{
            const auto& s=x.{self.field};
            int n=s.size();
            // best は任意の削除、full は区間をすべて消す場合の最高点。
            vector best(n+1,vector<long long>(n+1)),full=best;
            for(int len=1;len<=n;++len)for(int l=0,r=len;r<=n;++l,++r){{
                auto& all=full[l][r];
                all=-1;
                auto join=[&](long long a,long long b,long long gain){{
                    if(a>=0 && b>=0)all=max(all,a+b+gain);
                }};
                for(int i=l+1;i<r;++i){{
                    best[l][r]=max(best[l][r],best[l][i]+best[i][r]);
                    join(full[l][i],full[i][r],0);
                }}
                // 間の部分がすべて消えたときだけ、離れた文字をまとめて消せる。
                if(len>=2){{{rules}}}
                best[l][r]=max(best[l][r],all);
            }}
            return best[0][n];
        }}"""


def infer_erasures(s, oracle, log):
    from history import matches_observations

    if len(s.fields) == 3 and not s.domain.constraints:
        return infer_context_pairs(s, oracle, log)
    if (
        s.kind not in ("int", "int64")
        or len(s.fields) != 2
        or any(t["kind"] != "string_total" for t in s.domain.constraints)
    ):
        return []
    for name, spec in s.fields.items():
        if spec["type"] != "string":
            continue
        n = spec["length"]
        lo, hi = s.small_bounds(n)
        alphabet = spec["alphabet"]
        if lo > 1 or not 6 <= hi <= 64 or not alphabet.isascii() or len(alphabet) > 5:
            return []

        def obj(w, n=n, name=name):
            return {n: len(w), name: w}

        rules = []
        for length in range(1, 4):
            for letters in product(alphabet, repeat=length):
                w = "".join(letters)
                value = oracle.ask(obj(w))
                inherited = max([v for t, v in rules if t in w] + [0])
                if value < inherited or length == 1 and value:
                    return []
                if value > inherited:
                    rules.append((w, value))
        if not rules and 8 <= hi <= 16:
            # Long runs can be probed without enumerating the alphabet to that power.
            for d in range(3, hi // 2):
                for a, b in permutations(alphabet, 2):
                    for word in (a * d + b, b + a * d):
                        value = oracle.ask(obj(word))
                        if value > 0:
                            rules.append((word, value))
                if rules:
                    break
        if not rules or len(rules) > 12:
            return []
        model = Erasures(name, tuple(rules))
        if not list(model.plans(s)) or not matches_observations(s, model, oracle):
            return []
        for a, _ in rules:
            for b, _ in rules:
                for i in range(len(a)):
                    x = obj(a[:i] + b + a[i:])
                    if model.evaluate(x) != oracle.ask(x):
                        return []
        log("interval-reduction", rules=len(rules))
        return [model]
    return []


def pair_windows(alphabet, limit):
    """Cover every directed bigram once, including equal letters."""
    seq = []
    for i, a in enumerate(alphabet):
        seq.append(a)
        for b in alphabet[i + 1 :]:
            seq.extend((a, b))
    seq.append(alphabet[0])
    for start in range(0, len(seq) - 1, limit - 1):
        yield "".join(seq[start : start + limit])


def infer_context_pairs(s, oracle, log):
    strings = [k for k, v in s.fields.items() if v["type"] == "string"]
    if len(strings) != 1 or s.shifted:
        return []
    field = strings[0]
    spec = s.fields[field]
    alphabet = spec["alphabet"]
    n = spec["length"]
    (extra,) = s.fields.keys() - {field, n}
    lo, hi = s.small_bounds(n)
    if (
        s.fields[extra]["type"] != "int"
        or s.fields[extra]["min"] != 0
        or s.small_bounds(extra)[0] != 0
        or s.small_bounds(extra)[1] < 2
        or lo != 1
        or not 6 <= hi <= 16
        or not alphabet.isascii()
        or not 2 <= len(alphabet) <= 32
        or s.fields[n]["max"] > 600
    ):
        return []

    def obj(w, k=0):
        return {field: w, n: len(w), extra: k}

    y = oracle.ask(obj(alphabet[0]))
    if y not in (0, 1):
        return []
    residual = bool(y)
    rules = []
    # A window lacking a deletable pair must be unchanged. Recursively split
    # positive windows, with a one-letter overlap, to localize each witness.
    pending = list(pair_windows(alphabet, hi))
    while pending:
        w = pending.pop()
        value = oracle.ask(obj(w))
        erased = len(w) - value if residual else value
        if not erased:
            continue
        if not 2 <= erased <= len(w) or erased % 2:
            return []
        if len(w) == 2:
            rules.append(w)
            if len(rules) > 12:
                return []
        else:
            i = len(w) // 2
            pending.extend((w[: i + 1], w[i:]))
    if not rules:
        return []
    log("interval-reduction", pairs=len(rules), covered=len(alphabet) ** 2)
    candidates = [
        Erasures(field, tuple((w[::-1] if rev else w, 2) for w in rules), extra, rev, residual)
        for rev in (False, True)
    ]

    def probes():
        for w in rules:
            for c in alphabet:
                for k in (1, 2):
                    yield obj(c + w + c + c, k)
                    yield obj(w + c, k)
                    yield obj(c + w, k)
                for v in rules:
                    yield obj(w[0] + v + c + w[1] + c, 1)
                    yield obj(v + w + c + c, 2)

    return identify(s, oracle, candidates, probes(), log)


@dataclass(frozen=True)
class TakeEnds:
    length: str
    items: str
    actions: tuple
    split: bool
    clamp: bool
    gain: int

    def describe(self):
        return {"topology": "interval", "operator": "alternating removal", **asdict(self)}

    def evaluate(self, x):
        a = x[self.items]
        moves = [(1, 0)] + [(x[k], cost * x[p] + bias) for k, p, cost, bias in self.actions]

        @cache
        def best(i, j):
            if i == j:
                return 0
            return max(
                self.gain * (sum(a[i : i + u]) + sum(a[j - w + u : j])) - fee - best(i + u, j - w + u)
                for t, fee in moves
                if t <= j - i or self.clamp
                for w in (min(j - i, t),)
                for u in (range(w + 1) if self.split else (0, w))
            )

        return best(0, len(a))

    def bounded_evaluate(self, x):
        if x[self.length] <= 20:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        fee = max(w * s.fields[p]["max"] + v for _, p, w, v in self.actions)
        bound = self.gain * s.fields[self.items]["element"]["max"]
        if n >= 2**30 or n * (3 * bound + fee) >= 2**62:
            return
        cells = (n + 1) * (n + 2) // 2
        yield Plan(
            "interval-extrema",
            "O(P N²)",
            cells * (6 + 7 * len(self.actions)),
            cells,
            8 * cells + 128 * (n + 1) + s.input_bytes() + 65536,
            "int64",
            (
                "fixed removed length per action",
                "additive score of removed items",
            ),
        )

    def cpp(self, plan):
        extra = ",".join(f"{{x.{k},{w}LL*x.{p}+{v}LL}}" for k, p, w, v in self.actions)
        extrema = (
            """
            deque<int> q;
            for(int i=0;i<=n-m;++i){
                while(!q.empty()&&src[q.back()]>=src[i])q.pop_back();
                q.push_back(i);
                if(q.front()<i-w)q.pop_front();
                if(i>=w)dest[i-w]=min(dest[i-w],src[q.front()]+fee);
            }
        """
            if self.split
            else """
            for(int i=0;i<=n-len;++i)
                dest[i]=min(dest[i],min(src[i],src[i+w])+fee);
        """
        )
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            vector<long long> sum(n+1);
            for(int i=0;i<n;++i)sum[i+1]=sum[i]+{self.gain}LL*x.{self.items}[i];
            vector<pair<int,long long>> moves={{{{1,0}},{extra}}};
            // 区間の得点に、手番の側から見た最適な得点差を加えた値を持つ。
            vector<vector<long long>> dp(n+1);
            dp[0].resize(n+1);
            for(int len=1;len<=n;++len){{
                auto& dest=dp[len];
                dest.assign(n-len+1,LLONG_MAX);
                // 手数を固定すると、残る区間の長さがそろう。開始位置を動かして最小値を求める。
                for(auto [w,fee]:moves){{
                    {"w=min(w,len);" if self.clamp else "if(w>len)continue;"}
                    int m=len-w;
                    const auto& src=dp[m];
                    {extrema}
                }}
                for(int i=0;i<=n-len;++i)
                    dest[i]=2*(sum[i+len]-sum[i])-dest[i];
            }}
            return dp[n][0]-sum[n];
        }}"""


def infer_take(s, oracle, log):
    from choices import ref

    if s.domain.cases or len(s.lengths) != 1 or not 1 <= len(s.domain.constraints) <= 5 or s.kind != "int64":
        return []
    n = next(iter(s.lengths))
    cols = columns(s)
    if len(cols) != 1 or cols[0].attr or cols[0].minimum < 1 or s.shifted:
        return []
    a = cols[0].array
    lengths = []
    for rule in s.domain.constraints:
        if rule["kind"] != "bound" or rule["right"] != n or rule.get("coeff") or rule["left"] not in s.fields:
            return []
        lengths.append(rule["left"])
    prices = sorted(s.fields.keys() - {n, a, *lengths})
    if len(prices) != len(lengths) or any(
        s.fields[p]["type"] != "int"
        or s.small_bounds(p)[0] != 1
        or s.fields[p]["min"] != 1
        or s.small_bounds(p)[1] < 4
        for p in prices + lengths
    ):
        return []
    lo, hi = s.small_bounds(ref(cols[0]))
    if not (lo == 1 and hi >= 8 and s.small_bounds(n)[0] == 1 and 5 <= s.small_bounds(n)[1] <= 20):
        return []
    base = dict.fromkeys(prices + lengths, 1)

    def case(seq, /, **values):
        return {**base, n: len(seq), a: list(seq), **values}

    gain = oracle.ask(case([1]))
    if not 1 <= gain <= 10000 or oracle.ask(case([1, 1])) != 0 or oracle.ask(case([2])) != 2 * gain:
        return []
    # Against two identical large values the ordinary move is worth zero.
    # Enable one longer move and measure all fee derivatives independently.
    actions = []
    for k in lengths:

        def score(k=k, /, **kw):
            return oracle.ask(case([8, 8], **{k: 2}, **kw))

        y = score()
        if y <= 0:
            return []
        diff = [(p, y - score(**{p: 2})) for p in prices]
        nonzero = [t for t in diff if t[1]]
        if len(nonzero) != 1:
            return []
        p, w = nonzero[0]
        v = 16 * gain - y - w
        if w <= 0 or v < 0 or y <= w or score(**{p: 3}) != max(0, y - 2 * w):
            return []
        actions.append((k, p, w, v))
    if len({p for k, p, w, v in actions}) != len(prices):
        return []
    models = [
        TakeEnds(n, a, tuple(actions), split, clamp, gain)
        for split, clamp in product((False, True), repeat=2)
    ]

    def probes():
        for values in (
            (8, 1, 8),
            (1, 1, 8, 8),
            (8, 8, 1, 8),
            (2, 8, 3, 1, 7),
            (8, 1, 2, 8, 8),
            (3, 4, 1, 2, 5),
        ):
            for k in lengths:
                for w in range(2, min(4, len(values)) + 1):
                    yield case(values, **{k: w})

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class PivotTree:
    field: str
    base: int
    root: str
    op: str
    leaf: int
    weights: tuple

    def describe(self):
        return dict(topology="Cartesian tree", **asdict(self))

    def evaluate(self, x):
        a = x[self.field]

        def fold(l, r):
            top = max if self.root == "max" else min
            i = top(range(l, r), key=a.__getitem__)
            terms = []
            for j, k, (c, d, h) in ((l, i, self.weights[0]), (i + 1, r, self.weights[1])):
                if j < k:
                    root, total = fold(j, k)
                    terms.append(total + c + d * abs(i - root) + h * (k - j))
            return i, ({"sum": sum, "min": min, "max": max}[self.op](terms) if terms else 0)

        return self.leaf + fold(0, len(a))[1]

    def bounded_evaluate(self, x):
        if len(x[self.field]) < 180:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        bound = max(abs(c) + n * (abs(d) + abs(h)) for c, d, h in self.weights)
        if n >= 1 << 29 or abs(self.leaf) + n * bound >= 2 ** (30 if s.kind == "int" else 61):
            return
        yield Plan(
            "cartesian-fold",
            "O(N)",
            22 * n,
            7 * n,
            65536 + s.input_bytes() + 40 * n,
            "int64",
            ("order-preserving relabeling of the two subintervals",),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        order = "<" if self.root == "max" else ">"
        idx = "t" if self.root == "max" else "n-1-t"
        costs = [linear_cpp(row, ("1", "(long long)abs(i-j)", "(long long)width[j]")) for row in self.weights]
        combine = "left+right" if self.op == "sum" else self.op + "(left,right)"
        return f"""Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            int n=a.size();
            vector<int> pos(n),stack,l(n,-1),r(n,-1),width(n,1);
            // 区間の{"最大" if self.root == "max" else "最小"}要素を根として左右に分ける木を構築する。
            for(int i=0;i<n;++i){{
                pos[a[i]-{self.base}]=i;
                while(!stack.empty() && a[stack.back()]{order}a[i]){{
                    l[i]=stack.back();
                    stack.pop_back();
                }}
                if(!stack.empty())r[stack.back()]=i;
                stack.push_back(i);
            }}
            // 子の答えを先に求め、左右の区間からの寄与をまとめる。
            vector<long long> dp(n);
            for(int t=0;t<n;++t){{
                int i=pos[{idx}];
                long long left=0,right=0;
                if(int j=l[i];j>=0){{
                    width[i]+=width[j];
                    left=dp[j]+({costs[0]});
                }}
                if(int j=r[i];j>=0){{
                    width[i]+=width[j];
                    right=dp[j]+({costs[1]});
                }}
                dp[i]=l[i]<0?right:r[i]<0?left:{combine};
            }}
            return dp[stack.front()]+({self.leaf}LL);
        }}"""


def infer_pivot(s, oracle, seed, log):
    from linear_fit import fit_integer

    if len(s.domain.constraints) != 1 or s.domain.cases or len(s.fields) != 2:
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "permutation":
        return []
    f = rule["array"]
    n = s.fields[f]["length"]
    base = rule["base"]
    lo, hi = s.small_bounds(n)
    if s.fields[n]["min"] != 1 or lo != 1 or not 5 <= hi <= 16:
        return []

    def obj(p):
        return {n: len(p), f: [base + x for x in p]}

    def ask(p):
        return oracle.ask(obj(p))

    leaf = ask([0])
    pool = []
    for root in ("max", "min"):
        costs = []
        for side in (0, 1):
            data = []
            # Restrict one child to be empty. Compare with the same
            # subtree after removing the pivot and standardizing ranks.
            for p in ((0,), (0, 1), (1, 0), (1, 2, 0), (2, 0, 1)):
                m = len(p)
                i = p.index(m - 1 if root == "max" else 0)
                distance = i + 1 if side else m - i
                child = [x + int(root == "min") for x in p]
                top = [m if root == "max" else 0]
                full = top + child if side else child + top
                data.append(((1, distance, m), ask(full) - ask(p)))
            weights = fit_integer(data, unique=True)
            if weights is None:
                break
            costs.append(weights)
        if len(costs) == 2 and any(map(any, costs)):
            pool.extend(PivotTree(f, base, root, op, leaf, tuple(costs)) for op in ("sum", "max", "min"))

    def probes():
        for p in permutations(range(4)):
            yield obj(p)
        rng = Random(seed ^ 0xC646)
        for i in range(32):
            size = min(5 + i % 4, hi)
            yield obj(rng.sample(range(size), size))

    return identify(s, oracle, pool, probes(), log) if pool else []


@dataclass(frozen=True)
class EndPeeling:
    key: str
    backward: bool
    descending: bool
    strict: bool
    left: int
    right: int
    mod: int

    def describe(self):
        return {"topology": "interval", "operator": "endpoint comparisons", **asdict(self)}

    def evaluate(self, x):
        w = x[self.key]
        if self.backward:
            w = w[::-1]
        a = [ord(c) * (-1 if self.descending else 1) for c in w]

        @cache
        def rec(l, r):
            if l == r:
                return 1
            cost = 0
            if a[l] < a[r]:
                cost += self.right * rec(l, r - 1)
            if a[l] < a[l + 1] or (a[l] == a[l + 1] and not self.strict):
                cost += self.left * rec(l + 1, r)
            return cost % self.mod

        return rec(0, len(a) - 1)

    def plans(self, s):
        f = s.fields[self.key]
        n = s.fields[f["length"]]["max"]
        b = min(n, len(f["alphabet"]))
        if n <= 1 << 22 and self.mod == 998244353:
            yield Plan(
                "peel-convolution",
                "O(alphabet × N log N)",
                (6 * n.bit_length() + 22) * n * 2 * b,
                20 * n,
                128 * n + s.input_bytes() + 65536,
                "modint",
                ("monotone prefix", "strict comparison of endpoints", "nonzero left weight"),
            )

    def cpp(self, plan):
        cmp = "<" if self.strict else "<="
        return f"""
        #include <atcoder/convolution>
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const auto& s=x.{self.key};
            int n=s.size();
            vector<int> a;
            for(char c:s)a.push_back({"-" if self.descending else ""}int(c));
            {"reverse(a.begin(),a.end());" if self.backward else ""}
            int p=1;
            while(p<n&&a[p-1]{cmp}a[p])++p;
            const Mint c=Mint({self.right})/Mint({self.left});
            vector<Mint> inv(n+1),d;
            inv[1]=1;
            for(int i=2;i<=n;++i)inv[i]=-Mint({self.mod}/i)*inv[{self.mod}%i];
            // 区間長に応じた左側の重みを除くと、右端を伸ばす更新は累積和になる。
            // w 回分の係数は (c/(1-z))^w 。単調な範囲内では各回の初期値も加える。
            auto repeat=[&](int w,bool add){{
                int m=d.size();
                if(!m)return;
                if(w==1){{
                    Mint total=0;
                    for(int i=m-1;i>=0;--i){{
                        total+=d[i];
                        d[i]=c*total+int(add);
                    }}
                    return;
                }}
                vector<Mint> kernel(m+1);
                kernel[0]=c.pow(w);
                for(int i=1;i<=m;++i)kernel[i]=kernel[i-1]*(i+w-1)*inv[i];
                reverse(d.begin(),d.end());
                Mint last=kernel.back();
                kernel.pop_back();
                d=atcoder::convolution(d,kernel);
                d.resize(m);
                if(add){{
                    Mint offset=0,scale=c==1?Mint(0):(1-c).inv();
                    for(int i=0;i<m;++i){{
                        if(c==1)offset=i+1==m?last:kernel[i+1];
                        else offset=(offset+int(i==0)-kernel[i])*scale;
                        d[i]+=offset;
                    }}
                }}
                reverse(d.begin(),d.end());
            }};
            for(int i=0,j;i<p;i=j){{
                j=i+1;
                while(j<p&&a[j]==a[i])++j;
                repeat(j-i,true);
                d.resize(j,1);
            }}
            // 単調性が途切れた後は有効な左端の範囲が縮むだけなので、変化点ごとに更新する。
            for(int i=p,j;i<n;i=j){{
                while(!d.empty()&&a[d.size()-1]>=a[i])d.pop_back();
                if(d.empty())return 0;
                j=i+1;
                while(j<n&&a[d.size()-1]<a[j])++j;
                repeat(j-i,false);
            }}
            return (d[0]*Mint({self.left}).pow(n-1)).val();
        }}"""


def infer_end_peeling(s, oracle, seed, log):
    (n,) = s.lengths
    (key,) = s.fields.keys() - {n}
    f = s.fields[key]
    lo, hi = s.small_bounds(n)
    if (
        s.shifted
        or f["type"] != "string"
        or f.get("offset")
        or lo != 1
        or not 5 <= hi <= 16
        or not 3 <= len(f["alphabet"]) <= 26
        or not f["alphabet"].isascii()
        or s.output.get("modulus") != 998244353
    ):
        return []
    mod = s.output["modulus"]
    alphabet = sorted(f["alphabet"])
    a, b, c = alphabet[0], alphabet[len(alphabet) // 2], alphabet[-1]

    def x(w):
        return {n: len(w), key: w}

    if oracle.ask(x(a)) != 1:
        return []
    same = oracle.ask(x(a + a))
    pool = []
    for backward, descending in product((False, True), repeat=2):
        low, mid, high = (c, b, a) if descending else (a, b, c)

        def value(w, backward=backward):
            return oracle.ask(x(w[::-1] if backward else w))

        if value(high + low) != 0:
            continue
        both = value(low + high)
        if not both:
            continue
        right = value(low + high + mid) * pow(both, -1, mod) % mod
        left = (both - right) % mod
        if not left or not right or same not in (0, left):
            continue
        pool.append(EndPeeling(key, backward, descending, same == 0, left, right, mod))
    if not pool:
        return []
    rng = Random(seed)
    tests = [x("".join(w)) for w in product((a, b, c), repeat=3)]
    tests.extend(x("".join(rng.choices(alphabet, k=rng.randint(4, min(hi, 8))))) for _ in range(40))
    return identify(s, oracle, pool, tests, log)


@dataclass(frozen=True)
class OrderedSplit:
    n: str
    field: str
    backward: bool
    decreasing: bool
    strict_left: bool
    strict_right: bool

    def describe(self):
        return {"topology": "intervals", "operator": "ordered pivot subword", **asdict(self)}

    def evaluate(self, x):
        word = x[self.field]
        if self.backward:
            word = word[::-1]
        if self.decreasing:
            word = [-v for v in word]

        @cache
        def solve(l, r, a, b):
            if l >= r or a > b:
                return 0
            m = word[l]
            opt = solve(l + 1, r, a, b)
            if a <= m <= b:
                for j in range(l + 1, r + 1):
                    opt = max(
                        opt,
                        1 + solve(l + 1, j, a, m - self.strict_left) + solve(j, r, m + self.strict_right, b),
                    )
            return opt

        return solve(0, len(word), min(word), max(word))

    def bounded_evaluate(self, x):
        if x[self.n] <= 18:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        f = s.fields[self.field]["element"]
        d = min(n, f["max"] - f["min"] + 1)
        cells = (n + 1) ** 2 * d * d
        work = comb(n + 2, 3) * d * (d + 1) // 2
        if n > 1500 or cells >= 1 << 30:
            return
        yield Plan(
            "ordered-split",
            "O(N³ V²)",
            4 * work + cells,
            cells,
            4 * cells + s.input_bytes() + 65536,
            "int",
            ("only order and equality of values matter",),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            // 値を順位に置き換える。同じ値の要素は同じ順位を持つ。
            auto values=x.{self.field};
            ranges::sort(values);
            values.erase(unique(values.begin(),values.end()),values.end());
            int n=x.{self.n},d=values.size();
            vector<int> rank;
            for(auto v:x.{self.field}){{
                int p=lower_bound(values.begin(),values.end(),v)-values.begin();
                rank.push_back({"d-1-p" if self.decreasing else "p"});
            }}
            {"ranges::reverse(rank);" if self.backward else ""}
            // [l,r) から、使える値の範囲を [a,b] に制限して選ぶ。
            vector<int> dp((n+1)*(n+1)*d*d);
            auto id=[&](int l,int r,int a,int b){{return ((l*(n+1)+r)*d+a)*d+b;}};
            for(int l=n-1;l>=0;l--)for(int r=l+1;r<=n;r++){{
                int p=rank[l],u=p-{int(self.strict_left)},v=p+{int(self.strict_right)};
                for(int a=0;a<d;a++)for(int b=a;b<d;b++){{
                    int best=dp[id(l+1,r,a,b)];
                    // 先頭を残す場合、前後のグループの境目を全て試す。
                    if(a<=p&&p<=b)for(int j=l+1;j<=r;j++){{
                        int left=a<=u?dp[id(l+1,j,a,u)]:0;
                        int right=v<=b?dp[id(j,r,v,b)]:0;
                        best=max(best,1+left+right);
                    }}
                    dp[id(l,r,a,b)]=best;
                }}
            }}
            return dp[id(0,n,0,d-1)];
        }}
        """


def infer_ordered_split(s, oracle, seed, log):
    if s.shifted or s.domain.constraints or s.domain.cases or len(s.fields) != 2:
        return []
    cols = columns(s)
    if len(cols) != 1 or cols[0].attr:
        return []
    a = cols[0].array
    (n,) = s.lengths
    low, high = s.small_bounds(n)
    start, end = s.small_bounds(a + "[$i]")
    if s.fields[n]["min"] != 1 or low != 1 or not 5 <= high <= 14 or end - start < 2:
        return []

    def case(word):
        return {n: len(word), a: [start + t for t in word]}

    # Ordered triples detect the forbidden relative orders. Repeated
    # coordinates decide on which side an equality is allowed.
    if oracle.ask(case([0])) != 1 or oracle.ask(case([1, 0])) != 2:
        return []
    models = [OrderedSplit(n, a, *p) for p in product((False, True), repeat=4)]
    patterns = [case(p) for p in permutations(range(3))]
    if all(oracle.ask(x) == 3 for x in patterns):
        return []
    probes = patterns + [case(p) for k in (2, 3) for p in product(range(3), repeat=k)]
    rng = Random(seed)
    probes.extend(case(rng.choices(range(3), k=rng.randint(4, high))) for _ in range(40))
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class IntervalImage:
    size: str
    array: str
    left: str
    right: str
    parameter: str
    slope: int
    bias: int
    mod: int

    def describe(self):
        return {"topology": "interval", "operator": "extremum image", **asdict(self)}

    def evaluate(self, x):
        n = x[self.size]
        intervals = [range(e[self.left] - 1, e[self.right]) for e in x[self.array]]
        images = set()
        for p in permutations(range(n)):
            images.add(tuple(max(z, key=p.__getitem__) for z in intervals))
        w = x.get(self.parameter, 0) * self.slope + self.bias
        return sum(pow(w, len(set(t)), self.mod) for t in images) % self.mod

    def bounded_evaluate(self, x):
        if x[self.size] <= 7 and len(x[self.array]) <= 20:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        m = s.fields[s.fields[self.array]["length"]]["max"]
        yield Plan(
            "interval-image",
            "O(N³ + M)",
            2 * n**3 + 6 * m,
            2 * (n + 1) ** 2 + m,
            s.input_bytes() + 12 * (n + 1) ** 2 + 128 * n + 8 * m + 65536,
            "modint",
            ("one common priority order", "independent weights per distinct chosen position"),
        )

    def cpp(self, plan):
        weight = f"Mint(x.{self.parameter})*{self.slope}+{self.bias}" if self.parameter else str(self.bias)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.size};
            Mint weight={weight};
            vector<vector<int>> ends(n);
            for(auto [l,r]:x.{self.array})ends[l-1].push_back(r-1);
            vector<int> first(n,n);
            vector total(n+1,vector<Mint>(n+1)),ways=total;
            total[n][n]=1;
            for(int l=n-1;l>=0;l--){{
                for(int r:ends[l])first[r]=l;
                total[l][l]=ways[l][l]=1;
                for(int r=l+1;r<=n;r++){{
                    // 全体の最大位置にできるもののうち、最も左の位置 i で分ける。
                    ways[r][r]=0;
                    int start=n;
                    for(int i=r-1;i>=l;i--){{
                        start=min(start,first[i]);
                        // i を含む区間に覆われない左側の位置は、最大位置の候補にしない。
                        Mint left=ways[i][min(i,start)];
                        if(start<=i)left*=weight;
                        ways[r][i]=ways[r][i+1]+left*total[i+1][r];
                    }}
                    total[l][r]=ways[r][l];
                }}
            }}
            return total[0][n].val();
        }}"""


def infer_interval_image(s, oracle, seed, log, cols):
    if (
        len(cols) != 2
        or len(s.fields) not in (3, 4)
        or s.domain.cases
        or s.shifted
        or s.missing is not None
        or len(s.domain.constraints) != 2
        or any(not t.attr or t.minimum != 1 for t in cols)
    ):
        return []
    (m,) = s.lengths
    key = cols[0].array
    if cols[1].array != key:
        return []
    l, r = (c.attr for c in cols)
    prefix = key + "[*]."
    if not all(t["kind"] == "bound" and "coeff" not in t for t in s.domain.constraints):
        return []
    links = {t["left"]: t["right"] for t in s.domain.constraints}
    if links.get(prefix + l) != prefix + r:
        return []
    n = links.get(prefix + r)
    if not n or n == m or n not in s.fields or s.fields[n]["type"] != "int":
        return []
    k = next(iter(s.fields.keys() - {m, key, n}), "")
    if k and s.fields[k]["type"] not in ("int", "int64"):
        return []
    low, high = s.small_bounds(n)
    a, b = s.small_bounds(m)
    start, end = s.small_bounds(k) if k else (0, 0)
    mod = s.output["modulus"]
    if (
        not 1 <= s.fields[n]["min"] <= low <= 2
        or not 4 <= high <= 8
        or a != 1
        or b < 3
        or not 2 <= mod < 2**31
        or any(
            s.small_bounds(key + "[$i]." + f)[0] != 1 or s.small_bounds(key + "[$i]." + f)[1] < high
            for f in (l, r)
        )
    ):
        return []

    def obj(size, pairs, v=start):
        x = {n: size, m: len(pairs), key: [{l: i, r: j} for i, j in pairs]}
        if k:
            x[k] = v
        return x

    def weight(t):
        return oracle.ask(obj(2, [(1, 1)], t))

    w = weight(start)
    slope = (weight(start + 1) - w) % mod if end > start else 0
    if not (w or slope) or k and not slope:
        return []
    model = IntervalImage(n, key, l, r, k, slope, (w - start * slope) % mod, mod)

    def probes():
        for t in sorted({start, end}, reverse=True):
            for pair in ((1, 2), (1, 3), (2, 3), (1, 1), (2, 2), (3, 4), (2, 4)):
                for other in ((1, 2), (1, 4), (2, 3), (1, 1)):
                    yield obj(4, [pair, other], t)
        yield from samples(s, seed, 20)

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class IntervalPeeling:
    """Count words reducible by erasing monochromatic intervals."""

    n: str
    alphabet: str
    array: str
    left: str
    right: str
    total: tuple
    same: tuple
    mod: int

    def describe(self):
        return dict(topology="intervals", operator="monochromatic erasure", **asdict(self))

    def evaluate(self, x):
        # Enumerate equality patterns, independently of the gap DP.
        t = (self.total[0] + self.total[1] * x[self.alphabet]) % self.mod
        s = (self.same[0] + self.same[1] * x[self.alphabet]) % self.mod
        intervals = [((1 << e[self.right]) - 1) ^ ((1 << (e[self.left] - 1)) - 1) for e in x[self.array]]
        n = x[self.n]

        def visit(i, classes):
            if i == n:
                mask = (1 << n) - 1
                while mask:
                    prev = mask
                    for q in intervals:
                        if any(not mask & q & ~c for c in classes):
                            mask &= ~q
                    if prev == mask:
                        return 0
                return 1
            v = (t - len(classes) * s) * visit(i + 1, classes + [1 << i])
            for j in range(len(classes)):
                classes[j] |= 1 << i
                v += s * visit(i + 1, classes)
                classes[j] ^= 1 << i
            return v % self.mod

        return visit(0, [])

    def bounded_evaluate(self, x):
        if x[self.n] <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        m = s.fields[s.fields[self.array]["length"]]["max"]
        if n <= 600 and m < 1 << 29:
            yield Plan(
                "interval-peeling",
                "O(N³ + M)",
                5 * (n + 2) ** 3 + 2 * m,
                6 * (n + 2) ** 2,
                36 * (n + 2) ** 2 + 65536 + s.input_bytes(),
                "modint",
                ("erasures only depend on equality of remaining symbols",),
            )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        def expr(c):
            return f"Mint({c[0]})+Mint({c[1]})*x.{self.alphabet}"

        return Template(Path(__file__).with_name("interval_peeling.cpp.in").read_text()).substitute(
            n=self.n,
            mod=self.mod,
            array=self.array,
            left=self.left,
            right=self.right,
            total=expr(self.total),
            same=expr(self.same),
        )


def infer_peeling(s, oracle, seed, log):
    from linear_fit import solve_mod
    from series_product import prime

    rule = next((r for r in s.domain.constraints if r["kind"] == "cover"), None)
    if not rule or len(s.fields) != 4:
        return []
    n, key, l, r = (rule[k] for k in ("size", "array", "left", "right"))
    f = s.fields[key]
    m = f["length"]
    (alphabet,) = s.fields.keys() - {n, m, key}
    p = s.output["modulus"]
    lo, hi = s.small_bounds(n)
    if (
        lo != 1
        or not 4 <= hi <= 7
        or set(f["element"]["fields"]) != {l, r}
        or s.fields[alphabet]["type"] not in ("int", "int64")
        or p >= 1 << 31
        or not prime(p)
    ):
        return []
    start, end = s.small_bounds(alphabet)
    total, same = [], []

    def point(v, size, items):
        return {n: size, m: len(items), alphabet: v, key: [{l: a, r: b} for a, b in items]}

    def valid(x):
        return valid_probe(s, x)

    for v in range(start, min(end + 1, start + 4)):
        one = point(v, 1, [(1, 1)])
        pair = point(v, 2, [(1, 2)])
        if not valid(one) or not valid(pair):
            continue
        t = oracle.ask(one)
        total.append([1, v % p, t])
        if t:
            same.append([1, v % p, oracle.ask(pair) * pow(t, -1, p) % p])
    a = solve_mod(total, p)
    b = solve_mod(same, p)
    if not a or not b or a == b or not any(b):
        return []
    model = IntervalPeeling(n, alphabet, key, l, r, tuple(a), tuple(b), p)

    def probes():
        for v in range(start, min(end + 1, start + 4)):
            for intervals in ([(1, 3), (2, 4)], [(1, 4), (2, 3)], [(1, 2), (3, 4)], [(1, 2), (2, 3), (3, 4)]):
                x = point(v, 4, intervals)
                if valid(x):
                    yield x
        yield from samples(s, seed)

    return identify(s, oracle, [model], probes(), log)


@cache
def level_boxes(n):
    """Enumerate small partitions and the levels adjacent to each merge."""

    def pairs(d):
        return d * (d - 1) // 2

    result = set()

    def partition(left, parts, start):
        if not left:
            z = sum(map(pairs, parts))
            for i, a in enumerate(parts):
                for b in parts[:i]:
                    result.add((z, z + a * b))
        for d in range(start, left + 1):
            partition(left - d, parts + [d], d)

    partition(n, [], 1)
    return sorted(result)


@dataclass(frozen=True)
class MergeLevels:
    size: str
    field: str
    forward: bool
    mark: int
    unit: int

    def describe(self):
        return dict(operator="partition levels and adjacent exchanges", **asdict(self))

    def evaluate(self, x):
        bits = x[self.field][:: 1 if self.forward else -1]
        before = []
        count = 0
        for b in bits:
            if b == self.mark:
                count += 1
            else:
                before.append(count)
        return self.unit * min(
            sum(max(0, u - a) for u in before[: b - count])
            for a, b in level_boxes(x[self.size])
            if a <= count <= b
        )

    def bounded_evaluate(self, x):
        if x[self.size] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        length = n * (n - 1) // 2
        total = min(
            length * (s.domain.cases or {}).get("max", 1), s.domain.string_total.get(self.field, 1 << 60)
        )
        # sum_{d=2..n} floor(d²/4) <= n(n+1)(2n+1)/24.
        if n > 2000 or self.unit * length**2 >= 1 << (31 if s.kind == "int" else 62):
            return
        yield Plan(
            "merge-levels",
            "O(N³)",
            4 * n**3 // 3 + total * (2 * n + 54),
            5 * length,
            s.input_bytes() + 40 * length + 65536,
            "int64",
            ("pair cardinalities", "one component merge at a time", "uniform adjacent exchanges"),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        return Template(Path(__file__).with_name("merge_levels.cpp.in").read_text()).substitute(
            asdict(self), index="i" if self.forward else "len-1-i"
        )


def infer_merge_levels(s, oracle, seed, log):
    if (
        len(s.fields) != 2
        or s.kind not in ("int", "int64")
        or any(r["kind"] != "string_total" for r in s.domain.constraints)
    ):
        return []
    (n, _), (b, spec) = s.fields.items()
    if spec.get("pair_shift") != 0 or s.missing is not None:
        return []
    item = spec["element"]
    if item["min"] != 0 or item["max"] != 1 or s.small_bounds(b + "[$i]") != (0, 1):
        return []
    lo, hi = s.small_bounds(n)
    if lo > 3 or not 4 <= hi <= 8:
        return []
    models = []
    for forward, mark in product((True, False), (1, 0)):
        # On three vertices the attainable levels are 0,1,3. Crossing
        # the missing level exposes the two polarities and the unit cost.
        bits = [mark, mark, 1 - mark]
        value = oracle.ask({n: 3, b: bits if forward else bits[::-1]})
        if value > 0:
            models.append(MergeLevels(n, b, forward, mark, value))

    def probes():
        for row in product((0, 1), repeat=6):
            yield {n: 4, b: list(row)}
        rng = Random(seed)
        for t in range(20):
            yield s.draw(rng, t)

    return identify(s, oracle, models, probes(), log, audit=64)
