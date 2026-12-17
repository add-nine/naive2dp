"""Learn a binary decomposition, its pivot guard and the mixing of the two children."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import permutations, product
from math import comb
from random import Random

from choices import columns
from contract import cpp_char
from identify import identify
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

    def describe(self):
        return {
            "topology": "interval split",
            "operator": "shuffle" if self.shuffle else "product",
            **asdict(self),
        }

    def evaluate(self, x):
        a = x[self.field]
        n = x[self.length]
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
                if self.guard:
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
                ans += ways * count(left_start, left_end) * count(i + 1, r)
            return ans % self.mod

        return count(start, n)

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
            "O(N³ + M)",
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
        left = "dp[l][i]" if self.guard else "dp[l+1][i+1]"
        factor = "*ways[r-l-1][i-l]" if self.shuffle else ""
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


def infer_split(schema, oracle, seed, log):
    if schema.kind in ("int", "int64"):
        return infer_erasures(schema, oracle, log)
    if schema.kind != "modular" or len(schema.lengths) != 1:
        return []
    mod = schema.output["modulus"]
    cols = columns(schema)
    rules = schema.domain.constraints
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

    def describe(self):
        return dict(topology="weighted reductions", **asdict(self))

    def evaluate(self, x):
        s = x[self.field]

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

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        if n * max(v for _, v in self.rules) >= 2 ** (31 if schema.kind == "int" else 63):
            return
        cells = 2 * (n + 1) ** 2
        yield Plan(
            "interval-reduction",
            "O(N³ × rules)",
            (6 + len(self.rules)) * comb(n + 2, 3),
            cells,
            8 * cells + 128 * (n + 1),
        )

    def cpp(self, plan):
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

    if s.kind not in ("int", "int64") or len(s.fields) != 2 or s.domain.constraints:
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
        if not rules or len(rules) > 12:
            return []
        model = Erasures(name, tuple(rules))
        if not matches_observations(s, model, oracle):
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
