"""Learn a binary decomposition, its pivot guard and the mixing of the two children."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import permutations, product
from math import comb
from random import Random

from choices import columns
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
                "interval-direct", "O(N³ (M+1))", cells + (3 + m) * ops, cells, 4 * cells + 128 * n, "modint"
            )
        yield Plan(
            "interval-product", "O(N³ + M)", cells + 5 * ops + 3 * m, cells, 4 * cells + 128 * n, "modint"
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
