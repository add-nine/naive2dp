"""Count recursive decompositions of sets contiguous in several orders."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify, valid_probe
from indexed import Plan


def inverse(order):
    rank = [0] * len(order)
    for i, j in enumerate(order):
        rank[j] = i
    return rank


@dataclass(frozen=True)
class CommonIntervals:
    height: str
    width: str
    matrix: str
    base: int
    modulus: int
    ranks: bool
    circular: bool
    rule: str

    def describe(self):
        return dict(topology="common intervals", operator="split", **asdict(self))

    def evaluate(self, x):
        orders = []
        for row in x[self.matrix]:
            order = [v - self.base for v in row]
            if self.ranks:
                order = inverse(order)
            if self.circular:
                cut = order.index(0)
                order = order[cut + 1 :] + order[:cut]
            orders.append(order)
        first = orders[0]
        n = len(first)
        others = [{v: i for i, v in enumerate(row)} for row in orders[1:]]

        # Use sets of positions here. The generated code maintains their spans.
        def allowed(l, r):
            for rank in others:
                subset = [rank[v] for v in first[l:r]]
                if max(subset) - min(subset) + 1 != len(subset):
                    return False
            return True

        tree, forest = {}, {(i, i): 1 for i in range(n + 1)}
        for size in range(1, n + 1):
            for l in range(n - size + 1):
                r = l + size
                t = 0
                if allowed(l, r):
                    if self.rule == "binary":
                        t = int(size == 1) + sum(tree[l, k] * tree[k, r] for k in range(l + 1, r))
                    else:
                        t = sum(forest[l, k] * forest[k + 1, r] for k in range(l, r))
                tree[l, r] = t % self.modulus
                if self.rule != "binary":
                    forest[l, r] = sum(tree[l, k] * forest[k, r] for k in range(l + 1, r + 1)) % self.modulus
        return forest[0, n] if self.rule == "forest" else tree.get((0, n), 0)

    def bounded_evaluate(self, x):
        if x[self.width] ** 3 * x[self.height] <= 500000:
            return self.evaluate(x)

    def plans(self, s):
        n, m = s.fields[self.width]["max"], s.fields[self.height]["max"]
        yield Plan(
            "common-intervals",
            "O(MN² + N³)",
            (m * n * n * 2 + n**3 + 20 * m * n) * (s.domain.cases or {}).get("max", 1),
            2 * (n + 1) ** 2,
            s.input_bytes() + 10 * (n + 1) ** 2 + 65536,
            "modint",
            (
                "one common linear order after choosing an optional circular origin",
                "every block must be contiguous in every order",
            ),
        )

    def cpp(self, plan):
        convert = "order[row[i]-BASE]=i;" if self.ranks else "order[i]=row[i]-BASE;"
        cut = (
            ""
            if not self.circular
            else """
            // 基準点を先頭に回し、残りの点の順序を取り出す。
            rotate(order.begin(), find(order.begin(),order.end(),0), order.end());
            order.erase(order.begin());
        """
        )
        binary = self.rule == "binary"
        extra = (
            ""
            if binary
            else """
            vector forest(n+1,vector<Mint>(n+1));
            for(int i=0;i<=n;++i)forest[i][i]=1;
        """
        )
        split = (
            """
            // 左右の二つの区間を結合する。
            if(!ok[l][r])continue;
            if(len==1)tree[l][r]=1;
            for(int k=l+1;k<r;++k)tree[l][r]+=tree[l][k]*tree[k][r];
        """
            if binary
            else """
            // 根の位置 k を選んで左右に森を配置する。
            if(ok[l][r]){
                for(int k=l;k<r;++k) tree[l][r]+=forest[l][k]*forest[k+1][r];
            }
            // 森の先頭の木が占める区間 [l, k) を決める。
            for(int k=l+1;k<=r;++k)forest[l][r]+=tree[l][k]*forest[k][r];
        """
        )
        result = "forest" if self.rule == "forest" else "tree"
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.modulus}>;
        Answer solve(const Input& x){{
            int m=x.{self.width};
            auto read_order=[&](const auto& row){{
                vector<int> order(m);
                for(int i=0;i<m;++i) {convert.replace("BASE", str(self.base))}
                {cut}
                return order;
            }};
            const auto& rows=x.{self.matrix};
            auto first=read_order(rows.front());
            int n=first.size();
            vector ok(n+1,vector<char>(n+1,true));
            // 相異なる位置の最大値と最小値の差から、連続性を判定する。
            for(int a=1;a<int(rows.size());++a){{
                auto order=read_order(rows[a]);
                vector<int> pos(m);
                for(int i=0;i<n;++i)pos[order[i]]=i;
                for(int l=0;l<n;++l){{
                    int low=n,high=-1;
                    for(int r=l;r<n;++r){{
                        low=min(low,pos[first[r]]);
                        high=max(high,pos[first[r]]);
                        if(high-low!=r-l) ok[l][r+1]=false;
                    }}
                }}
            }}
            vector tree(n+1,vector<Mint>(n+1));
            {extra}
            for(int len=1;len<=n;++len)for(int l=0;l+len<=n;++l){{
                int r=l+len;
                {split}
            }}
            return {result}[0][n].val();
        }}
        """


def infer_intervals(s, oracle, seed, log):
    rules = [r for r in s.domain.constraints if r["kind"] == "permutation_rows"]
    if len(rules) != 1 or len(s.fields) != 3 or s.kind != "modular":
        return []
    key, base = rules[0]["array"], rules[0]["base"]
    h = s.fields[key]["length"]
    w = s.fields[key]["element"]["length"]
    if h == w or s.small_bounds(w)[1] < 4:
        return []
    models = [
        CommonIntervals(h, w, key, base, s.output["modulus"], r, c, t)
        for r, c, t in product((False, True), (False, True), ("tree", "forest", "binary"))
    ]

    def probes():
        rng = Random(seed)
        a, b = s.small_bounds(h)
        l, r = s.small_bounds(w)
        for i in range(48):
            m = rng.randint(max(2, a), min(6, b)) if max(2, a) <= min(6, b) else a
            n = min(r, max(l, 4 + i % 3))
            if n > 12 or m > 24:
                return
            row = list(range(base, base + n))
            if i % 3:
                rng.shuffle(row)
            rows = [row.copy() for _ in range(m)]
            if i % 4 == 1:
                rows[-1] = row[1:] + row[:1]
            elif i % 4 == 2:
                j = rng.randrange(n - 1)
                rows[-1][j], rows[-1][j + 1] = row[j + 1], row[j]
            elif i % 4 == 3:
                for entry in rows[1:]:
                    rng.shuffle(entry)
            x = {h: m, w: n, key: rows}
            if valid_probe(s, x):
                yield x

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class CutUnion:
    order: str
    n: str
    base: int
    mod: int
    axes: tuple
    overlap: int
    link: int

    def describe(self):
        return dict(topology="oriented orders", operator="chains of prefix cuts", **asdict(self))

    def evaluate(self, x):
        from functools import cache

        points = x[self.order]
        p = self.mod

        @cache
        def count(s):
            if len(s) == 1:
                return 1
            cuts = {}
            for axis in self.axes:
                row = sorted(s, key=lambda i: i if axis < 2 else points[i], reverse=bool(axis % 2))
                for j in range(1, len(s)):
                    t = frozenset(row[:j])
                    cuts[t] = self.overlap if t in cuts else 1
            end = {}
            for t in sorted(cuts, key=len):
                pairs = sum(a * count(t - u) for u, a in end.items() if u < t)
                end[t] = cuts[t] * (count(t) + self.link * pairs) % p
            return sum(a * count(s - t) for t, a in end.items()) % p

        return count(frozenset(range(len(points))))

    def bounded_evaluate(self, x):
        if x[self.n] <= 11:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n > 32:
            return
        # A nonempty intersection of strips has a unique tight x-range.
        # Within a range of m points the y-interval must include both ends,
        # so at most floor(m²/4) distinct subsets occur.
        cells = n
        work = 0
        r = len(self.axes)
        for m in range(2, n + 1):
            blocks = (n - m + 1) * (m * m // 4)
            cells += blocks
            work += blocks * (3 * (r * m) ** 2 + 12 * r * n)
        yield Plan(
            "cut-union",
            "O(N⁶)",
            work,
            cells,
            96 * cells + 4096 * n + 65536,
            "modint",
            (
                "recursively split by ordered axes",
                "overlap weights constant for duplicate cuts and successive cuts",
            ),
        )

    def cpp(self, plan):
        axes = ", ".join(map(str, self.axes))
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            vector<vector<int>> order(4,vector<int>(n));
            for(int i=0;i<n;++i){{
                order[0][i]=order[1][n-1-i]=i;
                int j=x.{self.order}[i]-{self.base};
                order[2][j]=order[3][n-1-j]=i;
            }}
            struct Cut{{unsigned mask;Mint weight,ways;}};
            unordered_map<unsigned,Mint> memo;
            auto count=[&](auto&& self,unsigned s)->Mint{{
                if(has_single_bit(s))return 1;
                if(auto it=memo.find(s);it!=memo.end())return it->second;
                // 各軸で先頭に置ける集合を求め、同じ分割をまとめる。
                vector<Cut> cuts;
                for(int axis:{{{axes}}}){{
                    unsigned prefix=0;
                    for(int i:order[axis])if(s>>i&1){{
                        prefix|=1u<<i;
                        if(prefix==s)break;
                        auto it=ranges::find(cuts,prefix,&Cut::mask);
                        if(it==cuts.end())cuts.push_back({{prefix,1,0}});
                        else it->weight={self.overlap};
                    }}
                }}
                ranges::sort(cuts,{{}},&Cut::mask);
                Mint ans=0;
                // 同時に成立する分割の先頭集合は包含関係で並ぶ。直前との差集合だけを再帰する。
                for(auto& [a,w,y]:cuts){{
                    y=self(self,a);
                    if constexpr({self.link}!=0){{
                        Mint prior=0;
                        for(auto& b:cuts){{
                            if(b.mask>=a)break;
                            if((a&b.mask)==b.mask)prior+=b.ways*self(self,a^b.mask);
                        }}
                        y+={self.link}*prior;
                    }}
                    y*=w;
                    ans+=y*self(self,s^a);
                }}
                return memo[s]=ans;
            }};
            return count(count,(unsigned)((1ULL<<n)-1)).val();
        }}"""


def infer_cut_union(s, oracle, seed, log):
    from dataclasses import replace
    from itertools import permutations

    from linear_fit import solve_mod
    from series_product import prime

    if (
        s.kind != "modular"
        or s.domain.cases
        or len(s.fields) != 2
        or s.missing is not None
        or len(s.domain.constraints) != 1
        or s.domain.constraints[0]["kind"] != "permutation"
    ):
        return []
    rule = s.domain.constraints[0]
    key = rule["array"]
    n = s.fields[key]["length"]
    base = rule["base"]
    p = s.output["modulus"]
    low, hi = s.small_bounds(n)
    if low != 1 or not 5 <= hi <= 11 or p <= 7 or not prime(p):
        return []

    def obj(row):
        return {n: len(row), key: [v + base for v in row]}

    if oracle.ask(obj((0,))) != 1:
        return []
    pairs = [obj((0, 1)), obj((1, 0))]
    triples = [obj(row) for row in permutations(range(3))]
    models = []
    # Reversing both axes reverses the output and preserves its count.
    for mask in range(1, 16):
        reverse = ((mask & 5) << 1) | ((mask & 10) >> 1)
        if mask > reverse or mask < 4 or mask % 4 == 0:
            continue
        axes = tuple(j for j in range(4) if mask >> j & 1)
        trial = CutUnion(key, n, base, p, axes, 0, 0)
        for xs, name in ((pairs, "overlap"), (triples, "link")):
            # Two points can exhibit a repeated cut. Three points can
            # additionally exhibit one proper nesting, still linear.
            raised = replace(trial, **{name: 1})
            rows = []
            for x in xs:
                y = trial.evaluate(x)
                rows.append([raised.evaluate(x) - y, oracle.ask(x) - y])
            coeff = solve_mod(rows, p)
            if not coeff:
                break
            c = coeff[0]
            trial = replace(trial, **{name: c if c < p // 2 else c - p})
        else:
            models.append(trial)
    rng = Random(seed)

    def probes():
        for m in (4, 5, min(hi, 6)):
            for _ in range(10):
                yield obj(rng.sample(range(m), m))

    return identify(s, oracle, models, probes(), log)
