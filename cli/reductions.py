"""Search for a reduction order using subset, coordinate and interval structure."""

from dataclasses import asdict, dataclass
from itertools import permutations, product
from math import comb, isqrt

from indexed import Plan


@dataclass(frozen=True)
class Partition:
    key: str
    length: str
    op: str
    upper: bool

    def describe(self):
        return {"topology": "subset", "operator": "partition", "kernel": "pair-sum", **asdict(self)}

    def evaluate(self, x):
        # Place the next element into an existing block or start a new block.
        matrix = x[self.key]
        n = len(matrix)
        blocks = []
        combine = max if self.op == "max" else min

        def visit(i):
            if i == n:
                return 0
            blocks.append([i])
            ans = visit(i + 1)
            blocks.pop()
            for block in blocks:
                cost = sum(matrix[j][i] if self.upper else matrix[i][j] for j in block)
                block.append(i)
                ans = combine(ans, cost + visit(i + 1))
                block.pop()
            return ans

        return visit(0)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        item = schema.fields[self.key]["element"]
        top = max(abs(item["min"]), abs(item["max"])) * comb(n, 2)
        if n <= 20 and top < 1 << (31 if schema.kind == "int" else 63):
            yield Plan("anchored-partition", "O(3^N)", 3**n + n * (1 << n), 2 << n, 16 << n)

    def cpp(self, plan):
        return f"""Answer solve(const Input& x){{
            // 先頭の要素を一つ外し、同じ組に入る相手の寄与を足す。
            unsigned size=1u<<x.{self.length};
            vector<long long> weight(size),best(size);
            for(unsigned s=1;s<size;++s){{
                int i=countr_zero(s);
                unsigned rest=s&(s-1);
                weight[s]=weight[rest];
                for(unsigned bits=rest;bits;bits&=bits-1){{
                    int j=countr_zero(bits);
                    weight[s]+=x.{self.key}{"[i][j]" if self.upper else "[j][i]"};
                }}
                // 先頭を含む組を固定すると、分割順の重複がなくなる。
                best[s]=weight[s];
                for(unsigned t=rest;t;t=(t-1)&rest)
                    best[s]={self.op}(best[s],best[t]+weight[s^t]);
            }}
            return best.back();
        }}"""


@dataclass(frozen=True)
class GuardedShift:
    key: str
    length: str
    delta: str
    cap: str
    score: str
    reorder: bool

    def describe(self):
        return {"topology": "scan", "operator": "guarded-shift", "algebra": "max-plus", **asdict(self)}

    def evaluate(self, x):
        # Keep the best score per subset. The guard is checked before the shift.
        rows = x[self.key]
        scores = {0: 0}
        for mask in range(1 << len(rows)):
            if mask not in scores:
                continue
            s = sum(r[self.delta] for i, r in enumerate(rows) if mask >> i & 1)
            for i, r in enumerate(rows):
                if mask >> i & 1 or s > r[self.cap] or not self.reorder and mask >> i:
                    continue
                k = mask | 1 << i
                scores[k] = max(scores.get(k, 0), scores[mask] + r[self.score])
        return max(scores.values())

    def plans(self, schema):
        cols = schema.fields[self.key]["element"]["fields"]
        n = schema.fields[self.length]["max"]
        w = cols[self.delta]["max"] + cols[self.cap]["max"] + 1
        top = n * max(abs(cols[self.score][s]) for s in ("min", "max"))
        if w < 2**31 and top < 1 << (31 if schema.kind == "int" else 63):
            yield Plan(
                "deadline-shift" if self.reorder else "guarded-shift",
                "O(N (K+log N))",
                n * (w + n.bit_length()),
                w + 3 * n,
                8 * w + 32 * n,
            )

    def cpp(self, plan):
        sort = "sort(rows.begin(),rows.end());" if self.reorder else ""
        return f"""Answer solve(const Input& x){{
            vector<tuple<int,int,long long>> rows;
            int width=0;
            for(const auto& item:x.{self.key}){{
                int w=item.{self.delta},limit=item.{self.cap}+w;
                rows.emplace_back(limit,w,item.{self.score});
                width=max(width,limit);
            }}
            {"// 更新後の上限が小さいものを先に処理する。" if self.reorder else ""}
            {sort}
            // 遷移前の添字が上限以内のときだけ選べる。
            vector<long long> best(width+1,-1);
            best[0]=0;
            for(auto [limit,w,score]:rows)
                for(int j=limit;j>=w;--j)if(best[j-w]>=0)
                    best[j]=max(best[j],best[j-w]+score);
            return *max_element(best.begin(),best.end());
        }}"""


@dataclass(frozen=True)
class Cover:
    key: str
    length: str
    end: str
    left: str
    right: str
    score: str
    op: str

    def describe(self):
        return {
            "topology": "scan",
            "summary": "last selected position",
            "operator": "range-add",
            **asdict(self),
        }

    def evaluate(self, x):
        n = x[self.end]
        entries = [(max(1, r[self.left]), min(n, r[self.right]), r[self.score]) for r in x[self.key]]
        choose = max if self.op == "max" else min
        return choose(
            sum(v for l, r, v in entries if l <= r and (mask >> (l - 1)) & ((1 << (r - l + 1)) - 1))
            for mask in range(1 << n)
        )

    def plans(self, schema):
        n = schema.fields[self.end]["max"]
        m = schema.fields[self.length]["max"]
        spec = schema.fields[self.key]["element"]["fields"][self.score]
        if n < 1 << 27 and m * max(abs(spec["min"]), abs(spec["max"])) < 1 << (
            31 if schema.kind == "int" else 61
        ):
            yield Plan(
                "range-add-optimum",
                "O((N+M) log(N+1))",
                6 * (n + m) * (n + 1).bit_length(),
                10 * n + 2 * m,
                128 * n + 24 * m,
            )

    def cpp(self, plan):
        identity = "-(1LL<<62)" if self.op == "max" else "(1LL<<62)"
        return f"""#include <atcoder/lazysegtree>
        Answer solve(const Input& x){{
            using V=long long;
            auto op=[](V a,V b){{return {self.op}(a,b);}};
            auto empty=[](){{return {identity};}};
            auto zero=[](){{return 0LL;}};
            auto add=[](V a,V b){{return a+b;}};
            auto apply=[](V f,V value){{return value=={identity}?value:f+value;}};
            const int n=x.{self.end};
            vector<vector<pair<int,V>>> ends(n+1);
            for(const auto& row:x.{self.key}){{
                auto l=max<V>(1,row.{self.left}),r=min<V>(n,row.{self.right});
                if(l<=r)ends[r].emplace_back(l,row.{self.score});
            }}
            // 最後に選んだ位置ごとの最適値を保持する。0 は一つも選ばない場合。
            atcoder::lazy_segtree<V,op,empty,V,apply,add,zero> dp(n+1);
            dp.set(0,0);
            for(int i=1;i<=n;++i){{
                dp.set(i,dp.all_prod());
                // 右端が i の各区間について、選択位置を含む場合だけ一度加点する。
                for(auto [l,v]:ends[i])dp.apply(l,i+1,v);
            }}
            return dp.all_prod();
        }}
        """


@dataclass(frozen=True)
class SparseLattice:
    key: str
    length: str
    height: str
    width: str
    row: str
    col: str
    base: int
    mod: int

    def describe(self):
        return {
            "topology": "grid",
            "preprocessing": "coordinate order",
            "operator": "first forbidden visit",
            **asdict(self),
        }

    def evaluate(self, x):
        blocked = {(r[self.row] - self.base, r[self.col] - self.base) for r in x[self.key]}
        dp = {}
        for i in range(x[self.height]):
            for j in range(x[self.width]):
                if (i, j) not in blocked:
                    dp[i, j] = (int(i == j == 0) + dp.get((i - 1, j), 0) + dp.get((i, j - 1), 0)) % self.mod
        return dp.get((x[self.height] - 1, x[self.width] - 1), 0)

    def plans(self, schema):
        count = schema.fields[self.length]["max"] + 1
        size = schema.fields[self.height]["max"] + schema.fields[self.width]["max"]
        if size < self.mod and not any(self.mod % d == 0 for d in range(2, isqrt(self.mod) + 1)):
            yield Plan(
                "sparse-lattice",
                "O(H+W+N²)",
                size * 4 + count**2 * 4,
                2 * size + 3 * count,
                16 * size + 24 * count,
            )

    def cpp(self, plan):
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int h=x.{self.height},w=x.{self.width};
            vector<pair<int,int>> cells;
            for(const auto& p:x.{self.key}){{
                long long i=p.{self.row},j=p.{self.col};
                if(i<{self.base}||j<{self.base}||i>=h+{self.base}||j>=w+{self.base})continue;
                cells.emplace_back(i-{self.base},j-{self.base});
            }}
            sort(cells.begin(),cells.end());
            cells.erase(unique(cells.begin(),cells.end()),cells.end());
            if(!cells.empty()&&cells.back()==pair(h-1,w-1))return 0;
            cells.emplace_back(h-1,w-1);
            vector<Mint> fac(h+w),inv(h+w);
            fac[0]=1;
            for(int i=1;i<h+w;++i)fac[i]=fac[i-1]*i;
            inv.back()=fac.back().inv();
            for(int i=h+w-1;i>0;--i)inv[i-1]=inv[i]*i;
            auto paths=[&](int a,int b){{return b<0?Mint(0):fac[a+b]*inv[a]*inv[b];}};
            // 最初に通る禁止点で経路を分類し、重複しないように引く。
            vector<Mint> dp;
            for(auto [r,c]:cells){{
                Mint ways=paths(r,c);
                for(int j=0;j<int(dp.size());++j)
                    ways-=dp[j]*paths(r-cells[j].first,c-cells[j].second);
                dp.push_back(ways);
            }}
            return dp.back().val();
        }}
        """


def reductions(schema):
    fields = schema.fields
    axes = [
        k
        for k, s in fields.items()
        if s["type"] in ("int", "int64") and s["min"] >= 1 and k not in schema.lengths
    ]
    for key, spec in fields.items():
        if spec["type"] != "array":
            continue
        n = spec["length"]
        elem = spec["element"]
        if (
            schema.kind in ("int", "int64")
            and elem["type"] == "row"
            and elem.get("length") == n
            and schema.small_bounds(n)[1] <= 8
        ):
            for op, upper in product(("max", "min"), (False, True)):
                yield Partition(key, n, op, upper)
        if elem["type"] != "record" or schema.small_bounds(n)[1] > 12:
            continue
        attrs = [k for k, col in elem["fields"].items() if col["type"] in ("int", "int64")]
        nonnegative = [k for k in attrs if elem["fields"][k]["min"] >= 0]
        if len(attrs) == 3 and schema.kind in ("int", "int64"):
            if not axes and schema.small_bounds(n)[1] <= 8:
                for a, b, c in permutations(attrs):
                    if a in nonnegative and b in nonnegative:
                        for ordered in (False, True):
                            yield GuardedShift(key, n, a, b, c, ordered)
            for k in axes:
                if schema.small_bounds(k)[1] <= 12:
                    for a, b, c in permutations(attrs):
                        if a in nonnegative and b in nonnegative:
                            for op in ("max", "min"):
                                yield Cover(key, n, k, a, b, c, op)
        if len(attrs) == 2 and schema.kind == "modular" and len(axes) == 2:
            h, w = axes
            if schema.small_bounds(h)[1] * schema.small_bounds(w)[1] <= 4096:
                for a, b in permutations(attrs):
                    for base in (0, 1):
                        yield SparseLattice(key, n, h, w, a, b, base, schema.output["modulus"])
