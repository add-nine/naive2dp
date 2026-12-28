"""Separate the leaf valuation of a rectangle from the algebra of its cuts."""

from dataclasses import asdict, dataclass
from functools import cache
from random import Random

from identify import identify
from indexed import Plan
from state_summary import samples


def splits(a, b, c, d):
    for i in range(a + 1, b):
        yield (a, i, c, d), (i, b, c, d)
    for j in range(c + 1, d):
        yield (a, b, c, j), (a, b, j, d)


def measures(h, w):
    return {
        "height": h,
        "width": w,
        "area": h * w,
        "longer": max(h, w),
        "shorter": min(h, w),
        "perimeter": h + w,
        "constant": 1,
    }


@dataclass(frozen=True)
class Cuts:
    h: str
    w: str
    field: str
    operator: str
    parameter: str = ""
    mark: str = ""
    scale: int = 1
    invalid: int = -1

    def describe(self):
        return {"topology": "rectangle partitions", **asdict(self)}

    def evaluate(self, x):
        board = x[self.field]
        h, w = x[self.h], x[self.w]
        full = (0, h, 0, w)

        @cache
        def cover(box):
            a, b, c, d = box
            if not any(self.mark in row[c:d] for row in board[a:b]):
                return 0
            ans = self.scale * measures(b - a, d - c)[self.operator]
            return min([ans] + [cover(l) + cover(r) for l, r in splits(*box)])

        if not self.parameter:
            return cover(full)

        # Retain both extrema here. The compiled program eliminates one
        # dimension by conditioning on a possible lower endpoint.
        @cache
        def intervals(box, k):
            a, b, c, d = box
            if k == 1:
                v = sum(sum(row[c:d]) for row in board[a:b])
                return {(v, v)}
            if k > (b - a) * (d - c):
                return set()
            return {
                (min(lo, x), max(hi, y))
                for l, r in splits(*box)
                for i in range(1, k)
                for lo, hi in intervals(l, i)
                for x, y in intervals(r, k - i)
            }

        p = x[self.parameter] + 1
        if p > h * w:
            return self.invalid
        values = intervals(full, p)
        if self.operator == "floor":
            return max(a for a, b in values)
        if self.operator == "ceiling":
            return min(b for a, b in values)
        return min(b - a for a, b in values)

    def bounded_evaluate(self, x):
        if x[self.h] * x[self.w] <= (12 if self.parameter else 64):
            return self.evaluate(x)

    def plans(self, s):
        h, w = (s.fields[key]["max"] for key in (self.h, self.w))
        if not self.parameter:
            if max(h, w) > 1000 or self.scale * 2 * h * w >= 2**30:
                return
            ops = h * (h + 1) * w * (w + 1) * (h + w + 1) // 12
            cells = h * h * w * w + (h + 1) * (w + 1)
            if cells < 2**30:
                yield Plan(
                    "rectangle-cover", "O(H² W² (H+W))", 3 * ops, cells, 4 * cells + s.input_bytes() + 65536
                )
            return
        if h * w > 80 or h * w * s.fields[self.field]["element"]["max"] >= 2**60:
            return
        parts = h * w
        count = h * (h + 1) * w * (w + 1) // 4
        ops = sum(
            (h - a + 1) * (w - b + 1) * (a * b + (a**3 - a) * b * b // 6 + (b**3 - b) * a * a // 6)
            for a in range(1, h + 1)
            for b in range(1, w + 1)
        )
        sweep = count if self.operator == "range" else 1
        cells = parts * parts + count * (parts + 1)
        yield Plan(
            "rectangle-extrema",
            "O(R (H+W) H² W² K²)",
            6 * ops * sweep,
            cells,
            8 * cells + count * (128 + 16 * (h + w)) + s.input_bytes() + 65536,
        )

    def cpp(self, plan):
        value = f"x.{self.field}[i][j]"
        if self.mark:
            value = f"({value}==char({ord(self.mark)}))"
        head = f"""
        Answer solve(const Input& x){{
            const int h=x.{self.h},w=x.{self.w};
            vector pref(h+1,vector<long long>(w+1));
            for(int i=0;i<h;++i)for(int j=0;j<w;++j)
                pref[i+1][j+1]=pref[i+1][j]+pref[i][j+1]-pref[i][j]+{value};
            auto id=[&](int a,int b,int i,int j){{
                return (((a-1)*w+b-1)*h+i)*w+j;
            }};
        """
        loop = """
            // 縦横のどちらで分けても、両側の長方形は計算済みになる。
            for(int a=1;a<=h;++a)for(int b=1;b<=w;++b)
                for(int i=0;i+a<=h;++i)for(int j=0;j+b<=w;++j){
                    long long sum=pref[i+a][j+b]-pref[i+a][j]-pref[i][j+b]+pref[i][j];
        """
        if not self.parameter:
            price = {
                "height": "a",
                "width": "b",
                "area": "a*b",
                "longer": "max(a,b)",
                "shorter": "min(a,b)",
                "perimeter": "(a+b)",
                "constant": "1",
            }[self.operator]
            return (
                head
                + "vector<int> dp(h*w*h*w);"
                + loop
                + f"""
                    if(!sum)continue;
                    int best={self.scale}*{price};
                    for(int t=1;t<a;++t)best=min(best,dp[id(t,b,i,j)]+dp[id(a-t,b,i+t,j)]);
                    for(int t=1;t<b;++t)best=min(best,dp[id(a,t,i,j)]+dp[id(a,b-t,i,j+t)]);
                    dp[id(a,b,i,j)]=best;
                }}
            return dp[id(h,w,0,0)];
        }}"""
            )
        low = self.operator == "floor"
        sweep = self.operator == "range"
        opt, join = ("max", "min") if low else ("min", "max")
        return (
            head
            + f"""
            if(x.{self.parameter}>=h*w)return {self.invalid}LL;
            const int k=x.{self.parameter}+1;
            vector<int> index(h*w*h*w);
            struct Box{{ long long sum; int limit; vector<pair<int,int>> cuts; }};
            vector<Box> boxes;
            vector<long long> bounds;
        """
            + loop
            + f"""
                    index[id(a,b,i,j)]=boxes.size();
                    Box cur{{sum,min(k,a*b),{{}}}};
                    for(int t=1;t<a;++t)cur.cuts.emplace_back(index[id(t,b,i,j)],index[id(a-t,b,i+t,j)]);
                    for(int t=1;t<b;++t)cur.cuts.emplace_back(index[id(a,t,i,j)],index[id(a,b-t,i,j+t)]);
                    boxes.push_back(move(cur));
                    {"if(sum<=pref[h][w]/k)bounds.push_back(sum);" if sweep else ""}
                }}
            {"sort(bounds.begin(),bounds.end());bounds.erase(unique(bounds.begin(),bounds.end()),bounds.end());" if sweep else "bounds.push_back(0);"}
            constexpr long long missing={"-1" if low else "1LL<<61"};
            long long ans=missing;
            vector dp(boxes.size(),vector<long long>(k+1));
            // 各長方形を指定数に分けたときの{"最小値を最大化する。" if low else "最大値を最小化する。"}
            for(auto lower:bounds){{
                for(int t=0;t<(int)boxes.size();++t){{
                    auto& row=dp[t];
                    const auto& box=boxes[t];
                    fill(row.begin(),row.begin()+box.limit+1,missing);
                    if(box.sum>=lower)row[1]=box.sum;
                    for(auto [l,r]:box.cuts)
                        for(int i=1;i<=boxes[l].limit;++i)if(dp[l][i]!=missing)
                            for(int j=1;j<=min(k-i,boxes[r].limit);++j)
                                row[i+j]={opt}(row[i+j],{join}(dp[l][i],dp[r][j]));
                }}
                if(dp.back()[k]!=missing)ans={opt}(ans,dp.back()[k]-lower);
            }}
            return ans;
        }}"""
        )


def infer_cover(s, b, oracle, seed, log):
    if (
        s.kind != "int64"
        or len(b.alphabet) != 2
        or any(not 3 <= s.small_bounds(t)[1] <= 6 for t in (b.h, b.w))
    ):
        return []
    h, w = b.shapes(s)[-1]
    # On an isolated filled subrectangle, every supported atomic price
    # is subadditive under cuts. Hence the optimum exposes the price.
    for empty, mark in (b.alphabet, b.alphabet[::-1]):
        if oracle.ask(b.pack([empty * w] * h)) != 0:
            continue
        live = list(measures(1, 1))
        for i, j in [(1, 1), (2, 3), (3, 2), (1, 3)]:
            x = b.pack([mark * j + empty * (w - j)] * i + [empty * w] * (h - i))
            y = oracle.ask(x)
            if i == j:
                scale = y
            m = measures(i, j)
            live = [k for k in live if y == scale * m[k]]
            if not live or scale <= 0:
                break
        if live and scale > 0:
            pool = [Cuts(b.h, b.w, b.field, k, mark=mark, scale=scale) for k in live]
            probes = list(b.probes(s, seed))
            rng = Random(seed ^ 0x673)
            rng.shuffle(probes)
            if found := identify(s, oracle, pool, probes, log):
                return found
    return []


def infer_extrema(s, b, key, oracle, seed, log):
    a = s.fields[b.field]["element"]
    if (
        s.kind != "int64"
        or b.height == b.width
        or a["min"] < 0
        or s.small_bounds(key)[0] != 1
        or any(s.small_bounds(t)[0] != 1 or s.small_bounds(t)[1] > 3 for t in (b.height, b.width))
        or s.fields[key]["max"] >= 2**60
    ):
        return []
    lo, hi = s.small_bounds(b.field + "[$i]")
    if hi - lo < 3:
        return []
    invalid = oracle.ask({**b.board(1, 1, lo), key: 1})
    if not -(2**60) < invalid < 0:
        return []
    pool = [
        Cuts(b.height, b.width, b.field, op, key, invalid=invalid) for op in ("range", "ceiling", "floor")
    ]

    def probes():
        for j in (1, 2, 3):
            x = b.board(2, 2, lo + 1)
            x[b.field][0][1] = lo + j
            yield {**x, key: 1}
        yield from samples(s, seed, 32)

    return identify(s, oracle, pool, probes(), log)


@dataclass(frozen=True)
class Clear:
    h: str
    w: str
    field: str
    row: str
    col: str
    square: bool
    coeff: tuple

    def describe(self):
        return {"topology": "clear subrectangles", **asdict(self)}

    def evaluate(self, x):
        h, w = x[self.h], x[self.w]
        a, b, c = self.coeff
        total = 0
        # For each pair of rows, accumulate all runs of unmarked columns.
        events = [set() for _ in range(h)]
        for p in x[self.field]:
            events[p[self.row] - 1].add(p[self.col] - 1)
        for i in range(h):
            holes = set()
            for j in range(i, h):
                holes.update(events[j])
                d = j - i
                count = 0
                run = 0
                for t in range(w):
                    run = 0 if t in holes else run + 1
                    count += int(run > d) if self.square else run
                total += count * (a + b * d + c * d * (d - 1) // 2)
        return total

    def bounded_evaluate(self, x):
        if max(x[self.h], x[self.w]) <= 60:
            return self.evaluate(x)

    def plans(self, s):
        h, w = (s.fields[k]["max"] for k in (self.h, self.w))
        n = s.fields[s.fields[self.field]["length"]]["max"]
        a, b, c = map(abs, self.coeff)
        size = h * w
        if size >= 2**30 or (a + b * h + c * h * h) * size * (min(h, w) if self.square else size) >= 2**62:
            return
        yield Plan(
            "clear-squares" if self.square else "clear-rectangles",
            "O(H W + N)",
            (7 if self.square else 18) * size + n,
            size + 4 * w + h,
            s.input_bytes() + size + 64 * w + 8 * h + 65536,
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        expr = linear_cpp(self.coeff, ("1", "d", "(d*(d-1)/2)"))
        head = f"""
        Answer solve(const Input& x){{
            const int h=x.{self.h},w=x.{self.w};
            vector<char> blocked(h*w);
            for(const auto& p:x.{self.field})blocked[(p.{self.row}-1)*w+p.{self.col}-1]=1;
            vector<long long> value(h+1);
            for(long long d=0;d<h;++d)value[d+1]=value[d]+({expr});
            vector<int> dp(w+1);
            long long ans=0;
        """
        if self.square:
            return (
                head
                + """
            // 右下端ごとに、空いている最大の正方形とそれ以下の寄与をまとめる。
            for(int i=0;i<h;++i){
                int diag=0;
                for(int j=1;j<=w;++j){
                    int prev=dp[j];
                    dp[j]=blocked[i*w+j-1]?0:1+min({prev,dp[j-1],diag});
                    ans+=value[dp[j]];
                    diag=prev;
                }
            }
            return ans;
        }"""
            )
        return (
            head
            + """
            // 左端の候補を区間内の最小の高さが等しいものごとにまとめる。
            vector<pair<int,int>> st;
            for(int i=0;i<h;++i){
                st.clear();
                long long cur=0;
                for(int j=0;j<w;++j){
                    int v=dp[j]=blocked[i*w+j]?0:dp[j]+1;
                    int count=1;
                    while(!st.empty()&&st.back().first>=v){
                        auto [u,n]=st.back();
                        st.pop_back();
                        count+=n;
                        cur-=value[u]*n;
                    }
                    st.emplace_back(v,count);
                    cur+=value[v]*count;
                    ans+=cur;
                }
            }
            return ans;
        }"""
        )


def infer_clear(s, oracle, seed, log):
    rules = s.domain.constraints
    if (
        s.kind != "int64"
        or s.domain.cases
        or s.shifted
        or len(s.fields) != 4
        or len(rules) != 2
        or any(r["kind"] != "bound" or set(r) != {"kind", "left", "right"} for r in rules)
    ):
        return []
    tables = [(k, a) for k, a in s.fields.items() if a["type"] == "array"]
    if len(tables) != 1:
        return []
    key, spec = tables[0]
    if spec.get("offset"):
        return []
    n = spec["length"]
    cols = spec["element"].get("fields", {})
    axes = {r["left"]: r["right"] for r in rules}
    if len(cols) != 2 or any(f"{key}[*].{t}" not in axes or v["min"] != 1 for t, v in cols.items()):
        return []
    r, c = cols
    h, w = [axes[f"{key}[*].{k}"] for k in cols]
    if (
        set(s.fields) != {key, n, h, w}
        or s.small_bounds(n)[0] != 0
        or s.small_bounds(n)[1] < 2
        or any(s.small_bounds(k)[0] != 1 or not 5 <= s.small_bounds(k)[1] <= 20 for k in (h, w))
    ):
        return []

    # Two backwards differences remove the number of translations
    # H-a+1 of a shape of height a. Repeat on the other axis.
    @cache
    def empty(i, j):
        return oracle.ask({h: i, w: j, n: 0, key: []}) if min(i, j) > 0 else 0

    def weight(i, j):
        return sum(
            a * b * empty(i - u, j - v) for u, a in enumerate((1, -2, 1)) for v, b in enumerate((1, -2, 1))
        )

    pool = []
    for y, z, u, v in ((h, w, r, c), (w, h, c, r)):
        for square in (True, False):
            if square and y != h:
                continue
            a, b, d = [weight(i, i if square else 1) if y == h else weight(1, i) for i in range(1, 4)]
            coeff = (a, b - a, d - 2 * b + a)
            if not any(coeff) or (y != h and not any(coeff[1:])):
                continue
            if all(
                (weight(i, j) if y == h else weight(j, i))
                == (a + (i - 1) * coeff[1] + (i - 1) * (i - 2) // 2 * coeff[2]) * (not square or i == j)
                for i in range(1, 6)
                for j in range(1, 6)
            ):
                pool.append(Clear(y, z, key, u, v, square, coeff))
    return identify(s, oracle, pool, samples(s, seed, 32), log)


@dataclass(frozen=True)
class ShiftedPieces:
    name: str
    axis: tuple
    op: str
    flag: str
    threshold: str
    move: str
    shift: int
    weights: tuple
    decreasing: bool

    def describe(self):
        return {"topology": "plane", "operator": "component-areas", **asdict(self)}

    def evaluate(self, x):
        sizes = []
        cells = set()
        for i in range(x[self.axis[0]]):
            for j in range(x[self.axis[1]]):
                a, b = i, j
                for e in x[self.name]:
                    if e[self.op] == self.flag:
                        b += e[self.move] * self.weights[a >= e[self.threshold] + self.shift]
                    else:
                        a += e[self.move] * self.weights[b >= e[self.threshold] + self.shift]
                cells.add((a, b))
        while cells:
            q = [cells.pop()]
            for a, b in q:
                for v in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if v in cells:
                        cells.remove(v)
                        q.append(v)
            sizes.append(len(q))
        return " ".join(map(str, [len(sizes), *sorted(sizes, reverse=self.decreasing)]))

    def bounded_evaluate(self, x):
        if x[self.axis[0]] * x[self.axis[1]] < 1000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.name]["length"]
        u = s.fields[n]["max"]
        a, b = (s.fields[t]["max"] for t in self.axis)
        if a * b >= 1 << 62 or u > 18:
            return
        cells = 1 << u
        yield Plan(
            "component-areas",
            "O(R log R), R ≤ 2^N",
            20 * cells * (u + 1),
            24 * cells,
            s.input_bytes() + 256 * cells + 65536,
            "int64",
            ("axis-preserving translations", "disjoint half-open rectangles"),
        )

    def cpp(self, plan):
        from contract import cpp_char

        lo, hi = self.weights
        return f"""
        #include <atcoder/dsu>
        Answer solve(const Input& x){{
            using ll=long long;
            struct Box{{ll l[2],r[2];}};
            vector<Box> boxes={{{{{{0,0}},{{x.{self.axis[0]},x.{self.axis[1]}}}}}}};
            // 切れ目をまたぐ長方形だけを二つに分け、両側をそれぞれ平行移動する。
            for(const auto& e:x.{self.name}){{
                int d=e.{self.op}=={cpp_char(self.flag)}?0:1;
                ll cut=e.{self.threshold}+({self.shift}LL);
                vector<Box> next;
                for(Box b:boxes)for(int side=0;side<2;++side){{
                    Box p=b;
                    if(side)p.l[d]=max(p.l[d],cut);
                    else p.r[d]=min(p.r[d],cut);
                    if(p.l[d]>=p.r[d])continue;
                    ll delta=(side?{hi}LL:{lo}LL)*e.{self.move};
                    p.l[d^1]+=delta;
                    p.r[d^1]+=delta;
                    next.push_back(p);
                }}
                boxes.swap(next);
            }}
            int n=boxes.size();
            atcoder::dsu uf(n);
            // 平行な辺を座標順にたどり、正の長さの重なりがあれば二つの領域をつなぐ。
            for(int d:{{0,1}}){{
                using Side=tuple<ll,ll,ll,int>;
                vector<Side> left,right;
                for(int i=0;i<n;++i){{
                    auto [l,r]=boxes[i];
                    left.emplace_back(l[d],l[d^1],r[d^1],i);
                    right.emplace_back(r[d],l[d^1],r[d^1],i);
                }}
                sort(left.begin(),left.end());
                sort(right.begin(),right.end());
                for(int i=0,j=0;i<n && j<n;){{
                    auto [a,l,r,u]=left[i];
                    auto [b,s,t,v]=right[j];
                    if(a==b && max(l,s)<min(r,t))uf.merge(u,v);
                    if(a<b || (a==b && r<t))++i;
                    else ++j;
                }}
            }}
            vector<ll> area(n);
            for(int i=0;i<n;++i){{
                auto [l,r]=boxes[i];
                area[uf.leader(i)]+=(r[0]-l[0])*(r[1]-l[1]);
            }}
            erase(area,0LL);
            sort(area.begin(),area.end(){",greater<ll>()" if self.decreasing else ""});
            string ans=to_string(area.size())+char(10);
            for(int i=0;i<ssize(area);++i){{
                if(i)ans+=' ';
                ans+=to_string(area[i]);
            }}
            return ans;
        }}"""


def infer_shifted_pieces(s, oracle, seed, log):
    from itertools import permutations, product

    if s.kind != "text" or s.domain.constraints or s.shifted or s.domain.cases or len(s.lengths) != 1:
        return []
    (n,) = s.lengths
    records = [k for k, t in s.fields.items() if len(t.get("element", {}).get("fields", {})) == 3]
    if (
        len(records) != 1
        or len(s.fields) != 4
        or s.small_bounds(n)[0] != 1
        or not 3 <= s.small_bounds(n)[1] <= 14
    ):
        return []
    (key,) = records
    attrs = s.fields[key]["element"]["fields"]
    chars = [a for a, t in attrs.items() if t["type"] == "char"]
    axes = tuple(a for a in s.fields if a != n and a != key)
    if len(chars) != 1 or any(
        s.fields[a]["type"] != "int"
        or s.fields[a]["min"] != 1
        or s.small_bounds(a)[0] != 1
        or not 5 <= s.small_bounds(a)[1] <= 20
        for a in axes
    ):
        return []
    (op,) = chars
    letters = attrs[op]["alphabet"]
    values = [a for a in attrs if a != op]
    if len(letters) != 2 or any(
        attrs[a]["type"] != "int"
        or s.small_bounds(f"{key}[$i].{a}")[0] > -4
        or s.small_bounds(f"{key}[$i].{a}")[1] < 5
        for a in values
    ):
        return []

    def point(h, w, rows):
        return {
            axes[0]: h,
            axes[1]: w,
            n: len(rows),
            key: [{op: letters[c], values[0]: a, values[1]: b} for c, a, b in rows],
        }

    if oracle.ask(point(3, 4, [(0, 0, 0)])) != "1 12":
        return []
    models = [
        ShiftedPieces(key, d, op, letters[0], a, b, shift, (l, r), rev)
        for d in permutations(axes)
        for a, b in permutations(values)
        for l, r in permutations((-1, 0, 1), 2)
        for shift, rev in product((-1, 0, 1), (True, False))
    ]
    probes = [point(3, 5, [(t, a, b)]) for t in (0, 1) for a, b in ((1, 4), (2, 5), (5, 2), (3, 1), (4, -3))]
    rng = Random(seed)
    for i in range(92):
        rows = [(j % 2, rng.randint(-2, 4), rng.randint(-4, 4)) for j in range(2 + i % 2)]
        probes.append(point(rng.randint(2, 5), rng.randint(2, 5), rows))
    return identify(s, oracle, models, probes, log)


@cache
def growth_orders(a, b, lag):
    # Count linear extensions column by column. The last column starts
    # 'lag' rows lower, so each of its cells has an extra prerequisite.
    @cache
    def visit(heights):
        if sum(heights) == a * b - lag:
            return 1
        ans = 0
        for i, h in enumerate(heights):
            if h < (heights[i - 1] if i else b) - (lag if i + 1 == a else 0):
                ans += visit(heights[:i] + (h + 1,) + heights[i + 1 :])
        return ans

    value = visit((0,) * a)
    visit.cache_clear()
    return value


@dataclass(frozen=True)
class GrowthProduct:
    rows: str
    cols: str
    mod_field: str
    mod: int
    factors: tuple

    def describe(self):
        return {"topology": "rectangle", "operator": "products of constrained growth orders", **asdict(self)}

    def evaluate(self, x):
        from math import prod

        p = x[self.mod_field] if self.mod_field else self.mod
        a, b = x[self.cols], x[self.rows]
        return prod(growth_orders(b, a, k) if rev else growth_orders(a, b, k) for k, rev in self.factors) % p

    def bounded_evaluate(self, x):
        if x[self.cols] * x[self.rows] <= 42:
            return self.evaluate(x)

    def plans(self, s):
        from math import comb

        a, b = (s.fields[k]["max"] for k in (self.cols, self.rows))
        bound = s.domain.bounds.products.get(
            (self.cols, self.rows), s.domain.bounds.products.get((self.rows, self.cols), a * b)
        )
        if a + b > 512:
            return
        peak = work = 0
        for i in range(s.fields[self.cols]["min"], a + 1):
            j = min(b, bound // i)
            if j < s.fields[self.rows]["min"]:
                continue
            count = comb(i + j, i)
            peak = max(peak, count)
            work = max(work, count * sum((j if rev else i) * 14 for lag, rev in self.factors))
        if peak >= 1 << 28:
            return
        cells = peak + (a + b + 1) ** 2
        yield Plan(
            "growth-product",
            "O((A+B) binom(A+B,A))",
            work,
            cells,
            65536 + cells * 12,
            "modint",
            (
                "the factors count independent linear extensions",
                "the inferred starting offsets hold for every rectangle",
            ),
        )

    def cpp(self, plan):
        if self.mod_field:
            setup = f"using Mint=atcoder::modint;Mint::set_mod(x.{self.mod_field});"
        else:
            setup = f"using Mint=atcoder::static_modint<{self.mod}>;"

        def call(lag, rev):
            u, v = (self.rows, self.cols) if rev else (self.cols, self.rows)
            return f"count(x.{u},x.{v},{lag})"

        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            {setup}
            auto count=[](int a,int b,int lag){{
                vector choose(a+b+1,vector<int>(a+1));
                for(int i=0;i<=a+b;++i){{
                    choose[i][0]=1;
                    for(int j=1;j<=min(a,i);++j)
                        choose[i][j]=min(1<<29,choose[i-1][j-1]+choose[i-1][j]);
                }}
                // 各列の高さを逆順に並べ、添字を足して狭義増加列にする。
                // その順位は二項係数の和で表せる。
                int size=choose[a+b][a];
                vector<Mint> ways(size);
                ways[0]=1;
                vector<int> pos(a+1);
                iota(pos.begin(),pos.end(),0);
                pos[a]=a+b;
                for(int rank=0;rank<size-1-lag;++rank){{
                    // 一つの列を伸ばすと、順位の差は二項係数一つで求まる。
                    for(int j=0;j<a;++j)if(pos[j]+1+(j==0?lag:0)<pos[j+1])
                        ways[rank+choose[pos[j]][j]]+=ways[rank];
                    // 右側の成分を優先した順序で次の組に進む。
                    int j=0;
                    while(pos[j]+1==pos[j+1]){{pos[j]=j;++j;}}
                    ++pos[j];
                }}
                return ways[size-1-lag];
            }};
            return ({"*".join(call(lag, rev) for lag, rev in self.factors)}).val();
        }}"""


def infer_growth(s, oracle, seed, log):
    from itertools import combinations_with_replacement

    if s.kind not in ("int64", "modular") or s.domain.cases or s.missing is not None or s.lengths:
        return []
    mod = s.output.get("modulus", 0)
    field = s.output.get("modulus_field", "")
    if (
        (not field and not 3 <= mod < 1 << 31)
        or len(s.fields) != 2 + bool(field)
        or len(s.domain.constraints) != 1
    ):
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "product_bound":
        return []
    a, b = rule["terms"]
    if (
        a == b
        or field in (a, b)
        or any(v["type"] not in ("int", "int64") for v in s.fields.values())
        or field
        and not 3 <= s.fields[field]["min"] <= s.fields[field]["max"] < 1 << 31
    ):
        return []
    l, u = s.small_bounds(a)
    r, v = s.small_bounds(b)
    if (
        l != 2
        or r != 2
        or min(s.fields[a]["min"], s.fields[b]["min"]) < 2
        or not (3 <= min(u, v) and 4 <= max(u, v) <= 8)
        or u * v > 48
    ):
        return []
    dimensions = [(i, j) for i in range(l, u + 1) for j in range(r, v + 1) if i * j <= rule["max"]]
    if len(dimensions) < 6:
        return []
    # Offset zero is rectangular. A single missing corner is symmetric
    # under transposition and order reversal, so use one representative.
    shapes = [(0, False), (1, False), (2, False), (2, True)]
    models = [
        GrowthProduct(b, a, field, mod, factors)
        for size in (1, 2)
        for factors in combinations_with_replacement(shapes, size)
    ]

    def probes():
        rng = Random(seed)
        for _ in range(3 if field else 1):
            for i, j in dimensions:
                x = {a: i, b: j}
                if field:
                    x[field] = rng.randint(*s.small_bounds(field))
                yield x

    # With a fixed modulus there is just one observation per shape.
    # Preserve unseen shapes for the independent submission checks.
    audit = 12 if field else min(12, len(dimensions) - 2)
    return identify(s, oracle, models, probes(), log, audit=audit)
