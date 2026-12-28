"""Infer an ordered path functional on strips before choosing its grid reduction."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from grid_dynamics import volume
from identify import identify
from indexed import Plan
from route_fold import valid


@dataclass(frozen=True)
class Plane:
    field: str
    h: str
    w: str

    def probes(self, s, seed):
        rng = Random(seed ^ 0x421)
        for t in range(50):
            point = s.draw(rng, t)
            h, w = point[self.h], point[self.w]
            if t >= 2 and t % 4 == 1 and self.h != self.w:
                # A strip has a unique path. Isolate the path objective
                # from the reduction over alternative paths.
                axis = self.h if t % 8 == 1 else self.w
                if s.small_bounds(axis)[0] == 1:
                    point[axis] = 1
                    h, w = point[self.h], point[self.w]
                    point[self.field] = [r[:w] for r in point[self.field][:h]]
                    for name, f in s.fields.items():
                        if f.get("add_length"):
                            point[name] = point[name][: h + w + f["offset"]]
                    for dep in s.domain.constraints:
                        if dep["kind"] == "sum_upper":
                            point[dep["left"]] = min(point[dep["left"]], h + w + dep["offset"])
                        if dep["kind"] == "bound" and dep["right"] == axis:
                            point[dep["left"]] = 1
            if valid(s, point):
                yield point

    def bound(self, s):
        a = s.fields[self.field]["element"]
        return max(abs(a["min"]), abs(a["max"]))


@dataclass(frozen=True)
class PathFold:
    board: Plane
    sign: int
    reverse: bool
    scale: int
    rank: str = ""
    series: str = ""
    price: int = 0

    def describe(self):
        return {"topology": "grid", "operator": "clamped-scan", **asdict(self)}

    def evaluate(self, x):
        b = self.board
        h, w = x[b.h], x[b.w]

        def scan(z):
            dp = [None] * w
            for i in range(h):
                prev = None
                for j in range(w):
                    a, c = (h - 1 - i, w - 1 - j) if self.reverse else (i, j)
                    v = self.scale * x[b.field][a][c]
                    t = min((t for t in (prev, dp[j]) if t is not None), default=0)
                    if self.rank:
                        t += max(0, v - z)
                    else:
                        t = self.sign * max(0, self.sign * t + v + self.price * x[self.series][a + c])
                    dp[j] = prev = t
            return dp[-1]

        if self.rank:
            return self.sign * min(
                x[self.rank] * z + scan(z) for z in {self.scale * t for row in x[b.field] for t in row}
            )
        return self.sign * scan(0)

    def bounded_evaluate(self, x):
        if x[self.board.h] * x[self.board.w] <= 256:
            return self.evaluate(x)

    def plans(self, s):
        b = self.board
        area, total = volume(s, b)
        w = s.fields[b.w]["max"]
        bound = b.bound(s)
        if self.series:
            a = s.fields[self.series]["element"]
            bound += max(abs(a["min"]), abs(a["max"]))
        if bound * area * 4 >= 1 << 62:
            return
        if self.rank:
            cells = w + area
            name, cost, work = "path-threshold", "O((H W)^2)", total * (area * 6 + area.bit_length())
        else:
            cells = w
            name, cost, work = "path-deficit", "O(H W)", total * 7
        yield Plan(name, cost, work, cells, s.input_bytes() + cells * 8 + 65536)

    def cpp(self, plan):
        b = self.board
        value = f"{self.scale}LL*x.{b.field}[a][c]"
        if self.rank:
            update = f"dp[j]=v+max(0LL,{value}-z);"
            main = f"""
            // 第 k 位の値を境界とし、それを超える分だけを各マスで加算する。
            long long best=inf;
            for(const auto& row:x.{b.field})for(long long t:row){{
                long long z={self.scale}*t;
                best=min(best,z*x.{self.rank}+scan(z));
            }}
            return {self.sign}*best;"""
        else:
            update = f"dp[j]={self.sign}*max(0LL,{self.sign}*v+{value}+{self.price}LL*x.{self.series}[a+c]);"
            main = f"return {self.sign}*scan();"
        a, c = ("h-1-i", "w-1-j") if self.reverse else ("i", "j")
        return f"""
        Answer solve(const Input& x){{
            const int h=x.{b.h},w=x.{b.w};
            constexpr long long inf=1LL<<62;
            vector<long long> dp(w);
            // 直前の二つのマスを比較し、同じ列の値を上書きする。
            auto scan=[&]({"long long z" if self.rank else ""}){{
                fill(dp.begin(),dp.end(),inf);
                dp[0]=0;
                for(int i=0;i<h;++i)for(int j=0;j<w;++j){{
                    int a={a},c={c};
                    long long v=j?min(dp[j-1],dp[j]):dp[j];
                    {update}
                }}
                return dp.back();
            }};
            {main}
        }}"""


@dataclass(frozen=True)
class Walk:
    board: Plane
    origin: tuple
    horizon: str
    sign: int
    steps: tuple

    def describe(self):
        return {"topology": "grid", "operator": "reward-walk", **asdict(self)}

    def evaluate(self, x):
        b = self.board
        a = x[b.field]
        h, w = x[b.h], x[b.w]
        live = {(x[self.origin[0]] - 1, x[self.origin[1]] - 1): 0}
        for _ in range(x[self.horizon]):
            nxt = {}
            for (i, j), v in live.items():
                for di, dj in self.steps:
                    u, t = i + di, j + dj
                    if 0 <= u < h and 0 <= t < w:
                        value = v + self.sign * a[u][t]
                        nxt[u, t] = max(nxt.get((u, t), value), value)
            live = nxt
        return self.sign * max(live.values())

    def bounded_evaluate(self, x):
        b = self.board
        if x[b.h] * x[b.w] * x[self.horizon] <= 100000:
            return self.evaluate(x)

    def plans(self, s):
        b = self.board
        area, total = volume(s, b)
        k = s.fields[self.horizon]["max"]
        if k * b.bound(s) >= 1 << 61:
            return
        # Replace everything after the first maximum by stays. Cycles
        # preceding it can likewise be moved there without decreasing gain.
        yield Plan(
            "walk-stay",
            "O(H W min(K,H W))",
            total * min(k, area) * (3 + len(self.steps)),
            3 * area,
            s.input_bytes() + 24 * area + 65536,
        )

    def cpp(self, plan):
        b = self.board
        steps = ", ".join(f"{{{i}, {j}}}" for i, j in self.steps)
        return f"""
        Answer solve(const Input& x){{
            const int h=x.{b.h},w=x.{b.w};
            long long k=x.{self.horizon};
            constexpr long long low=-(1LL<<62);
            constexpr int steps[][2]={{{steps}}};
            vector<long long> dp(h*w,low),next(h*w);
            dp[(x.{self.origin[0]}-1)*w+x.{self.origin[1]}-1]=0;
            long long ans=low;
            // 同じマスを再訪する分の手数は、経路上で最も有利なマスに滞在する時間に回せる。
            for(int t=0;t<=min<long long>(h*w-1,k);++t){{
                fill(next.begin(),next.end(),low);
                for(int i=0;i<h;++i)for(int j=0;j<w;++j){{
                    long long v=dp[i*w+j];
                    if(v==low)continue;
                    ans=max(ans,v+(k-t)*({self.sign}LL*x.{b.field}[i][j]));
                    if(t==k)continue;
                    for(auto [di,dj]:steps){{
                        int a=i+di,c=j+dj;
                        if(a<0||a>=h||c<0||c>=w)continue;
                        long long& dest=next[a*w+c];
                        dest=max(dest,v+{self.sign}LL*x.{b.field}[a][c]);
                    }}
                }}
                dp.swap(next);
            }}
            return {self.sign}*ans;
        }}"""


def walks(s, b, keys, oracle):
    axes = {r["right"]: r["left"] for r in s.domain.constraints if r["kind"] == "bound" and r["left"] in keys}
    if set(axes) != {b.h, b.w} or b.h == b.w or len(set(axes.values())) != 2:
        return []
    origin = axes[b.h], axes[b.w]
    (k,) = keys - set(origin)
    if s.fields[k]["min"] < 0 or s.small_bounds(k)[0] > 1 or s.small_bounds(k)[1] < 2:
        return []
    for name, axis in zip(origin, (b.h, b.w), strict=True):
        if (
            s.fields[name]["min"] < 1
            or {"kind": "bound", "left": name, "right": axis} not in s.domain.constraints
        ):
            return []
    # A pulse in a constant field measures the entire one-step footprint,
    # including asymmetric and nonlocal moves, without enumerating masks.
    h, w = (min(7, s.small_bounds(n)[1]) for n in (b.h, b.w))
    lo, hi = s.small_bounds(b.field + "[$i]")
    if min(h, w) < 3 or lo == hi:
        return []
    models = []
    for sign, base, pulse in ((1, lo, hi), (-1, hi, lo)):
        steps = []
        for i, j in product(range(h), range(w)):
            a = [[base] * w for _ in range(h)]
            a[i][j] = pulse
            x = {b.h: h, b.w: w, b.field: a, origin[0]: h // 2 + 1, origin[1]: w // 2 + 1, k: 1}
            if not valid(s, x):
                return []
            y = oracle.ask(x)
            if y == pulse:
                steps.append((i - h // 2, j - w // 2))
            elif y != base:
                return []
        if (0, 0) in steps:
            models.append(Walk(b, origin, k, sign, tuple(steps)))
    return models


def infer_numeric(s, oracle, seed, log):
    if s.kind != "rows" and (s.kind not in ("int", "int64") or s.domain.cases):
        return []
    planes = {
        name: Plane(name, f["length"], f["element"]["length"])
        for name, f in s.fields.items()
        if f["type"] == "array"
        and f["element"]["type"] == "row"
        and "length" in f["element"]
        and not (
            f.get("offset")
            or f["element"].get("offset")
            or f.get("power_of_two")
            or f["element"].get("upper")
            or f["element"].get("positive_sum")
        )
    }
    if len(planes) != 1:
        return []
    (b,) = planes.values()
    if s.kind == "rows":
        return infer_envelopes(s, b, oracle, seed, log)
    if any(r["kind"] == "permutation_grid" for r in s.domain.constraints):
        return cycle_splits(s, b, oracle, seed, log)
    if any(s.fields[n]["min"] < 1 or not 2 <= s.small_bounds(n)[1] <= 10 for n in (b.h, b.w)):
        return []
    models = []
    keys = s.fields.keys() - {b.h, b.w, b.field}
    if len(keys) == 1:
        (k,) = keys
        a = s.fields[k]
        if (
            a["type"] in ("int", "int64")
            and a["min"] >= 1
            and any(
                r["kind"] == "sum_upper"
                and r["left"] == k
                and sorted(r["terms"]) == sorted([b.h, b.w])
                and r["offset"] <= -1
                for r in s.domain.constraints
            )
        ):
            models = [PathFold(b, sign, False, scale, rank=k) for sign, scale in product((1, -1), repeat=2)]
        elif (
            a.get("add_length")
            and sorted((a["length"], a["add_length"])) == sorted((b.h, b.w))
            and a["offset"] == -1
        ):
            models = [
                PathFold(b, sign, reverse, scale, series=k, price=price)
                for sign, reverse, scale, price in product((1, -1), (False, True), (1, -1), (1, -1))
            ]
    elif len(keys) == 2:
        models = credit(s, b, keys, oracle, seed)
        if models:
            return identify(s, oracle, models, (s.draw(Random(seed + t), t) for t in range(32)), log)
    elif len(keys) == 3 and all(s.fields[k]["type"] in ("int", "int64") for k in keys):
        models = walks(s, b, keys, oracle)
    return identify(s, oracle, models, b.probes(s, seed), log)


@dataclass(frozen=True)
class Credit:
    board: Plane
    right: str
    down: str
    rate_cost: int
    move_cost: int
    reverse: bool

    def describe(self):
        return {"topology": "grid", "operator": "credit-frontier", **asdict(self)}

    def evaluate(self, x):
        b = self.board
        h, w = x[b.h], x[b.w]
        live = [{} for _ in range(w)]
        live[0] = {0: (0, 0)}
        for i in range(h):
            for j in range(w):
                a, c = (h - 1 - i, w - 1 - j) if self.reverse else (i, j)
                if i == h - 1 and j == w - 1:
                    return min(t for t, r in live[j].values()) * self.rate_cost + (h + w - 2) * self.move_cost
                old, live[j] = live[j], {}
                for k, (t, r) in old.items():
                    d = max(k, x[b.field][a][c])
                    for step in range(2):
                        if step:
                            if j == w - 1:
                                continue
                            fee = x[self.right][a][c - self.reverse]
                        else:
                            if i == h - 1:
                                continue
                            fee = x[self.down][a - self.reverse][c]
                        more = max(0, (fee + r + d - 1) // d)
                        dest = live[j + step]
                        cost = t + more, r + fee - more * d
                        if d not in dest or cost < dest[d]:
                            dest[d] = cost

    def bounded_evaluate(self, x):
        if x[self.board.h] * x[self.board.w] <= 512:
            return self.evaluate(x)

    def plans(self, s):
        b = self.board
        area, total = volume(s, b)
        h, w = s.fields[b.h]["max"], s.fields[b.w]["max"]
        fee = max(s.fields[n]["element"]["max"] for n in (self.right, self.down))
        bound = (h + w) * (fee * max(1, self.rate_cost) + self.move_cost) + b.bound(s)
        if bound >= 1 << 60 or area >= 1 << 26:
            return
        size = (w + 2) * area
        yield Plan(
            "credit-frontier", "O((H W)^2)", 10 * area * total, size * 2, s.input_bytes() + 16 * size + 65536
        )

    def cpp(self, plan):
        b = self.board
        a, c = ("h-1-i", "w-1-j") if self.reverse else ("i", "j")
        back = "-1" if self.reverse else ""
        return f"""
        Answer solve(const Input& x){{
            const int h=x.{b.h},w=x.{b.w},n=h*w;
            using State=pair<long long,long long>;
            constexpr State inf={{1LL<<61,0}};
            vector<vector<State>> dp(w,vector<State>(n,inf));
            vector<State> old(n,inf);
            dp[0][0]={{0,0}};
            // 最大の獲得量ごとに、回数が少なく、同数なら残高が多い状態を残す。
            for(int i=0;i<h;++i)for(int j=0;j<w;++j){{
                int a={a},c={c};
                old.swap(dp[j]);
                fill(dp[j].begin(),dp[j].end(),inf);
                if(i+1==h&&j+1==w)
                    return min_element(old.begin(),old.end())->first*{self.rate_cost}LL+(h+w-2)*{self.move_cost}LL;
                for(int k=0;k<n;++k)if(old[k]!=inf){{
                    int p=i||j?k:a*w+c;
                    if(x.{b.field}[p/w][p%w]<x.{b.field}[a][c])p=a*w+c;
                    long long gain=x.{b.field}[p/w][p%w];
                    auto [t,debt]=old[k];
                    // 移動費が足りないときにだけ、これまでで最も有利なマスで補う。
                    auto relax=[&](int col,long long fee){{
                        long long more=max(0LL,(fee+debt+gain-1)/gain);
                        dp[col][p]=min(dp[col][p],State{{t+more,debt+fee-more*gain}});
                    }};
                    if(j+1<w)relax(j+1,x.{self.right}[a][c{back}]);
                    if(i+1<h)relax(j,x.{self.down}[a{back}][c]);
                }}
            }}
            return -1;
        }}"""


def credit(s, b, keys, oracle, seed):
    from linear_fit import fit_integer

    side = {}
    for k in keys:
        f = s.fields[k]
        e = f.get("element", {})
        if (
            f.get("length") != b.h
            or e.get("length") != b.w
            or e["type"] != "row"
            or e.get("upper")
            or f.get("power_of_two")
            or e["min"] < 0
        ):
            return []
        side[f.get("offset", 0), e.get("offset", 0)] = k
    if set(side) != {(-1, 0), (0, -1)} or s.fields[b.field]["element"]["min"] < 1:
        return []
    right, down = side[0, -1], side[-1, 0]
    samples = []
    rng = Random(seed ^ 0x8AE)
    for t in range(9):
        x = s.draw(rng, t)
        h, w = x[b.h], x[b.w]
        # Constant rates decouple the required number of acquisitions
        # from the path. Recover the prices of both kinds of actions.
        d = x[b.field][0][0]
        r = rng.randint(*s.small_bounds(right + "[$i]"))
        v = rng.randint(*s.small_bounds(down + "[$i]"))
        x[b.field] = [[d] * w for _ in range(h)]
        x[right] = [[r] * (w - 1) for _ in range(h)]
        x[down] = [[v] * w for _ in range(h - 1)]
        if valid(s, x):
            samples.append((((r * (w - 1) + v * (h - 1) + d - 1) // d, h + w - 2), oracle.ask(x)))
    prices = fit_integer(samples, unique=True)
    if not prices or prices[0] <= 0 or prices[1] < 0:
        return []
    return [Credit(b, right, down, *prices, rev) for rev in (False, True)]


@dataclass(frozen=True)
class CycleSplits:
    board: Plane
    base: int
    axis: str
    residue: bool
    different: int
    bonus: int

    def describe(self):
        return {"topology": "permutation cycles", "operator": "noncrossing links", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        a = [v - self.base for row in x[self.board.field] for v in row]

        def group(v):
            return v % x[self.axis] if self.residue else v // x[self.axis]

        @cache
        def split(t):
            if len(t) < 2:
                return 0
            return max(
                int(group(t[i]) == group(t[j])) + split(t[i + 1 : j + 1]) + split(t[j + 1 :] + t[: i + 1])
                for j in range(len(t))
                for i in range(j)
            )

        seen = set()
        value = 0
        for i in range(len(a)):
            t = []
            while i not in seen:
                t.append(i)
                seen.add(i)
                i = a[i]
            if t:
                value += self.different * (len(t) - 1) + self.bonus * split(tuple(t))
        return value

    def bounded_evaluate(self, x):
        if x[self.board.h] * x[self.board.w] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        h, w = self.board.h, self.board.w
        size = s.fields[h]["max"] * s.fields[w]["max"]
        repeat = size // s.fields[self.axis]["max"] if self.residue else s.fields[self.axis]["max"]
        if size * (abs(self.different) + abs(self.bonus)) >= 1 << 60 or size >= 1 << 27:
            return
        yield Plan(
            "cycle-splits",
            "O(size² × group size)",
            size * size * (2 * repeat + 2) // 2,
            (size + 1) ** 2,
            4 * (size + 1) ** 2 + 128 * size + s.input_bytes() + 65536,
            "int64",
            ("cycle splits only", "reward depends on equality of groups", "unit gain on noncrossing links"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            vector<int> p;
            for(auto& row:x.{self.board.field})for(int v:row)p.push_back(v-{self.base});
            vector<bool> seen(p.size());
            long long ans=0;
            for(int start=0;start<(int)p.size();++start)if(!seen[start]){{
                // 一つの巡回をたどり、各位置が属するグループを記録する。
                vector<int> a;
                for(int i=start;!seen[i];i=p[i]){{
                    seen[i]=true;
                    a.push_back(i{"%" if self.residue else "/"}x.{self.axis});
                }}
                int n=a.size();
                if(n==1)continue;
                // 左端と同じグループの点を結ぶ場合、内側とその点以降を独立に分割できる。
                vector dp(n+1,vector<int>(n+1));
                for(int i=n-1;i>=0;--i){{
                    dp[i]=dp[i+1];
                    for(int j=i+1;j<n;++j)if(a[i]==a[j]){{
                        int gain=dp[i+1][j]+1;
                        for(int r=j+1;r<=n;++r)dp[i][r]=max(dp[i][r],gain+dp[j][r]);
                    }}
                }}
                ans+={self.different}LL*(n-1)+{self.bonus}LL*dp[0][n];
            }}
            return ans;
        }}"""


def cycle_splits(s, b, oracle, seed, log):
    if len(s.fields) != 3 or len(s.domain.constraints) != 1 or b.h == b.w or s.kind != "int64":
        return []
    if any(s.small_bounds(t)[0] != 1 or s.small_bounds(t)[1] != 3 for t in (b.h, b.w)):
        return []
    base = s.domain.constraints[0]["base"]

    def point(h, w, p):
        return {b.h: h, b.w: w, b.field: [[v + base for v in p[i : i + w]] for i in range(0, len(p), w)]}

    def transposition(h, w, j):
        seq = list(range(h * w))
        seq[0], seq[j] = seq[j], seq[0]
        return point(h, w, seq)

    # Two-cycles isolate the weight of a single split. Rectangular shapes
    # distinguish row-major segments from congruence classes.
    probes = [(j, oracle.ask(transposition(2, 3, j))) for j in range(1, 6)]
    models = []
    for axis, residue in product((b.h, b.w), (True, False)):
        width = 2 if axis == b.h else 3
        groups = {True: set(), False: set()}
        for j, y in probes:
            groups[(j % width == 0) if residue else (j < width)].add(y)
        if all(len(w) == 1 for w in groups.values()):
            diff = groups[False].pop()
            gain = groups[True].pop() - diff
            if gain:
                models.append(CycleSplits(b, base, axis, residue, diff, gain))
    if not models:
        return []
    rng = Random(seed)
    tests = [transposition(3, 2, j) for j in range(1, 6)]
    for h, w in ((2, 3), (3, 2), (3, 3)):
        tests.extend(point(h, w, rng.sample(range(h * w), h * w)) for _ in range(10))
    return identify(s, oracle, models, tests, log)


@dataclass(frozen=True)
class PathEnvelope:
    """A path visits one state per layer. Each output constrains one layer."""

    board: Plane
    transpose: bool
    minimize: bool
    moves: tuple
    footprint: tuple
    access: tuple

    def describe(self):
        return {"topology": "layered paths", "operator": "forward-backward optimum", **asdict(self)}

    def evaluate(self, x):
        a = x[self.board.field]
        if self.transpose:
            a = list(zip(*a))
        w = len(a[0])
        opt = min if self.minimize else max

        def neighbors(row, j, offsets):
            return (row[j + d] for d in offsets if 0 <= j + d < w)

        costs = [[sum(neighbors(row, j, self.footprint)) for j in range(w)] for row in a]

        def states(rows, offsets):
            dp = [0] * w
            for row in rows:
                incoming = [opt(neighbors(dp, j, offsets)) for j in range(w)]
                yield incoming
                dp = [row[j] + incoming[j] for j in range(w)]

        left = states(costs, tuple(-d for d in self.moves))
        right = list(states(reversed(costs), self.moves))
        ans = []
        for row, before, after in zip(costs, left, reversed(right)):
            through = [v + p + q for v, p, q in zip(row, before, after)]
            ans.append([opt(neighbors(through, j, self.access)) for j in range(w)])
        if self.transpose:
            ans = zip(*ans)
        return [v for row in ans for v in row]

    def plans(self, s):
        b = self.board
        h, w = (b.w, b.h) if self.transpose else (b.h, b.w)
        area, total = volume(s, b)
        if b.bound(s) * len(self.footprint) * s.fields[h]["max"] >= 1 << 61:
            return
        cells = area * 2 + 3 * s.fields[w]["max"]
        yield Plan(
            "path-envelope",
            "O(H W)",
            total * 20,
            cells,
            s.input_bytes() + cells * 8 + 64 * s.fields[b.h]["max"] + 65536,
        )

    def cpp(self, plan):
        b = self.board
        h, w, (i, j) = (b.w, b.h, "ji") if self.transpose else (b.h, b.w, "ij")

        def offsets(ds):
            return "{" + ", ".join(map(str, ds)) + "}"

        opt = "min" if self.minimize else "max"
        inf = "1LL<<61" if self.minimize else "-(1LL<<61)"
        return f"""
        Answer solve(const Input& x){{
            int h=x.{h},w=x.{w};
            constexpr long long inf={inf};
            // その行の状態を一つ選んだときに加える値。
            auto cost=[&](int i,int j){{
                long long sum=0;
                for(int d:{offsets(self.footprint)}) if(0<=j+d && j+d<w)
                    sum+=x.{b.field}[{i}{" + d" if i == "j" else ""}][{j}{" + d" if j == "j" else ""}];
                return sum;
            }};
            vector<long long> prefix(h*w),suffix(w),next(w),through(w);
            // 先頭から各状態までの最適値を保存する。
            for(int i=0;i<h;++i)for(int j=0;j<w;++j){{
                long long best=i==0?0:inf;
                if(i)for(int d:{offsets(self.moves)})if(0<=j-d && j-d<w)
                    best={opt}(best,prefix[(i-1)*w+j-d]);
                prefix[i*w+j]=best+cost(i,j);
            }}
            Answer ans(x.{b.h},vector<long long>(x.{b.w},inf));
            // 末尾からの値を加え、各マスから選べる状態の中で最適なものを取る。
            for(int i=h-1;i>=0;--i){{
                for(int j=0;j<w;++j){{
                    through[j]=prefix[i*w+j]+suffix[j];
                    next[j]=suffix[j]+cost(i,j);
                }}
                for(int j=0;j<w;++j){{
                    auto& value=ans[{i}][{j}];
                    for(int d:{offsets(self.access)})if(0<=j+d && j+d<w)
                        value={opt}(value,through[j+d]);
                    suffix[j]=inf;
                    for(int d:{offsets(self.moves)})if(0<=j+d && j+d<w)
                        suffix[j]={opt}(suffix[j],next[j+d]);
                }}
            }}
            return ans;
        }}"""


def infer_envelopes(s, b, oracle, seed, log):
    if (s.output.get("height"), s.output["width"]) != (b.h, b.w) or set(s.fields) != {b.h, b.w, b.field}:
        return []
    if any(s.fields[t]["min"] < 1 or not 3 <= s.small_bounds(t)[1] <= 12 for t in (b.h, b.w)):
        return []
    # All states must admit a predecessor, successor, and queried state, even on the border.
    choices = [(0,), (-1, 0), (0, 1), (-1, 0, 1)]
    models = []
    for trans in (False, True):
        offsets = choices + ([(-1, 1)] if s.fields[b.h if trans else b.w]["min"] >= 2 else [])
        models.extend(
            PathEnvelope(b, trans, *args) for args in product((True, False), offsets, offsets, offsets)
        )
    return identify(s, oracle, models, b.probes(s, seed), log)


@dataclass(frozen=True)
class MovingCut:
    board: Plane
    start: tuple
    queries: str
    move: str
    value: str
    mod: int
    flip: bool
    shift: int
    update: tuple
    scale: tuple

    def describe(self):
        return {"topology": "layered path product", "operator": "moving cut", **asdict(self)}

    def evaluate(self, x):
        from domains import DIRECTIONS

        i, j = (x[k] - 1 for k in self.start)
        p = self.mod
        h, w = x[self.board.h], x[self.board.w]
        a = [list(row) for row in x[self.board.field]]
        c, d, e = self.update
        z, r, s = self.scale
        scale = z * pow(r, h - 2, p) * pow(s, w - 2, p) % p
        out = []
        for query in x[self.queries]:
            di, dj = DIRECTIONS[query[self.move]]
            i += di
            j += dj
            a[i][j] = (c * a[i][j] + d * query[self.value] + e) % p
            dp = [0] * (w + 1)
            dp[0] = scale
            for row in a:
                for k, t in enumerate(reversed(row) if self.flip else row):
                    dp[k] = (dp[k] + dp[k - 1]) * (t + self.shift) % p
            out.append(dp[w - 1])
        return out

    def bounded_evaluate(self, x):
        if x[self.board.h] * x[self.board.w] * len(x[self.queries]) <= 200000:
            return self.evaluate(x)

    def plans(self, s):
        from math import isqrt

        area, _ = volume(s, self.board)
        h, w = (s.fields[k]["max"] for k in (self.board.h, self.board.w))
        width = min(h, w, isqrt(area))
        q = s.fields[s.output["length"]]["max"]
        cells = 3 * (area + 2 * h + 2 * w + 4)
        if cells < 1 << 30:
            yield Plan(
                "moving-cut",
                "O(HW + Q min(H,W))",
                12 * area + (4 * width + 20) * q,
                cells,
                4 * cells + s.input_bytes() + 16 * q + 65536,
                "modint",
                (
                    "each edit moves between consecutive layers",
                    "fixed affine update at the destination",
                    "path weight is a product of affine cell weights",
                ),
            )

    def cpp(self, plan):
        b = self.board
        u, v = self.start
        c, d, e = self.update
        z, r, s = self.scale
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int h=x.{b.h},w=x.{b.w},stride=w+2,n=(h+2)*stride;
            vector<Mint> a(n),left(n),right(n);
            auto index=[&](int i,int j){{return i*stride+j;}};
            for(int i=1;i<=h;++i)for(int j=1;j<=w;++j)
                a[index(i,j)]=x.{b.field}[i-1][{"w-j" if self.flip else "j-1"}];
            // 外側の一か所ずつに 1 を置き、始点と終点の境界を扱う。
            left[index(0,1)]=right[index(h+1,w)]=1;
            auto layer=[&](int t,vector<Mint>& dp,int step){{
                for(int i=max(1,t-w);i<=min(h,t-1);++i){{
                    int k=index(i,t-i);
                    dp[k]=(dp[k-step]+dp[k-step*stride])*(a[k]+{self.shift});
                }}
            }};
            for(int t=2;t<=h+w;++t)layer(t,left,1);
            for(int t=h+w;t>=2;--t)layer(t,right,-1);
            Mint scale=Mint({z})*Mint({r}).pow(h-2)*Mint({s}).pow(w-2);
            Mint total=left[index(h,w)];
            int i=x.{u},j={"w+1-" if self.flip else ""}x.{v};
            Answer out;
            for(auto& q:x.{self.queries}){{
                char ch=q.{self.move};
                int di=(ch=='D')-(ch=='U');
                int dj=(ch=='{"L" if self.flip else "R"}')-(ch=='{"R" if self.flip else "L"}');
                // 境界を一段動かす直前に、通り過ぎる層だけを確定する。
                if(di+dj>0)layer(i+j,left,1);
                else layer(i+j,right,-1);
                i+=di;
                j+=dj;
                int k=index(i,j);
                Mint next={c}*a[k]+Mint({d})*q.{self.value}+{e};
                // 変更を受けるのはこのマスを通る経路だけ。
                total+=(next-a[k])*(left[k-1]+left[k-stride])*(right[k+1]+right[k+stride]);
                a[k]=next;
                out.push_back((total*scale).val());
            }}
            return out;
        }}"""


def infer_moving_cut(s, oracle, seed, log):
    from history import matches_observations
    from series_product import prime

    rule = next(r for r in s.domain.constraints if r["kind"] == "walk")
    key = rule["array"]
    move = rule["move"]
    h, w = rule["shape"]
    u, v = rule["start"]
    q = s.fields[key]["length"]
    p = s.output.get("modulus")
    if (
        s.kind != "vector"
        or s.output.get("length") != q
        or s.domain.cases
        or s.shifted
        or not p
        or not 5 <= p < 1 << 30
        or not prime(p)
        or len({h, w, u, v, key, q}) != 6
        or len(s.fields) != 7
    ):
        return []
    name = next(iter(set(s.fields) - {h, w, u, v, key, q}))
    f = s.fields[name]
    elem = f.get("element", {})
    row = s.fields[key]["element"]["fields"]
    if (
        f.get("length") != h
        or elem.get("type") != "row"
        or elem.get("length") != w
        or len(row) != 2
        or s.small_bounds(q)[0] != 1
        or any(s.small_bounds(k)[0] != 2 or s.small_bounds(k)[1] < 3 for k in (h, w))
        or any(s.small_bounds(k)[0] != 1 or s.small_bounds(k)[1] < 2 for k in (u, v))
        or any(r["kind"] not in ("walk", "bound", "product_bound") for r in s.domain.constraints)
    ):
        return []
    value = next(k for k in row if k != move)
    if row[value]["type"] not in ("int", "int64"):
        return []
    lo, hi = s.small_bounds(name + "[$i]")
    low, high = s.small_bounds(key + "[$i]." + value)
    if hi - lo < 2 or low >= high:
        return []

    def probe(i, j, side, c, delta=0, target=0, op=0):
        grid = [[c] * j for _ in range(i)]
        grid[-1][0 if side else -1] += delta
        grid[0][side * (j - 1)] += target
        x = {
            h: i,
            w: j,
            q: 1,
            name: grid,
            u: 1,
            v: j - 1 if side else 2,
            key: [{move: "R" if side else "L", value: low + op}],
        }
        if not s.domain.legal(x) or not s.within_small(x):
            return None
        return oracle.ask(x)[0]

    def diff(i, j, side, c, delta=0):
        a, b = (probe(i, j, side, c, delta, op=t) for t in range(2))
        return None if None in (a, b) else (b - a) % p

    for side, c in product((0, 1), (lo, lo + 1)):
        # Changing the command isolates paths through the destination.
        # A mixed difference with the opposite endpoint identifies
        # orientation and removes the common multiplier.
        t = diff(2, 2, side, c)
        alt = diff(2, 2, side, c, 1)
        if not t or alt is None or t == alt:
            continue
        phi = t * pow(alt - t, -1, p) % p
        shift = (phi - c) % p
        center = probe(2, 2, side, c)
        other = probe(2, 2, 1 - side, c)
        prev = probe(2, 2, side, c, target=1)
        x, y = diff(3, 2, side, c), diff(2, 3, side, c)
        if None in (center, other, prev, x, y):
            continue
        # Only one of the two paths visits the off-diagonal cell.
        z = (2 * other - center) * pow(2 * phi**3, -1, p) % p
        if not z:
            continue
        factor = pow(2 * z * phi**2, -1, p)
        a = (prev - center) * factor % p
        d = t * factor % p
        e = (center * factor - a * c - d * low - shift) % p
        norm = 2 * pow(3 * t * phi, -1, p) % p
        scale = (z, x * norm % p, y * norm % p)
        model = MovingCut(Plane(name, h, w), (u, v), key, move, value, p, bool(side), shift, (a, d, e), scale)
        rng = Random(seed ^ 0x441)
        for i in range(14):
            obj = s.draw(rng, i)
            if model.evaluate(obj) != oracle.ask(obj):
                return []
        if matches_observations(s, model, oracle):
            log("moving-cut", shift=shift, update=model.update, scale=scale, flip=bool(side))
            return [model]
    return []


def grid_flow(x, ranks, inputs, terminal):
    """Coefficients of additive charges on the explicit small dependency graph."""
    a, b = (x[k] for k in ranks)
    n = len(a)
    sources = [[int(not terminal or (i == n - 1 and j == n - 1)) for j in range(n)] for i in range(n)]
    spent = [[0] * n for _ in range(2)]
    own = [0] * n
    for i in reversed(range(n)):
        for j in reversed(range(n)):
            if not i and not j:
                continue
            mass = sources[i][j]
            if a[i] > b[j]:
                own[i] += mass
                spent[0][j] += mass
                sources[i - 1][j] += mass
            else:
                spent[1][i] += mass
                sources[i][j - 1] += mass
    # In a square, either direction crosses a given index the same
    # number of times. Keep one representative for moving-axis charges.
    return [
        sources[0][0],
        sum(own),
        *(sum(w * v for w, v in zip(f, x[k], strict=True)) for f in (own, *spent) for k in inputs),
    ]


@dataclass(frozen=True)
class AxisElimination:
    ranks: tuple
    inputs: tuple
    terminal: bool
    weights: tuple
    mod: int

    def describe(self):
        return dict(topology="priority grid", operator="axis elimination", **asdict(self))

    def evaluate(self, x):
        row = grid_flow(x, self.ranks, self.inputs, self.terminal)
        return sum(t * v for t, v in zip(row, self.weights, strict=True)) % self.mod

    def bounded_evaluate(self, x):
        if len(x[self.ranks[0]]) <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.ranks[0]]["length"]]["max"]
        if n >= 1 << 28:
            return
        yield Plan(
            "priority-grid",
            "O(N)",
            n * (78 + 24 * len(self.inputs)),
            12 * n,
            s.input_bytes() + 104 * n + 65536,
            "modint",
            ("two priority lists", "one predecessor per cell", "linear additive charges"),
        )

    def cpp(self, plan):
        a, b = self.ranks
        k = len(self.inputs)

        def dot(t):
            v = self.weights[2 + k * t : 2 + k * (t + 1)]
            return (
                "+".join(f"Mint({w})*Mint(x.{key}[i])" for w, key in zip(v, self.inputs, strict=True) if w)
                or "Mint(0)"
            )

        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{a}.size();
            vector<pair<int,int>> order(2*n);
            for(int i=0;i<n;++i){{
                order[x.{a}[i]-1]={{0,i}};
                order[x.{b}[i]-1]={{1,i}};
            }}
            // 各軸で残っている位置の両隣と、そこに集まった始点の個数を持つ。
            struct Item{{int prev,next;Mint count,price;}};
            vector<vector<Item>> axis(2,vector<Item>(n));
            Mint total[2]={{}},answer=Mint({self.weights[0]})*{"1" if self.terminal else "Mint(n)*n"};
            for(int i=0;i<n;++i){{
                int w={"i==n-1" if self.terminal else "1"};
                axis[0][i]={{i-1,i+1,w,{dot(2)}}};
                axis[1][i]={{i-1,i+1,w,{dot(1)}}};
                for(int t=0;t<2;++t)total[t]+=axis[t][i].price*w;
                if(i)answer+=(Mint({self.weights[1]})+{dot(0)})*{"1" if self.terminal else "Mint(n-i)*n"};
            }}
            // 最大の順位を持つ行または列は、どの相手に対しても同じ向きに進む。
            for(int rank=2*n-1;rank>=2;--rank){{
                auto [t,i]=order[rank];
                auto& cur=axis[t][i];
                auto& dest=axis[t][cur.prev];
                answer+=cur.count*(i-cur.prev)*total[1-t];
                total[t]+=cur.count*(dest.price-cur.price);
                dest.count+=cur.count;
                dest.next=cur.next;
                if(cur.next<n)axis[t][cur.next].prev=cur.prev;
            }}
            return answer.val();
        }}"""


def infer_elimination(s, oracle, seed, log):
    from identify import consistent
    from linear_fit import ObservedSystem, back_substitute

    rules = s.domain.constraints
    if (
        s.kind != "modular"
        or len(rules) != 1
        or rules[0]["kind"] != "joint_permutation"
        or len(rules[0]["arrays"]) != 2
        or s.domain.cases
        or s.missing is not None
    ):
        return []
    r = rules[0]
    a, b = r["arrays"]
    if sorted(r["fixed"]) != sorted([[a, 1, 1], [b, 1, 2]]) and sorted(r["fixed"]) != sorted(
        [[a, 1, 2], [b, 1, 1]]
    ):
        return []
    n = s.fields[a]["length"]
    keys = tuple(k for k in s.fields if k not in (n, a, b))
    if (
        not 1 <= len(keys) <= 4
        or not 4 <= s.small_bounds(n)[1] <= 32
        or any(
            s.fields[k].get("length") != n
            or s.fields[k].get("element", {}).get("type") not in ("int", "int64")
            or set(s.fields[k]) != {"element", "length", "type"}
            for k in keys
        )
    ):
        return []
    mod = s.output["modulus"]
    size = 2 + 3 * len(keys)
    systems = [ObservedSystem(size, mod) for _ in range(2)]
    rng = Random(seed)
    for j in range(size * 6):
        x = s.draw(rng, j)
        features = [grid_flow(x, (a, b), keys, flag) for flag in (False, True)]
        pred = [eq.predict(row) for eq, row in zip(systems, features, strict=True) if not eq.failure]
        if not pred:
            return []
        if None not in pred and len(set(pred)) == 1:
            if sum(not eq.failure for eq in systems) == 1:
                break
            continue
        y = oracle.ask(x)
        for eq, row in zip(systems, features, strict=True):
            if not eq.failure:
                eq.add(row, y, j)
    pool = []
    for terminal, eq in enumerate(systems):
        if not eq.failure and len(eq.pivots) == size:
            weights = back_substitute(eq.pivots, mod)
            if any(weights[2 + len(keys) :]):
                pool.append(AxisElimination((a, b), keys, bool(terminal), weights, mod))
    if len(pool) != 1:
        return []
    for i in range(16):
        oracle.ask(s.draw(rng, i + 2))
    live = consistent(s, oracle, pool)
    if live:
        log("priority-grid", **live[0].describe())
    return live
