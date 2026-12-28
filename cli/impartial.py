"""Recover impartial games by comparing a position with a second component."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from random import Random

from choices import columns, ref
from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


def mex(values):
    used = set(values)
    return next(i for i in range(len(used) + 1) if i not in used)


@dataclass(frozen=True)
class Game:
    array: str
    left: str
    right: str
    invert: bool
    limits: tuple = ()
    closed: bool = False
    reorder: bool = False

    def describe(self):
        return {"topology": "independent subgames", **asdict(self)}

    def evaluate(self, x):
        # Solve the small positions by the definition of mex. No period
        # assumption or coordinate compression is used in the interpreter.
        z = 0
        if self.limits:
            u, v = (a + b * x[self.left] + c * x[self.right] for a, b, c in self.limits)

            @cache
            def pile(t):
                return mex(pile(t - d) for d in range(u, min(v, t) + 1))

            for t in x[self.array]:
                z ^= pile(t)
        else:
            spans = []
            for e in x[self.array]:
                a, b = e[self.left], e[self.right]
                if self.reorder and b < a:
                    a, b = b, a
                b += self.closed
                if b <= a:
                    z ^= 1
                else:
                    spans.append((a, b))

            @cache
            def solve(l, r):
                return mex(solve(l, i) ^ solve(j, r) for i, j in spans if l <= i < j <= r)

            if spans:
                z ^= solve(min(i for i, _ in spans), max(j for _, j in spans))
        return bool(z) != self.invert

    def plans(self, s):
        arr = s.fields[self.array]
        n = s.fields[arr["length"]]["max"]
        cases = (s.domain.cases or {}).get("max", 1)
        if n >= 2**29:
            return
        if self.limits:
            yield Plan("periodic-mex", "O(N)", cases * n * 6, 1, 256)
        else:
            fields = arr["element"]["fields"].values()
            d = min(2 * n, max(t["max"] for t in fields) - min(t["min"] for t in fields) + 1 + self.closed)
            yield Plan(
                "interval-mex",
                "O(D² N)",
                cases * (4 * d * d * (n + 1) + 8 * n * n.bit_length()),
                d * d + 6 * n,
                4 * d * d + 128 * (d + n) + 65536,
            )

    def cpp(self, plan):
        if self.limits:
            u, v = (
                linear_cpp(w, ("1", "(long long)x." + self.left, "(long long)x." + self.right))
                for w in self.limits
            )
            body = f"""
            // 一山の値は、取れる最小個数ごとに一つ増え、最小と最大の和で繰り返す。
            long long low={u},high={v};
            for(long long t:x.{self.array})ans^=t%(low+high)/low;
            """
        else:
            body = f"""
            vector<pair<long long,long long>> moves;
            vector<long long> keys;
            for(auto e:x.{self.array}){{
                long long l=e.{self.left},r=e.{self.right};
                {"if(r<l)swap(l,r);" if self.reorder else ""}
                {"++r;" if self.closed else ""}
                if(l>=r){{ans^=1; continue;}}
                moves.emplace_back(l,r);
                keys.push_back(l);
                keys.push_back(r);
            }}
            // 端点の相対順序だけを残す。
            sort(keys.begin(),keys.end());
            keys.erase(unique(keys.begin(),keys.end()),keys.end());
            for(auto& [a,b]:moves){{
                a=lower_bound(keys.begin(),keys.end(),a)-keys.begin();
                b=lower_bound(keys.begin(),keys.end(),b)-keys.begin();
            }}
            int d=keys.size(),m=moves.size();
            vector dp(d,vector<int>(d));
            vector<int> used(m+1);
            for(int l=d-1;l>=0;--l)for(int r=l+1;r<d;++r){{
                fill(used.begin(),used.end(),0);
                // 一手選ぶと左右は独立する。移動先にない最小の非負整数を求める。
                for(auto [a,b]:moves)if(l<=a && b<=r){{
                    int g=dp[l][a]^dp[b][r];
                    if(g<=m)used[g]=1;
                }}
                while(used[dp[l][r]])++dp[l][r];
            }}
            if(d)ans^=dp[0][d-1];
            """
        return f"""Answer solve(const Input& x){{
            long long ans=0;
            {body}
            return ans{"==" if self.invert else "!="}0;
        }}"""


def removals(s, oracle, n, col):
    if len(s.fields) != 4 or len(s.domain.constraints) != 1:
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "bound" or rule.get("coeff"):
        return []
    a, b = rule["left"], rule["right"]
    if {a, b} != s.fields.keys() - {n, col.array}:
        return []
    if any(
        s.fields[k]["type"] != "int"
        or s.fields[k]["min"] != 1
        or s.small_bounds(k)[0] != 1
        or s.small_bounds(k)[1] < 3
        for k in (a, b)
    ):
        return []
    lo, hi = s.small_bounds(ref(col))
    if col.minimum < 0 or lo != 1 or not 5 <= hi <= 80:
        return []

    def obj(u, v, t):
        return {a: u, b: v, n: len(t), col.array: t}

    # Two identical independent components must cancel. Single components
    # expose the first winning size and the next losing size.
    invert = oracle.ask(obj(1, 1, [1, 1]))
    eq = []
    for u, v in ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3)):
        y = [oracle.ask(obj(u, v, [t])) != invert for t in range(1, min(hi, 9) + 1)]
        if not any(y) or not any(not t for t in y[y.index(True) + 1 :]):
            return []
        start = y.index(True) + 1
        end = y.index(False, start) + 1
        eq.append(((1, u, v), start, end - start))
    bounds = tuple(fit_integer(((x, row[j]) for x, *row in eq), unique=True) for j in (0, 1))
    if not all(bounds):
        return []
    # Positivity and order must hold for every 1 <= a <= b, not only at probes.
    p, q = bounds
    if any(min(sum(t), t[2], t[1] + t[2]) < 0 for t in (p, [v - u for u, v in zip(p, q)])) or sum(p) < 1:
        return []
    if max(abs(w) for pair in bounds for w in pair) > 2**20:
        return []
    return [Game(col.array, a, b, invert, bounds)]


def infer_games(s, oracle, seed, log):
    cols = columns(s)
    if not 1 <= len(cols) <= 2 or len({c.array for c in cols}) != 1:
        return []
    (n,) = s.lengths
    if s.small_bounds(n)[0] != 1 or not 3 <= s.small_bounds(n)[1] <= 14 or s.fields[n]["min"] < 1:
        return []
    if len(cols) == 1 and not cols[0].attr:
        if result := infer_threshold(s, oracle, n, cols[0].array, log):
            return result
        models = removals(s, oracle, n, cols[0])
    elif len(cols) == 2 and all(c.attr for c in cols) and len(s.fields) == 2:
        u, v = cols
        if any(max(abs(c.minimum), abs(c.maximum)) >= 2**60 for c in cols):
            return []
        if s.domain.constraints:
            if s.domain.constraints != [
                {"kind": "bound", "left": ref(u).replace("$i", "*"), "right": ref(v).replace("$i", "*")}
            ]:
                return []
            modes = [(u, v, False)]
        else:
            modes = [(u, v, False), (v, u, False), (u, v, True)]
        models = [
            Game(a.array, a.attr, b.attr, invert, closed=touch, reorder=swap)
            for a, b, swap in modes
            for invert, touch in product((False, True), repeat=2)
        ]
    else:
        return []
    rng = Random(seed + 495)

    def probes():
        if len(cols) == 2:
            lo = max(s.small_bounds(ref(c))[0] for c in cols)
            hi = min(s.small_bounds(ref(c))[1] for c in cols)
            if hi - lo >= 3:
                intervals = [(0, 1), (1, 2), (0, 2), (2, 3), (1, 1), (2, 0)]
                for l, r in product(intervals, repeat=2):
                    x = {n: 2, u.array: [{u.attr: lo + i, v.attr: lo + j} for i, j in (l, r)]}
                    if s.domain.legal(x):
                        yield x
        for i in range(25):
            yield s.draw(rng, i, size=2 + i % 4)

    return identify(s, oracle, models, probes(), log) if models else []


@dataclass(frozen=True)
class BoundaryGame:
    length: str
    field: str
    reverse: bool
    success: bool
    gate: tuple
    coefficients: tuple

    def describe(self):
        return {"topology": "interval", "operator": "two-sided-threshold", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field][:: -1 if self.reverse else 1]
        i, j = self.gate

        @cache
        def threshold(w):
            if not w:
                return 0
            terms = w[-1], threshold(w[:-1]), threshold(w[:-1][::-1]), 1
            if terms[i] <= terms[j]:
                return 0
            return max(0, sum(c * t for c, t in zip(self.coefficients, terms, strict=True)))

        return (a[0] > threshold(tuple(a[1:]))) == self.success

    def bounded_evaluate(self, x):
        if x[self.length] <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        total = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        a, b, c, d = map(abs, self.coefficients)
        bound = a * s.fields[self.field]["element"]["max"] + d
        if bound * (1 + (b + c) * n) >= 1 << 61:
            return
        yield Plan("boundary-game", "O(N^2)", total * n * 10, 2 * (n + 1), s.input_bytes() + 16 * n + 65536)

    def cpp(self, plan):
        terms = "z", "same", "other", "1"
        i, j = self.gate
        f = linear_cpp(self.coefficients, terms)
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.length};
            auto at=[&](int j){{return x.{self.field}[{"n-1-j" if self.reverse else "j"}];}};
            auto update=[](long long z,long long same,long long other){{
                if({terms[i]}<={terms[j]})return 0LL;
                return max(0LL,{f});
            }};
            // 両端から見た勝敗の境界を、短い区間から順に計算する。
            vector<long long> left(n+1),right(n+1);
            for(int len=1;len<n;++len)for(int l=1;l+len<=n;++l){{
                long long u=update(at(l+len-1),left[l],right[l]);
                right[l]=update(at(l),right[l+1],left[l+1]);
                left[l]=u;
            }}
            return at(0){">" if self.success else "<="}left[1];
        }}"""


def infer_threshold(s, oracle, n, field, log):
    if len(s.fields) != 2 or s.domain.constraints and any(r["kind"] != "sum" for r in s.domain.constraints):
        return []
    f = s.fields[field].get("element", {})
    if (
        f.get("type") not in ("int", "int64")
        or f["min"] != 1
        or s.fields[n]["min"] != 1
        or s.small_bounds(n)[1] < 4
        or s.fields[n]["max"] > 6000
    ):
        return []
    lo, cap = s.small_bounds(field + "[$i]")
    if lo != 1 or cap < 4:
        return []
    cap = min(cap, 8)

    def ask(w):
        return oracle.ask({n: len(w), field: list(w)})

    success = bool(ask((1,)))
    if ask((cap,)) != success:
        return []
    candidates = []
    for rev in (False, True):

        @cache
        def measure(w, rev=rev):
            # Only the first positive response identifies an exact boundary.
            # An all-negative column gives a lower bound, never an equality.
            l, h = 0, cap + 1
            while h - l > 1:
                mid = (l + h) // 2
                t = (mid,) + w
                if ask(t[::-1] if rev else t) == success:
                    h = mid
                else:
                    l = mid
            return l

        if measure((1,)) >= measure((3,)):
            continue
        samples = []
        for length in range(1, 4):
            for w in product(range(1, 4), repeat=length):
                u, v = measure(w[:-1]), measure(w[:-1][::-1])
                if max(u, v) < cap:
                    samples.append(((w[-1], u, v, 1), measure(w)))
        if not any(y == 0 for x, y in samples):
            continue
        for i, j in product(range(3), repeat=2):
            if i == j or any(x[i] <= x[j] and y for x, y in samples):
                continue
            weights = fit_integer(((x, y) for x, y in samples if x[i] > x[j] and y < cap), unique=True)
            if not weights or sum(max(0, w) for w in weights[1:3]) > 1:
                continue
            if any(sum(w * t for w, t in zip(weights, x, strict=True)) < cap for x, y in samples if y == cap):
                continue
            candidates.append(BoundaryGame(n, field, rev, success, (i, j), weights))
    if not candidates:
        return []
    rng = Random(126)
    return identify(s, oracle, candidates, (s.draw(rng, i) for i in range(30)), log)
