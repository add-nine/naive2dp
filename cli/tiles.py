"""Factor responses on two sequences into local moves on a prefix lattice."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from math import gcd
from random import Random

from history import matches_observations
from indexed import Plan
from residual import Unsupported


def pattern(word):
    # Canonical names for the distinct values, in order of occurrence.
    ids = {}
    return tuple(ids.setdefault(c, len(ids)) for c in word)


@dataclass(frozen=True)
class Move:
    x: int
    y: int
    guard: tuple
    weight: int

    def fits(self, a, b, i, j):
        return (
            i >= self.x
            and j >= self.y
            and (not self.guard or pattern(a[i - self.x : i] + b[j - self.y : j]) == self.guard)
        )

    def condition(self):
        terms = []
        if self.x:
            terms.append(f"i>={self.x}")
        if self.y:
            terms.append(f"j>={self.y}")
        refs = [f"a[i-{k}]" for k in range(self.x, 0, -1)] + [f"b[j-{k}]" for k in range(self.y, 0, -1)]
        seen = {}
        for v, label in zip(refs, self.guard):
            if label in seen:
                terms.append(f"{v}=={seen[label]}")
            else:
                terms.extend(f"{v}!={p}" for p in seen.values())
                seen[label] = v
        return "&&".join(terms)


def value(a, b, moves, mod):
    """Full table for inference and verification, independent of the chosen schedule."""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    dp[0][0] = int(bool(mod))
    for i, row in enumerate(dp):
        for j in range(len(row)):
            if not (i or j):
                continue
            arcs = ((dp[i - t.x][j - t.y], t.weight) for t in moves if t.fits(a, b, i, j))
            if mod:
                row[j] = sum(v * w for v, w in arcs) % mod
            else:
                row[j] = min(v + w for v, w in arcs)
    return dp[-1][-1]


@dataclass(frozen=True)
class PrefixTiles:
    first: str
    second: str
    threshold: str
    sign: int
    modulus: int
    moves: tuple[Move, ...]

    @property
    def rows(self):
        return 1 + max(t.x for t in self.moves)

    def slopes(self):
        if not self.threshold or any(t.weight < 0 for t in self.moves):
            return None
        # All unbalanced moves have unit displacement. A trip away from the
        # segment between the start and end diagonals must also come back.
        slopes = tuple(min(t.weight for t in self.moves if (t.x - t.y) * s > 0) for s in (1, -1))
        return slopes if min(slopes) > 0 else None

    def describe(self):
        return {
            "topology": "alignment",
            "operator": "prefix-tiles",
            "rows": self.rows,
            "diagonal_costs": self.slopes(),
            **asdict(self),
        }

    def evaluate(self, obj):
        y = self.sign * value(obj[self.first], obj[self.second], self.moves, self.modulus)
        return y <= obj[self.threshold] if self.threshold else y

    def plans(self, schema):
        n, m = (schema.fields[schema.fields[k]["length"]]["max"] for k in (self.first, self.second))
        if max(n, m) >= 2**30:
            return
        if not self.modulus:
            limit = 2 ** (31 if schema.kind == "int" else 60)
            if (n + m) * max(abs(t.weight) for t in self.moves) >= limit:
                return
        work = len(self.moves) + 1
        size = 4 if self.modulus else 8
        full = (m + 1) * self.rows
        yield Plan(
            "prefix-rows",
            "O(N M × moves)",
            (n + 1) * (m + 1) * work,
            full,
            size * full,
            "modint" if self.modulus else "int64",
        )
        if slopes := self.slopes():
            k = schema.fields[self.threshold]["max"]
            # Total absolute displacement cannot exceed K/min(slopes).
            width = k // min(slopes) + 1
            if width < 2**30 and k < 2**60:
                cells = (width + 2) * self.rows
                yield Plan(
                    "prefix-band",
                    "O(N (1 + K / min_cost) × moves)",
                    (n + 1) * (width + 2) * work,
                    cells,
                    size * cells,
                )

    def cpp(self, plan):
        band = plan.schedule == "prefix-band"
        if self.modulus:
            header = "#include <atcoder/modint>"
            typ = f"using V=atcoder::static_modint<{self.modulus}>;"
            empty, initial, result = "V(0)", "1", "answer.val()"
        else:
            header = ""
            typ = "using V=long long; constexpr V inf=1LL<<61;"
            empty, initial = "inf", "0"
            result = "answer" if self.sign > 0 else "-answer"
            if self.threshold:
                result += f"<=x.{self.threshold}"
        setup = "int width=m+1;"
        lo, hi, index, last = "0", "m", "j", "m"
        if band:
            left, right = self.slopes()
            setup = f"""
            // 終点とのずれに必要な費用を先に引き、残りで往復できる幅を求める。
            int d=n-m;
            long long rest=x.{self.threshold}-{left}LL*max(d,0)-{right}LL*max(-d,0);
            if(rest<0)return false;
            int extra=rest/{left + right}LL;
            int low=min(0,d)-extra, high=max(0,d)+extra;
            // 対角線 i-j を添字にする。両端の番兵は到達不能のままにする。
            int width=high-low+3;
            """
            lo, hi, index, last = "max(0,i-high)", "min(m,i-low)", "i-j-low+1", "d-low+1"
        code = []
        for t in self.moves:
            delta = t.y - t.x if band else -t.y
            cell = f"dp[(i-{t.x})%rows][k{delta:+d}]" if t.x else f"row[k{delta:+d}]"
            cell = cell.replace("+0]", "]")
            if self.modulus:
                term = cell if t.weight == 1 else f"{cell}*{t.weight}"
                action = f"v+={term};"
            else:
                term = cell if not t.weight else f"{cell}{t.weight:+d}LL"
                action = f"v=min(v,{term});"
            code.append(f"if({t.condition()}){action}")
        return f"""
        {header}
        Answer solve(const Input& x){{
            {typ}
            const auto& a=x.{self.first};
            const auto& b=x.{self.second};
            int n=a.size(),m=b.size();
            {setup}
            // 最も遠い遷移元の行までを残し、古い行を上書きする。
            constexpr int rows={self.rows};
            vector<vector<V>> dp(rows,vector<V>(width,{empty}));
            for(int i=0;i<=n;++i){{
                auto& row=dp[i%rows];
                fill(row.begin(),row.end(),{empty});
                for(int j={lo};j<={hi};++j){{
                    int k={index};
                    auto& v=row[k];
                    if(!i&&!j){{v={initial};continue;}}
                    // 両方の末尾の一致関係から、使える遷移を選ぶ。
                    {chr(10).join(code)}
                }}
            }}
            V answer=dp[n%rows][{last}];
            return {result};
        }}"""


def layout(schema):
    if schema.kind not in ("int", "int64", "modular", "bool") or schema.domain.constraints:
        return
    fields = schema.fields
    names = [k for k, s in fields.items() if s["type"] in ("string", "array")]
    if len(names) != 2 or len(schema.lengths) != 2:
        return
    a, b = names
    x, y = fields[a], fields[b]
    if x["type"] != y["type"] or any(s.get("offset") for s in (x, y)):
        return
    if x["type"] == "string":
        alphabet = list(dict.fromkeys(c for c in x["alphabet"] if c in y["alphabet"]))
    else:
        if any(s["element"]["type"] not in ("int", "int64") for s in (x, y)):
            return
        bounds = [schema.small_bounds(k + "[$i]") for k in names]
        low = max(v[0] for v in bounds)
        alphabet = list(range(low, min(low + 4, min(v[1] for v in bounds) + 1)))
    if len(alphabet) < 2:
        return
    rest = set(fields) - schema.lengths - set(names)
    if len(rest) != int(schema.kind == "bool"):
        return
    limit = next(iter(rest), "")
    if limit:
        if fields[limit]["type"] not in ("int", "int64") or fields[limit]["min"] < 0:
            return
        lo, hi = schema.small_bounds(limit)
        if lo > 1 or hi < 1:
            return
    for key in schema.lengths:
        lo, hi = schema.small_bounds(key)
        if lo > 1 or hi < 4:
            return
    return a, b, limit, alphabet[:4]


def infer_tiles(schema, oracle, seed, log):
    shape = layout(schema)
    if not shape:
        return []
    first, second, key, alphabet = shape
    left, right = (schema.fields[k]["length"] for k in (first, second))
    mod = schema.output.get("modulus", 0)
    pack = "".join if schema.fields[first]["type"] == "string" else list
    symbols = range(len(alphabet))

    low, high = schema.small_bounds(key) if key else (0, 0)
    high = min(high, 64)
    clipped = bool(key) and high == schema.fields[key]["max"]

    @cache
    def observe(a, b):
        x = {
            left: len(a),
            right: len(b),
            first: pack(alphabet[i] for i in a),
            second: pack(alphabet[i] for i in b),
        }
        if not key:
            return oracle.ask(x)
        # Invert the threshold only where it is observable. At the lower
        # endpoint a true answer can mean either zero or one.
        l, r = low, high

        def test(k):
            return oracle.ask({**x, key: k})

        if test(low):
            return low
        if not test(high):
            if clipped:
                return high + 1
            raise Unsupported("threshold beyond observable range")
        while r - l > 1:
            mid = (r + l) // 2
            if test(mid):
                r = mid
            else:
                l = mid
        return r

    def recover(sign):
        def gap(transpose):
            def f(word):
                p, q = word, (0,)
                return sign * observe(q, p) if transpose else sign * observe(p, q)

            if mod:
                # With one symbol on the opposite side, changing the first
                # symbol cancels every two-sided last move after two more steps.
                delta = [(f((1,) + (0,) * i) - f((0,) * (i + 1))) % mod for i in (2, 3)]
                if gcd(delta[0], mod) != 1:
                    raise Unsupported("unobservable boundary ratio")
                return delta[1] * pow(delta[0], -1, mod) % mod
            if clipped:
                # For a repeated symbol against one symbol, at most two
                # positions belong to a joint move. After that, every new
                # position costs exactly one gap. Keep the full censoring
                # interval when K never reveals zero or a cost above high.
                curve = [f((0,) * n) for n in (1, 2, 3, 4)]

                if curve[1] > high:
                    return high + 1

                def clamp(v):
                    return min(high + 1, max(low, v))

                for slope in range(high + 2):
                    for start in range(high + 2):
                        if start > curve[0] + slope and curve[0] <= high:
                            continue
                        if [clamp(start + i * slope) for i in range(3)] == curve[1:]:
                            return slope
                raise Unsupported("nonlinear boundary")
            return f((0,) * 4) - f((0,) * 3)

        moves = [Move(1, 0, (), gap(False)), Move(0, 1, (), gap(True))]
        if key and min(t.weight for t in moves) < 0:
            raise Unsupported("negative threshold cost")
        # Induction by total length. Every proper split already has its
        # contribution in the closure of the shorter moves.
        for r, s in ((1, 1), (1, 2), (2, 1), (2, 2)):
            for word in product(symbols, repeat=r + s):
                if pattern(word) != word:
                    continue
                a, b = word[:r], word[r:]
                y = sign * observe(a, b)
                known = value(a, b, moves, mod)
                if mod:
                    w = (y - known) % mod
                    if not w:
                        continue
                else:
                    if clipped and y > high and known > high:
                        continue
                    if key and low == 1 and y == 1 and (not known or observe(a * 2, b * 2) == 1):
                        y = 0
                    if known < y:
                        raise Unsupported("a split improves the observed optimum")
                    if known == y:
                        continue
                    w = y
                moves.append(Move(r, s, word, w))
        if len(moves) == 2:
            raise Unsupported("no interaction")
        return PrefixTiles(first, second, key, sign, mod, tuple(moves))

    candidates = []
    for sign in (1,) if mod or key else (1, -1):
        try:
            model = recover(sign)
        except Unsupported as error:
            log("prefix-tiles", declined=str(error))
            continue
        # Repeated symbols and correlated sequences stress diagonals which
        # uniform samples on a large alphabet almost never visit.
        rng = Random(seed ^ 0x2A78)
        for i in range(24):
            n = rng.randint(3, min(10, schema.small_bounds(left)[1]))
            m = rng.randint(3, min(10, schema.small_bounds(right)[1]))
            a = tuple(rng.choices(symbols, k=n))
            b = tuple(rng.choices(symbols, k=m))
            if i % 3 == 0:
                b = (a * 4)[:m]
            if i % 3 == 1:
                b = (a[1:] + a[:1]) * 4
                b = b[:m]
            try:
                observe(a, b)
            except Unsupported:
                pass
        if matches_observations(schema, model, oracle):
            candidates.append(model)
            log("prefix-tiles", moves=len(model.moves), rows=model.rows, diagonal_costs=model.slopes())
    return candidates
