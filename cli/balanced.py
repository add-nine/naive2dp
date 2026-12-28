"""Recover a stationary local rule on complete trees from level-wise observations."""

import json
from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from contract import cpp_char
from identify import identify
from indexed import Plan


def pattern(values):
    return sum(t << j for j, t in enumerate(values))


def equivalent(a, b, depth):
    """A synchronized product certifies equality up to a per-level bit flip.

    Each pair is reachable on a common input. Child blocks are independent,
    so the Cartesian power gives exactly the next relation.
    """
    pairs = {(0, 0), (1, 1)}
    for _ in range(depth):
        result = set()
        for block in product(pairs, repeat=a.arity):
            i, j = zip(*block, strict=True)
            result.add((a.gate[pattern(i)], b.gate[pattern(j)]))
        if len({u ^ v for u, v in result}) != 1:
            return False
        if result == pairs:
            return True
        pairs = result
    return True


@dataclass(frozen=True)
class EditTree:
    field: str
    one: str
    arity: int
    gate: tuple

    def describe(self):
        return dict(topology="complete tree", operator="minimum change", **asdict(self))

    def evaluate(self, x):
        d = self.arity
        values = [(int(c == self.one), int(c != self.one)) for c in x[self.field]]
        while len(values) > 1:
            parent = []
            for start in range(0, len(values), d):
                rows = values[start : start + d]
                cost = [len(x[self.field]) + 1] * 2
                for i, j in enumerate(self.gate):
                    cost[j] = min(cost[j], sum(t[i >> k & 1] for k, t in enumerate(rows)))
                parent.append(cost)
            values = parent
        return max(values[0])

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 256:
            return self.evaluate(x)

    def plans(self, s):
        n = self.arity ** s.fields[s.fields[self.field]["length"]]["max"]
        if n >= 2**29:
            return
        yield Plan(
            "gate-reduction",
            "O(N B 2^B)",
            n * (self.arity + 1) * (1 << self.arity),
            2 * n,
            s.input_bytes() + 65536 + 8 * n,
            "int64",
            ("same Boolean operator at every internal node", "disjoint child blocks"),
        )

    def cpp(self, plan):
        table = ", ".join(map(str, self.gate))
        return f"""Answer solve(const Input& x){{
            constexpr int arity={self.arity},gate[]={{{table}}};
            int n=x.{self.field}.size();
            // 各区間を 0 と 1 にする最小変更回数を持つ。
            vector<array<int,2>> dp(n);
            for(int i=0;i<n;++i){{
                int v=x.{self.field}[i]=={cpp_char(self.one)};
                dp[i]={{v,1-v}};
            }}
            for(int m=n;m>1;m/=arity)for(int i=0;i<m;i+=arity){{
                array<int,2> cost={{n,n}};
                for(int s=0;s<(1<<arity);++s){{
                    int sum=0;
                    for(int j=0;j<arity;++j)sum+=dp[i+j][s>>j&1];
                    cost[gate[s]]=min(cost[gate[s]],sum);
                }}
                dp[i/arity]=cost;
            }}
            // 元の値の費用は 0 なので、もう一方の費用を返す。
            return max(dp[0][0],dp[0][1]);
        }}"""


def infer_gates(s, oracle, log, n, f, t):
    d = t["power_base"]
    if d not in (2, 3) or len(t["alphabet"]) != 2 or not 2 <= s.small_bounds(n)[1] <= 4:
        return []
    zero, one = t["alphabet"]
    examples = [{n: 1, f: "".join(bits)} for bits in product((zero, one), repeat=d)]
    answers = [oracle.ask(x) for x in examples]
    if not all(1 <= v <= d for v in answers):
        return []
    pool = []
    for word in range(1, (1 << (1 << d)) - 1):
        gate = tuple((word >> i) & 1 for i in range(1 << d))
        model = EditTree(f, one, d, gate)
        if all(model.evaluate(x) == v for x, v in zip(examples, answers, strict=True)) and not any(
            equivalent(model, p, s.fields[n]["max"]) for p in pool
        ):
            pool.append(model)

    def probes():
        rng = Random(9231)
        for _ in range(80):
            yield {n: 2, f: "".join(rng.choices((zero, one), k=d * d))}

    return identify(s, oracle, pool, probes(), log) if pool else []


@dataclass(frozen=True)
class Knockout:
    field: str
    depth: str
    maximize: bool
    accumulate: bool

    def describe(self):
        return dict(topology="complete tree", operator="surviving representative", **asdict(self))

    def evaluate(self, x):
        opt = max if self.maximize else min
        pay = x[self.field]

        def reward(i, j):
            return sum(pay[i][:j]) if self.accumulate else pay[i][j - 1] if j else 0

        def merge(i, h):
            if h == 0:
                return {i: 0}
            a, b = merge(i, h - 1), merge(i + (1 << (h - 1)), h - 1)
            out = {}
            for u, p in a.items():
                for v, q in b.items():
                    for winner, loser in ((u, v), (v, u)):
                        y = p + q + reward(loser, h - 1)
                        out[winner] = opt(out.get(winner, y), y)
            return out

        h = x[self.depth]
        return opt(v + reward(i, h) for i, v in merge(0, h).items())

    def bounded_evaluate(self, x):
        if x[self.depth] <= 6:
            return self.evaluate(x)

    def plans(self, s):
        h = s.fields[self.depth]["max"]
        n = 1 << h
        f = s.fields[self.field]["element"]
        if h * n * max(abs(f["min"]), abs(f["max"])) >= 2**61:
            return
        yield Plan(
            "representative-tree",
            "O(N log N)",
            8 * n * h,
            2 * n,
            65536 + s.input_bytes() + 32 * n,
            "int64",
            ("rewards paid at elimination", "independent tournament halves"),
        )

    def cpp(self, plan):
        opt = "max" if self.maximize else "min"
        update = "+=" if self.accumulate else "="
        return f"""Answer solve(const Input& x){{
            int n=x.{self.field}.size();
            vector<long long> dp(n),reward(n);
            // 各候補が勝ち残った場合に、他の参加者から得る得点を記録する。
            auto best=[&](int l,int r){{
                long long ans=dp[l]+reward[l];
                for(int i=l+1;i<r;++i)ans={opt}(ans,dp[i]+reward[i]);
                return ans;
            }};
            for(int h=0;h<x.{self.depth};++h){{
                int w=1<<h;
                for(int j=0;j<n;j+=2*w){{
                    long long l=best(j,j+w),r=best(j+w,j+2*w);
                    for(int i=j;i<j+2*w;++i){{
                        dp[i]+=i<j+w?r:l;
                        reward[i]{update}x.{self.field}[i][h];
                    }}
                }}
            }}
            return best(0,n);
        }}"""


def infer_balanced(s, oracle, log):
    if s.kind == "modular" and not any(f.get("power_base") for f in s.fields.values()):
        return infer_cube_fold(s, oracle, 0, log)
    if any(f.get("power_base") and f.get("offset") for f in s.fields.values()):
        return lattice(s, oracle, log)
    if (
        len(s.fields) != 2
        or s.kind not in ("int64", "int")
        or len(s.lengths) != 1
        or s.domain.cases
        or s.domain.constraints
    ):
        return []
    n = next(iter(s.lengths))
    (f,) = s.fields.keys() - {n}
    t = s.fields[f]
    if s.fields[n]["min"] != 1 or s.small_bounds(n)[0] != 1:
        return []
    if t["type"] == "string" and t.get("power_base"):
        return infer_gates(s, oracle, log, n, f, t) or infer_ordered_cube(s, oracle, log, n, f, t)
    if (
        t["type"] != "array"
        or not t.get("power_of_two")
        or s.kind != "int64"
        or t["element"]["type"] != "row"
        or t["element"].get("length") != n
        or t["element"].get("positive_sum")
        or not 2 <= s.small_bounds(n)[1] <= 5
    ):
        return []
    lo, hi = s.small_bounds(f + "[$i]")
    if lo >= hi:
        return []
    models = [Knockout(f, n, m, c) for m, c in product((False, True), repeat=2)]

    def probes():
        for a, b in product((lo, hi), repeat=2):
            yield {n: 1, f: [[a], [b]]}
            yield {n: 2, f: [[a, b]] * 4}
        for i in range(8):
            row = [[lo, lo] for _ in range(4)]
            row[i // 2][i % 2] = hi
            yield {n: 2, f: row}

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class SubsetLattice:
    n: str
    field: str
    alphabet: str
    join: str
    gates: tuple
    mod: int

    def describe(self):
        return {"topology": "subset lattice", "operator": "one-step extension", **asdict(self)}

    def evaluate(self, x):
        w = x[self.field]
        dp = [1]
        for i, c in enumerate(w, 1):
            row = [dp[i ^ (1 << j)] for j in range(i.bit_length()) if (i >> j) & 1]
            gate = self.gates[self.alphabet.index(c)]
            if self.mod:
                dp.append(gate * sum(row) % self.mod)
            else:
                bit = any(row) if self.join == "or" else all(row) if self.join == "and" else sum(row) % 2
                dp.append(gate[int(bit)])
        return dp[-1]

    def bounded_evaluate(self, x):
        if x[self.n] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        size = (1 << n) - 1
        total = min(
            s.domain.string_total.get(self.field, 1 << 60), size * (s.domain.cases or {}).get("max", 1)
        )
        yield Plan(
            "subset-lattice",
            "O(N 2^N)",
            total * (n * 3 + len(self.alphabet)),
            size + 1,
            s.input_bytes() + 8 * (size + 1) + 65536,
            "modint" if self.mod else "bits",
        )

    def cpp(self, plan):
        prefix = ""
        if self.mod:
            prefix = "#include <atcoder/modint>"
            typ = f"atcoder::static_modint<{self.mod}>"
            gates = ", ".join(map(str, self.gates))
            update = "v+=dp[i^bit];"
            emit = "dp[i]=v*gate[c];"
        else:
            typ = "int"
            gates = ", ".join(str(a + 2 * b) for a, b in self.gates)
            op = {"or": "|", "and": "&", "xor": "^"}[self.join]
            update = f"v{op}=dp[i^bit];"
            emit = "dp[i]=gate[c]>>v&1;"
        return f"""{prefix}
        Answer solve(const Input& x){{
            using V={typ};
            constexpr int gate[]={{{gates}}};
            constexpr string_view symbols={json.dumps(self.alphabet)};
            int limit=1<<x.{self.n};
            vector<V> dp(limit);
            dp[0]=1;
            // 集合から 1 要素を取り除いた直前の状態を集計し、今の集合の記号で更新する。
            for(int i=1;i<limit;++i){{
                V v={int(self.join == "and")};
                for(int rem=i;rem;rem&=rem-1){{
                    int bit=rem&-rem;
                    {update}
                }}
                int c=symbols.find(x.{self.field}[i-1]);
                {emit}
            }}
            return dp.back(){".val()" if self.mod else ""};
        }}"""


def lattice(s, oracle, log):
    if (
        s.kind not in ("bool", "modular")
        or len(s.lengths) != 1
        or len(s.fields) != 2
        or any(r["kind"] != "string_total" for r in s.domain.constraints)
    ):
        return []
    (n,) = s.lengths
    (k,) = s.fields.keys() - {n}
    a = s.fields[k]
    if a.get("power_base") != 2 or a.get("offset") != -1 or s.fields[n]["min"] != 1:
        return []
    letters = a["alphabet"]
    l, h = s.small_bounds(n)
    if not letters.isascii() or not 2 <= len(letters) <= 4 or l != 1 or not 3 <= h <= 12:
        return []
    one = tuple(int(oracle.ask({n: 1, k: c})) for c in letters)
    if len(set(one)) == 1:
        return []
    if s.kind == "modular":
        models = [SubsetLattice(n, k, letters, "sum", one, s.output["modulus"])]
    else:
        models = [
            SubsetLattice(n, k, letters, op, tuple(zip(zero, one, strict=True)), 0)
            for zero in product((0, 1), repeat=len(letters))
            for op in ("or", "and", "xor")
        ]

    def probes():
        for t in product(letters, repeat=3):
            yield {n: 2, k: "".join(t)}
        for t in product(letters, repeat=7):
            yield {n: 3, k: "".join(t)}

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class Expansion:
    n: str
    center: tuple
    left: tuple
    right: tuple

    def describe(self):
        return {"topology": "binary tree", "operator": "inorder expansion", **asdict(self)}

    def evaluate(self, x):
        row = []
        for i in range(1, x[self.n] + 1):
            a, b = self.center
            row = (
                [self.left[0] * v + self.left[1] for v in row]
                + [a * i + b]
                + [self.right[0] * v + self.right[1] for v in row]
            )
        return row

    def bounded_evaluate(self, x):
        if x[self.n] <= 16:
            return self.evaluate(x)

    def plans(self, s):
        depth = s.fields[self.n]["max"]
        bound = 0
        for i in range(1, depth + 1):
            bound = max(
                abs(self.center[0] * i + self.center[1]),
                *(abs(a) * bound + abs(b) for a, b in (self.left, self.right)),
            )
        if bound >= 1 << 61 or any(abs(v) >= 1 << 61 for v in self.center):
            return
        yield Plan("binary-expansion", "O(2^N)", 6 << depth, 2 << depth, (16 << depth) + 65536)

    def cpp(self, plan):
        from linear_fit import linear_cpp

        return f"""
        Answer solve(const Input& x){{
            Answer row;
            // 前の段の列を左右に写し、中央に段数で決まる値を入れる。
            for(long long level=1;level<=x.{self.n};++level){{
                Answer next;
                next.reserve(2*row.size()+1);
                for(long long v:row)next.push_back({linear_cpp(self.left, ("v", "1"))});
                next.push_back({linear_cpp(self.center, ("level", "1"))});
                for(long long v:row)next.push_back({linear_cpp(self.right, ("v", "1"))});
                row.swap(next);
            }}
            return row;
        }}"""


def expansion(s, oracle, log):
    from linear_fit import fit_integer

    n = s.output["length"]
    if (
        s.fields.keys() != {n}
        or s.fields[n]["min"] != 1
        or s.output.get("offset") != -1
        or s.domain.cases
        or s.domain.constraints
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(n)[1] < 5
    ):
        return []
    prev = []
    center = []
    left = []
    right = []
    for i in range(1, 5):
        row = oracle.ask({n: i})
        center.append(((i, 1), row[len(prev)]))
        for j, v in enumerate(prev):
            left.append(((v, 1), row[j]))
            right.append(((v, 1), row[j + len(prev) + 1]))
        prev = row
    fits = [fit_integer(rows, unique=True) for rows in (center, left, right)]
    if not all(fits):
        return []
    model = Expansion(n, *fits)
    log("binary-expansion", model=model.describe())
    return [model]


def subset_basis(a, mode, mod):
    if not mode:
        return a
    b = a.copy()
    for i in range((len(a) - 1).bit_length()):
        for j in range(len(a)):
            if bool(j >> i & 1) == (mode > 0):
                b[j] = (b[j] + (1 if abs(mode) == 1 else -1) * b[j ^ (1 << i)]) % mod
    return b


@dataclass(frozen=True)
class CubeFold:
    bits: str
    field: str
    sparse: bool
    mode: int
    high_first: bool
    weights: tuple
    mod: int

    def describe(self):
        return {"topology": "Boolean lattice", "operator": "bilinear fold", **asdict(self)}

    def evaluate(self, x):
        if self.sparse:
            a = [0] * (1 << x[self.bits])
            for v in x[self.field]:
                if v < len(a):
                    a[v] += 1
        else:
            a = x[self.field]
        a = subset_basis(a, self.mode, self.mod)
        c, u, v, w = self.weights
        while len(a) > 1:
            mid = len(a) // 2
            pairs = zip(a[:mid], a[mid:]) if self.high_first else zip(a[::2], a[1::2])
            a = [(c + u * p + v * q + w * p * q) % self.mod for p, q in pairs]
        return a[0]

    def bounded_evaluate(self, x):
        if x[self.bits] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        k = s.fields[self.bits]["max"]
        n = 1 << k
        load = s.fields[s.fields[self.field]["length"]]["max"] if self.sparse else n
        yield Plan(
            "cube-fold",
            "O(M + K 2^K)",
            (k * n // 2 if self.mode else 0) + 10 * n + load,
            n,
            s.input_bytes() + n * 4 + 65536,
            "modint",
            ("same bilinear map at each level",),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        coeff = [w if 2 * w <= self.mod else w - self.mod for w in self.weights]
        merge = linear_cpp(coeff, ("1", "u", "v", "u*v"))
        if self.sparse:
            source = f"for(auto mask:x.{self.field})if(mask<n)a[mask]++;"
        else:
            source = f"for(int i=0;i<n;i++)a[i]=x.{self.field}[i];"
        transform = ""
        if self.mode:
            lhs, rhs = ("i+j+h", "i+j") if self.mode > 0 else ("i+j", "i+j+h")
            transform = f"""
            // ビットを一つずつ処理し、{"部分集合" if self.mode > 0 else "上位集合"}の{"和" if abs(self.mode) == 1 else "メビウス変換"}を求める。
            for(int h=1;h<n;h*=2)
                for(int i=0;i<n;i+=h*2)
                    for(int j=0;j<h;j++)a[{lhs}]{"+" if abs(self.mode) == 1 else "-"}=a[{rhs}];"""
        pair = "a[i],v=a[i+h]" if self.high_first else "a[2*i],v=a[2*i+1]"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=1<<x.{self.bits};
            vector<Mint> a(n);
            {source}
            {transform}
            // {"上位" if self.high_first else "下位"}ビットから順に、値が 0 と 1 の場合を組にしてまとめる。
            for(int h=n/2;h>0;h/=2){{
                for(int i=0;i<h;i++){{
                    Mint u={pair};
                    a[i]={merge};
                }}
            }}
            return a[0].val();
        }}"""


def infer_cube_fold(s, oracle, seed, log):
    from linear_fit import solve_mod

    if (
        s.kind != "modular"
        or s.domain.constraints
        or s.domain.cases
        or len(s.lengths) != 1
        or (s.shifted and not s.exponential)
    ):
        return []
    (length,) = s.lengths
    if s.exponential:
        if len(s.fields) != 2:
            return []
        (field,) = s.fields.keys() - {length}
        spec = s.fields[field]
        if (
            spec["type"] != "array"
            or spec["element"]["type"] not in ("int", "int64")
            or not spec.get("power_of_two")
        ):
            return []
        bits = length
    else:
        shape = s.integer_sequence(1)
        if not shape or len(shape[-1]) != 1 or s.fields[shape[1]]["element"]["min"] < 0:
            return []
        _, field, (bits,) = shape
        lo, hi = s.small_bounds(length)
        if lo > 1 or hi < 4:
            return []
    a, b = s.small_bounds(field + "[$i]")
    low, high = s.small_bounds(bits)
    if (
        s.fields[bits]["min"] != 1
        or s.fields[bits]["max"] > 26
        or low != 1
        or not 2 <= high <= 12
        or a > 0
        or b < (2 if s.exponential else 3)
    ):
        return []
    mod = s.output["modulus"]
    if not 2 < mod < 2**31:
        return []

    # A one-bit cube is a single internal node. Fit its operation in
    # several coordinate systems before attempting any larger cube.
    samples = []
    for u, v in product(range(3), repeat=2):
        if s.exponential:
            x = {bits: 1, field: [u, v]}
        elif u + v < lo:
            continue
        else:
            x = {bits: 1, field: [0] * u + [1] * v, length: u + v}
        samples.append(([u, v], oracle.ask(x)))
    family = []
    for mode in (0, 1, -1, 2, -2):
        rows = []
        for pair, y in samples:
            u, v = subset_basis(pair, mode, mod)
            rows.append((1, u, v, u * v, y))
        coeff = solve_mod(rows, mod)
        if not coeff or not any(coeff[1:]):
            continue
        c, u, v, w = coeff
        # Swapping the order in which axes are removed gives the same
        # answer if the operation satisfies the interchange law.
        exchangeable = (w * (u - v)) % mod == 0 and (w * (u * u - u - c * w)) % mod == 0
        for reverse in [False] if exchangeable else [False, True]:
            family.append(CubeFold(bits, field, not s.exponential, mode, reverse, coeff, mod))

    def probes():
        rng = Random(seed ^ 0x6B)
        for i in range(40):
            k = rng.randint(2, min(4, high))
            if s.exponential:
                yield {bits: k, field: rng.choices(range(3), k=1 << k)}
            else:
                m = rng.randint(max(1, lo), min(hi, 10))
                yield {bits: k, length: m, field: rng.choices(range(min(1 << k, b + 1)), k=m)}

    return identify(s, oracle, family, probes(), log)


@dataclass(frozen=True)
class LevelCuts:
    size: str
    rows: str
    left: str
    right: str
    shifts: tuple
    arity: int
    idle: int
    cost: int
    maximize: bool

    def describe(self):
        return {"topology": "ordered hierarchy", "operator": "last level", **asdict(self)}

    def evaluate(self, x):
        from collections import Counter
        from functools import cache

        counts = Counter()
        for row in x[self.rows]:
            pair = sorted((row[self.left], row[self.right]))
            for i, t in enumerate(self.shifts):
                if t is not None and 0 < pair[i] + t < x[self.size]:
                    counts[pair[i] + t] += 1
        if not counts:
            return [0, len(x[self.rows]) * self.idle]
        weights = [counts[k] for k in sorted(counts)]
        capacity, level = 1, 1
        while capacity * self.arity < len(weights) + 1:
            capacity *= self.arity
            level += 1

        @cache
        def assign(pos, groups):
            if not groups:
                return 0
            left = len(weights) + 1 - pos
            choices = []
            for take in range(1, self.arity + 1):
                if groups - 1 <= left - take <= (groups - 1) * self.arity:
                    choices.append(sum(weights[pos : pos + take - 1]) + assign(pos + take, groups - 1))
            return (max if self.maximize else min)(choices)

        return [level, self.cost * assign(0, capacity)]

    def bounded_evaluate(self, x):
        if x[self.size] <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        m = s.fields[s.fields[self.rows]["length"]]["max"]
        if max(n, m) >= 1 << 28 or max(abs(self.idle), abs(self.cost)) * m >= 1 << 59:
            return
        yield Plan(
            "level-cuts",
            "O(Q + B N²)",
            6 * m + 4 * self.arity * n * n,
            4 * n,
            32 * n + s.input_bytes() + 65536,
            assumptions=("ordered blocks with a uniform branching bound", "additive last-level cost"),
        )

    def cpp(self, plan):
        events = "".join(
            f"mark({key}+({off}));" for key, off in zip(("l", "r"), self.shifts) if off is not None
        )
        sign = -1 if self.maximize else 1
        return f"""Answer solve(const Input& x){{
            int n=x.{self.size};
            vector<int> freq(n);
            // 境界を持たない隣接区間をまとめる。
            auto mark=[&](__int128 i){{if(0<i&&i<n)freq[i]++;}};
            for(const auto& row:x.{self.rows}){{
                __int128 l=row.{self.left},r=row.{self.right};
                if(l>r)swap(l,r);
                {events}
            }}
            vector<long long> w;
            for(int v:freq)if(v)w.push_back({sign}LL*v);
            if(w.empty())return {{0,{self.idle}LL*ssize(x.{self.rows})}};
            int m=ssize(w)+1,depth=1,groups=1;
            constexpr int b={self.arity};
            while(groups*b<m)groups*=b,depth++;
            // 最下段の各組は 1 個以上 b 個以下。組の内側に残る境界の重みを足す。
            constexpr long long inf=1LL<<60;
            vector<long long> dp(m+1,inf),next(m+1);
            dp[0]=0;
            for(int i=0;i<groups;i++){{
                ranges::fill(next,inf);
                for(int j=i;j<m;j++)if(dp[j]!=inf){{
                    long long s=dp[j];
                    for(int k=1;k<=b&&j+k<=m;k++){{
                        if(k>1)s+=w[j+k-2];
                        next[j+k]=min(next[j+k],s);
                    }}
                }}
                dp.swap(next);
            }}
            return {{depth,{sign * self.cost}LL*dp[m]}};
        }}"""


def infer_level_cuts(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or s.output.get("length") != 2
        or s.output.get("modulus")
        or len(s.fields) != 3
        or s.domain.cases
        or s.domain.constraints
        or len(s.lengths) != 1
    ):
        return []
    (m,) = s.lengths
    keys = [k for k, f in s.fields.items() if f["type"] == "array"]
    if len(keys) != 1:
        return []
    (r,) = keys
    (n,) = s.fields.keys() - {m, r}
    spec = s.fields[r]
    cols = spec["element"].get("fields", {})
    if (
        s.fields[n]["type"] not in ("int", "int64")
        or s.fields[n]["min"] != 2
        or any(k in spec for k in ("offset", "power_of_two", "scale", "add_length"))
        or len(cols) != 2
        or any(v["type"] not in ("int", "int64") for v in cols.values())
    ):
        return []
    l, h = s.small_bounds(n)
    a, b = s.small_bounds(m)
    if (
        l != 2
        or not 5 <= h <= 14
        or a != 1
        or b < 3
        or any(s.small_bounds(f"{r}[$i].{c}")[0] > 1 or s.small_bounds(f"{r}[$i].{c}")[1] < h for c in cols)
    ):
        return []
    p, q = cols

    def test(z, edges):
        return {n: z, m: len(edges), r: [{p: u, q: v} for u, v in edges]}

    # One interval isolates a boundary or an empty observation. Triples
    # and repeated endpoints separate tree arities and weighting rules.
    levels = {}
    for u, v in ((1, 2), (1, 1), (2, 2)):
        d, c = oracle.ask(test(2, [(u, v)]))
        if d not in (0, 1):
            return []
        levels.setdefault(d, set()).add(c)
    if set(levels) != {0, 1} or len(levels[0]) != 1:
        return []
    idle = next(iter(levels[0]))
    family = [
        LevelCuts(n, r, p, q, (u, v), arity, idle, c, maximize)
        for u, v, arity, c, maximize in product(
            (None, -1, 0), (None, -1, 0), range(2, 5), sorted(levels[1]), (False, True)
        )
        if (u, v) != (None, None) and c
    ]

    def probes():
        for z in range(3, h + 1):
            for u, v in ((1, 1), (z, z), (1, 2), (2, 2), (2, z - 1)):
                yield test(z, [(u, v)])
                yield test(z, [(u, v), (u, v), (1, z - 1)])
        rng = Random(seed)
        for _ in range(40):
            yield test(h, [(rng.randint(1, h), rng.randint(1, h)) for _ in range(rng.randint(1, min(b, 8)))])

    return identify(s, oracle, family, probes(), log)


@dataclass(frozen=True)
class OrderedCube:
    bits: str
    field: str
    offset: int
    radix: int
    reverse: bool
    indexed: bool
    use_xor: bool
    mod: int

    def describe(self):
        return dict(topology="Boolean lattice", operator="ordered reduction", **asdict(self))

    def values(self, word):
        # At stage b each entry represents its submasks on the lower b
        # axes. Both halves of a merge have 2^popcount(j) letters.
        a = [ord(c) - self.offset for c in word]
        powers = [self.radix]
        h = 1
        while h < len(word):
            for i in range(0, len(word), 2 * h):
                for j in range(h):
                    u, v = a[i + j], a[i + h + j]
                    if self.reverse:
                        u, v = v, u
                    combined = u * powers[j.bit_count()] + v
                    a[i + h + j] = combined % self.mod if self.mod else combined
            powers.append(powers[-1] ** 2 % self.mod if self.mod else powers[-1] ** 2)
            h *= 2
        return a

    def reduce(self, values):
        answer = 0
        for i, val in enumerate(values):
            entry = val ^ i if self.indexed else val
            answer = answer ^ entry if self.use_xor else answer + entry
        return answer

    def evaluate(self, x):
        return self.reduce(self.values(x[self.field]))

    def bounded_evaluate(self, x):
        if x[self.bits] <= 12:
            return self.evaluate(x)

    def plans(self, s):
        k = s.fields[self.bits]["max"]
        size = 1 << k
        if not self.mod or k > 26 or (s.kind == "int" and (self.mod + size) * size >= 1 << 31):
            return
        yield Plan(
            "ordered-subsets",
            "O(K 2^K)",
            size * (3 * k + 6),
            size + k,
            s.input_bytes() + 8 * size + 65536,
            "modint",
            (
                "the same positional weights are used on all subcubes",
                "the inferred modulus is the exact period of the inner reduction",
            ),
        )

    def cpp(self, plan):
        merge = "b*shift[popcount(j)]+a" if self.reverse else "a*shift[popcount(j)]+b"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int k=x.{self.bits};
            int n=1<<k;
            vector<Mint> val(n),shift(k);
            for(int i=0;i<n;++i)val[i]=int(x.{self.field}[i])-{self.offset};
            // 有効なビットが一つ増えるたび、片側の列の長さが倍になる。
            shift[0]={self.radix};
            for(int i=1;i<k;++i)shift[i]=shift[i-1]*shift[i-1];
            // 下位ビットから順に、部分集合を二つの連続する列に分けて結合する。
            for(int h=1;h<n;h*=2){{
                for(int i=0;i<n;i+=2*h)for(unsigned j=0;j<unsigned(h);++j){{
                    Mint a=val[i+j],b=val[i+j+h];
                    val[i+j+h]={merge};
                }}
            }}
            long long ans=0;
            for(int i=0;i<n;++i)ans {"^=" if self.use_xor else "+="} (val[i].val(){" ^ i" if self.indexed else ""});
            return ans;
        }}"""


def recover_modulus(model, batches):
    from math import gcd

    # At the first dimension where a reduction changes the result,
    # every proper subcube has already been decoded. Remove those terms
    # and invert the output operator on the one remaining term.
    peak = 0
    for batch in batches:
        modulus = changes = 0
        for word, y in batch:
            values = model.values(word)
            tail = values.pop()
            partial = model.reduce(values)
            residue = y ^ partial if model.use_xor else y - partial
            if model.indexed:
                residue ^= len(values)
            if not 0 <= residue <= tail:
                return None
            peak = max(peak, residue)
            if tail != residue:
                modulus = gcd(modulus, tail - residue)
                changes += 1
        if modulus:
            return modulus if changes >= 2 and max(peak, 1) < modulus < 1 << 31 else None
    return None


def infer_ordered_cube(s, oracle, log, n, field, spec):
    from dataclasses import replace

    from linear_fit import fit_integer

    chars = spec["alphabet"]
    hi = s.small_bounds(n)[1]
    if spec["power_base"] != 2 or len(chars) < 2 or not 3 <= hi <= 12:
        return []

    def point(word):
        return {n: len(word).bit_length() - 1, field: word}

    basis = sorted(chars)
    chosen = sorted({basis[0], basis[1], basis[-1]})
    raw = {(a, b): oracle.ask(point(a + b)) for a, b in product(chosen, repeat=2)}
    low = ord(basis[0])
    candidates = []
    for offset, indexed, use_xor in product(
        sorted({0, low - 1, low, min(48, low)}), (False, True), (False, True)
    ):
        rows = []
        for (a, b), answer in raw.items():
            left, right = ord(a) - offset, ord(b) - offset
            value = answer ^ left if use_xor else answer - left
            rows.append(((left, right), value ^ int(indexed)))
        pair = fit_integer(rows, unique=True)
        if pair and min(pair) == 1 and 2 <= max(pair) <= 1 << 16:
            candidates.append(OrderedCube(n, field, offset, max(pair), pair[1] != 1, indexed, use_xor, 0))
    if not candidates:
        return []
    rng = Random(133)
    batches = []
    for k in range(2, min(hi, 6) + 1):
        words = [basis[0] * (1 << k), basis[-1] * (1 << k)] + [
            "".join(rng.choices(chars, k=1 << k)) for _ in range(6)
        ]
        batches.append([(w, oracle.ask(point(w))) for w in words])
    models = []
    for model in candidates:
        mod = recover_modulus(model, batches)
        if mod and mod > ord(basis[-1]) - model.offset:
            models.append(replace(model, mod=mod))

    def probes():
        for i in range(24):
            yield point("".join(rng.choices(chars, k=1 << (2 + i % (min(hi, 8) - 1)))))

    return identify(s, oracle, models, probes(), log)
