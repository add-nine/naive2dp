"""Recover polynomial transitions and transfers across equal-value runs."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement, pairwise
from random import Random

from choices import columns, ref
from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from recurrence import weighted_sum
from shuffle import Inventory, Shuffle, infer_shuffle
from state_summary import samples


@dataclass(frozen=True)
class Insertion:
    length: str
    field: str
    degree: str
    mod: int
    weights: tuple
    tail: tuple = ()

    def describe(self):
        return {
            "topology": "grouped scan",
            "summary": ["rank", "multiplicity"],
            "features": ["1", "processed", "degree", "equal"],
            **asdict(self),
        }

    def evaluate(self, x):
        dp = [1]
        count = 0
        for _, freq in sorted(Counter(x[self.field]).items()):
            for same in range(freq):
                after = [0] * (len(dp) + 1)
                for j, v in enumerate(dp):
                    for shift in (0, 1):
                        w = self.weights[4 * shift : 4 * shift + 4]
                        factor = sum(a * b for a, b in zip(w, (1, count, j, same), strict=True))
                        after[j + shift] = (after[j + shift] + factor * v) % self.mod
                dp = after
                count += 1
        k = x[self.degree]
        if self.tail:
            return sum(v * self.tail[(k - j) % len(self.tail)] for j, v in enumerate(dp) if j <= k) % self.mod
        return dp[k] if k < len(dp) else 0

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 100:
            return self.evaluate(x)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        k = min(n, schema.fields[self.degree]["max"])
        if n < 2**30 and max(min(w, self.mod - w) for w in self.weights) < 2**20:
            yield Plan(
                "multiplicity-insert",
                "O(N log(N+1) + N(K+1))",
                n * (n.bit_length() + 12 * (k + 1)),
                n + k + 1,
                schema.input_bytes() + 8 * n + 4 * (k + 1) + 65536,
                "modint",
            )

            if not self.weights[2] and not self.weights[6] and n > 1:
                from series_product import convolution_plan

                yield from convolution_plan(
                    "multiplicity-product",
                    self.mod,
                    n,
                    n,
                    n,
                    n * (n.bit_length() + 5),
                    schema.input_bytes() + 16 * n + 65536,
                )

    def cpp(self, plan):
        def expr(i):
            return weighted_sum(
                [
                    (w, t)
                    for w, t in zip(
                        self.weights[i : i + 4], ("1LL", "1LL*i", "1LL*j", "1LL*same"), strict=True
                    )
                    if w
                ],
                self.mod,
            )

        guard = "" if self.tail else f"if(x.{self.degree}>n)return 0;"
        finish = "return dp[k].val();"
        if self.tail:
            values = ", ".join(map(str, self.tail))
            finish = f"""
            // 残りの回数に応じて、各次数の係数に周期的な重みを掛ける。
            constexpr int cycle[]={{{values}}};
            Mint ans=0;
            for(int j=0;j<int(dp.size());++j)ans+=dp[j]*cycle[(x.{self.degree}-j)%{len(self.tail)}];
            return ans.val();"""
        if plan.schedule == "multiplicity-product":
            from series_product import product_tree

            leaf = f"""int i=l,same=earlier[l];
                vector<Mint> f={{{expr(0)},{expr(4)}}};"""
            return f"""#include <atcoder/convolution>
            Answer solve(const Input& x){{
                using Mint=atcoder::static_modint<{self.mod}>;
                int n=x.{self.length};
                {guard}
                int k=min<long long>(n,x.{self.degree});
                auto a=x.{self.field};
                sort(a.begin(),a.end());
                vector<int> earlier(n);
                for(int i=1;i<n;++i)if(a[i-1]==a[i])earlier[i]=earlier[i-1]+1;
                // 挿入の重みが現在の次数に依存しないので、一次式をまとめて掛ける。
                {product_tree(leaf, "k")}
                auto dp=product(product,0,n);
                if(int(dp.size())>k+1)dp.resize(k+1);
                {finish}
            }}"""
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.length};
            {guard}
            int k=min<long long>(n,x.{self.degree});
            auto a=x.{self.field};
            sort(a.begin(),a.end());
            vector<Mint> dp(k+1);
            dp[0]=1;
            // 同じ値を何個処理したかと現在の次数から、挿入先の重みを求める。
            for(int i=0,same=0;i<n;++i){{
                if(!i || a[i]!=a[i-1])same=0;
                for(int j=min(k,i);j>=0;--j){{
                    if(j<k)dp[j+1]+=dp[j]*({expr(4)});
                    dp[j]*=({expr(0)});
                }}
                ++same;
            }}
            {finish}
        }}"""


def periodic_insertions(s, oracle, n, col, k):
    from identify import valid_probe
    from series_product import prime

    mod = s.output["modulus"]
    lo, hi = s.small_bounds(n)
    start, end = s.small_bounds(k)
    size = 5
    first, last = s.small_bounds(ref(col))
    if (
        lo > size
        or hi < size
        or last - first + 1 < size
        or start not in (0, 1)
        or end - start < 5
        or s.fields[k]["min"] < 0
        or not 2 < mod < 1 << 31
        or not prime(mod)
    ):
        return
    positions = range(start, min(end, start + 7) + 1)

    def row(same):
        # Replace one singleton class by one additional equal value.
        seq = [first] * (same + 1) + list(range(first + 1, first + size - same))
        inputs = [{n: size, k: j, col.array: seq} for j in positions]
        if all(valid_probe(s, x) for x in inputs):
            return [oracle.ask(x) for x in inputs]

    base = row(0)
    if not base or not any(base):
        return
    for d in range(1, len(base) // 2 + 1):
        cycle = tuple(base[(j - start) % d] for j in range(d))
        if all(y == cycle[j % d] for j, y in zip(positions, base, strict=True)):
            break
    else:
        return
    equations = []
    old = base
    for same in range(1, size):
        new = row(same)
        if not new:
            return
        for j, y in enumerate(new):
            if not j and start:
                continue
            prev = old[j - 1] if j else 0
            equations.append((same * old[j], same * prev, y - old[j]))
        old = new
    # A first occurrence has the identity factor. A repetition
    # contributes an affine factor independent of the current degree.
    pair = solve_mod(equations, mod)
    if pair and pair[1]:
        yield Insertion(n, col.array, k, mod, (1, 0, 0, pair[0], 0, 0, 0, pair[1]), cycle)


def insertions(schema, oracle, n, col, k):
    yield from periodic_insertions(schema, oracle, n, col, k)
    low, high = schema.small_bounds(n)
    first, end = schema.small_bounds(ref(col))
    a, b = schema.small_bounds(k)
    mod = schema.output["modulus"]
    if low > 2 or high < 5 or end - first < 3 or a != 0 or b < 4 or schema.fields[k]["min"] < 0:
        return

    def row(values):
        probes = [{n: len(values), col.array: list(values), k: j} for j in range(len(values))]
        if not all(schema.domain.legal(x) for x in probes):
            return None
        return [oracle.ask(x) for x in probes]

    # Observe changes along covers of the multiset lattice. Reuse a row
    # across all extensions with the same prefix.
    # A point mass on an equal pair is a cheap filter for rank statistics.
    pair = row((first, first))
    if pair is None or sum(bool(v) for v in pair) != 1:
        return
    table = {(first,): [1]}
    equations = []
    for size in range(2, 6):
        for vs in combinations_with_replacement(range(first, first + 4), size):
            if vs[0] != first or any(v > u + 1 for u, v in pairwise(vs)):
                continue
            old = table[vs[:-1]]
            new = table[vs] = row(vs)
            if new is None:
                return
            same = vs.count(vs[-1]) - 1
            for j, y in enumerate(new):
                eq = []
                for t in (j, j - 1):
                    v = old[t] if 0 <= t < len(old) else 0
                    eq.extend((v, v * (size - 1), v * t, v * same))
                equations.append([*eq, y])
    weights = solve_mod(equations, mod)
    if weights and any(weights[4:]) and (weights[3] or weights[7]):
        yield Insertion(n, col.array, k, mod, weights)


@dataclass(frozen=True)
class Carry:
    length: str
    field: str
    mod: int
    radix: int
    sign: int

    def describe(self):
        return {"topology": "grouped scan", "summary": ["multiplicity", "carry"], **asdict(self)}

    def evaluate(self, x):
        freq = Counter(self.sign * v for v in x[self.field])
        dp = [1]

        def step(c):
            row = [0] * ((len(dp) - 1 + c) // self.radix + 1)
            for i, v in enumerate(dp):
                for j in range((i + c) // self.radix + 1):
                    row[j] = (row[j] + v) % self.mod
            return row

        prev = None
        for key, count in sorted(freq.items()):
            while prev is not None and key > prev + 1 and len(dp) > 1:
                dp = step(0)
                prev += 1
            dp = step(count)
            prev = key
        while len(dp) > 1:
            dp = step(0)
        return dp[0]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n < 2**30:
            yield Plan(
                "carry-suffix",
                "O(N log(N+1))",
                n * (n.bit_length() + 18),
                3 * n + 4,
                20 * n + 32,
                "modint",
                ("sum of maximum carries <= N/(radix-1)",),
            )

    def cpp(self, plan):
        compare = "less" if self.sign > 0 else "greater"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.field};
            sort(a.begin(),a.end(),{compare}<>());
            vector<Mint> dp{{1}};
            auto advance_level=[&](int count){{
                // 次の個数 j を作れる直前の状態は、ある下限以上の全て。
                for(int i=int(dp.size())-1;i>0;--i)dp[i-1]+=dp[i];
                int last=(int(dp.size())-1+count)/{self.radix};
                vector<Mint> next(last+1);
                for(int j=0;j<=last;++j)next[j]=dp[max(0,j*{self.radix}-count)];
                dp.swap(next);
            }};
            for(int i=0,j;i<ssize(a);i=j){{
                for(j=i+1;j<ssize(a) && a[j]==a[i];++j){{}}
                advance_level(j-i);
                // 繰り上がりが消えたら、次の値までの空白を飛ばす。
                for(int d=1;dp.size()>1 && (j==ssize(a) || ((__int128)a[j]-a[i])*{self.sign}>d);++d)
                    advance_level(0);
            }}
            return dp[0].val();
        }}"""


def carries(schema, oracle, n, col):
    a, b = schema.small_bounds(ref(col))
    low, hi = schema.small_bounds(n)
    if low > 1 or hi < 5 or b - a < 3:
        return
    # A repeated singleton first changes its answer at the transfer radix.
    for r in range(1, min(hi - 1, 6) + 1):
        x = {n: r, col.array: [a] * r}
        if not schema.domain.legal(x):
            return
        y = oracle.ask(x)
        if y != 1:
            if r >= 2 and y == 2:
                for sign in (1, -1):
                    yield Carry(n, col.array, schema.output["modulus"], r, sign)
            return


@dataclass(frozen=True)
class Center:
    """A translation-invariant distance on binary points, possibly modulo complement."""

    field: str
    width: str
    bits: int
    scale: int
    capped: int
    complement: bool
    one: str

    def describe(self):
        return {"topology": "aggregation", "operator": "binary-center", **asdict(self)}

    def distance(self, w, h):
        if self.complement:
            h = min(h, w - h)
        return self.scale * min(self.capped, h) if self.capped else self.scale * h

    def bounded_evaluate(self, x):
        if len(x[self.field]) * (1 << x.get(self.width, self.bits)) <= 1 << 17:
            return self.evaluate(x)
        return None

    def evaluate(self, x):
        rows = x[self.field]
        w = x.get(self.width, self.bits)
        if self.width:
            rows = [sum((c == self.one) << i for i, c in enumerate(row)) for row in rows]
        costs = [self.distance(w, i) for i in range(w + 1)]
        return min(sum(costs[(v ^ z).bit_count()] for v in rows) for z in range(1 << w))

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        m = 1 << self.bits
        high = self.scale * n * self.bits
        if high >= 2 ** (31 if s.kind == "int" else 63) or high * m * m >= 2**63:
            return
        yield Plan(
            "xor-center",
            "O(N W + W 2^W)",
            n * self.bits + (3 * self.bits + 8) * m,
            2 * m,
            s.input_bytes() + 16 * m,
        )

    def cpp(self, plan):
        w = f"x.{self.width}" if self.width else str(self.bits)
        read = (
            f"""
        for(const auto& row:x.{self.field}){{
            int mask=0;
            for(int i=0;i<w;++i)mask|=(row[i]=={ord(self.one)})<<i;
            ++freq[mask];
        }}"""
            if self.width
            else f"for(auto v:x.{self.field})++freq[v];"
        )
        return f"""
        Answer solve(const Input& x){{
            int w={w},n=1<<w;
            vector<long long> freq(n),cost(n);
            {read}
            // 中心との差だけで費用が決まるので、全候補で同じ表を使う。
            for(int v=0;v<n;++v){{
                int h=popcount(unsigned(v));
                {"h=min(h,w-h);" if self.complement else ""}
                {"h=min(h," + str(self.capped) + ");" if self.capped else ""}
                cost[v]={self.scale}LL*h;
            }}
            // Walsh–Hadamard 変換で XOR 畳み込みを計算する。
            auto transform=[&](vector<long long>& a){{
                for(int step=1;step<n;step*=2)
                    for(int l=0;l<n;l+=2*step)for(int i=l;i<l+step;++i){{
                        auto u=a[i],v=a[i+step];
                        a[i]=u+v;
                        a[i+step]=u-v;
                    }}
            }};
            transform(freq);
            transform(cost);
            for(int i=0;i<n;++i)cost[i]*=freq[i];
            transform(cost);
            return ranges::min(cost)/n;
        }}"""


def centers(s, oracle, seed, log):
    if s.domain.constraints or s.shifted or s.domain.cases or s.kind not in ("int", "int64"):
        return []
    if layout := s.integer_sequence():
        length, field, _ = layout
        item = s.fields[field]["element"]
        bits = item["max"].bit_length()
        if (
            not 3 <= bits <= 10
            or s.small_bounds(field + "[$i]") != (0, (1 << bits) - 1)
            or item["min"] != 0
            or item["max"] != 2**bits - 1
        ):
            return []
        width, chars = "", ""
        m = bits
    else:
        arrays = [(k, a) for k, a in s.fields.items() if a["type"] == "array"]
        if len(arrays) != 1:
            return []
        field, a = arrays[0]
        e = a["element"]
        if e["type"] != "string" or a.get("offset") or e.get("offset"):
            return []
        chars = e["alphabet"]
        length, width = a["length"], e["length"]
        if (
            width == length
            or set(s.fields) != {field, width, length}
            or len(chars) != 2
            or not chars.isascii()
        ):
            return []
        bits = s.fields[width]["max"]
        m = s.small_bounds(width)[1]
        if not (s.fields[width]["min"] >= 1 and 4 <= m <= 10 and bits <= 21):
            return []
    lo, hi = s.small_bounds(length)
    if not lo <= 2 < hi <= 24:
        return []

    def pack(rows):
        if not width:
            return {length: len(rows), field: rows}
        return {
            length: len(rows),
            width: m,
            field: ["".join(chars[v >> i & 1] for i in range(m)) for v in rows],
        }

    # A pseudometric recovers its entire kernel on two points: choose either
    # point as the center for the upper bound and apply the triangle inequality.
    if oracle.ask(pack([0, 0])) != 0:
        return []
    scale = oracle.ask(pack([0, 1]))
    if scale <= 0:
        return []
    values = [0, scale] + [oracle.ask(pack([0, (1 << i) - 1])) for i in range(2, m + 1)]
    quotient = not values[-1]
    top = m // 2 if quotient else m
    cap = 0 if values[top] == scale * top else values[top] // scale
    model = Center(field, width, bits, scale, cap, quotient, chars[1:] if chars else "")
    if any(v != model.distance(m, i) for i, v in enumerate(values)):
        return []

    def tests():
        rng = Random(seed ^ 9371)
        for _ in range(12):
            mask = rng.randrange(1 << m)
            rows = [rng.randrange(1 << m) for _ in range(rng.randint(3, hi))]
            yield pack(rows)
            yield pack([v ^ mask for v in rows])

    return identify(s, oracle, [model], tests(), log)


def infer_frequencies(schema, oracle, seed, log):
    if schema.kind == "modular" and (models := infer_occupations(schema, oracle, seed, log)):
        return models
    if schema.kind in ("int", "int64"):
        return centers(schema, oracle, seed, log)
    if (
        schema.kind == "modular"
        and (not schema.lengths or schema.integer_sequence())
        and (models := infer_blocks_from_counts(schema, oracle, seed, log))
    ):
        return models
    if models := infer_shuffle(schema, oracle, seed, log):
        return models
    if schema.kind != "modular" or schema.domain.structural or len(schema.lengths) != 1:
        return []
    cols = columns(schema)
    if len(cols) != 1 or cols[0].attr:
        return []
    c = cols[0]
    (n,) = schema.lengths
    if schema.small_bounds(n)[1] > 16:
        return []
    params = set(schema.fields) - {n, c.array}
    if not params:
        models = carries(schema, oracle, n, c)
    elif len(params) == 1 and schema.fields[k := next(iter(params))]["type"] in ("int", "int64"):
        models = insertions(schema, oracle, n, c, k)
    else:
        return []

    def probes():
        rng = Random(seed ^ 0x43A1)
        a, b = schema.small_bounds(ref(c))
        for x in samples(schema, seed, 48):
            if a < b and len(x[c.array]) >= 2 and not schema.domain.bounds.rows:
                x[c.array] = [rng.randint(a, min(a + 3, b)) for _ in x[c.array]]
                rng.shuffle(x[c.array])
            yield x

    return identify(schema, oracle, models, probes(), log)


def infer_blocks_from_counts(s, oracle, seed, log):
    from renewal import deconvolve

    if s.domain.constraints or (s.lengths and s.small_bounds(next(iter(s.lengths)))[1] > 16):
        return []
    fields = tuple(s.fields)
    array = ""
    if layout := s.integer_sequence():
        n, array, _ = layout
        item = s.fields[array]["element"]
        lo, hi = s.small_bounds(n)
        if not lo <= 1 <= hi or hi < 3 or s.small_bounds(array + "[$i]") != (0, item["max"]):
            return []
        fields = ()

        def single(m):
            return {n: 1, array: [m]}
    elif len(fields) >= 3 and all(v["type"] in ("int", "int64") and v["min"] == 0 for v in s.fields.values()):
        name = max(fields, key=lambda k: s.small_bounds(k)[1])
        item = s.fields[name]
        if any(s.small_bounds(k)[0] or s.fields[k]["max"] != item["max"] for k in fields):
            return []
        if s.small_bounds(name)[1] != item["max"] or sum(s.small_bounds(k)[1] > 0 for k in fields) < 3:
            return []

        def single(m):
            return {k: m if k == name else 0 for k in fields}
    else:
        return []
    d = item["max"]
    if item["min"] != 0 or not 2 <= d <= 32:
        return []
    mod = s.output["modulus"]
    # Single-colour responses give 1/(1-W). Interleave sequences of blocks
    # using the recovered W and test the result on mixed multiplicities.
    y = [1] + [oracle.ask(single(i)) for i in range(1, d + 1)]
    if not y[1]:
        return []
    w = deconvolve(y, mod)
    weights = [(1,)]
    for i in range(1, d + 1):
        weights.append(
            (0,)
            + tuple(sum(w[i - t] * weights[t][j - 1] for t in range(j - 1, i)) % mod for j in range(1, i + 1))
        )
    model = Shuffle(Inventory(fields, array, weights=tuple(weights)), mod)
    return identify(s, oracle, [model], samples(s, seed, 32), log)


@dataclass(frozen=True)
class VisitFlow:
    n: str
    field: str
    start: str
    end: str
    mod: int

    def describe(self):
        return {"topology": "path", "operator": "last exits", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        a = x[self.field]
        n = len(a)
        opts = {"free": range(n), "first": [0], "last": [n - 1], "boundary": {0, n - 1}}

        @cache
        def walk(prev, remaining):
            if not any(remaining):
                return int(prev in opts[self.end])
            out = 0
            for i in opts[self.start] if prev < 0 else (prev - 1, prev + 1):
                if 0 <= i < n and remaining[i]:
                    out += walk(i, remaining[:i] + (remaining[i] - 1,) + remaining[i + 1 :])
            return out % self.mod

        return walk(-1, tuple(a))

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 7 and sum(x[self.field]) <= 36:
            return self.evaluate(x)

    def plans(self, s):
        from series_product import prime

        n = s.fields[self.n]["max"]
        h = s.fields[self.field]["element"]["max"]
        if h < min(self.mod, 1 << 28) and n < 1 << 28 and prime(self.mod):
            yield Plan(
                "visit-flow",
                "O(N + max count)",
                160 * n + 12 * h,
                2 * h + 100,
                s.input_bytes() + 8 * h + 65536,
                "modint",
                ("positive multiplicities", "unit steps", "last departure points toward the final position"),
            )

    def cpp(self, plan):
        allowed = {"free": "true", "first": "i==0", "last": "i==n-1", "boundary": "(i==0||i==n-1)"}
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const auto& a=x.{self.field};
            int n=a.size(),h=*max_element(a.begin(),a.end());
            vector<Mint> fact(h+1,1),inv(h+1);
            for(int i=1;i<=h;++i)fact[i]=fact[i-1]*i;
            inv[h]=fact[h].inv();
            for(int i=h;i>0;--i)inv[i-1]=inv[i]*i;
            // 境界を左右に通る回数と、始点・終点を既に使ったかを持つ。
            map<array<int,4>,Mint> dp;
            dp[{{0,0,0,0}}]=1;
            for(int i=0;i<n;++i){{
                decltype(dp) next;
                int v=a[i];
                for(auto [key,ways]:dp){{
                    auto [in,out,s,t]=key;
                    for(int begin=0;begin<=(!s&&{allowed[self.start]});++begin)
                    for(int end=0;end<=(!t&&{allowed[self.end]});++end){{
                        int r=v-end-out,l=v-begin-in;
                        if(l<0||r<0||(i==n-1&&(l||r)))continue;
                        // 終点以外では最後の出発方向を終点側に固定し、残りの順序だけを選ぶ。
                        int k=t?r:out;
                        if(k>=v)continue;
                        next[{{r,l,s+begin,t+end}}]+=ways*fact[v-1]*inv[k]*inv[v-1-k];
                    }}
                }}
                dp.swap(next);
            }}
            return dp[{{0,0,1,1}}].val();
        }}"""


def infer_occupations(s, oracle, seed, log):
    if s.shifted or s.domain.cases or len(s.lengths) != 1 or len(s.fields) != 2:
        return []
    (n,) = s.lengths
    (a,) = s.fields.keys() - {n}
    elem = s.fields[a].get("element", {})
    if elem.get("type") not in ("int", "int64") or s.fields[n]["min"] < 1 or s.fields[a].get("offset"):
        return []
    lo, hi = s.small_bounds(n)
    l, h = s.small_bounds(a + "[$i]")
    if lo != 1 or not 4 <= hi <= 7 or l != 1 or h < 3 or elem["min"] != 1:
        return []
    mod = s.output["modulus"]

    def point(data):
        return {n: len(data), a: list(data)}

    if s.domain.constraints == [{"kind": "bound", "left": a + "[*]", "right": n}]:
        return infer_capacity_levels(s, oracle, point, n, a, hi, h, mod, seed, log)
    if s.domain.constraints or hi * h > 36 or oracle.ask(point([2])) != 0 or oracle.ask(point([1])) != 1:
        return []
    models = [
        VisitFlow(n, a, b, t, mod)
        for b, t in combinations_with_replacement(("free", "first", "last", "boundary"), 2)
    ]
    rng = Random(seed)
    tests = [
        point(seq) for seq in ((1, 1), (1, 2), (2, 1), (2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2), (1, 2, 2, 1))
    ]
    for _ in range(50):
        size = rng.randint(3, hi)
        path = [rng.randrange(size)]
        counts = [0] * size
        counts[path[0]] = 1
        for _ in range(3 * size):
            choices = [v for v in (path[-1] - 1, path[-1] + 1) if 0 <= v < size and counts[v] < h]
            if not choices:
                break
            path.append(rng.choice(choices))
            counts[path[-1]] += 1
        tests.append(point([max(1, v) for v in counts]))
    return identify(s, oracle, models, tests, log)


@dataclass(frozen=True)
class CapacityLevels:
    n: str
    field: str
    targets: int | None
    positions: int | None
    mod: int

    def describe(self):
        return {"topology": "allocation", "operator": "nested eligibility", **asdict(self)}

    def evaluate(self, x):
        from math import comb

        a = x[self.field]
        n = len(a)

        def allocations(i, left, parts):
            if i == n:
                if left:
                    return 0
                total = 1
                used = 0
                for k in sorted(parts, reverse=True):
                    choices = n if self.positions is None else sum(t + self.positions >= k for t in a)
                    if choices - used < k:
                        return 0
                    total = total * comb(choices - used, k) % self.mod
                    used += k
                return total
            top = left if self.targets is None else min(left, a[i] + self.targets)
            return sum(allocations(i + 1, left - k, parts + [k]) for k in range(top + 1)) % self.mod

        return allocations(0, n, [])

    def bounded_evaluate(self, x):
        if x[self.n] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n > 1200:
            return
        changes = sum(k * (n - d * k + 1) for d in range(1, n + 1) for k in range(1, n // d + 1))
        yield Plan(
            "capacity-levels",
            "O(N³)",
            9 * changes + 12 * n * n * n.bit_length(),
            2 * (n + 1) ** 2,
            s.input_bytes() + 12 * (n + 1) ** 2 + 65536,
            "modint",
            ("eligibility sets nested by multiplicity", "ordered slots", "independent target and slot usage"),
        )

    def cpp(self, plan):
        def available(delta):
            return "n" if delta is None else f"count[clamp(d-({delta}),1,n+1)]"

        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            vector<int> count(n+2);
            for(int v:x.{self.field})++count[v];
            for(int i=n;i>=1;--i)count[i]+=count[i+1];
            vector choose(n+1,vector<Mint>(n+1)),dp(n+1,vector<Mint>(n+1));
            for(int i=0;i<=n;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
            }}
            dp[0][0]=1;
            // 出現回数を下げると候補は広がる。使用済みの値と位置の個数だけを引く。
            for(int d=n;d>=1;--d){{
                int values={available(self.targets)},slots={available(self.positions)};
                for(int i=min(n/d,values)-1;i>=0;--i)for(int j=i*d;j+d<=slots;++j)if(dp[i][j].val()){{
                    Mint ways=dp[i][j];
                    // 同時に採用する値を選び、各値に d 個ずつ位置を割り当てる。
                    for(int k=1;i+k<=values&&j+k*d<=slots;++k){{
                        ways*=choose[slots-j-(k-1)*d][d];
                        dp[i+k][j+k*d]+=ways*choose[values-i][k];
                    }}
                }}
            }}
            Mint ans=0;
            for(auto& row:dp)ans+=row[n];
            return ans.val();
        }}"""


def infer_capacity_levels(s, oracle, point, n, a, hi, h, mod, seed, log):
    from itertools import product

    if s.fields[n]["max"] > 1200 or h < 4:
        return []
    models = [
        CapacityLevels(n, a, t, p, mod)
        for t, p in product((0, 1, None), repeat=2)
        if t is not None or p is not None
    ]
    for seq in ([1], [2, 2], [1, 1, 1], [2, 1, 3], [1, 1, 3, 3], [4, 2, 2, 4]):
        x = point(seq)
        y = oracle.ask(x)
        models = [m for m in models if m.evaluate(x) == y]
        if not models:
            return []
    rng = Random(seed)
    tests = []
    for _ in range(30):
        size = rng.randint(3, min(hi, 5))
        tests.append(point([rng.randint(1, min(h, size)) for _ in range(size)]))
    return identify(s, oracle, models, tests, log)
