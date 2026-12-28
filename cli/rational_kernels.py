"""Identify reciprocal kernels from boundary increments and measured directional derivatives."""

from dataclasses import asdict, dataclass
from math import factorial
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from recurrence import residue_cpp
from series_product import prime


def features(i, mod):
    return 1, pow(i, -1, mod), pow(i + 1, -1, mod)


def fit(rows, mod):
    # Fail closed on an inconsistent or underdetermined coefficient function.
    if len(rows) < 3:
        return
    result = solve_mod([(*features(i, mod), y) for i, y in rows], mod)
    if result is not None and all(apply(result, i, mod) == y for i, y in rows):
        return tuple(result)


def apply(weights, i, mod):
    return sum(a * b for a, b in zip(weights, features(i, mod))) % mod


def render(weights, mod):
    terms = []
    for w, t in zip(weights, ("", "*inv[i]", "*inv[i+1]")):
        if w:
            terms.append(f"Mint({residue_cpp(w, mod)}){t}")
    return "+".join(terms) or "Mint(0)"


def inverses(size):
    return f"""
    // 係数に必要な分母の逆元をまとめて求める。
    vector<Mint> inv({size}+2);
    inv[1]=1;
    for(int i=2;i<=({size})+1;++i)inv[i]=-inv[Mint::mod()%i]*(Mint::mod()/i);
    """


@dataclass(frozen=True)
class Response:
    size: str
    count: str
    value: str
    query: str
    ends: tuple
    mod: int
    scale: int
    kernels: tuple

    def describe(self):
        return {"topology": "linear response", "operator": "piecewise reciprocal", **asdict(self)}

    def evaluate(self, x):
        n = x[self.size]
        multiplier = pow(factorial(n - 1), self.scale, self.mod)
        out = []
        for q in x[self.query]:
            u, v = sorted(q[k] for k in self.ends)
            t = 0
            if u < v <= n:
                for i, w in enumerate(x[self.value], 2):
                    if i > v:
                        break
                    t += w * apply(self.kernels[(i >= u) + (i > u) + (i == v)], i, self.mod)
            out.append(t * multiplier % self.mod)
        return out

    def bounded_evaluate(self, x):
        if x[self.size] * x[self.count] <= 256:
            return self.evaluate(x)

    def plans(self, s):
        n, q = s.fields[self.size]["max"], s.fields[self.count]["max"]
        if n + 1 < self.mod and q < 2**30:
            yield Plan(
                "response-prefix",
                "O(N+Q)",
                56 * n + 16 * q + 100,
                6 * n + q,
                40 * n + 8 * q + s.input_bytes() + 65536,
                "modint",
            )

    def cpp(self, plan):
        before, first, middle, last = [render(w, self.mod) for w in self.kernels]
        a, b = self.ends
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.size};
            {inverses("n")}
            Mint scale=1;
            {"for(int i=1;i<n;++i)scale*=i;" if self.scale else ""}
            {"scale=scale.inv();" if self.scale < 0 else ""}
            // 左端より前、左端、両端の間、右端の四つに分けて係数を掛ける。
            vector<Mint> prefix(n+1),left(n+1),inside(n+1),right(n+1);
            for(int i=2;i<=n;++i){{
                Mint w=scale*x.{self.value}[i-2];
                prefix[i]=prefix[i-1]+w*({before});
                left[i]=w*({first});
                inside[i]=inside[i-1]+w*({middle});
                right[i]=w*({last});
            }}
            Answer ans;
            for(auto q:x.{self.query}){{
                int l=q.{a},r=q.{b};
                if(l>r)swap(l,r);
                // 両端以外は累積和から取り出す。
                Mint value=0;
                if(l<r&&r<=n)value=prefix[l-1]+left[l]+inside[r-1]-inside[l]+right[r];
                ans.push_back(value.val());
            }}
            return ans;
        }}"""


def response(s, oracle, seed, log):
    if (
        s.kind != "vector"
        or len(s.lengths) != 2
        or len(s.fields) != 4
        or s.domain.cases
        or s.domain.constraints
        or not s.shifted
    ):
        return []
    mod = s.output.get("modulus", 0)
    q = s.output.get("length")
    if q not in s.lengths or not 100 < mod < 2**31 or not prime(mod):
        return []
    (n,) = s.lengths - {q}
    arrays = {t.get("length"): k for k, t in s.fields.items() if t["type"] == "array"}
    if arrays.keys() != {n, q}:
        return []
    col, query = arrays[n], arrays[q]
    values = s.fields[col]
    rows = s.fields[query]
    if (
        values.get("offset") != -1
        or values["element"]["type"] not in ("int", "int64")
        or rows.get("offset")
        or rows["element"]["type"] != "record"
    ):
        return []
    ends = tuple(rows["element"]["fields"])
    if (
        len(ends) != 2
        or s.fields[n]["min"] < 2
        or s.fields[q]["min"] != 1
        or not (
            s.small_bounds(n)[0] <= 3
            and 6 <= s.small_bounds(n)[1] <= 10
            and s.small_bounds(q)[0] == 1
            and 4 <= s.small_bounds(q)[1] <= 16
        )
    ):
        return []
    for name in ends:
        t = rows["element"]["fields"][name]
        if t["type"] not in ("int", "int64") or t["min"] != 1 or t["max"] >= 2**31:
            return []
        l, h = s.small_bounds(query + "[$i]." + name)
        if l != 1 or h < 6:
            return []
    low, high = s.small_bounds(col + "[$i]")
    if high == low:
        return []
    data = [[] for _ in range(4)]
    for size in (6, 5, 4, 3):
        for i in range(2, size + 1):
            # Probe four output queries at once. Their answers distinguish
            # both endpoint atoms from the two summable intervals.
            pairs = [(i + 1, i + 2), (i, i + 1), (1, i + 1), (1, i)]
            qs = [dict(zip(ends, pair)) for pair in pairs if pair[1] <= size]
            obj = {n: size, q: len(qs), query: qs, col: [low] * (size - 1)}
            a = oracle.ask(obj)
            v = obj[col][:]
            v[i - 2] += 1
            b = oracle.ask({**obj, col: v})
            for j, (before, after) in enumerate(zip(a, b), 4 - len(qs)):
                data[j].append((size, i, (after - before) % mod))
    candidates = []
    for scale in (0, 1, -1):
        coeff = [
            fit([(i, y * pow(factorial(t - 1), -scale, mod) % mod) for t, i, y in records], mod)
            for records in data
        ]
        if all(v is not None for v in coeff) and any(v[1:] != (0, 0) for v in coeff):
            candidates.append(Response(n, q, col, query, ends, mod, scale, tuple(coeff)))
    rng = Random(seed)
    return identify(s, oracle, candidates, (s.draw(rng, i) for i in range(48)), log) if candidates else []


@dataclass(frozen=True)
class Margins:
    axes: tuple
    mod: int
    constant: int
    kernel: tuple

    def describe(self):
        return {"topology": "linear response", "operator": "outside margins", **asdict(self)}

    def evaluate(self, x):
        d = 0
        margin = []
        for l, a, b in self.axes:
            lo, hi = sorted((x[a], x[b]))
            if hi > x[l]:
                return 0
            d += hi - lo
            margin.extend((lo - 1, x[l] - hi))
        if not d:
            return 0
        total = self.constant
        for m in margin:
            total += sum(apply(self.kernel, d + i, self.mod) for i in range(1, m + 1))
        return total % self.mod

    def bounded_evaluate(self, x):
        if max(x.values()) <= 256:
            return self.evaluate(x)

    def plans(self, s):
        size = sum(s.fields[k]["max"] for k, _, _ in self.axes)
        if size + 1 < self.mod:
            yield Plan(
                "outer-margins",
                "O(sum of axis lengths)",
                24 * size,
                2 * size + 10,
                8 * size + 65536,
                "modint",
            )

    def cpp(self, plan):
        axes = ", ".join("{x." + k + ", x." + a + ", x." + b + "}" for k, a, b in self.axes)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            array<int,3> axes[]={{{axes}}};
            int length=0,d=0;
            vector<int> outside;
            // 二点の間の距離と、その外側にある各方向の長さを求める。
            for(auto [n,a,b]:axes){{
                if(a>b)swap(a,b);
                if(b>n)return 0;
                length+=n;
                d+=b-a;
                outside.push_back(a-1);
                outside.push_back(n-b);
            }}
            if(!d)return 0;
            {inverses("length")}
            Mint ans={residue_cpp(self.constant, self.mod)};
            // 境界を一つ広げたときの増分を各方向について加える。
            for(int w:outside)for(int i=d+1;i<=d+w;++i)ans+={render(self.kernel, self.mod)};
            return ans.val();
        }}"""


def infer_margins(s, oracle, seed, log):
    if (
        s.kind != "modular"
        or s.lengths
        or s.domain.constraints
        or s.domain.cases
        or len(s.fields) not in (3, 6, 9)
    ):
        return []
    mod = s.output["modulus"]
    if (
        not 100 < mod < 2**31
        or not prime(mod)
        or any(
            f["type"] not in ("int", "int64")
            or f["min"] != 1
            or f["max"] >= 2**30
            or s.small_bounds(k)[0] != 1
            or not 5 <= s.small_bounds(k)[1] <= 18
            for k, f in s.fields.items()
        )
    ):
        return []

    def observe(default, changes):
        return oracle.ask({k: changes.get(k, default) for k in s.fields})

    if observe(3, {}):
        return []
    # A one-coordinate displacement uncovers which fields describe
    # points. Reducing one length then identifies the coordinate pairing.
    points = [k for k in s.fields if observe(3, {k: 2})]
    if len(points) * 3 != 2 * len(s.fields):
        return []
    axes = []
    for n in sorted(s.fields.keys() - set(points)):
        # Make all points coincide at 2, then move just one of them to 3.
        origin = {k: 2 for k in points}
        pair = [k for k in points if not observe(3, {**origin, n: 2, k: 3})]
        if len(pair) != 2:
            return []
        axes.append((n, *pair))
    if len({v for _, a, b in axes for v in (a, b)}) != len(points):
        return []
    n, _, b = axes[0]
    constant = observe(1, {n: 2, b: 2})
    rows = []
    for d in range(1, 5):
        value = observe(1, {n: d + 1, b: d + 1})
        if value != constant:
            return []
        for t in range(d + 1, 5):
            updated = observe(1, {n: t + 1, b: d + 1})
            rows.append((t, (updated - value) % mod))
            value = updated
    weights = fit(rows, mod)
    if not weights or not any(weights[1:]):
        return []
    model = Margins(tuple(axes), mod, constant, weights)
    if not any(model.plans(s)):
        return []
    rng = Random(seed)
    probes = []
    for _ in range(32):
        x = {}
        for k, a, b in axes:
            x[k] = rng.randint(2, 5)
            x[a] = rng.randint(1, x[k])
            x[b] = rng.randint(1, x[k])
        probes.append(x)
    return identify(s, oracle, [model], probes, log)
