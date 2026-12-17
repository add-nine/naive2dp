"""Observe range actions on short arrays. Lower a closed set of moments to ACL."""

from dataclasses import asdict, dataclass, replace
from itertools import permutations
from random import Random

from choices import columns, ref
from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from recurrence import residue_cpp
from state_summary import samples

FEATURES = ("1", "len", "sum", "square", "len*len", "len*sum", "sum*sum")


@dataclass(frozen=True)
class Moments:
    length: str
    queries: str
    field: str
    keys: tuple
    mod: int
    scale: int
    coefficients: tuple = ()

    def describe(self):
        return {
            "topology": "range",
            "summary": ("len", "sum", "square")[: self.order + 1],
            "features": FEATURES,
            "update": "v <- scale*v + input",
            **asdict(self),
        }

    @property
    def order(self):
        return 2 if self.coefficients[3] else 1

    def rows(self, x):
        # Interpret updates on the actual cells, independently of the
        # aggregated action and of the order of segment tree composition.
        a = [0] * x[self.length]
        for q in x[self.field]:
            l, r, w = (q[c] for c in self.keys)
            lo = max(0, l - 1)
            hi = min(max(0, r), len(a))
            for i in range(lo, hi):
                a[i] = (a[i] * self.scale + w) % self.mod
            v = a[lo:hi]
            n, s = len(v), sum(v)
            yield 1, n, s, sum(y * y for y in v), n * n, n * s, s * s

    def evaluate(self, x):
        return [
            sum(a * b for a, b in zip(self.coefficients, row, strict=True)) % self.mod for row in self.rows(x)
        ]

    def plans(self, schema):
        n, q = (schema.fields[k]["max"] for k in (self.length, self.queries))
        if max(n, q) >= 2**29:
            return
        yield Plan("range-scan", "O(N Q)", q * (n * 5 + 8), n + q, 4 * n + 8 * q, "modint")
        size = 1 << max(n - 1, 0).bit_length()
        cells = (2 * size + n) * (self.order + 1) + 2 * size
        yield Plan(
            "range-lazy",
            "O(N + Q log(N+1))",
            12 * size + q * 64 * (size.bit_length() + 1),
            cells + q,
            4 * cells + 8 * q,
            "modint",
            ("affine action on additive power sums",),
        )

    def cpp(self, plan):
        l, r, w = self.keys
        lazy = plan.schedule == "range-lazy"
        square = self.order == 2
        fields = "len,sum,square" if square else "len,sum"
        combine = ",a.square+b.square" if square else ""
        # The binomial formula requires exactly the lower moments. Composition
        # in ACL maps f after g, which matters for a non-translation action.
        second = ",f.a*f.a*s.square+2*f.a*f.b*s.sum+f.b*f.b*s.len" if square else ""
        code = f"""#include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        struct Summary{{Mint {fields};}};
        """
        if lazy:
            code += f"""#include <atcoder/lazysegtree>
            Summary merge_range(Summary a,Summary b){{return {{a.len+b.len,a.sum+b.sum{combine}}};}}
            Summary empty_range(){{return {{}};}}
            struct Change{{Mint a,b;}};
            // 各要素を a 倍して b を足した後の集計値を求める。
            Summary transform_range(Change f,Summary s){{
                return {{s.len,f.a*s.sum+f.b*s.len{second}}};
            }}
            Change compose(Change f,Change g){{return {{f.a*g.a,f.a*g.b+f.b}};}}
            Change identity_change(){{return {{1,0}};}}
            """
            setup = """vector<Summary> init(n);
            for(auto& s:init)s.len=1;
            atcoder::lazy_segtree<Summary,merge_range,empty_range,Change,transform_range,compose,identity_change> seg(init);"""
            update = f"""seg.apply(l,r,Change{{{self.scale},w}});
            auto s=seg.prod(l,r);"""
        else:
            setup = "vector<Mint> a(n);"
            update = f"""Summary s{{}};
            s.len=r-l;
            for(int i=l;i<r;++i){{
                a[i]=a[i]*({self.scale})+w;
                s.sum+=a[i];
                {"s.square+=a[i]*a[i];" if square else ""}
            }}"""
        terms = []
        for w_i, feature in zip(self.coefficients, FEATURES, strict=True):
            if not w_i:
                continue
            term = "*".join("s." + col for col in feature.split("*")) if feature != "1" else "Mint(1)"
            if w_i != 1:
                term = f"({residue_cpp(w_i, self.mod)})*" + term
            terms.append(term)
        return (
            code
            + f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            {setup}
            Answer ans;
            ans.reserve(x.{self.queries});
            for(const auto& q:x.{self.field}){{
                // 1 始まりの閉区間を半開区間に変換して更新する。
                int l=clamp<long long>(q.{l},1,n+1)-1;
                int r=clamp<long long>(q.{r},l,n);
                Mint w=q.{w};
                {update}
                ans.push_back(({"+".join(terms)}).val());
            }}
            return ans;
        }}"""
        )


def infer_moments(schema, oracle, seed, log):
    if (
        schema.kind != "vector"
        or "modulus" not in schema.output
        or len(schema.fields) != 3
        or schema.domain.structural
    ):
        return []
    q = schema.output["length"]
    cols = columns(schema)
    if len(cols) != 3 or len({c.array for c in cols}) != 1 or any(not c.attr for c in cols):
        return []
    field = cols[0].array
    if schema.fields[field]["length"] != q:
        return []
    (n,) = set(schema.fields) - {q, field}
    if schema.fields[n]["type"] not in ("int", "int64") or schema.fields[n]["min"] < 1:
        return []
    if any(not 4 <= schema.small_bounds(k)[1] <= 32 for k in (n, q)):
        return []
    mod = schema.output["modulus"]
    rng = Random(seed ^ 0x5EA)
    data = []
    # Alternate overlapping intervals and independently perturbed update sizes.
    # All columns get a chance to be an endpoint, even when their domains coincide.
    for i in range(16):
        x = schema.draw(rng, i + 3, size=32)
        for row in x[field]:
            for c in cols:
                if ref(c).replace("$i", "*") in schema.domain.bounds.limits:
                    continue
                a, b = schema.small_bounds(ref(c))
                row[c.attr] = rng.randint(a, min(b, max(a, x[n]))) if i % 3 else rng.randint(a, b)
        data.append((x, oracle.ask(x)))
    models = []
    for perm in permutations(cols):
        for scale in (1, 0, -1):
            m = Moments(n, q, field, tuple(c.attr for c in perm), mod, scale)
            rows = [
                [*features, y] for x, values in data for features, y in zip(m.rows(x), values, strict=True)
            ]
            w = solve_mod(rows, mod)
            if w and any(w[j] for j in (2, 3, 5, 6)):
                models.append(replace(m, coefficients=w))
    return identify(schema, oracle, models, samples(schema, seed), log)
