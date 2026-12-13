"""Recover a convolution kernel from prefix counts and synthesize interval sums."""

from dataclasses import asdict, dataclass

from history import matches_observations
from indexed import Plan
from recurrence import sparse_laws, weighted_sum


def deconvolve(seq, mod):
    """For F(0)=1, the unique K with F=1+K*F is K=1-1/F."""
    kernel = [0]
    for i in range(1, len(seq)):
        kernel.append((seq[i] - sum(kernel[d] * seq[i - d] for d in range(1, i))) % mod)
    return kernel


def features(records, left, right, lag):
    count = sum(v[left] <= lag <= v[right] for v in records)
    union = int(count > 0)
    return (union, lag * union, count, lag * count)


@dataclass(frozen=True)
class Renewal:
    index: str
    offset: int
    array: str
    left: str
    right: str
    mod: int
    weights: tuple

    def describe(self):
        return {
            "topology": "renewal",
            "features": ["covered", "lag*covered", "multiplicity", "lag*multiplicity"],
            **asdict(self),
        }

    def evaluate(self, x):
        n = x[self.index] - self.offset
        kernel = [0]
        values = [1]
        for i in range(1, n + 1):
            row = features(x[self.array], self.left, self.right, i)
            kernel.append(sum(w * row[j] for j, w in self.weights) % self.mod)
            values.append(sum(kernel[j] * values[i - j] for j in range(1, i + 1)) % self.mod)
        return values[-1]

    def plans(self, schema):
        n = schema.fields[self.index]["max"] - self.offset
        k = schema.fields[schema.fields[self.array]["length"]]["max"]
        if max(n, k) >= 2**31 - 1:
            return
        weighted = any(i % 2 for i, _ in self.weights)
        cells = (1 + weighted) * (n + 1)
        ops = k * (k.bit_length() + n * (4 + 6 * weighted) * len(self.weights))
        yield Plan(
            "interval-convolution",
            "O(K log K + NK)",
            ops,
            cells,
            4 * cells + 32 * k + schema.input_bytes(),
            "modint",
            (
                "unit initial term",
                "first-step weights affine in lag on the interval cover",
            ),
        )

    def cpp(self, plan):
        union = any(i < 2 for i, _ in self.weights)
        weighted = any(i % 2 for i, _ in self.weights)
        prepare = ""
        if union:
            prepare = """
            // 重なった区間をまとめ、各移動幅を一度だけ数える。
            sort(ranges.begin(),ranges.end());
            vector<pair<int,int>> cover;
            for(auto [l,r]:ranges){
                if(cover.empty()||cover.back().second<l)cover.emplace_back(l,r);
                else cover.back().second=max(cover.back().second,r);
            }
            """
        loops = []
        for start, intervals in ((0, "cover"), (2, "ranges")):
            terms = [
                (w, "total" if i % 2 == 0 else "(i*total-moment)")
                for i, w in self.weights
                if start <= i < start + 2
            ]
            if not terms:
                continue
            first = (
                "Mint moment=sum(prefix1,a,b);"
                if weighted and any("moment" in expr for _, expr in terms)
                else ""
            )
            loops.append(f"""
            for(auto [l,r]:{intervals}){{
                if(i<l)continue;
                int a=max(0,i-r),b=i-l;
                Mint total=sum(prefix,a,b);
                {first}
                cur+={weighted_sum(terms, self.mod)};
            }}
            """)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.index}-({self.offset});
            vector<pair<int,int>> ranges;
            for(auto v:x.{self.array}){{
                if(v.{self.left}<=v.{self.right}&&v.{self.left}<=n)
                    ranges.emplace_back(v.{self.left},min<long long>(n,v.{self.right}));
            }}
            {prepare}
            // 過去の値の区間和から、最後の一歩ごとの寄与を求める。
            auto sum=[](const vector<Mint>& p,int l,int r){{ return l?p[r]-p[l-1]:p[r]; }};
            vector<Mint> prefix(n+1);
            {"vector<Mint> prefix1(n+1);" if weighted else ""}
            Mint cur=prefix[0]=1;
            for(int i=1;i<=n;++i){{
                cur=0;
                {"".join(loops)}
                prefix[i]=prefix[i-1]+cur;
                {"prefix1[i]=prefix1[i-1]+i*cur;" if weighted else ""}
            }}
            return cur.val();
        }}
        """


def infer_renewal(schema, oracle, log):
    if schema.kind != "modular" or len(schema.fields) != 3 or len(schema.lengths) != 1:
        return []
    length = next(iter(schema.lengths))
    pair = [k for k, s in schema.fields.items() if s["type"] == "array"]
    if len(pair) != 1:
        return []
    array = pair[0]
    index = next(k for k in schema.fields if k not in (length, array))
    fields = schema.fields[array]["element"].get("fields", {})
    if len(fields) != 2 or schema.fields[index]["type"] not in ("int", "int64"):
        return []
    if any(s["type"] not in ("int", "int64") or s["min"] < 1 for s in fields.values()):
        return []
    mod = schema.output["modulus"]
    a, b = fields
    low, high = schema.small_bounds(index)
    lo, hi = schema.small_bounds(length)
    if not (
        1 < mod < 2**31
        and low == schema.fields[index]["min"]
        and low in (0, 1, 2)
        and 8 <= high <= 64
        and lo == 1
        and 2 <= hi <= 64
    ):
        return []
    for name in (a, b):
        left, right = schema.small_bounds(f"{array}[$i].{name}")
        if left != 1 or right < 5:
            return []
    examples = []
    for pairs in ([(1, 1)], [(2, 5)], [(1, 3), (2, 4)], [(3, 5), (1, 2)], [(5, 2)]):
        records = [{a: l, b: r} for l, r in pairs]
        seq = []
        for n in range(low, min(high, 10) + 1):
            seq.append(oracle.ask({length: len(records), array: records, index: n}))
        examples.append((records, seq))
    # A declared unit value at the first index is the seed itself. Otherwise
    # try a virtual seed just before the first observable index.
    includes_seed = all(seq[0] == 1 for _, seq in examples)
    offset = low if includes_seed else low - 1
    kernels = [(records, deconvolve(seq if includes_seed else [1, *seq], mod)) for records, seq in examples]
    for left, right in ((a, b), (b, a)):
        equations = [
            [*features(records, left, right, d), kernel[d]]
            for records, kernel in kernels
            for d in range(1, len(kernel))
        ]
        for weights in sparse_laws(equations, mod, oracle.budget):
            model = Renewal(index, offset, array, left, right, mod, weights)
            if matches_observations(schema, model, oracle):
                log("deconvolution", observations=len(equations), weights=weights)
                return [model]
    return []
