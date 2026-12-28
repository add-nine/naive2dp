"""Power a one-variable parity polynomial while reading carries one bit at a time."""

from dataclasses import asdict, dataclass

from indexed import Plan


@dataclass(frozen=True)
class XorSeries:
    n: str
    array: str
    steps: str
    scale: int
    offset: int
    initial: int

    def describe(self):
        return {"topology": "series product", "operator": "xor of additive scores", **asdict(self)}

    def evaluate(self, x):
        row = {self.initial}
        for _ in range(x[self.steps]):
            after = set()
            for w in x[self.array]:
                d = self.scale * w + self.offset
                for i in row:
                    if i + d in after:
                        after.remove(i + d)
                    else:
                        after.add(i + d)
            row = after
        out = 0
        for i in row:
            out ^= i
        return out

    def bounded_evaluate(self, x):
        if x[self.steps] <= 6 and x[self.n] <= 9:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        steps = s.fields[self.steps]["max"]
        val = self.scale * s.fields[self.array]["element"]["max"] + self.offset
        width = max(val, self.initial) + 1
        if steps * val + self.initial >= 1 << (31 if s.kind == "int" else 63) or width > 1 << 22:
            return
        size = 1 << (2 * width - 2).bit_length()
        yield Plan(
            "parity-power",
            "O(N+A log(A+1) log(K+1))",
            n + steps.bit_length() * 6 * size * size.bit_length(),
            12 * size,
            s.input_bytes() + 64 * size + 65536,
            "modint",
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/convolution>
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::modint998244353;
            const auto& a=x.{self.array};
            int size={self.scale}*(*max_element(a.begin(),a.end()))+{self.offset}+1;
            vector<Mint> poly(size),row({self.initial + 1});
            row.back()=1;
            // 同じ得点が偶数回現れると排他的論理和では打ち消し合う。
            for(int v:a){{
                auto& count=poly[{self.scale}*v+{self.offset}];
                count=1-count;
            }}
            long long ans=0,t=x.{self.steps};
            for(int bit=0;t||row.size()>1;++bit,t>>=1){{
                // 係数の偶奇だけを見ると、二乗は全ての指数を 2 倍する操作になる。
                if(t&1)row=atcoder::convolution(row,poly);
                vector<Mint> carry((row.size()+1)/2);
                for(int i=0;i<int(row.size());++i)if(row[i].val()&1){{
                    carry[i/2]=1-carry[i/2];
                    if((i&1)&&(t<=1||(a.size()&1)))ans^=1LL<<bit;
                }}
                row.swap(carry);
            }}
            return ans;
        }}"""


def infer_parity(s, oracle, seed, log):
    from identify import identify
    from state_summary import samples

    if s.kind not in ("int", "int64") or not (layout := s.integer_sequence(1)):
        return []
    n, p, params = layout
    if len(params) != 1:
        return []
    (k,) = params
    l, h = s.small_bounds(n)
    a, b = s.small_bounds(p + "[$i]")
    u, v = s.small_bounds(k)
    if not (
        l == 1
        and 3 <= h <= 12
        and a == 0
        and b >= 3
        and u == 1
        and 3 <= v <= 10
        and s.fields[k]["min"] == 1
        and s.fields[p]["element"]["min"] == 0
    ):
        return []

    def ask(row, length=1):
        return oracle.ask({n: len(row), p: row, k: length})

    if ask([1, 1]) or ask([1, 1], 2):
        return []
    shift = ask([0])
    step = ask([1]) - shift
    if not (0 <= shift <= 256 and 1 <= step <= 256 and ask([2]) == shift + 2 * step):
        return []
    if ask([1, 2]) != ((shift + step) ^ (shift + 2 * step)):
        return []
    models = []

    for offset in ((0, shift), (shift, 0)) if shift else ((0, 0),):
        candidate = XorSeries(n, p, k, step, *offset)
        if any(candidate.plans(s)):
            models.append(candidate)
    return identify(s, oracle, models, samples(s, seed, 48), log) if models else []
