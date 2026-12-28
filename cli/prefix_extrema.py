"""Identify which ordered differences of prefix counts need a running maximum."""

from dataclasses import asdict, dataclass
from itertools import combinations, permutations
from math import comb
from random import Random

from contract import cpp_char
from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class PrefixExtrema:
    length: str
    word: str
    letters: str
    blank: str
    pairs: tuple
    scale: int
    mod: int

    def describe(self):
        return {"topology": "prefix counts", "operator": "sum of selected extrema", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        d = len(self.letters)
        limit = n * self.scale
        cells = {((0,) * d, (0,) * len(self.pairs)): 1}
        for c in x[self.word]:
            choices = range(d) if c == self.blank else (self.letters.index(c),)
            row = {}
            for (counts, peaks), value in cells.items():
                for i in choices:
                    if counts[i] == n:
                        continue
                    a = list(counts)
                    a[i] += 1
                    b = tuple(max(h, a[u] - a[v]) for (u, v), h in zip(self.pairs, peaks))
                    if sum(b) <= limit:
                        key = (tuple(a), b)
                        row[key] = (row.get(key, 0) + value) % self.mod
            cells = row
        return sum(cells.values()) % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] * len(self.letters) <= 18 or not self.blank:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        d, r = len(self.letters), len(self.pairs)
        states = (n + 1) ** (d - 1 + r) if self.blank else 1
        # For all layers together, each count tuple fixes its own layer.
        visits = (n + 1) ** d * min((n + 1) ** r, comb(self.scale * n + r, r)) if self.blank else n * d
        work = visits * (d + r + (d if self.blank else 1) * (2 * d + 4 * r))
        if states >= 1 << 30 or n * r >= 1 << 30:
            return
        yield Plan(
            "prefix-extrema",
            "O((N+1)^(letters + peaks))" if self.blank else "O(N)",
            work,
            states * 4,
            s.input_bytes() + states * 24 + 65536,
            "modint",
            (
                "each letter has the same final count",
                "the sum of the inferred running maxima has a linear upper bound",
            ),
        )

    def cpp(self, plan):
        d, r = len(self.letters), len(self.pairs)
        setup = f"""
            constexpr int d={d},r={r};
            constexpr char letters[]={{{", ".join(map(cpp_char, self.letters))}}};
            constexpr int from[]={{{", ".join(str(u) for u, _ in self.pairs)}}};
            constexpr int to[]={{{", ".join(str(v) for _, v in self.pairs)}}};
            int n=x.{self.length},limit=n*{self.scale};
            // 一文字を追加し、選んだ文字対の個数差の最大値だけを更新する。
            auto extend=[&](auto& a,int c){{
                if(++a[c]>n)return false;
                int total=0;
                for(int j=0;j<r;++j){{
                    int& peak=a[d+j];
                    peak=max(peak,a[from[j]]-a[to[j]]);
                    total+=peak;
                }}
                return total<=limit;
            }};
        """
        if not self.blank:
            return f"""
            Answer solve(const Input& x){{
                {setup}
                array<int,d+r> a{{}};
                for(char c:x.{self.word})if(!extend(a,find(letters,letters+d,c)-letters))return 0;
                return 1;
            }}"""
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            {setup}
            int base=n+1,size=1;
            for(int j=0;j<d+r-1;++j)size*=base;
            vector<Mint> dp(size),next(size);
            vector<int> active={{0}},dest;
            vector<char> seen(size);
            dp[0]=1;
            for(int i=0;i<n*d;++i){{
                char ch=x.{self.word}[i];
                for(int id:active){{
                    // 最後の文字の個数は既に読んだ長さから復元する。
                    array<int,d+r> a;
                    int code=id;
                    a[d-1]=i;
                    for(int j=0;j<d+r;++j)if(j!=d-1){{
                        a[j]=code%base;
                        code/=base;
                        if(j<d-1)a[d-1]-=a[j];
                    }}
                    for(int c=0;c<d;++c)if(ch=={cpp_char(self.blank)} || ch==letters[c]){{
                        auto b=a;
                        if(!extend(b,c))continue;
                        int k=0;
                        for(int j=d+r-1;j>=0;--j)if(j!=d-1)k=k*base+b[j];
                        if(!seen[k]){{seen[k]=true;dest.push_back(k);}}
                        next[k]+=dp[id];
                    }}
                    dp[id]=0;
                }}
                // 到達した状態だけを次の段に移す。
                for(int id:dest)seen[id]=false;
                dp.swap(next);
                active.swap(dest);
                dest.clear();
            }}
            Mint answer=0;
            for(int id:active)answer+=dp[id];
            return answer.val();
        }}"""


def infer_extrema(s, oracle, seed, log):
    if (
        len(s.fields) != 2
        or s.domain.cases
        or s.domain.constraints
        or s.missing is not None
        or not 2 <= s.output.get("modulus", 0) < 1 << 31
    ):
        return []
    for word, f in s.fields.items():
        if f["type"] == "string" and 2 <= f.get("scale", 0) <= 4 and not f.get("offset"):
            break
    else:
        return []
    n, d, abc = f["length"], f["scale"], f["alphabet"]
    lo, hi = s.small_bounds(n)
    if lo != 1 or not 2 <= hi <= 10 or len(abc) not in (d, d + 1) or hi * d > 18:
        return []

    def point(w):
        return {n: len(w) // d, word: w}

    mod = s.output["modulus"]
    # Test the diagonal before enumerating any order. A wildcard repeated
    # in every position should count the accepted permutations.
    repeated = {c: oracle.ask(point(c * d)) for c in abc}
    wild = [c for c, y in repeated.items() if y]
    if len(wild) != len(abc) - d:
        return []
    blank = "".join(wild)
    letters = "".join(c for c in abc if c != blank)
    data = []
    edges = list(permutations(range(d), 2))
    for order in permutations(range(d)):
        y = oracle.ask(point("".join(letters[i] for i in order)))
        if y not in (0, 1):
            return []
        # With one copy of each letter, every peak is exactly a comparison.
        mask = sum(1 << j for j, (a, b) in enumerate(edges) if order.index(a) < order.index(b))
        data.append((mask, y))
    if len({y for mask, y in data}) < 2 or (blank and sum(y for _, y in data) % mod != repeated[blank]):
        return []

    models = []
    for r in range(1, min(len(edges), 4) + 1):
        for indices in combinations(range(len(edges)), r):
            selected = sum(1 << j for j in indices)
            lo = max((mask & selected).bit_count() for mask, y in data if y)
            hi0 = min((mask & selected).bit_count() for mask, y in data if not y)
            for limit in range(lo, hi0):
                models.append(
                    PrefixExtrema(n, word, letters, blank, tuple(edges[j] for j in indices), limit, mod)
                )
    if not 1 <= len(models) <= 128:
        return []

    def probes():
        rng = Random(seed)
        for i in range(36):
            k = rng.randint(2, hi)
            w = list(letters * k)
            rng.shuffle(w)
            if blank and i % 3 != 0:
                for j in rng.sample(range(d * k), rng.randint(1, d * k)):
                    w[j] = blank
            yield point("".join(w))
        if blank:
            yield point(blank * (hi * d))

    tests = list(probes())
    models = identify(s, oracle, models, tests, log)
    if len(models) != 1:
        return []
    model = models[0]
    # Balanced words are rare in a uniform draw. Audit those and the
    # all-wildcard sum independently of the unconstrained heldout set.
    for x in tests[-9:]:
        if model.evaluate(x) != oracle.ask(x):
            return []
    return models
