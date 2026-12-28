"""Discover a local tensor on two dictionaries and sum its powers in batch."""

import json
from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify, valid_probe
from indexed import Plan


@dataclass(frozen=True)
class WordTensor:
    width: str
    left: str
    right: str
    alphabets: tuple
    events: tuple
    some: bool
    invert: bool
    reversed_digits: bool

    def describe(self):
        return dict(topology="tensor product", operator="point events", **asdict(self))

    def evaluate(self, x):
        result = []
        for word in product(self.events, repeat=x[self.width]):
            order = word[::-1] if self.reversed_digits else word
            matches = any if self.some else all
            total = 0
            for p in x[self.left]:
                for q in x[self.right]:
                    hit = matches(a == c and b == d for (a, b), c, d in zip(order, p, q, strict=True))
                    total += hit != self.invert
            result.append(total)
        return result

    def bounded_evaluate(self, x):
        k = x[self.width]
        if k * len(self.events) ** k * len(x[self.left]) * len(x[self.right]) <= 200000:
            return self.evaluate(x)

    def plans(self, s):
        k = s.fields[self.width]["max"]
        a, b = (s.fields[s.fields[key]["length"]]["max"] for key in (self.left, self.right))
        if max(a, b) >= 1 << 31:
            return
        base = len(self.events)
        outputs = base**k
        cells = (base + self.some) ** k
        # Replace one axis at a time; axes not yet transformed are compact.
        fibers = cells - outputs if self.some else k * outputs // base
        yield Plan(
            "word-tensor",
            "O(K(N+M) + (B+1)^K)" if self.some else "O(K(N+M+B^K))",
            3 * k * (a + b) + (6 * base + 2) * fibers + 3 * cells,
            cells,
            s.input_bytes() + 8 * (cells + outputs) + 65536,
            "integer",
            (
                "pairs of words contribute independently",
                "one local event per output symbol",
                "events are combined by a common existential or universal quantifier",
            ),
        )

    def cpp(self, plan):
        def mapping(which):
            return "{" + ", ".join(str(self.alphabets[which].index(t[which])) for t in self.events) + "}"

        wildcard = (
            ""
            if not self.some
            else """
            uint64_t total=0;
            for(auto v:values)total+=v;
            table[dst+b*step]=total;
        """
        )
        fold = (
            ""
            if not self.some
            else """
            // 各桁で「任意の組」から「条件に合う組」を引き、一度も該当しない組を数える。
            for(int h=0;h<k;++h){
                step/=radix;
                for(int g=0;g<groups;++g)for(int r=0;r<step;++r){
                    int src=g*radix*step+r,dst=g*b*step+r;
                    auto total=table[src+b*step];
                    for(int j=0;j<b;++j)table[dst+j*step]=total-table[src+j*step];
                }
                groups*=b;
            }
        """
        )
        return f"""
        Answer solve(const Input& x){{
            constexpr int b={len(self.events)},radix=b+{int(self.some)};
            constexpr int left[b]={mapping(0)},right[b]={mapping(1)};
            int k=x.{self.width},size=1,cells=1;
            for(int i=0;i<k;++i)size*=b,cells*=radix;
            // 各集合の個数は 32 ビットに収まるので、一つの整数の上下に分けて集計する。
            vector<uint64_t> table(cells);
            auto count=[&](const auto& words,string alphabet,uint64_t unit){{
                for(const auto& word:words){{
                    int i=0;
                    for(int j=0;j<k;++j)i=b*i+alphabet.find(word[{"k-1-j" if self.reversed_digits else "j"}]);
                    table[i]+=unit;
                }}
            }};
            count(x.{self.left},{json.dumps(self.alphabets[0])},1);
            count(x.{self.right},{json.dumps(self.alphabets[1])},1ULL<<32);
            int step=1,groups=size;
            // 一桁ずつ、出力記号に対応する二つの文字の出現数に変換する。
            for(int h=0;h<k;++h){{
                groups/=b;
                for(int g=groups-1;g>=0;--g)for(int r=step-1;r>=0;--r){{
                    int src=g*b*step+r,dst=g*radix*step+r;
                    uint64_t values[b];
                    for(int j=0;j<b;++j)values[j]=table[src+j*step];
                    for(int j=0;j<b;++j)
                        table[dst+j*step]=(values[left[j]]&0xffffffffULL)|(values[right[j]]&0xffffffff00000000ULL);
                    {wildcard}
                }}
                step*=radix;
            }}
            // 両方の文字列の選択は独立なので、個数を掛け合わせる。
            for(auto& v:table)v=(v>>32)*(v&0xffffffffULL);
            {fold}
            Answer ans(size);
            for(int i=0;i<size;++i)ans[i]={"1LL*x." + self.left + ".size()*x." + self.right + ".size()-" if self.invert != self.some else ""}table[i];
            return ans;
        }}
        """


def infer_tensor(s, oracle, seed, log):
    k = s.output["length"]
    b = s.output.get("power_base", 2)
    if (
        len(s.fields) != 5
        or s.domain.cases
        or s.kind != "vector"
        or s.output.get("offset")
        or set(s.output) - {"type", "length", "line", "power_base", "power_of_two", "offset"}
    ):
        return []
    keys = [
        t
        for t, arr in s.fields.items()
        if arr["type"] == "array" and arr["element"]["type"] == "string" and arr["element"]["length"] == k
    ]
    if len(keys) != 2 or b > 5 or s.small_bounds(k)[0] != 1:
        return []
    a, c = keys
    n, m = (s.fields[t]["length"] for t in keys)
    alphabet = tuple(s.fields[t]["element"]["alphabet"] for t in keys)
    if len({k, m, n}) != 3 or any(len(sigma) != b for sigma in alphabet):
        return []
    if b ** s.small_bounds(k)[1] * s.small_bounds(n)[1] * s.small_bounds(m)[1] > 150000:
        return []
    # Every one-letter query gives a whole slice of the unknown truth table.
    slices = [[] for _ in range(b)]
    for u, v in product(*alphabet):
        x = {k: 1, n: 1, m: 1, a: [u], c: [v]}
        if not valid_probe(s, x):
            return []
        y = oracle.ask(x)
        if any(t not in (0, 1) for t in y):
            return []
        for row, value in zip(slices, y, strict=True):
            row.append((value, u, v))
    models = []
    for invert in (False, True):
        hits = [[(u, v) for value, u, v in row if value != invert] for row in slices]
        if any(len(row) != 1 for row in hits):
            continue
        events = tuple(row[0] for row in hits)
        orders = (False, True) if len(set(events)) > 1 else (False,)
        models.extend(
            WordTensor(k, a, c, alphabet, events, mode, invert, rev)
            for mode, rev in product((False, True), orders)
        )

    def probes():
        # Mix a hit and a miss. Reversing the word separately disambiguates
        # which digit of the answer index corresponds to which position.
        rng = Random(seed)
        for u, v in models[0].events:
            for suffix in product(*alphabet):
                x = {k: 2, n: 1, m: 1, a: [u + suffix[0]], c: [v + suffix[1]]}
                if valid_probe(s, x):
                    yield x
        for j in range(24):
            yield s.draw(rng, j + 2)

    return identify(s, oracle, models, probes(), log) if models else []
