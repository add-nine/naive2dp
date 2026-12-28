"""Quotient a take-away game by a meet and the parity of the number already taken."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from math import ceil, gcd, log
from operator import and_
from random import Random

from identify import identify, valid_probe
from indexed import Plan


@dataclass(frozen=True)
class MeetGame:
    array: str
    operation: str
    minimum: int
    misere: bool
    first: bool

    def describe(self):
        return dict(topology="finite meet semilattice", operator="deletion game", **asdict(self))

    def evaluate(self, x):
        a = x[self.array]
        meet = gcd if self.operation == "gcd" else and_

        @cache
        def moves(g):
            targets = [meet(g, v) for v in a]
            return targets.count(g), {t for t in targets if self.minimum <= t < g}

        @cache
        def win(g, t):
            same, lower = moves(g)
            if same == t and not lower:
                return self.misere
            return (same > t and not win(g, t + 1)) or any(not win(h, t + 1) for h in lower)

        return [int(win(g, 1) != self.first) for g in a]

    def bounded_evaluate(self, x):
        if len(x[self.array]) <= 60:
            return self.evaluate(x)

    def plans(self, s):
        spec = s.fields[self.array]
        n = s.fields[spec["length"]]["max"]
        m = spec["element"]["max"]
        if m >= 1 << 24:
            return
        if self.operation == "gcd":
            # Sum over h|g and d|h is bounded by M times the square of a harmonic number.
            levels = 1 + log(m)
            edges = ceil(m * levels)
            work = ceil(m * levels**2)
        else:
            edges = 3 ** m.bit_length()
            work = 4 ** m.bit_length()
        yield Plan(
            "meet-game",
            "O(N + M log² M)" if self.operation == "gcd" else "O(N + M²)",
            4 * n + 24 * edges + 7 * work,
            edges + 5 * m + n,
            12 * edges + 80 * m + 16 * n + s.input_bytes() + 65536,
            assumptions=(
                "a move is legal from its meet with the current state",
                "each remaining element can be taken once",
            ),
        )

    def cpp(self, plan):
        build = (
            f"""
            // 約数の大きい順に、各数から移れる値の候補を用意する。
            for(int h=m;h>={self.minimum};--h)
                for(int g=h;g<=m;g+=h)lower[g].push_back(h);
        """
            if self.operation == "gcd"
            else f"""
            // ビット集合の部分集合を大きい順に並べる。
            for(int g=1;g<=m;++g)
                for(int h=g;h>={self.minimum};h=(h-1)&g)lower[g].push_back(h);
        """
        )
        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.array};
            int m=*max_element(a.begin(),a.end());
            vector<vector<int>> lower(m+1);
            {build}
            // 現在の値を変えない要素を、使用済みのものも含めて数える。
            vector<int> freq(m+1),count(m+1),exact(m+1);
            for(int v:a)++freq[v];
            for(int v=1;v<=m;++v)if(freq[v])for(int h:lower[v])count[h]+=freq[v];
            vector<array<bool,2>> win(m+1);
            for(int g={self.minimum};g<=m;++g){{
                if(!count[g])continue;
                for(int h:lower[g])exact[h]=count[h];
                // より大きな値に移る分を引き、各遷移先を選べるか調べる。
                bool change[2]={{}};
                {"bool terminal=true;" if self.misere else ""}
                for(int h:lower[g])if(exact[h]){{
                    for(int d:lower[h])if(d!=h)exact[d]-=exact[h];
                    if(h==g)continue;
                    {"terminal=false;" if self.misere else ""}
                    for(int t=0;t<2;++t)change[t]|=!win[h][1-t];
                }}
                // 同じ値に留まる手を使い切った状態と、一手残した状態の勝敗を求める。
                int t=count[g]%2;
                win[g][t]=change[t]{" || terminal" if self.misere else ""};
                win[g][1-t]=change[1-t] || !win[g][t];
            }}
            Answer ans;
            for(int v:a)ans.push_back({"!" if self.first else ""}win[v][1]);
            return ans;
        }}"""


def infer_meet(s, oracle, seed, log_event):
    if (
        len(s.fields) != 2
        or s.domain.cases
        or s.shifted
        or any(c["kind"] != "gcd" for c in s.domain.constraints)
    ):
        return []
    n = s.output["length"]
    arrays = [
        k
        for k, f in s.fields.items()
        if f["type"] == "array" and f["length"] == n and f["element"]["type"] in ("int", "int64")
    ]
    if len(arrays) != 1:
        return []
    key = arrays[0]
    lo, hi = s.small_bounds(n)
    low, high = s.small_bounds(key + "[$i]")
    amin = s.fields[key]["element"]["min"]
    if not (1 <= lo <= 3 and 5 <= hi <= 24 and 1 <= amin <= 8 and high - low >= 6):
        return []
    models = [
        MeetGame(key, op, cap, end, side)
        for op, cap, end, side in product(("gcd", "and"), range(1, amin + 1), (True, False), (True, False))
        if op != "gcd" or cap > 1
    ]
    rng = Random(seed)

    def probes():
        # Repetitions test passes. Mixed values separate meet operations and cuts.
        for i in range(120):
            size = rng.randint(max(3, lo), hi)
            pool = rng.sample(range(low, min(high, low + 31) + 1), rng.randint(2, min(6, size)))
            a = rng.choices(pool, k=size)
            if i % 3 == 0:
                a[-2:] = [low, low + 1]
            x = {n: size, key: a}
            if valid_probe(s, x):
                yield x

    return identify(s, oracle, models, probes(), log_event)
