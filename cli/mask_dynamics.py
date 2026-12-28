"""Equivariant local transitions, compiled once per bit mask and selected site."""

from dataclasses import asdict, dataclass

from indexed import Plan


@dataclass(frozen=True)
class SiteRule:
    size: str
    field: str
    steps: str
    mod: int
    table: tuple
    reverse: bool

    def describe(self):
        return {"topology": "scan", "operator": "site-rule", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field]
        n = len(a)
        ways = {0: 1}
        for _ in range(x[self.steps]):
            new = {}
            for mask, v in ways.items():
                for i in range(n):
                    if mask >> i & 1:
                        continue
                    dest = 0
                    for j in range(n):
                        tied = a[i] == j + 1 if self.reverse else a[j] == i + 1
                        index = 4 + tied if j == i else 2 * tied + ((mask >> j) & 1)
                        dest |= self.table[index] << j
                    new[dest] = (new.get(dest, 0) + v) % self.mod
            ways = new
        return sum(ways.values()) % self.mod

    def plans(self, s):
        m, n = s.fields[self.size]["max"], s.fields[self.steps]["max"]
        states = 1 << m
        edges = states * m // 2
        cells = 2 * states + edges
        yield Plan(
            "site-rule",
            "O((N+M) M 2^M)",
            edges * (m + 2 * n) + states * (n + 1),
            cells,
            4 * cells + 40 * states + 65536,
            "modint",
        )

    def cpp(self, plan):
        row = ", ".join(map(str, self.table))
        edge = f"x.{self.field}[i]==j+1" if self.reverse else f"x.{self.field}[j]==i+1"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int rule[]={{{row}}};
            int m=x.{self.size},states=1<<m;
            // 各要素の選択可否をビットで表し、選んだ後の状態を先に計算する。
            vector<vector<int>> dest(states);
            for(int mask=0;mask<states;++mask){{
                dest[mask].reserve(m-popcount(unsigned(mask)));
                for(int i=0;i<m;++i)if(!(mask>>i&1)){{
                    int next=0;
                    for(int j=0;j<m;++j){{
                        bool linked={edge};
                        int old=mask>>j&1;
                        int index=i==j?4+linked:2*linked+old;
                        next|=rule[index]<<j;
                    }}
                    dest[mask].push_back(next);
                }}
            }}
            // 同じ状態になる選び方も、それぞれ一通りとして加算する。
            vector<Mint> dp(states),next(states);
            dp[0]=1;
            for(int t=0;t<x.{self.steps};++t){{
                fill(next.begin(),next.end(),0);
                for(int mask=0;mask<states;++mask)
                    for(int to:dest[mask])next[to]+=dp[mask];
                dp.swap(next);
            }}
            return accumulate(dp.begin(),dp.end(),Mint(0)).val();
        }}"""
