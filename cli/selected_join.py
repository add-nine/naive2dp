"""Compile periodic weights on a join into coverage counts on a Boolean lattice."""

from dataclasses import asdict, dataclass
from math import isqrt, lcm
from operator import or_

from indexed import Plan


def prime_bound(m):
    # The smallest number with r distinct prime factors is the r-th primorial.
    p = 2
    count = 0
    while p <= m:
        if all(p % j for j in range(2, isqrt(p) + 1)):
            count += 1
            m //= p
        p += 1
    return count


@dataclass(frozen=True)
class Join:
    key: str
    target: str
    mod: int
    weights: tuple
    operation: str

    def describe(self):
        return {"topology": "subsequence", "operator": "periodic-join", **asdict(self)}

    def evaluate(self, x):
        # No target factorization or mask DP in the interpreter.
        join = lcm if self.operation == "lcm" else or_
        identity = 1 if self.operation == "lcm" else 0
        dp = {(0, identity): 1}
        m = x[self.target]
        for v in x[self.key]:
            if join(v, m) != m:
                continue
            for (k, s), count in list(dp.items()):
                state = k + 1, join(s, v)
                dp[state] = (dp.get(state, 0) + count) % self.mod
        return (
            sum(w * self.weights[k % len(self.weights)] for (k, s), w in dp.items() if s == m and k)
            % self.mod
        )

    def plans(self, schema):
        f = schema.fields[self.key]
        n = schema.fields[f["length"]]["max"]
        m = schema.fields[self.target]["max"]
        factors = self.operation == "lcm"
        if min(f["element"]["min"], schema.fields[self.target]["min"]) < int(factors) or n >= 2**30:
            return
        bits = prime_bound(m) if factors else (m + 1).bit_length() - 1
        if bits >= 30:
            return
        q = len(self.weights)
        ops = (2 * isqrt(m) if factors else 64) + n * (3 * bits + 4 * q + 3) + (bits + 3) * (1 << bits)
        cells = n + 1 + (1 << bits)
        yield Plan(
            "selection-cover",
            "O(factorization + N (B+q) + B 2^B)",
            ops,
            cells,
            schema.input_bytes() + cells * 4 + 65536,
            "modint",
            ("independent maximal components of the target",),
        )

    def cpp(self, plan):
        factors = self.operation == "lcm"
        components = (
            """
            // 各素数について目標に現れる最大の素数べきを一つの条件にする。
            long long left=m;
            for(long long p=2;p*p<=left;++p)if(left%p==0){
                long long power=1;
                do{power*=p;left/=p;}while(left%p==0);
                parts.push_back(power);
            }
            if(left>1)parts.push_back(left);
        """
            if factors
            else """
            // 目標に含まれるビットだけを状態に使う。
            for(long long bits=m;bits;bits&=bits-1)parts.push_back(bits&-bits);
        """
        )
        q = len(self.weights)
        by_size = (
            """
            for(int i=1;i<=n;++i)total[i]=total[i-1]*2+weight[0];
        """
            if q == 1
            else f"""
            // 選べる要素が i 個のとき、非空な選び方を個数の余りで集計する。
            constexpr int q={q};
            array<Mint,q> row{{}};
            for(int i=1;i<=n;++i){{
                auto prev=row;
                ++row[1];
                for(int k=0;k<q;++k)row[(k+1)%q]+=prev[k];
                for(int k=0;k<q;++k)total[i]+=weight[k]*row[k];
            }}
        """
        )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const long long m=x.{self.target};
            vector<long long> parts;
            {components}
            const int n=x.{self.key}.size(),b=parts.size(),size=1<<b;
            vector<int> count(size);
            for(long long v:x.{self.key}){{
                if({"m%v!=0" if factors else "(v|m)!=m"})continue;
                int mask=0;
                for(int i=0;i<b;++i)if({"v%parts[i]==0" if factors else "v&parts[i]"})mask|=1<<i;
                ++count[mask];
            }}
            // 部分集合ゼータ変換で、マスクの範囲内に収まる要素を数える。
            for(int bit=1;bit<size;bit<<=1)
                for(int s=0;s<size;++s)if(s&bit)count[s]+=count[s^bit];
            vector<Mint> total(n+1);
            const Mint weight[]={{{", ".join(map(str, self.weights))}}};
            {by_size}
            // 包除原理で、全ての条件が満たされた選び方を取り出す。
            Mint ans=0;
            for(int s=0;s<size;++s){{
                Mint v=total[count[s]];
                ans+=(b-popcount(unsigned(s)))%2?-v:v;
            }}
            return ans.val();
        }}"""
