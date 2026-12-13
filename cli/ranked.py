"""Ordered extensions of a prefix: ranks without replacement and bounded radix words."""

from dataclasses import asdict, dataclass
from itertools import product

from indexed import Plan


@dataclass(frozen=True)
class RankExtension:
    field: str
    n: str
    guards: tuple[tuple[str, int], ...]
    modulus: int

    def describe(self):
        return {"topology": "scan", "operator": "rank-insertion", **asdict(self)}

    def plans(self, schema):
        count = schema.fields[self.n]["max"]
        if count < 2**31 - 1:
            yield Plan("rank-prefix", "O(N²)", 2 * count * count, 2 * count, 16 * count)

    def evaluate(self, x):
        guard = dict(self.guards)
        # Retain the used ranks explicitly in the small interpreter.
        n = x[self.n]
        table = {(1 << r, r): 1 for r in range(n)}
        for c in x[self.field]:
            nxt = {}
            for (bits, prev), count in table.items():
                for j in range(n):
                    if bits >> j & 1 or not guard[c] >> (prev < j) & 1:
                        continue
                    key = bits | 1 << j, j
                    nxt[key] = (nxt.get(key, 0) + count) % self.modulus
            table = nxt
        return sum(table.values()) % self.modulus

    def cpp(self, plan):
        masks = "".join(f"if(c=={ord(c)})guard={mask};" for c, mask in self.guards)
        return f"""Answer solve(const Input& x){{
            // 追加する要素の相対順位を決める。既使用の値は順位だけで区別する。
            constexpr int mod={self.modulus};
            vector<long long> row{{1}};
            for(char c:x.{self.field}){{
                int guard=0;
                {masks}
                long long sum=accumulate(row.begin(),row.end(),0LL)%mod,left=0;
                vector<long long> next(row.size()+1);
                for(size_t j=0;j<next.size();++j){{
                    if(guard&1)next[j]=sum-left+mod;
                    if(guard&2)next[j]+=left;
                    next[j]%=mod;
                    if(j<row.size())left=(left+row[j])%mod;
                }}
                row.swap(next);
            }}
            return accumulate(row.begin(),row.end(),0LL)%mod;
        }}"""


@dataclass(frozen=True)
class RadixRange:
    field: str
    bound: str
    radix: int
    weight: str
    exclude_zero: bool
    mod: int

    def describe(self):
        return {"topology": "scan", "operator": "bounded-prefix", "domain": "tight × residue", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        k = schema.fields[self.bound]["max"]
        if n < 2**31 and k < 2**30:
            yield Plan("tight-residue", "O(N B K)", 2 * n * self.radix * k, 4 * k, 32 * k)

    def evaluate(self, x):
        k = x[self.bound]
        upper = int(x[self.field], self.radix)
        ans = 0
        for value in range(int(self.exclude_zero), upper + 1):
            total = 0
            while value:
                value, d = divmod(value, self.radix)
                total += d if self.weight == "linear" else (d * d if self.weight == "square" else int(d > 0))
            ans += total % k == 0
        return ans % self.mod

    def cpp(self, plan):
        expr = {"linear": "d", "square": "d*d", "presence": "(d!=0)"}[self.weight]
        return f"""Answer solve(const Input& x){{
            // 上限と接頭辞が一致しているか、これまでの重みの和の余りはいくつかを保持する。
            constexpr int mod={self.mod};
            const int k=x.{self.bound};
            vector<array<long long,2>> dp(k),next(k);
            dp[0][1]=1;
            for(char c:x.{self.field}){{
                fill(next.begin(),next.end(),array<long long,2>{{}});
                for(int s=0;s<k;++s)for(int tight=0;tight<2;++tight){{
                    int hi=tight?c-'0':{self.radix - 1};
                    for(int d=0;d<=hi;++d){{
                        auto& v=next[(s+{expr})%k][tight && d==hi];
                        v=(v+dp[s][tight])%mod;
                    }}
                }}
                dp.swap(next);
            }}
            return (dp[0][0]+dp[0][1]+mod-{int(self.exclude_zero)})%mod;
        }}"""


@dataclass(frozen=True)
class TreeProduct:
    name: str
    n: str
    base: int
    mod: str
    bias: int
    optional: int

    def describe(self):
        return {"topology": "tree", "operator": "product-messages", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.n]["max"]
        if n < 2**31:
            yield Plan("reroot", "O(N)", 16 * n, 9 * n, 128 * n)

    def evaluate(self, x):
        n = x[self.n]
        g = [[] for _ in range(n)]
        for u, v in x[self.name]:
            g[u - self.base].append(v - self.base)
            g[v - self.base].append(u - self.base)

        def visit(v, p):
            result = 1
            for w in g[v]:
                if w != p:
                    result = result * (self.optional + visit(w, v)) % x[self.mod]
            return (result + self.bias) % x[self.mod]

        return [visit(i, -1) for i in range(n)]

    def cpp(self, plan):
        return f"""Answer solve(const Input& x){{
            const int n=x.{self.n},mod=x.{self.mod};
            constexpr int bias={self.bias},extra={self.optional};
            vector<vector<int>> g(n);
            for(auto [u,v]:x.{self.name}){{
                u-={self.base};v-={self.base};g[u].push_back(v);g[v].push_back(u);
            }}
            vector<int> order{{0}},parent(n,-1);
            for(int i=0;i<n;++i){{
                int u=order[i];
                for(int v:g[u])if(v!=parent[u]){{order.push_back(v);parent[v]=u;}}
            }}
            // 子から親への値を求め、親から各子への値は左右の積で計算する。
            vector<long long> down(n,1),up(n),ans(n);
            for(int i=n-1;i>=0;--i){{
                int v=order[i];
                for(int u:g[v])if(u!=parent[v])down[v]=down[v]*(extra+down[u])%mod;
                down[v]=(down[v]+bias)%mod;
            }}
            for(int v:order){{
                long long left=v==0?1:(extra+up[v])%mod;
                for(int u:g[v])if(u!=parent[v]){{up[u]=left;left=left*(extra+down[u])%mod;}}
                ans[v]=(left+bias)%mod;
                long long right=1;
                for(auto it=g[v].rbegin();it!=g[v].rend();++it)if(*it!=parent[v]){{
                    int u=*it;
                    up[u]=(up[u]*right+bias)%mod;
                    right=right*(extra+down[u])%mod;
                }}
            }}
            return ans;
        }}"""


def extensions(schema):
    f = schema.fields
    for key, spec in f.items():
        if (
            spec["type"] == "tree"
            and schema.kind == "vector"
            and schema.output["length"] == spec["vertices"]
            and schema.small_bounds(spec["vertices"])[1] <= 40
        ):
            for k, p in f.items():
                if k == spec["vertices"] or p["type"] != "int" or p["min"] < 2:
                    continue
                for bias, optional in product(range(2), repeat=2):
                    yield TreeProduct(key, spec["vertices"], spec.get("base", 1), k, bias, optional)
        if spec["type"] != "string" or schema.kind != "modular":
            continue
        n = spec["length"]
        chars = spec["alphabet"]
        mod = schema.output["modulus"]
        if spec.get("offset") == -1 and len(chars) <= 3 and schema.small_bounds(n)[1] <= 10:
            for guards in product((1, 2, 3), repeat=len(chars)):
                yield RankExtension(key, n, tuple(zip(chars, guards, strict=True)), mod)
        radix = len(chars)
        if (
            not 2 <= radix <= 10
            or chars != "0123456789"[:radix]
            or not 1 <= f[n]["min"] <= schema.small_bounds(n)[1] <= 4
            or spec.get("offset")
        ):
            continue
        for k, p in f.items():
            if k == n or p["type"] != "int" or p["min"] < 1:
                continue
            for weight in ("linear", "square", "presence"):
                for exclude in (False, True):
                    yield RadixRange(key, k, radix, weight, exclude, mod)
