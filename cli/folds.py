"""Bounded structural search for reductions over paths, intervals and tree edges."""

from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

from indexed import Plan


@dataclass(frozen=True)
class SequenceFold:
    field: str
    length: str
    topology: str
    op: str
    window: int | str = 0
    fee: str = ""
    squared: bool = False

    def describe(self):
        return {"learner": "structural", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field]
        op = min if self.op == "min" else max
        k = x[self.window] if isinstance(self.window, str) else self.window or len(a)
        c = x[self.fee] if self.fee else 0

        @cache
        def f(l, r):
            if self.topology == "ends":
                if l == r:
                    return a[l]
                return op(a[l] - f(l + 1, r), a[r] - f(l, r - 1))
            if l == r:
                return 0
            if self.topology == "split":
                return sum(a[l : r + 1]) + op(f(l, i) + f(i + 1, r) for i in range(l, r))
            return op(f(l, j) + abs(a[j] - a[r]) ** (1 + self.squared) + c for j in range(max(l, r - k), r))

        return f(0, len(a) - 1)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        item = schema.fields[self.field]["element"]
        height = max(abs(item["min"]), abs(item["max"]))
        if self.topology == "path":
            k = schema.fields[self.window]["max"] if isinstance(self.window, str) else self.window or n
            ops, cells = n * min(n, k), n
            size = (item["max"] - item["min"]) ** (1 + self.squared)
            top = n * (size + (schema.fields[self.fee]["max"] if self.fee else 0))
            cost = "O(N min(N,K))" if self.window else "O(N²)"
        elif self.topology == "ends":
            ops, cells, top, cost = n * n, n, n * height, "O(N²)"
        else:
            ops, cells, top, cost = n**3, n * n + n + 1, n * n * height, "O(N³)"
        if top < (1 << (31 if schema.kind == "int" else 63)) - 1 and n < 2**31 - 1:
            yield Plan(self.topology, cost, ops, cells, cells * 8)
            if self.topology == "path" and self.squared and not self.window and height < 2**55 and n < 2**28:
                yield Plan(
                    "li-chao",
                    "O(N log(N+1))",
                    n * 6 * n.bit_length(),
                    5 * n,
                    136 * n,
                    "__int128",
                    ("all previous positions remain eligible", "quadratic edge cost"),
                )

    def cpp(self, plan):
        init = "LLONG_MAX" if self.op == "min" else "LLONG_MIN"
        code = f"""Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            const int n=a.size();
        """
        if plan.schedule == "li-chao":
            body = Path(__file__).with_name("line_envelope.cpp.in").read_text()
            body += Path(__file__).with_name("quadratic.cpp.in").read_text()
            return code + body.replace("SIGN", "1" if self.op == "min" else "-1").replace(
                "FEE", "x." + self.fee if self.fee else "0"
            )
        if self.topology == "ends":
            return (
                code
                + f"""
            // 区間を一つずつ延ばし、手番から見た得点差を更新する。
            vector<long long> d(a.begin(),a.end());
            for(int w=1;w<n;++w)for(int i=0;i+w<n;++i)
                d[i]={self.op}(a[i]-d[i+1],a[i+w]-d[i]);
            return d[0];
            }}
            """
            )
        if self.topology == "split":
            return (
                code
                + f"""
            // 左右の区間をまとめる費用を、全ての分割位置で比較する。
            vector<long long> sum(n+1);
            for(int i=0;i<n;++i)sum[i+1]=sum[i]+a[i];
            vector d(n,vector<long long>(n));
            for(int w=1;w<n;++w)for(int l=0;l+w<n;++l){{
                int r=l+w;
                d[l][r]={init};
                for(int k=l;k<r;++k)d[l][r]={self.op}(d[l][r],d[l][k]+d[k+1][r]);
                d[l][r]+=sum[r+1]-sum[l];
            }}
            return d[0][n-1];
            }}
            """
            )
        w = "x." + self.window if isinstance(self.window, str) else self.window or "n"
        fee = "x." + self.fee if self.fee else "0"
        return (
            code
            + f"""
        // 直前に通れる位置を列挙して、終点までの経路を集約する。
        vector<long long> dp(n,{init});
        dp[0]=0;
        for(int i=1;i<n;++i)for(int j=max(0LL,i-1LL*{w});j<i;++j){{
            long long d=abs(1LL*a[i]-a[j]);
            dp[i]={self.op}(dp[i],dp[j]+{"d*d" if self.squared else "d"}+{fee});
        }}
        return dp.back();
        }}
        """
        )


@dataclass(frozen=True)
class EdgeFold:
    field: str
    length: str
    base: int
    mask: int
    mod: int

    def describe(self):
        return {"topology": "tree", "learner": "edge relation", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        count = 0
        for bits in range(1 << n):
            if all(
                (self.mask >> (((bits >> (u - self.base)) & 1) + ((bits >> (v - self.base)) & 1))) & 1
                for u, v in x[self.field]
            ):
                count += 1
        return count % self.mod

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        yield Plan("postorder", "O(N)", 12 * n, 6 * n, 112 * n)

    def cpp(self, plan):
        return f"""Answer solve(const Input& x){{
            const int n=x.{self.length};
            constexpr int mask={self.mask},mod={self.mod};
            vector<vector<int>> g(n);
            for(auto [u,v]:x.{self.field}){{
                u-={self.base};v-={self.base};
                g[u].push_back(v);g[v].push_back(u);
            }}
            // 根からの訪問順を逆にたどり、辺の条件を満たす子の配置数を掛ける。
            vector<int> order{{0}},parent(n,-1);
            for(int i=0;i<n;++i){{
                int u=order[i];
                for(int v:g[u])if(v!=parent[u]){{parent[v]=u;order.push_back(v);}}
            }}
            vector<array<long long,2>> ways(n,{{1,1}});
            for(int i=n-1;i>0;--i){{
                int v=order[i],u=parent[v];
                for(int a=0;a<2;++a){{
                    long long sum=0;
                    for(int b=0;b<2;++b)if(mask>>(a+b)&1)sum+=ways[v][b];
                    ways[u][a]=ways[u][a]*sum%mod;
                }}
            }}
            return (ways[0][0]+ways[0][1])%mod;
        }}"""


def folds(schema):
    for name, field in schema.fields.items():
        if (
            field["type"] == "tree"
            and schema.kind == "modular"
            and schema.small_bounds(field["vertices"])[1] <= 16
        ):
            for mask in range(8):
                yield EdgeFold(name, field["vertices"], field.get("base", 1), mask, schema.output["modulus"])
        if field["type"] != "array" or schema.kind not in ("int", "int64"):
            continue
        n = field["length"]
        if (
            field["element"]["type"] not in ("int", "int64")
            or schema.fields[n]["min"] < 1
            or schema.small_bounds(n)[1] > 120
        ):
            continue
        scalars = [
            k for k, s in schema.fields.items() if k != n and s["type"] in ("int", "int64") and s["min"] >= 1
        ]
        if len(schema.fields) > 2 + len(scalars):
            continue
        for op in ("min", "max"):
            for topology in ("ends", "split"):
                yield SequenceFold(name, n, topology, op)
            for k in (1, 2, 3, 0, *scalars):
                for squared in (False, True):
                    for fee in ("", *scalars):
                        if fee and fee == k:
                            continue
                        yield SequenceFold(name, n, "path", op, k, fee, squared)
