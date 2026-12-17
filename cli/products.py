"""Construct products of row shifts, predecessor games and repeated finite relations."""

from dataclasses import asdict, dataclass

from contract import cpp_char
from indexed import Algebra, Plan


@dataclass(frozen=True)
class Product:
    name: str
    length: str
    width: str
    limit: str
    shift: str
    score: str
    algebra: Algebra
    modulus: int

    def describe(self):
        return {"topology": "scan", "domain": "range-product", "operator": "saturate", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        d = schema.fields[self.width]["max"]
        k = schema.fields[self.limit]["max"]
        if d > 20 or k >= 2**31 - 1:
            return
        bound = n * schema.fields[self.name]["element"]["fields"][self.score]["max"] if self.score else 1
        if bound >= 1 << (31 if schema.kind == "int" else 63):
            return
        size = (k + 1) ** d
        if size >= 2**31:
            return
        yield Plan("mixed-radix", "O(N D (K+1)^D)", n * (d + 2) * size, size, 8 * size)

    def evaluate(self, x):
        k = x[self.limit]
        dp = {(0,) * x[self.width]: 0 if self.score else 1}
        for row in x[self.name]:
            after = dp.copy()
            for s, y in dp.items():
                t = tuple(min(k, a + b) for a, b in zip(s, row[self.shift], strict=True))
                if self.score:
                    v = y + row[self.score]
                    op = min if self.algebra == Algebra.MIN else max
                    after[t] = op(after.get(t, v), v)
                elif self.modulus:
                    after[t] = (after.get(t, 0) + y) % self.modulus
                else:
                    after[t] = 1
            dp = after
        return dp.get((k,) * x[self.width], -1 if self.score else 0)

    def cpp(self, plan):
        if self.score:
            op = "min" if self.algebra == Algebra.MIN else "max"
            update = f"if(dp[t]<0)dp[t]=dp[s]+row.{self.score};else dp[t]={op}(dp[t],dp[s]+row.{self.score});"
        elif self.modulus:
            update = f"dp[t]=(dp[t]+dp[s])%{self.modulus}LL;"
        else:
            update = "dp[t]=1;"
        return f"""Answer solve(const Input& x){{
            // 各軸を上限で打ち切り、基数 k+1 の整数にまとめる。
            const int k=x.{self.limit};
            int size=1;
            for(int j=0;j<x.{self.width};++j)size*=k+1;
            vector<long long> dp(size,{-1 if self.score else 0});
            dp[0]={0 if self.score else 1};
            // 更新先は元の添字以上なので、降順に一度だけ更新する。
            for(const auto& row:x.{self.name})for(int s=size-1;s>=0;--s){{
                if(dp[s]=={-1 if self.score else 0})continue;
                int t=0,p=1;
                for(long long v:row.{self.shift}){{
                    t+=p*min<long long>(k,s/p%(k+1)+v);
                    p*=k+1;
                }}
                {update}
            }}
            return dp.back();
        }}
        """


@dataclass(frozen=True)
class RepeatedRelation:
    field: str
    size: str
    exponent: str
    symbol: str
    readout: str
    modulus: int
    paths: bool = False

    def describe(self):
        return {"topology": "repeat", "operator": "matrix-product", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field]
        n = len(a)
        mat = [[int(c == self.symbol) for c in row] for row in a]
        if self.paths:
            # Enumerate simple paths for the small interpreter, including
            # choosing to stay at the starting vertex.
            def visit(i, used, row):
                row[i] += 1
                for j in range(n):
                    if mat[i][j] and j not in used:
                        visit(j, used | {j}, row)

            paths = [[0] * n for _ in a]
            for i in range(n):
                visit(i, {i}, paths[i])
            mat = paths
        total = 0
        for start in range(n):
            row = [int(i == start) for i in range(n)]
            for _ in range(x[self.exponent]):
                row = [sum(row[i] * mat[i][j] for i in range(n)) % self.modulus for j in range(n)]
            if self.readout == "entry":
                return row[0]
            total += row[start] if self.readout == "trace" else sum(row)
        return total % self.modulus

    def plans(self, schema):
        n = schema.fields[self.size]["max"]
        cells = n * (1 << n) if self.paths else 0
        yield Plan(
            "path-matrix-power" if self.paths else "matrix-power",
            "O(N³ 2^N + N³ log(K+1))" if self.paths else "O(N³ log(K+1))",
            2 * n**3 * schema.fields[self.exponent]["max"].bit_length() + cells * n * (n + 1),
            3 * n * n + cells,
            24 * n * n + 96 * n + 8 * cells,
        )

    def cpp(self, plan):
        step = (
            f"for(int i=0;i<n;++i)for(int j=0;j<n;++j)a[i][j]=x.{self.field}[i][j]=={cpp_char(self.symbol)};"
        )
        if self.paths:
            step = f"""
            // 訪問済み集合と終点を持ち、単純路の本数を始点と終点ごとにまとめる。
            for(int s=0;s<n;++s){{
                vector<long long> dp((1<<n)*n);
                dp[(1<<s)*n+s]=1;
                for(int mask=1;mask<(1<<n);++mask)if(mask>>s&1){{
                    for(int i=0;i<n;++i)if(auto v=dp[mask*n+i]){{
                        a[s][i]=(a[s][i]+v)%mod;
                        for(int j=0;j<n;++j)if(!(mask>>j&1) && x.{self.field}[i][j]=={cpp_char(self.symbol)}){{
                            auto& t=dp[(mask|1<<j)*n+j];
                            t=(t+v)%mod;
                        }}
                    }}
                }}
            }}"""
        answer = (
            "return r[0][0];"
            if self.readout == "entry"
            else f"""
            long long ans=0;
            for(int i=0;i<n;++i)for(int j=0;j<n;++j){"if(i==j)" if self.readout == "trace" else ""}ans=(ans+r[i][j])%mod;
            return ans;"""
        )
        return f"""Answer solve(const Input& x){{
            const int n=x.{self.size};
            constexpr int mod={self.modulus};
            using Matrix=vector<vector<long long>>;
            auto mul=[&](const Matrix& a,const Matrix& b){{
                Matrix c(n,vector<long long>(n));
                for(int i=0;i<n;++i)for(int k=0;k<n;++k)for(int j=0;j<n;++j)
                    c[i][j]=(c[i][j]+a[i][k]*b[k][j])%mod;
                return c;
            }};
            Matrix a(n,vector<long long>(n)),r=a;
            for(int i=0;i<n;++i)r[i][i]=1;
            {step}
            // 1 回の遷移を二乗して、指定された回数の積を作る。
            for(auto k=x.{self.exponent};k;k>>=1){{
                if(k&1)r=mul(r,a);
                a=mul(a,a);
            }}
            {answer}
        }}
        """


@dataclass(frozen=True)
class Predecessors:
    field: str
    length: str
    target: str
    invert: bool
    initial: bool

    def describe(self):
        return {"topology": "dag", "operator": "existential-predecessor", **asdict(self)}

    def evaluate(self, x):
        result = [self.initial]
        for i in range(1, x[self.target] + 1):
            result.append(any(result[i - d] != self.invert for d in x[self.field] if d <= i))
        return int(result[-1])

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        k = schema.fields[self.target]["max"]
        if k < 2**31 - 1:
            yield Plan("predecessor", "O(N K)", n * k, k + 1, k + 1, "byte")

    def cpp(self, plan):
        return f"""Answer solve(const Input& x){{
            // 小さい添字から順に、条件を満たす遷移先があるかを判定する。
            vector<char> d(x.{self.target}+1);
            d[0]={int(self.initial)};
            for(int i=1;i<=x.{self.target};++i)
                for(auto v:x.{self.field})if(v<=i && d[i-v]!={int(self.invert)}){{d[i]=1;break;}}
            return d.back();
        }}"""


def products(schema):
    extras = [
        k
        for k, s in schema.fields.items()
        if k not in schema.lengths and s["type"] in ("int", "int64") and s["min"] >= 0
    ]
    mod = schema.output.get("modulus", 0)
    for name, spec in schema.fields.items():
        if spec["type"] != "array":
            continue
        n = spec["length"]
        elem = spec["element"]
        for k in extras:
            if (
                schema.kind == "bool"
                and elem["type"] in ("int", "int64")
                and elem["min"] > 0
                and schema.small_bounds(k)[1] <= 500
            ):
                for inv in (True, False):
                    for initial in (False, True):
                        yield Predecessors(name, n, k, inv, initial)
            if (
                schema.kind == "modular"
                and elem["type"] == "string"
                and elem["length"] == n
                and not (spec.get("offset") or elem.get("offset"))
                and schema.small_bounds(k)[1] <= 24
                and schema.small_bounds(n)[1] <= 12
            ):
                for symbol in elem["alphabet"]:
                    for read in ("sum", "trace", "entry"):
                        if read == "entry" and schema.fields[n]["min"] < 1:
                            continue
                        yield RepeatedRelation(name, n, k, symbol, read, mod)
                        if schema.fields[n]["max"] <= 16 and schema.small_bounds(n)[1] <= 7:
                            yield RepeatedRelation(name, n, k, symbol, read, mod, True)
            if elem["type"] != "record":
                continue
            for shift in elem["fields"]:
                col = elem["fields"][shift]
                if col["type"] != "row" or "length" not in col or col["min"] < 0:
                    continue
                width = col["length"]
                if schema.fields[width]["min"] < 1 or schema.small_bounds(n)[1] > 16:
                    continue
                if schema.kind in ("modular", "bool"):
                    yield Product(name, n, width, k, shift, "", Algebra.COUNT if mod else Algebra.REACH, mod)
                elif schema.kind in ("int", "int64"):
                    for score, item in elem["fields"].items():
                        if item["type"] in ("int", "int64") and item["min"] >= 0:
                            for algebra in (Algebra.MIN, Algebra.MAX):
                                yield Product(name, n, width, k, shift, score, algebra, 0)
