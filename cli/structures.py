"""Additional finite grammars for sequence composition and stochastic processes."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

from indexed import Plan


@dataclass(frozen=True)
class Distribution:
    field: str
    length: str
    strict: bool

    def describe(self):
        return {"topology": "scan", "algebra": "probability", "operator": "chance", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        yield Plan("distribution", "O(N^2)", (n + 1) ** 2, n + 1, (n + 1) * 16, "long double")

    def evaluate(self, obj):
        mass = [Fraction(1)]
        for value in obj[self.field]:
            p = Fraction(str(value))
            new = [Fraction(0)] * (len(mass) + 1)
            for j, v in enumerate(mass):
                new[j] += (1 - p) * v
                new[j + 1] += p * v
            mass = new
        return float(sum(v for j, v in enumerate(mass) if 2 * j >= obj[self.length] + self.strict))

    def cpp(self, plan):
        return (
            """
Answer solve(const Input& x) {
    // 表が出た回数ごとに確率を集計する。
    int n = x.LENGTH;
    vector<long double> mass(n+1);
    mass[0]=1;
    int used=0;
    for (long double p : x.FIELD) {
        for (int j=++used; j>0; --j)
            mass[j] = mass[j]*(1-p)+mass[j-1]*p;
        mass[0] *= 1-p;
    }
    return accumulate(mass.begin()+(n+STRICT+1)/2, mass.end(), 0.L);
}
""".replace("LENGTH", self.length)
            .replace("FIELD", self.field)
            .replace("STRICT", str(int(self.strict)))
        )


@dataclass(frozen=True)
class Depletion:
    field: str
    length: str
    maximum: int

    def describe(self):
        return {"topology": "dag+self-loop", "summary": "histogram", "operator": "chance", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        # A tetrahedral layout for counts of 1, 2 and 3; the zero bucket is implicit.
        cells = comb(n + 3, 3)
        yield Plan("histogram", "O(N^3)", 4 * cells, cells, 16 * cells, "long double")

    def evaluate(self, obj):
        @lru_cache(None)
        def expectation(counts):
            total = sum(counts)
            if not total:
                return Fraction()
            value = Fraction(obj[self.length])
            for k, count in enumerate(counts):
                if count:
                    nxt = list(counts)
                    nxt[k] -= 1
                    if k:
                        nxt[k - 1] += 1
                    value += count * expectation(tuple(nxt))
            return value / total

        return float(expectation(tuple(obj[self.field].count(k) for k in (1, 2, 3))))

    def cpp(self, plan):
        return """
Answer solve(const Input& x) {
    // 同じ残量の要素をまとめ、何も変化しない分岐を消去する。
    int n=x.LENGTH;
    auto tetra=[](long long s) {return s*(s+1)*(s+2)/6;};
    vector<long double> dp(tetra(n+1));
    auto at=[&](long long a, long long b, long long c)->long double& {
        return dp[tetra(a+b+c)+(b+c)*(b+c+1)/2+c];
    };
    for(int c=0;c<=n;++c)for(int b=0;b+c<=n;++b)for(int a=0;a+b+c<=n;++a){
        if(!a&&!b&&!c)continue;
        long double sum=n;
        if(a)sum+=a*at(a-1,b,c);
        if(b)sum+=b*at(a+1,b-1,c);
        if(c)sum+=c*at(a,b+1,c-1);
        at(a,b,c)=sum/(a+b+c);
    }
    int count[4]={};
    for(int v:x.FIELD)++count[v];
    return at(count[1],count[2],count[3]);
}
""".replace("LENGTH", self.length).replace("FIELD", self.field)


@dataclass(frozen=True)
class Alignment:
    first: str
    second: str
    edit: bool
    witness: bool = False

    def describe(self):
        return {
            "topology": "alignment",
            "operator": "edit" if self.edit else "common-subsequence",
            **asdict(self),
        }

    def plans(self, schema):
        n, m = [schema.fields[schema.fields[k]["length"]]["max"] for k in (self.first, self.second)]
        if self.witness:
            cells = (n + 1) * (m + 1)
            yield Plan("backtrack", "O(N M)", cells, cells, 4 * cells + min(n, m), "int")
            return
        yield Plan("rolling-rows", "O(N M)", (n + 1) * (m + 1), 2 * (m + 1), 8 * (m + 1), "int")

    def evaluate(self, obj):
        a, b = obj[self.first], obj[self.second]

        @lru_cache(None)
        def f(i, j):
            if i == 0 or j == 0:
                return i + j if self.edit else 0
            if a[i - 1] == b[j - 1]:
                return f(i - 1, j - 1) + int(not self.edit)
            if self.edit:
                return 1 + min(f(i - 1, j), f(i, j - 1), f(i - 1, j - 1))
            return max(f(i - 1, j), f(i, j - 1))

        return f(len(a), len(b))

    def cpp(self, plan):
        if self.witness:
            return """
Answer solve(const Input& x){
    // 接頭辞の最適値を求め、一致した文字を末尾から復元する。
    const auto& a=x.FIRST;
    const auto& b=x.SECOND;
    size_t n=a.size(),m=b.size();
    vector<int> dp((n+1)*(m+1));
    auto at=[&dp, stride=m+1](size_t i,size_t j)->int&{return dp[i*stride+j];};
    for(size_t i=1;i<=n;++i)for(size_t j=1;j<=m;++j)
        at(i,j)=a[i-1]==b[j-1]?1+at(i-1,j-1):max(at(i-1,j),at(i,j-1));
    string result;
    while(n&&m){
        if(a[n-1]==b[m-1]){
            result+=a[n-1];
            --n;
            --m;
        }else if(at(n-1,m)>=at(n,m-1))--n;
        else --m;
    }
    reverse(result.begin(),result.end());
    return result;
}
""".replace("FIRST", self.first).replace("SECOND", self.second)
        return (
            """
Answer solve(const Input& x) {
    // 2 列の接頭辞の組を、前の行と現在の行だけで評価する。
    const auto& a=x.FIRST;
    const auto& b=x.SECOND;
    constexpr bool edit=EDIT;
    vector<int> prev(b.size()+1),cur(prev);
    if(edit)iota(prev.begin(),prev.end(),0);
    for(char c:a){
        cur[0]=prev[0]+edit;
        for(size_t j=1;j<=b.size();++j){
            if(c==b[j-1])cur[j]=prev[j-1]+!edit;
            else if(edit)cur[j]=min({prev[j],cur[j-1],prev[j-1]})+1;
            else cur[j]=max(prev[j],cur[j-1]);
        }
        swap(prev,cur);
    }
    return prev.back();
}
""".replace("FIRST", self.first)
            .replace("SECOND", self.second)
            .replace("EDIT", str(int(self.edit)))
        )


def structural_models(schema):
    strings = [k for k, spec in schema.fields.items() if spec["type"] == "string"]
    if schema.witness:
        yield Alignment(*strings, False, True)
    if len(strings) == 2 and schema.kind in ("int", "int64"):
        for edit in (False, True):
            yield Alignment(*strings, edit)
    if schema.kind == "real":
        for key, spec in schema.fields.items():
            if spec["type"] != "array":
                continue
            item = spec["element"]
            if item["type"] == "real" and 0 <= item["min"] <= item["max"] <= 1:
                for strict in (True, False):
                    yield Distribution(key, spec["length"], strict)
            if item["type"] == "int" and 0 <= item["min"] <= item["max"] <= 3:
                yield Depletion(key, spec["length"], item["max"])
