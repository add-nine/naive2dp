"""Combine identical choice differences before applying a min/max-plus scan."""

from dataclasses import asdict, dataclass
from math import isqrt

from choices import columns, make_rows, ref
from identify import identify
from indexed import Plan
from state_summary import samples


@dataclass(frozen=True)
class Differences:
    length: str
    field: str
    target: str
    keys: tuple
    prices: tuple
    maximize: bool
    bounded_sum: bool

    def describe(self):
        return {"topology": "grouped scan", "summary": "difference multiplicities", **asdict(self)}

    def evaluate(self, x):
        m = x[self.target]
        op = max if self.maximize else min
        dp = {0: 0}
        for row in x[self.field]:
            nxt = {}
            for s, v in dp.items():
                for k, c in zip(self.keys, self.prices, strict=True):
                    t = s + row[k]
                    if t <= m:
                        nxt[t] = op(nxt.get(t, v + c), v + c)
            dp = nxt
        return [dp.get(i, -1) for i in range(m + 1)]

    def plans(self, schema):
        n, m = (schema.fields[k]["max"] for k in (self.length, self.target))
        if max(n, m) >= 2**30 or (n + m + 1) * max(self.prices) >= 2**60:
            return
        yield Plan("choice-rows", "O(N M)", 4 * n * (m + 1), 2 * (m + 1), 16 * (m + 1))
        # Each positive absolute difference can occur with two orientations.
        # At least g²/4 total weight is needed for g distinct signed steps.
        g = min(n, isqrt(4 * m) if self.bounded_sum else 2 * m)
        cells = 4 * (m + 1) + 8 * g
        yield Plan(
            "difference-window",
            "O(N log(G+1) + G M)",
            2 * g * (m + 1) + n * (1 + g.bit_length()),
            cells,
            8 * cells,
            assumptions=(f"at most {g} signed steps",),
        )

    def cpp(self, plan):
        a, b = self.keys
        p, q = self.prices
        sign = -1 if self.maximize else 1
        head = f"""Answer solve(const Input& x){{
            const int m=x.{self.target};
            const long long inf=1LL<<62;
            Answer dp(m+1,inf);
        """
        if plan.schedule == "choice-rows":
            body = f"""dp[0]=0;
            // 行ごとに一つの選択肢を使う。
            for(auto row:x.{self.field}){{
                Answer after(m+1,inf);
                for(int i=0;i<=m;++i)if(dp[i]!=inf){{
                    if(row.{a}<=m-i)after[i+row.{a}]=min(after[i+row.{a}],dp[i]+({sign * p}LL));
                    if(row.{b}<=m-i)after[i+row.{b}]=min(after[i+row.{b}],dp[i]+({sign * q}LL));
                }}
                dp.swap(after);
            }}"""
        else:
            body = f"""// 小さい値を基準にし、同じ差分を持つ行の個数を数える。
            int base=0;
            long long initial=0;
            map<pair<int,long long>,int> count;
            for(auto row:x.{self.field}){{
                long long a=row.{a},b=row.{b},p={sign * p}LL,q={sign * q}LL;
                if(a>b || (a==b && p>q)){{swap(a,b);swap(p,q);}}
                if(a>m-base)return Answer(m+1,-1);
                base+=a;
                initial+=p;
                if(a!=b && b<=m)++count[{{int(b-a),q-p}}];
            }}
            dp[base]=initial;
            vector<pair<int,long long>> window(m+1);
            for(auto [key,num]:count){{
                auto [step,cost]=key;
                // 同じ剰余ごとに、個数制限内の最小値を単調キューで保つ。
                for(int r=0;r<step;++r){{
                    int head=0,tail=0;
                    for(int i=base+r,j=0;i<=m;i+=step,++j){{
                        if(head<tail && window[head].first<j-num)++head;
                        if(dp[i]!=inf){{
                            long long v=dp[i]-j*cost;
                            while(head<tail && window[tail-1].second>=v)--tail;
                            window[tail++]={{j,v}};
                        }}
                        dp[i]=head==tail?inf:window[head].second+j*cost;
                    }}
                }}
            }}"""
        return (
            head
            + body
            + f"""
            for(auto& v:dp)v=v==inf?-1:v*({sign});
            return dp;
        }}"""
        )


def infer_differences(schema, oracle, seed, log):
    if (
        schema.kind != "vector"
        or schema.output.get("offset") != 1
        or "modulus" in schema.output
        or len(schema.fields) != 3
    ):
        return []
    cols = columns(schema)
    if len(cols) != 2 or any(c.minimum < 0 or not c.attr for c in cols):
        return []
    m = schema.output["length"]
    field = cols[0].array
    n = schema.fields[field]["length"]
    if m == n or schema.fields[field].get("offset") or schema.fields[m]["min"] < 0:
        return []
    keys = tuple(c.attr for c in cols)
    rules = schema.domain.constraints
    if rules and not (
        len(rules) == 1
        and rules[0]["kind"] == "column_sum"
        and rules[0]["target"] == m
        and set(rules[0]["members"]) == set(keys)
    ):
        return []
    if (
        not schema.small_bounds(n)[0] <= 1 <= schema.small_bounds(n)[1] <= 16
        or schema.small_bounds(m)[1] > 64
    ):
        return []
    if not schema.small_bounds(m)[0] <= 3 <= schema.small_bounds(m)[1] or any(
        not (schema.small_bounds(ref(c))[0] <= 1 and schema.small_bounds(ref(c))[1] >= 2) for c in cols
    ):
        return []
    y = oracle.ask({n: 1, m: 3, **make_rows(cols, [(1, 2)])})
    if y[0] != -1 or y[3] != -1 or min(y[1:3]) < 0 or y[1] == y[2]:
        return []
    models = [Differences(n, field, m, keys, tuple(y[1:3]), flag, bool(rules)) for flag in (False, True)]
    return identify(schema, oracle, models, samples(schema, seed, 56), log)
