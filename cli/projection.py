"""Infer and execute integer projections of additive subset statistics."""

from dataclasses import asdict, dataclass
from functools import reduce
from math import gcd, prod

from conflicts import Relation
from indexed import Plan
from subset import Layout, Objective

# A term multiplies a sum of selected entries by a global scalar. The
# pseudo-column '#' counts selected rows. '' is the affine constant.
Term = tuple[int, str, str]
Equation = tuple[Term, ...]


def primitive(terms):
    merged = {}
    for coefficient, key, param in terms:
        merged[key, param] = merged.get((key, param), 0) + coefficient
    terms = [(v, key, p) for (key, p), v in sorted(merged.items()) if v]
    if not terms:
        return ()
    divisor = reduce(gcd, (v for v, _, _ in terms))
    if terms[0][0] < 0:
        divisor *= -1
    return tuple((v // divisor, key, p) for v, key, p in terms)


def coordinates(layout, equation, obj):
    delta = [0] * obj[layout.length]
    target = 0
    for k, key, param in equation:
        multiplier = k * (obj[param] if param else 1)
        if not key:
            target -= multiplier
        elif key == "#":
            for i in range(len(delta)):
                delta[i] += multiplier
        else:
            col = layout.field(key)
            for i in range(len(delta)):
                delta[i] += multiplier * col.value(obj, i)
    return delta, target


def formula(layout, equation, constant=False):
    expr = ""
    for k, key, param in equation:
        if bool(key) == constant:
            continue
        if constant:
            k = -k
        factors = []
        if key not in ("", "#"):
            factors.append(layout.field(key).cpp())
        if param:
            factors.append("x." + param)
        if abs(k) != 1 or not factors:
            factors.insert(0, str(abs(k)) + "LL")
        elif len(factors) > 1:
            factors.insert(0, "1LL")
        else:
            factors[0] = "static_cast<long long>(" + factors[0] + ")"
        expr += ("-" if k < 0 else "+" if expr else "") + "*".join(factors)
    return expr or "0LL"


def width_bound(schema, layout, eq):
    n = schema.fields[layout.length]["max"]
    step = intercept = 0
    for k, key, param in eq:
        term = abs(k)
        if param:
            p = schema.fields[param]
            term *= max(abs(p["min"]), abs(p["max"]), 1)
        if key not in ("", "#"):
            c = layout.field(key)
            term *= max(abs(c.minimum), abs(c.maximum), 1)
        if key:
            step += term
        else:
            intercept += term
    if max(n, 1) * step + intercept >= 2**62:
        return None
    # For a fixed input each item expands the range by |delta_i|.
    return 1 + n * step


@dataclass(frozen=True)
class Projected:
    layout: Layout
    equations: tuple[Equation, ...]
    objective: Objective
    spacing: Relation | None = None

    def describe(self):
        return {
            "learner": "subset-projection",
            "topology": "scan",
            "nonempty": True,
            "axes": [
                {"step": formula(self.layout, eq), "target": formula(self.layout, eq, True)}
                for eq in self.equations
            ],
            **asdict(self),
        }

    def evaluate(self, obj):
        # Sparse interpretation, independent of packing, scaling and scheduling.
        objv = self.objective
        axes = [coordinates(self.layout, eq, obj) for eq in self.equations]
        target = tuple(t for _, t in axes)
        dp = {}
        order = range(obj[self.layout.length])
        if self.spacing:
            order = sorted(order, key=lambda i: self.spacing.key.value(obj, i))
        for i in order:
            d = tuple(delta[i] for delta, _ in axes)
            weight = objv.weight(obj, i)
            after = dp.copy()
            v = self.spacing.key.value(obj, i) if self.spacing else None
            after[d, v] = objv.merge(after.get((d, v)), weight)
            for (key, last), value in dp.items():
                if self.spacing and self.spacing.conflict(v, last, self.spacing.distance(obj)):
                    continue
                dest = tuple(x + y for x, y in zip(key, d, strict=True)), v
                updated = value + weight if objv.optimize else value
                after[dest] = objv.merge(after.get(dest), updated)
            dp = after
        answer = None
        for (key, _), value in dp.items():
            if key == target:
                answer = objv.merge(answer, value)
        return objv.missing if answer is None else answer

    def plans(self, schema):
        n = schema.fields[self.layout.length]["max"]
        widths = [width_bound(schema, self.layout, eq) for eq in self.equations]
        if None in widths or n >= 2**31 or not self.objective.safe(schema, n):
            return
        k = len(widths)
        cells = prod(widths)
        if self.spacing:
            live = cells * (n + 1) + 2 * n
            if live < 2**61 and self.spacing.safe(schema):
                yield Plan(
                    "spaced-projection",
                    "O(N (log(N+1) + product of widths))",
                    n * (2 * cells + 4 * k + n.bit_length()),
                    live,
                    8 * live,
                )
            return
        if cells < 2**62:
            live = 2 * cells + n
            yield Plan(
                "projected-scan", "O(N (K + product of widths))", n * (2 * cells + 4 * k), live, 8 * live
            )
        if k == 1 and n <= 42:
            yield halves_plan(n)

    def cpp(self, plan):
        if plan.schedule == "subset-halves":
            return self.cpp_halves()
        o = self.objective
        code = f"""Answer solve(const Input& x){{
            const int n=x.{self.layout.length};
            // 選んだ要素の和を等式ごとに一つの添字へ射影する。
            vector<long long> shift(n);
            long long width=1,zero=0,goal=0;
        """
        for eq in self.equations:
            code += f"""{{
                auto step=[&](int i)->long long{{return {formula(self.layout, eq)};}};
                long long target={formula(self.layout, eq, True)};
                long long g=0,lo=0,hi=0;
                for(int i=0;i<n;++i)g=gcd(g,step(i));
                g=max(g,1LL);
                if(target%g)return {o.missing};
                target/=g;
                for(int i=0;i<n;++i){{
                    long long d=step(i)/g;
                    lo+=min(0LL,d); hi+=max(0LL,d);
                    shift[i]+=d*width;
                }}
                if(target<lo||target>hi)return {o.missing};
                zero-=lo*width;
                goal+=(target-lo)*width;
                width*=hi-lo+1;
            }}
            """
        if self.spacing:
            return code + self.spaced_tail()
        updated = "dp[j]+weight" if o.optimize else "dp[j]"
        return (
            code
            + f"""
            // 空集合を除くため、各要素を最初に選ぶ場合も別に加える。
            vector<long long> dp(width,{o.missing});
            for(int i=0;i<n;++i){{
                auto next=dp;
                const long long weight={o.cpp_weight()};
                {o.cpp_merge("next[zero+shift[i]]", "weight")}
                for(long long j=0;j<width;++j){{
                    if(dp[j]=={o.missing}) continue;
                    auto& value=next[j+shift[i]];
                    {o.cpp_merge("value", updated)}
                }}
                dp.swap(next);
            }}
            return dp[goal];
        }}"""
        )

    def spaced_tail(self):
        rule = self.spacing
        o = self.objective
        move = ">=" if rule.relation == "<" else ">"
        updated = "prior[j]+weight" if o.optimize else "prior[j]"
        return f"""
            // 値の順に並べ、今回の要素と両立する接頭辞を探す。
            const long long gap={rule.cpp_gap()};
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            auto key=[&](int i)->long long{{return {rule.key.cpp()};}};
            sort(order.begin(),order.end(),[&](int a,int b){{return key(a)<key(b);}});
            vector<long long> dp((n+1)*width,{o.missing});
            int left=0;
            for(int t=0;t<n;++t){{
                int i=order[t];
                while(left<t&&key(i)-key(order[left]){move}gap)++left;
                // 飛ばす場合は直前の行、選ぶ場合は両立する接頭辞の行を参照する。
                auto next=dp.begin()+(t+1)*width;
                copy_n(dp.begin()+t*width,width,next);
                auto prior=dp.begin()+left*width;
                const long long weight={o.cpp_weight()};
                {o.cpp_merge("next[zero+shift[i]]", "weight")}
                for(long long j=0;j<width;++j){{
                    if(prior[j]=={o.missing})continue;
                    auto& value=next[j+shift[i]];
                    {o.cpp_merge("value", updated)}
                }}
            }}
            return dp[n*width+goal];
        }}"""

    def cpp_halves(self, prefix=False):
        o = self.objective
        eq = self.equations[0]
        if o.optimize:
            join, extend = "a+b", "score+weight"
        else:
            join, extend = "a*b", "score"
        # An ordinary non-negative knapsack allows the empty subset and a
        # prefix readout. Both scans can share enumeration and sorted joining.
        compare = "<=" if prefix else "=="
        accumulate = (
            "for(size_t i=1;i<right.size();++i)right[i].second=max(right[i].second,right[i-1].second);"
            if prefix
            else ""
        )
        return f"""Answer solve(const Input& x){{
            const int n=x.{self.layout.length};
            const long long target={formula(self.layout, eq, True)};
            long long answer={0 if prefix else o.missing};
            // 各半分の空でない部分集合を列挙し、同じ添字の答えをまとめる。
            auto collect=[&](int l,int r){{
                vector<pair<long long,long long>> v;
                v.reserve(1ULL<<(r-l));
                for(int i=l;i<r;++i){{
                    const long long d={formula(self.layout, eq)},weight={o.cpp_weight()};
                    for(int j=int(v.size())-1;j>=0;--j){{
                        auto [s,score]=v[j];
                        v.emplace_back(s+d,{extend});
                    }}
                    v.emplace_back(d,weight);
                }}
                sort(v.begin(),v.end());
                size_t sz=0;
                for(auto [s,score]:v){{
                    if(!sz||v[sz-1].first!=s)v[sz++]={{s,{o.missing}}};
                    auto& value=v[sz-1].second;
                    {o.cpp_merge("value", "score")}
                    if(s{compare}target){{{o.cpp_merge("answer", "score")}}}
                }}
                v.resize(sz);
                return v;
            }};
            auto left=collect(0,n/2),right=collect(n/2,n);
            {accumulate}
            // 両方から選ぶ場合、条件を満たす相手を二つの端から探す。
            int j=int(right.size())-1;
            for(auto [s,a]:left){{
                while(j>=0&&s+right[j].first>target)--j;
                if(j>=0&&s+right[j].first{compare}target){{
                    auto b=right[j].second;
                    {o.cpp_merge("answer", join)}
                }}
            }}
            return answer;
        }}"""


def halves_plan(n):
    states = (1 << (n // 2)) + (1 << ((n + 1) // 2))
    return Plan("subset-halves", "O(N 2^(N/2))", states * (n + 4), states * 2, 16 * states)
