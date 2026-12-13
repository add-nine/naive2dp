"""Identify forbidden pairs and reduce their components to independent prefix choices."""

from dataclasses import asdict, dataclass

from indexed import Algebra, Column, Plan
from subset import Objective


@dataclass(frozen=True)
class Relation:
    key: Column
    relation: str
    gap: str | int

    def cpp_gap(self):
        return "x." + self.gap if isinstance(self.gap, str) else str(self.gap)

    def safe(self, schema):
        return self.key.maximum - self.key.minimum < 2**63 and (
            not isinstance(self.gap, str) or schema.fields[self.gap]["min"] >= 0
        )

    def distance(self, obj):
        return obj[self.gap] if isinstance(self.gap, str) else self.gap

    def conflict(self, a, b, gap):
        delta = abs(a - b)
        return {"==": delta == gap, "<": delta < gap, "<=": delta <= gap}[self.relation]


@dataclass(frozen=True)
class Exclusion(Relation):
    length: str
    objective: Objective
    include_empty: bool = True

    def describe(self):
        return {"learner": "subset-conflict", "topology": "independent-set", **asdict(self)}

    def evaluate(self, obj):
        # Delete/contract on the actual conflict graph. The submission uses
        # an ordering argument and never materializes this graph.
        n = obj[self.length]
        o = self.objective
        values = [self.key.value(obj, i) for i in range(n)]
        weights = [o.weight(obj, i) for i in range(n)]
        gap = self.distance(obj)
        neighbors = [0] * n
        for i in range(n):
            for j in range(i):
                if self.conflict(values[i], values[j], gap):
                    neighbors[i] |= 1 << j
                    neighbors[j] |= 1 << i
        memo = {0: int(not o.optimize)}

        def visit(mask):
            if mask not in memo:
                i = mask.bit_length() - 1
                rest = mask ^ (1 << i)
                take = visit(rest & ~neighbors[i])
                memo[mask] = o.merge(visit(rest), take + weights[i] if o.optimize else take)
            return memo[mask]

        best = visit((1 << n) - 1)
        if o.complement:
            return sum(weights) - best
        if not self.include_empty:
            return (best - 1) % o.modulus if o.modulus else best - 1
        return best

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n >= 2**31 - 1 or not self.objective.safe(schema, n):
            return
        if not self.safe(schema):
            return
        live = 4 * n + 1
        yield Plan("independent-prefix", "O(N log(N+1))", n * (8 + n.bit_length() * 2), live, 8 * live)

    def cpp(self, plan):
        o = self.objective
        gap = self.cpp_gap()
        exact = self.relation == "=="
        code = f"""Answer solve(const Input& x){{
            const int n=x.{self.length};
            const long long gap={gap};
            vector<pair<long long,long long>> items;
            items.reserve(n);
            {"long long total=0;" if o.complement else ""}
            for(int i=0;i<n;++i){{
                long long key={self.key.cpp()},weight={o.cpp_weight()};
                items.emplace_back(key,weight);
                {"total+=weight;" if o.complement else ""}
            }}
        """
        if exact:
            minimum = "LLONG_MIN" if self.key.minimum == -(2**63) else str(self.key.minimum) + "LL"
            normalized = f"(v-({minimum}))" if self.key.minimum else "v"
            code += f"""
            // 差が一致する辺は同じ剰余の中にしかない。差 0 では同じ値から一つまで選べる。
            auto group=[&](long long v)->long long{{
                return gap?{normalized}%gap:0;
            }};
            sort(items.begin(),items.end(),[&](auto a,auto b){{
                return pair(group(a.first),a.first)<pair(group(b.first),b.first);
            }});
            """
        else:
            code += "sort(items.begin(),items.end());"
        count = o.algebra == Algebra.COUNT
        if count:
            add = f"(ways*2+1)%{o.modulus}LL" if o.modulus else "ways*2+1"
            extend = "dp[left]*ways"
        else:
            add = "ways+items[i].second"
            extend = "dp[left]+ways"
        move = "items[i].first-items[left].first" + (">=gap" if self.relation == "<" else ">gap")
        if exact:
            move = "group(items[left].first)!=group(items[i].first)||" + move
        consume = (
            f"""long long ways=0;
                do{{
                    ways={add};
                    ++i;
                }}while(gap&&i<n&&items[i].first==items[begin].first);"""
            if exact
            else """long long ways=items[i].second;
                ++i;"""
        )
        code += f"""
            // 各グループを使う場合、同時に選べる直前の範囲まで戻る。
            vector<long long> dp(n+1);
            dp[0]={int(count)};
            int left=0;
            for(int i=0;i<n;){{
                while(left<i&&({move}))++left;
                int begin=i;
                {consume}
                dp[i]=dp[begin];
                {o.cpp_merge("dp[i]", extend) if count else "dp[i]=max(dp[i],dp[left]+ways);"}
            }}
        """
        result = "total-dp[n]" if o.complement else "dp[n]"
        if not self.include_empty:
            result = f"(dp[n]+{o.modulus}LL-1)%{o.modulus}LL" if o.modulus else "dp[n]-1"
        return code + "return " + result + ";}"
