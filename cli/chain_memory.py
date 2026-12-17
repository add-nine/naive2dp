"""Discover an additional lag by testing whether feasible edges compose."""

from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


@dataclass(frozen=True)
class ChainMemory:
    key: str
    fields: tuple
    direction: int
    gap: tuple
    slack: tuple

    def describe(self):
        return {"topology": "ordered-chain", "lags": 2, **asdict(self)}

    def evaluate(self, x):
        # Keep original pairs of indices; do not prune dominated histories here.
        a = [self.direction * v for v in x[self.key]]
        args = (1, *(x[f] for f in self.fields))
        g, d = (sum(c * v for c, v in zip(row, args, strict=True)) for row in (self.gap, self.slack))
        dp = []
        for i, v in enumerate(a):
            row = [0] * i
            for j in range(i):
                if a[j] <= v + g:
                    row[j] = max([1] + [dp[j][k] for k in range(j) if a[k] <= v + g + d]) + 1
            dp.append(row)
        return max([1] + [max(row) for row in dp if row])

    def plans(self, schema):
        n = schema.fields[schema.fields[self.key]["length"]]["max"]
        col = schema.fields[self.key]["element"]
        if n >= 2**29 or max(abs(col["min"]), abs(col["max"])) >= 2**60:
            return
        # The dominance argument requires both margins nonnegative on the
        # full input box. Also bound partial sums, not just the final result.
        for row in (self.gap, self.slack):
            lo = row[0]
            bound = abs(lo)
            for c, f in zip(row[1:], self.fields, strict=True):
                a, b = schema.fields[f]["min"], schema.fields[f]["max"]
                lo += min(a * c, b * c)
                bound += abs(c) * max(1, abs(a), abs(b))
            if lo < 0 or bound >= 2**60:
                return
        yield Plan(
            "chain-frontier",
            "O(N log N)",
            n * (21 * n.bit_length() + 24),
            n * 16,
            schema.input_bytes() + n * 224 + 65536,
            "int64",
            ("two nested one-sided bounds with nonnegative slack",),
        )

    def cpp(self, plan):
        terms = ["1", *(f"(long long)x.{f}" for f in self.fields)]
        gap = linear_cpp(self.gap, terms)
        slack = linear_cpp(self.slack, terms)
        return f"""
        #include <atcoder/segtree>
        struct State {{
            long long need;
            int length;
        }};
        State merge_rows(State a, State b){{
            return {{min(a.need,b.need),max(a.length,b.length)}};
        }}
        State empty_row(){{return {{LLONG_MAX,0}};}}

        Answer solve(const Input& x){{
            const long long gap={gap}, slack={slack};
            vector<long long> keys(x.{self.key}.begin(),x.{self.key}.end());
            {"for(auto& v:keys)v=-v;" if self.direction < 0 else ""}
            sort(keys.begin(),keys.end());
            keys.erase(unique(keys.begin(),keys.end()),keys.end());
            const int m=keys.size();

            // 末尾の値ごとに、次の要素に必要な下限と達成した長さの組を持つ。
            vector<vector<State>> rows(m);
            atcoder::segtree<State,merge_rows,empty_row> seg(m);
            int ans=0;
            for(long long value:x.{self.key}){{
                {"value=-value;" if self.direction < 0 else ""}
                int i=lower_bound(keys.begin(),keys.end(),value)-keys.begin();
                long long limit=value+gap;
                vector<State> next;
                // 末尾が小さければ全て延長でき、新しい下限も同じになる。
                next.push_back({{value,seg.prod(0,i).length+1}});
                int last=seg.min_left(m,[&](State s){{return s.need>limit;}})-1;
                for(int j=i;j<=last;){{
                    j=seg.max_right(j,[](State s){{return s.length==0;}});
                    if(j>last) break;
                    auto& row=rows[j];
                    int best=0;
                    while(!row.empty() && row.back().need<=limit){{
                        best=row.back().length+1;
                        row.pop_back();
                    }}
                    long long need=max(value,keys[j]-slack);
                    if(best>next.back().length){{
                        if(need==next.back().need) next.pop_back();
                        next.push_back({{need,best}});
                    }}
                    // 最後の行から作る状態が、それより手前の行の残りを支配する。
                    if(j<last) row.clear();
                    seg.set(j,row.empty()?empty_row():State{{row.back().need,row.front().length}});
                    ++j;
                }}
                ans=max(ans,next.back().length);
                seg.set(i,{{next.front().need,next.back().length}});
                reverse(next.begin(),next.end());
                rows[i]=move(next);
            }}
            return ans;
        }}
        """


def infer_memory(schema, oracle, key, n, fields, seed, log):
    if schema.kind == "modular" or schema.domain.constraints:
        return []
    left, right = schema.small_bounds(key + "[$i]")
    span = min(7, (right - left) // 2)
    if span < 2:
        return []
    base = max(left, min(1, right - 2 * span))

    def inputs():
        for f in fields:
            l, r = schema.small_bounds(f)
            yield range(l, min(r, l + 3) + 1)

    def ask(a):
        return oracle.ask({n: len(a), key: a, **params})

    direction = 0
    gaps = []
    slacks = []
    for values in product(*inputs()):
        params = dict(zip(fields, values, strict=True))
        if ask([base, base]) != 2:
            return []
        up = ask([base, base + span]) == 2
        down = ask([base + span, base]) == 2
        if up and down:
            continue
        sign = 1 if up else -1
        if not (up or down) or direction not in (0, sign):
            return []
        direction = sign
        top = base + 2 * span if sign > 0 else base

        def threshold(prefix, hi, sign=sign):
            # Inclusive largest accepted drop from the last element.
            lo = -1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if ask([*prefix, prefix[-1] - sign * mid]) == len(prefix) + 1:
                    lo = mid
                else:
                    hi = mid
            return lo

        g = threshold([top], span + 1)
        if not 0 <= g < span:
            return []
        features = (1, *values)
        gaps.append((features, g))
        if g:
            d = threshold([top, top - sign * g], g + 1)
            if d < 0:
                return []
            if d < g:
                # d=g is right-censored: the last edge alone blocks a larger drop.
                slacks.append((features, d))
    if not slacks:
        return []
    gap, slack = fit_integer(gaps), fit_integer(slacks)
    if gap is None or slack is None:
        return []
    model = ChainMemory(key, tuple(fields), direction, gap, slack)
    if not next(model.plans(schema), None) or not matches_observations(schema, model, oracle):
        return []
    rng = Random(seed ^ 0xB637)
    size = min(10, schema.small_bounds(n)[1])
    for i in range(24):
        a = rng.choices(range(base, base + 2 * span + 1), k=rng.randint(4, size))
        if i % 3 == 1:
            a.sort(reverse=direction > 0)
        params = {k: rng.choice(r) for k, r in zip(fields, inputs(), strict=True)}
        if ask(a) != model.evaluate({key: a, **params}):
            return []
    log("chain-memory", lags=2, gap=gap, slack=slack, uncensored=len(slacks))
    return [model]
