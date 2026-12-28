"""A separable capacity objective with marginal rewards and optional classes."""

import re
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from indexed import Column, Plan
from linear_fit import linear_cpp


def linear(coeff, features):
    return coeff[0] + sum(w * x for w, x in zip(coeff[1:], features, strict=True))


@dataclass(frozen=True)
class Packing:
    length: str
    capacity: str
    weight: Column
    gain: Column
    params: tuple
    first: tuple
    # Each further copy earns 'drop' less. No explicit stock means
    # unlimited supply for a repeated action, or one copy otherwise.
    repeated: bool = False
    drop: int = 0
    stock: Column | None = None
    radix: int = 0
    label: Column | None = None
    opening: tuple = ()
    minimum: bool = False
    quota: str = ""

    def describe(self):
        return {"topology": "packing", "operator": "marginal-rewards", **asdict(self)}

    def evaluate(self, x):
        # Independent semantics: try every allowable number of copies,
        # retaining used labels or their separate totals where necessary.
        cap = x[self.capacity]
        params = tuple(x[k] for k in self.params)
        classes = self.label.maximum - self.label.minimum + 1 if self.minimum else 0
        initial = (0,) * classes if self.minimum else frozenset() if self.label else 0
        dp = {(0, initial): 0}
        for i in range(x[self.length]):
            cost = self.weight.value(x, i)
            if self.radix:
                cost = self.radix**cost
            gain = linear(self.first, (self.gain.value(x, i), *params))
            stock = self.stock.value(x, i) if self.stock else (cap // cost if self.repeated else 1)
            tag = self.label.value(x, i) if self.label else None
            nxt = dp.copy()
            for (w, history), v in dp.items():
                for j in range(1, min(stock, (cap - w) // cost) + 1):
                    profit = j * gain - self.drop * (j * (j - 1) // 2)
                    if self.minimum:
                        k = tag - self.label.minimum
                        h = list(history)
                        h[k] += profit
                        key = (w + j * cost, tuple(h))
                        y = min(h)
                    elif self.label:
                        used = history
                        if self.quota and tag not in used and len(used) >= x[self.quota]:
                            continue
                        key = (w + j * cost, used | {tag})
                        y = v + profit + (0 if tag in used else linear(self.opening, params))
                    else:
                        key = (w + j * cost, 0)
                        y = v + profit
                    nxt[key] = max(y, nxt.get(key, y))
            dp = nxt
        return max(dp.values())

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        cap = schema.fields[self.capacity]["max"]
        if n >= 2**30 or max(map(abs, (*self.first, *self.opening, self.drop))) >= 2**60:
            return
        limits = [(schema.fields[k]["min"], schema.fields[k]["max"]) for k in self.params]
        v = [self.gain.minimum, self.gain.maximum]
        earns = [linear(self.first, row) for row in product(v, *limits)]
        bonuses = [linear(self.opening, row) for row in product(*limits)] if self.opening else [0]
        if min(bonuses) < 0:
            return
        # Guard intermediate terms too, even if they cancel in the result.
        maximum = [1, self.gain.maximum, *(b for _, b in limits)]
        safe = sum(abs(a) * b for a, b in zip(self.first, maximum, strict=True))
        if self.opening:
            safe += sum(abs(a) * b for a, b in zip(self.opening, [1, *maximum[2:]], strict=True))
        if safe >= 2**62:
            return
        unit = 1 if self.radix else self.weight.minimum
        amount = min(cap // unit, n * self.stock.maximum if self.stock else cap if self.repeated else n)
        total = amount * (max(0, max(earns)) + max(bonuses))
        if total >= 2 ** (31 if schema.kind == "int" else 63):
            return
        base = schema.input_bytes() + 65536
        if self.radix:
            if self.weight.maximum > 62 or self.repeated or n * max(earns) >= 2**63:
                return
            yield Plan(
                "packing-carry",
                "O(N log N + log W)",
                12 * n * (n.bit_length() + 3) + 512,
                4 * n + 128,
                base + 72 * n,
            )
            return
        if self.label:
            if cap >= 2**28:
                return
            if self.minimum:
                classes = self.label.maximum - self.label.minimum + 1
                ops = 4 * n * (cap + 1) + classes * 64 * (cap.bit_length() + 1)
                yield Plan(
                    "packing-floor",
                    "O(N W + G log V log W)",
                    ops,
                    classes * (cap + 1),
                    base + 8 * classes * (cap + 1),
                )
            else:
                layers = min(n, schema.fields[self.quota]["max"]) if self.quota else 1
                cells = (layers + 1 + bool(self.quota)) * (cap + 1)
                ops = 9 * n * (cap + 1) * max(1, layers) + 3 * n * n.bit_length()
                yield Plan(
                    "packing-open",
                    "O(N W G + N log N)" if self.quota else "O(N W + N log N)",
                    ops,
                    cells,
                    base + 8 * cells + 32 * (n + 1),
                )
            return
        if self.drop:
            # Products of intercept and slope differences must also fit.
            if cap < 2**28 and 64 * self.drop * cap * (total + cap * safe + self.drop * cap**2) < 2**125:
                yield Plan(
                    "packing-hull",
                    "O(N W)",
                    n * (cap + 1) * 24,
                    2 * (cap + 1),
                    base + 56 * (cap + 1),
                    "__int128",
                )
            return
        if cap < 2**28:
            yield Plan(
                "packing-window",
                "O(N W)",
                n * (cap + 1) * 12,
                3 * (cap + 1),
                base + 64 * (cap + 1),
                "__int128",
            )
        b = self.weight.maximum
        if b < 128:
            r = 2 * b * b + b
            residual = b * r + b
            count = sum(2 * (r // i) for i in range(1, b + 1))
            yield Plan(
                "packing-density",
                "O(N log N + B⁵ log(B+1))",
                n * (14 + 6 * n.bit_length()) + 3 * residual * count,
                n + residual + count,
                base + 64 * n + 8 * (residual + 1) + 32 * count,
                assumptions=("positive integral weights bounded by B",),
            )

    def cpp(self, plan):
        terms = ["1", *("(long long)x." + p for p in self.params)]
        gain = linear_cpp(self.first, ["1", "(long long)" + self.gain.cpp(), *terms[1:]])
        stock = self.stock.cpp() if self.stock else ("capacity" if self.repeated else "1")
        text = Path(__file__).with_name(plan.schedule + ".cpp.in").read_text()
        if self.drop:
            text = Path(__file__).with_name("monotone_hull.cpp.in").read_text() + text
        substitutions = {
            "COIN": self.weight.cpp(),
            "REWARD": gain,
            "LIMIT": stock,
            "RADIX": str(self.radix),
            "LOSS": str(self.drop) + "LL",
            "MAXW": str(self.weight.maximum),
        }
        if self.label:
            substitutions["QUOTA"] = f"min<long long>(n,x.{self.quota})" if self.quota else "0"
            substitutions["CHARGE"] = str(int(bool(self.quota)))
            substitutions["CLASS"] = self.label.cpp()
            substitutions["LOW"] = str(self.label.minimum) + "LL"
            substitutions["GROUPS"] = str(self.label.maximum - self.label.minimum + 1)
            if self.opening:
                substitutions["BONUS"] = linear_cpp(self.opening, terms)
        text = re.sub(r"\b[A-Z]+\b", lambda m: substitutions.get(m[0], m[0]), text)
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            long long capacity=x.{self.capacity};
            {text}
        }}"""


@dataclass(frozen=True)
class Reusable:
    length: str
    capacity: str
    gate: Column
    auxiliary: Column
    base: tuple
    cost: tuple
    reward: tuple

    def describe(self):
        return {"topology": "packing", "operator": "gated-reuse", **asdict(self)}

    def evaluate(self, x):
        cap = x[self.capacity]
        moves = []
        for i in range(x[self.length]):
            row = (self.gate.value(x, i), self.auxiliary.value(x, i))
            moves.append((row[0], linear(self.cost, row), linear(self.reward, row)))
        dp = [0]
        for t in range(1, cap + 1):
            dp.append(max((dp[t - c] + v for a, c, v in moves if a <= t), default=0))
        return linear(self.base, [cap]) + dp[cap]

    def bounded_evaluate(self, x):
        return self.evaluate(x) if x[self.capacity] * x[self.length] <= 1000000 else None

    def plans(self, s):
        n = s.fields[self.length]["max"]
        u = self.gate.maximum
        cells = 2 * u * u + 4 * u + 8
        yield Plan(
            "gated-reuse",
            "O(N + U³)",
            n + u**3 + 3 * u * u,
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "int64",
            ("positive cost within gate", "density exchange above U+U²"),
        )

    def cpp(self, plan):
        cols = ["1", self.gate.cpp(), self.auxiliary.cpp()]
        cost = linear_cpp(self.cost, cols)
        reward = linear_cpp(self.reward, cols)
        base = linear_cpp(self.base, ["1", "cap"])
        return f"""
        Answer solve(const Input& x){{
            constexpr int upper={self.gate.maximum};
            long long cap=x.{self.capacity};
            vector gate(upper+1,vector<long long>(upper+1));
            long long best=0;
            int step=1;
            for(int i=0;i<x.{self.length};++i){{
                int a={self.gate.cpp()},c={cost};
                long long v={reward};
                gate[a][c]=max(gate[a][c],v);
                if(best*c<v*step)step=c,best=v;
            }}
            // 最初の step 回の操作には、消費量の和が step の倍数の連続部分がある。
            // 残量に余裕がある間は、その部分を効率最大の操作に置き換えて先に行える。
            int bound=upper+step*upper;
            long long repeat=cap<bound?0:(cap-bound)/step+1;
            int limit=cap-repeat*step;
            vector<long long> dp(limit+1),gain(upper+1);
            for(int t=1;t<=limit;++t){{
                // 開始条件を満たした操作だけを消費量ごとにまとめる。
                if(t<=upper)for(int c=1;c<=t;++c)gain[c]=max(gain[c],gate[t][c]);
                dp[t]=dp[t-1];
                for(int c=1;c<=min(upper,t);++c)dp[t]=max(dp[t],dp[t-c]+gain[c]);
            }}
            return {base}+repeat*best+dp[limit];
        }}"""


@dataclass(frozen=True)
class BalancedActions:
    length: str
    threshold: str
    cost: Column
    reward: Column
    direction: int
    boundary: int
    gains: tuple
    offset: int

    def describe(self):
        return {"topology": "packing", "operator": "minimum repetitions with a signed budget", **asdict(self)}

    def evaluate(self, x):
        target = x[self.threshold] + self.offset
        moves = [
            (
                self.direction * self.cost.value(x, i) - self.boundary,
                linear(self.gains, [self.reward.value(x, i)]),
            )
            for i in range(x[self.length])
        ]
        if not any(c <= 0 for c, _ in moves):
            return -1
        dp = {0: 0}
        for step in range(1, target + 1):
            nxt = {}
            for c, d in moves:
                for used, value in dp.items():
                    if used + c <= 0:
                        if value + d >= target:
                            return step
                        nxt[used + c] = max(nxt.get(used + c, 0), value + d)
            dp = nxt
        return -1

    def bounded_evaluate(self, x):
        if x[self.threshold] <= 40 and x[self.length] <= 10:
            return self.evaluate(x)

    def width(self):
        return max(abs(self.direction * v - self.boundary) for v in (self.cost.minimum, self.cost.maximum))

    def plans(self, s):
        n = s.fields[self.length]["max"]
        a = s.fields[self.threshold]
        limit = a["max"] + self.offset
        b = self.width()
        if (
            a["min"] + self.offset < 1
            or limit >= 1 << 62
            or (s.kind == "int" and limit >= 1 << 31)
            or b > 1024
            or abs(self.boundary) > 1 << 40
            or min(linear(self.gains, [v]) for v in (self.reward.minimum, self.reward.maximum)) <= 0
            or abs(self.gains[0])
            + abs(self.gains[1]) * max(abs(self.reward.minimum), abs(self.reward.maximum))
            >= 1 << 62
        ):
            return
        bits = limit.bit_length()
        cells = (4 * b + 1) * (bits + 3)
        work = n * 6 + bits * ((4 * b + 1) ** 2 + 2 * (2 * b + 1) ** 2)
        yield Plan(
            "balanced-powers",
            "O(N + B² log H)",
            work,
            cells,
            s.input_bytes() + cells * 8 + 65536,
            assumptions=(
                "actions may be repeated and reordered",
                "the total cost must be nonpositive and every reward positive",
            ),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            constexpr int b={self.width()},w=2*b;
            long long goal=x.{self.threshold}+({self.offset}LL);
            vector<long long> gain(2*w+1,-1);
            for(int i=0;i<x.{self.length};++i){{
                int c={self.direction}LL*{self.cost.cpp()}-({self.boundary}LL);
                long long v={self.gains[0]}LL+({self.gains[1]}LL)*{self.reward.cpp()};
                gain[w+c]=max(gain[w+c],min(goal,v));
            }}
            // 余った資源を捨ててもよいので、最後の収支を 0 にそろえる。
            for(int c=-b;c<0;++c)gain[w+c+1]=max(gain[w+c+1],gain[w+c]);
            if(gain[w]<0)return -1;
            // 正負を交互に補えば途中の収支は ±b 以内。任意の連続部分は ±2b に収まる。
            vector<vector<long long>> power;
            power.push_back(move(gain));
            while(power.back()[w]<goal){{
                const auto& a=power.back();
                vector<long long> next(2*w+1,-1);
                for(int i=-w;i<=w;++i)if(a[w+i]>=0){{
                    for(int j=max(i,-w-i);j<=min(w,w-i);++j)if(a[w+j]>=0){{
                        auto& best=next[w+i+j];
                        best=max(best,min(goal,a[w+i]+a[w+j]));
                    }}
                }}
                power.push_back(move(next));
            }}
            // 大きい桁から、まだ目標に届かない回数を伸ばす。
            vector<long long> dp(2*b+1,-1);
            dp[b]=0;
            long long steps=0;
            for(int k=int(power.size())-2;k>=0;--k){{
                vector<long long> next(2*b+1,-1);
                for(int i=-b;i<=b;++i)if(dp[b+i]>=0){{
                    for(int j=-b;j<=b;++j){{
                        long long v=power[k][w+j-i];
                        if(v>=0)next[b+j]=max(next[b+j],min(goal,dp[b+i]+v));
                    }}
                }}
                if(next[b]<goal){{
                    steps+=1LL<<k;
                    dp.swap(next);
                }}
            }}
            return steps+1;
        }}"""
