"""Bounded synthesis for indexed scans. The model and its schedule are independent."""

from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import product

from contract import Failure


class Algebra(StrEnum):
    REACH = "boolean"
    COUNT = "count"
    MIN = "min-plus"
    MAX = "max-plus"


def combine(algebra, modulus, previous, value):
    """Reduce alternatives. None denotes absence even for a zero residue."""
    if algebra == Algebra.REACH:
        return 1
    if algebra == Algebra.COUNT:
        total = (previous or 0) + value
        return total % modulus if modulus else total
    if previous is None:
        return value
    return min(previous, value) if algebra == Algebra.MIN else max(previous, value)


class Move(StrEnum):
    SHIFT = "shift"
    RESIDUE = "cyclic-shift"
    CLAMP = "saturate"
    RESET = "reset"


@dataclass(frozen=True)
class Column:
    array: str
    attr: str
    maximum: int
    minimum: int

    def value(self, obj, i):
        x = obj[self.array][i]
        return x[self.attr] if self.attr else x

    def cpp(self):
        return "x." + self.array + "[i]" + ("." + self.attr if self.attr else "")


class NoSchedule(Failure):
    """Only this candidate is infeasible. Other search paths can still run."""

    def __init__(self, message):
        super().__init__("ProductionTooLarge", message)


@dataclass(frozen=True)
class Plan:
    schedule: str
    symbolic_operations: str
    operations: int
    live_cells: int
    peak_bytes: int
    storage: str = "int64"
    assumptions: tuple = ()

    def fits(self, args):
        return self.operations <= args.max_operations and self.peak_bytes <= args.memory


def weight_cap(schema, n, col):
    upper = schema.fields[n]["max"] * col.maximum
    for rule in schema.domain.constraints:
        if rule["kind"] == "column_cap" and rule["array"] == col.array and col.attr in rule["members"]:
            upper = min(upper, rule["max"])
    return upper


@dataclass(frozen=True)
class Scan:
    length: str
    bound: str
    weight: Column
    algebra: Algebra
    readout: str
    move: Move = Move.SHIFT
    reward: Column | None = None
    # Transition cost in (previous choice, next choice) order. Start with previous = take.
    costs: tuple = (0, 0, 0, 0)
    modulus: int = 0
    vector: bool = False
    unreachable: int = -1

    @property
    def states(self):
        return 2 if self.costs[:2] != self.costs[2:] else 1

    def describe(self):
        return {"topology": "scan", "finite_states": self.states, "domain": "range", **asdict(self)}

    def evaluate(self, obj):
        # Reference semantics: fresh destinations, explicit absence, no in-place update.
        if not self.bound:
            if self.readout in ("absolute", "signed"):
                # Include -v, 0 and +v. Symmetry pairs the two signs.
                sums = {0}
                for i in range(obj[self.length]):
                    v = self.weight.value(obj, i)
                    sums = sums | {t + v for t in sums} | {t - v for t in sums}
                return len(sums) if self.readout == "signed" else (len(sums) + 1) // 2
            if obj[self.length] <= 16:
                sums = {0}
                for i in range(obj[self.length]):
                    v = self.weight.value(obj, i)
                    sums |= {x + v for x in sums}
                return len(sums) - (self.readout == "positive")
            bits = 1
            for i in range(obj[self.length]):
                bits |= bits << self.weight.value(obj, i)
            return bits.bit_count() - (self.readout == "positive")
        limit = obj[self.bound]
        values = {(0, 1): 1 if self.algebra in (Algebra.COUNT, Algebra.REACH) else 0}
        for i in range(obj[self.length]):
            dest = {}
            for (s, last), value in values.items():
                for take in (0, 1):
                    t = s + take * self.weight.value(obj, i)
                    if self.move == Move.RESET and not take:
                        t = 0
                    if self.move == Move.RESIDUE:
                        t %= limit
                    if self.move == Move.CLAMP:
                        t = min(t, limit)
                    if t > limit:
                        continue
                    key = t, take
                    score = self.reward.value(obj, i) * take if self.reward else self.costs[2 * last + take]
                    dest[key] = self.combine(dest.get(key), value + score)
            values = dest
        by_sum = {}
        for (s, _), value in values.items():
            by_sum[s] = self.combine(by_sum.get(s), value)
        missing = 0 if self.algebra in (Algebra.COUNT, Algebra.REACH) else self.unreachable
        if self.vector:
            return [by_sum.get(k, missing) for k in range(1, limit + 1)]
        if self.readout == "prefix":
            result = None
            for v in by_sum.values():
                result = self.combine(result, v)
            return missing if result is None else result
        return by_sum.get(0 if self.move == Move.RESIDUE else limit, missing)

    def combine(self, a, b):
        return combine(self.algebra, self.modulus, a, b)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        copies = 2 if self.readout in ("absolute", "signed") else 1
        w = (
            schema.fields[self.bound]["max"]
            if self.bound
            else copies * weight_cap(schema, self.length, self.weight)
        )
        if self.algebra == Algebra.COUNT and not self.modulus and n > (30 if schema.kind == "int" else 62):
            return
        score = self.reward.maximum if self.reward else max(self.costs)
        if n * score > (2**31 - 1 if schema.kind == "int" else 2**63 - 1):
            return
        dominance = getattr(schema.domain, "dominance", None)
        if (
            dominance
            and self.bound
            and not self.vector
            and self.move == Move.SHIFT
            and self.weight.array == dominance.key
            and self.weight.attr == dominance.member
        ):
            total = schema.domain.total.get(self.length, n * (schema.domain.cases or {}).get("max", 1))
            yield Plan(
                "dominating-bits",
                "O(N)",
                total * 24,
                16,
                65536 + schema.input_bytes(),
                assumptions=("each weight strictly dominates all earlier weights together",),
            )
        if (
            self.reward
            and self.readout == "prefix"
            and self.algebra == Algebra.MAX
            and self.move == Move.SHIFT
            and n <= 42
            and not any(self.costs)
            and n * self.weight.maximum < 2**62
        ):
            from projection import halves_plan

            yield halves_plan(n)
        if max(w, n) >= 2**31 - 1:
            return
        if (
            self.algebra == Algebra.REACH
            and self.move == Move.SHIFT
            and (self.readout == "point" or not self.bound)
            and not self.vector
        ):
            words = (w + 64) // 64
            if not self.bound and (copies > 1 or w < n * self.weight.maximum):
                from math import isqrt

                # Keep one or two copies at every weight, carrying pairs
                # upwards. The first j retained items weigh >= j^2/4.
                items = min(copies * n, isqrt(4 * w))
                yield Plan(
                    "bitset-groups",
                    "O(N+S+min(N,sqrt(S)) ceil(S/64))",
                    n + 4 * w + (items + 1) * words,
                    words + w + 1,
                    8 * words + 4 * (w + 1) + schema.input_bytes() + 65536,
                    "uint64",
                )
                return
            yield Plan(
                "bitset", "O(N ceil((W+1)/64))", (n + (not self.bound)) * words, words, words * 8, "uint64"
            )
            if not self.bound:
                return
        if (
            self.reward
            and self.readout == "prefix"
            and self.algebra == Algebra.MAX
            and self.move == Move.SHIFT
        ):
            v = n * self.reward.maximum
            if v < 2**31 - 1:
                yield Plan(
                    "value",
                    "O(N V)",
                    n * (v + 1),
                    v + 1,
                    8 * (v + 1),
                    assumptions=("nonnegative weights and rewards",),
                )
        if self.states == 1 and self.move == Move.SHIFT and self.costs[0] == 0:
            live = w + 1 + (w if self.vector else 0)
            yield Plan("capacity", "O(N (W+1))", n * (w + 1), live, 8 * live)
        else:
            cells = self.states * (w + 1)
            live = 2 * cells + (w if self.vector else 0)
            yield Plan("rolling", "O(N (W+1) q)", n * cells * 2, live, 8 * live)

    def merge_cpp(self, name, x):
        if self.algebra == Algebra.REACH:
            return f"{name} = 1;"
        if self.algebra == Algebra.COUNT:
            mod = f" % {self.modulus}LL" if self.modulus else ""
            return f"{name} = ({name} + {x}){mod};"
        op = "min" if self.algebra == Algebra.MIN else "max"
        return f"{name} = {name} < 0 ? {x} : {op}({name}, {x});"

    def cpp(self, plan):
        n = "x." + self.length
        w = "x." + self.bound if self.bound else f"n * {self.weight.maximum}"
        weight = self.weight.cpp()
        reward = self.reward.cpp() if self.reward else f"{self.costs[1]}LL"
        if plan.schedule == "dominating-bits":
            from superincreasing import render

            return render(self)
        if plan.schedule == "subset-halves":
            from choices import ref
            from projection import Projected
            from subset import Layout, Objective

            axis = ((1, ref(self.weight), ""), (-1, "", self.bound))
            layout = Layout(self.length, (self.weight,), (self.bound,))
            return Projected(layout, (axis,), Objective(self.algebra, self.reward)).cpp_halves(prefix=True)
        head = f"Answer solve(const Input& x) {{ const int n = {n}, limit = {w};\n"
        if plan.schedule == "bitset-groups":
            copies = 2 if self.readout in ("absolute", "signed") else 1
            ans = {"support": "ans", "positive": "ans-1", "absolute": "(ans+1)/2", "signed": "ans"}[
                self.readout
            ]
            return f"""
            Answer solve(const Input& x){{
                int n={n},limit=0;
                for(int i=0;i<n;++i)limit+={copies}*{weight};
                vector<int> count(limit+1);
                for(int i=0;i<n;++i)count[{weight}]+={copies};
                // 同じ重みを 1 個か 2 個残し、残りを 2 個ずつまとめても作れる和は変わらない。
                vector<unsigned long long> bits(limit/64+1);
                bits[0]=1;
                int end=0;
                for(int w=1;w<=limit;++w)if(count[w]){{
                    int carry=(count[w]-1)/2;
                    if(carry)count[2*w]+=carry;
                    for(int left=count[w]-2*carry;left>0;--left){{
                        end+=w;
                        int a=w/64,b=w%64;
                        for(int j=end/64;j>=a;--j){{
                            auto added=bits[j-a]<<b;
                            if(b&&j>a)added|=bits[j-a-1]>>(64-b);
                            bits[j]|=added;
                        }}
                    }}
                }}
                long long ans=0;
                for(auto row:bits)ans+=popcount(row);
                return {ans};
            }}"""
        if plan.schedule == "bitset":
            result = "return (bits[limit/64] >> (limit%64)) & 1;"
            if not self.bound:
                result = f"""
                long long ans={-int(self.readout == "positive")};
                for (auto word : bits) ans += popcount(word);
                return ans;"""
            return (
                head
                + r"""
// 到達可能な和だけをビットで保持する。大きい和から更新して二重使用を防ぐ。
vector<unsigned long long> bits(limit / 64 + 1);
bits[0] = 1;
for(int i=0; i<n; ++i) {
    long long shift = WEIGHT;
    if (shift > limit) continue;
    int whole = shift / 64, part = shift % 64;
    for(int k=limit/64; k>=whole; --k) {
        auto added = bits[k-whole] << part;
        if(part && k>whole) added |= bits[k-whole-1] >> (64-part);
        bits[k] |= added;
    }
}
""".replace("WEIGHT", weight)
                + result
                + "\n}\n"
            )
        if plan.schedule == "value":
            return (
                head
                + r"""
// 価値ごとに必要な重さの最小値を保持する。
long long total=0;
for(int i=0;i<n;++i) total+=REWARD;
vector<long long> cost(total+1, limit+1LL);
cost[0]=0;
for(int i=0;i<n;++i){
    long long value=REWARD, weight=WEIGHT;
    if (weight>limit) continue;
    for(long long j=total;j>=value;--j)
        cost[j]=min(cost[j],cost[j-value]+weight);
}
while(cost[total]>limit) --total;
return total;
}
""".replace("REWARD", reward).replace("WEIGHT", weight)
            )
        zero, one = (0, 1) if self.algebra in (Algebra.REACH, Algebra.COUNT) else (-1, 0)
        if plan.schedule == "capacity":
            code = f"""
// 処理済みの要素だけを使って、和ごとの答えを更新する。
vector<long long> dp(limit+1, {zero});
dp[0]={one};
for(int i=0;i<n;++i){{
    long long weight={weight};
    for(long long j=limit;j>=weight;--j){{
        if(dp[j-weight]=={zero}) continue;
        long long next=dp[j-weight]+{reward};
        {self.merge_cpp("dp[j]", "next")}
    }}
}}
"""
        else:
            q = self.states
            code = f"""
// 前の選択と和で分類し、次の要素を選ぶ場合と飛ばす場合を集約する。
vector<long long> dp({q}LL*(limit+1), {zero}), next(dp.size());
dp[{q - 1}]={one};
for(int i=0;i<n;++i){{
    fill(next.begin(),next.end(),{zero});
    for(int s=0;s<=limit;++s){{
"""
            for prev in range(q):
                for take in range(2):
                    delta = f"static_cast<long long>({weight})" if take else "0LL"
                    t = f"s + {delta}"
                    if self.move == Move.RESET and not take:
                        t = "0"
                    if self.move == Move.CLAMP:
                        t = f"min<long long>(limit, {t})"
                    if self.move == Move.RESIDUE:
                        t = f"({t})%limit"
                    cost = reward if self.reward and take else f"{self.costs[2 * prev + take]}LL"
                    code += f"""
{{ long long t={t}; auto v=dp[{q}LL*s+{prev}];
if(t<=limit && v!={zero}){{
    auto& dest=next[t*{q}+{take % q}];
    {self.merge_cpp("dest", "v+" + cost)}
}} }}
"""
            code += "}\ndp.swap(next);\n}\n"
            if q == 2:
                code += f"for(int s=0;s<=limit;++s){{auto v=dp[2LL*s]; if(dp[2LL*s+1]!={zero}){{{self.merge_cpp('v', 'dp[2LL*s+1]')}}} dp[s]=v;}}\n"
        if self.vector:
            code += "return Answer(dp.begin()+1,dp.begin()+limit+1);"
        elif self.readout == "prefix":
            code += f"long long ans={zero};for(int j=0;j<=limit;++j)if(dp[j]!={zero}){{{self.merge_cpp('ans', 'dp[j]')}}}return ans;"
        else:
            code += "return dp[0];" if self.move == Move.RESIDUE else "return dp[limit];"
        return head + code + "\n}\n"


def layouts(schema):
    arrays = [key for key, spec in schema.fields.items() if spec["type"] == "array"]
    if not arrays or len(schema.lengths) != 1:
        return
    n = next(iter(schema.lengths))
    cols = []
    for name in arrays:
        spec = schema.fields[name]["element"]
        for attr, s in spec.get("fields", {"": spec}).items():
            if s["type"] not in ("int", "int64") or s["min"] < 0 or s["max"] > 2**63 - 2**31:
                return
            cols.append(Column(name, attr, s["max"], s["min"]))
    for name, spec in schema.fields.items():
        if spec["type"] not in ("int", "int64") or name == n or spec["min"] < 0:
            continue
        if schema.kind == "vector" and schema.output["length"] != name:
            continue
        yield n, name, cols


def grammar(schema):
    if schema.kind not in ("int", "int64", "modular", "bool", "vector"):
        return
    if len(schema.lengths) == 1 and schema.kind in ("int", "int64"):
        from choices import columns

        n = next(iter(schema.lengths))
        cols = columns(schema)
        if set(schema.fields) == {n, *(c.array for c in cols)}:
            for col in cols:
                # With no explicit cutoff the full sum bounds every reachable bit.
                if col.minimum >= 0 and weight_cap(schema, n, col) < 2**31 - 1:
                    for read in ("support", "positive"):
                        yield Scan(n, "", col, Algebra.REACH, read)
                    if (
                        schema.small_bounds(n)[1] <= 10
                        and 2 * weight_cap(schema, n, col) < 2**31 - 1
                        and any(
                            r["kind"] == "column_cap" and r["array"] == col.array
                            for r in schema.domain.constraints
                        )
                    ):
                        for read in ("absolute", "signed"):
                            yield Scan(n, "", col, Algebra.REACH, read)
    for n, bound, cols in layouts(schema):
        many = schema.kind == "vector"
        reads = ["point"] if many else ["point", "prefix"]
        for col in cols:
            for move in Move:
                if move == Move.RESIDUE and (schema.fields[bound]["min"] == 0 or many):
                    continue
                for read in reads:
                    if read == "prefix" and move != Move.SHIFT:
                        continue
                    if "modulus" not in schema.output:
                        yield Scan(n, bound, col, Algebra.REACH, read, move, vector=many)
                    if schema.kind != "bool":
                        yield Scan(
                            n,
                            bound,
                            col,
                            Algebra.COUNT,
                            read,
                            move,
                            vector=many,
                            modulus=schema.output.get("modulus", 0),
                        )
                    if schema.kind not in ("int", "int64", "vector") or "modulus" in schema.output:
                        continue
                    for algebra in (Algebra.MAX, Algebra.MIN):
                        for value in cols:
                            yield Scan(n, bound, col, algebra, read, move, value, vector=many)
                        for costs in [(0, 1, 0, 1), (1, 0, 1, 0)]:
                            yield Scan(n, bound, col, algebra, read, move, costs=costs, vector=many)
            if schema.kind in ("int", "int64", "vector") and "modulus" not in schema.output:
                for costs in product((0, 1), repeat=4):
                    if costs[:2] != costs[2:]:
                        for algebra in (Algebra.MIN, Algebra.MAX):
                            yield Scan(n, bound, col, algebra, "point", costs=costs, vector=many)
