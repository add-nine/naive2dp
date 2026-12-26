"""Finite quotients of nonnegative sums, with learned branch multiplicities."""

from dataclasses import asdict, dataclass

from indexed import Algebra, Column, Plan
from subset import Objective


@dataclass(frozen=True)
class FractionBound:
    numerator: int
    denominator: int
    strict: bool

    @property
    def bias(self):
        return self.denominator - 1 + int(self.strict)

    def apply(self, total):
        return (self.numerator * total + self.bias) // self.denominator


@dataclass(frozen=True)
class Axis:
    column: Column
    test: str
    bound: int | str | FractionBound | None

    def limit(self, obj, n):
        if isinstance(self.bound, FractionBound):
            return self.bound.apply(sum(self.column.value(obj, i) for i in range(n)))
        if self.bound is None:
            return sum(self.column.value(obj, i) for i in range(n)) // 2
        return obj[self.bound] if isinstance(self.bound, str) else self.bound

    def maximum(self, schema, n):
        if isinstance(self.bound, FractionBound):
            return self.bound.apply(n * self.column.maximum)
        if self.bound is None:
            return n * self.column.maximum // 2
        return schema.fields[self.bound]["max"] if isinstance(self.bound, str) else self.bound

    def accepts(self, value, limit):
        if self.test == "==":
            return value == limit
        if self.test == ">=":
            return value >= limit
        if self.test == "<=":
            return value <= limit
        return (value % limit != 0) == (self.test == "%!=")

    def cpp_target(self):
        if isinstance(self.bound, FractionBound):
            return f"({self.bound.numerator}LL*total+{self.bound.bias})/{self.bound.denominator}"
        if self.bound is None:
            return "total/2"
        return "x." + self.bound if isinstance(self.bound, str) else str(self.bound) + "LL"


def bounded_cells(axes, schema, n):
    """Bound each reduced coordinate, including its sum before reduction."""
    cells = 1
    for axis in axes:
        bound = axis.maximum(schema, n)
        if isinstance(axis.bound, FractionBound) and (
            axis.bound.numerator * n * axis.column.maximum + axis.bound.bias >= 2**63
        ):
            return None
        if axis.column.minimum < 0 or bound + axis.column.maximum >= 2**63:
            return None
        residue = axis.test.startswith("%")
        if residue and (schema.fields[axis.bound]["min"] if isinstance(axis.bound, str) else bound) <= 0:
            return None
        cells *= bound if residue else bound + 1
    return cells if cells < 2**60 else None


def bounded_indices(axes, stride="1LL"):
    """Append mixed-radix coordinates after the faster varying signed axes."""
    setup = ""
    checks, transition = [], ""
    for i, a in enumerate(axes):
        limit = f"bound{i}"
        width = f"width{i}"
        value = f"(j/{stride}%{width})"
        setup += f"""
        const long long {limit}={a.cpp_target()};
        const long long {width}={limit}{"" if a.test.startswith("%") else "+1"};
        """
        transition += f"long long t{i}={value}+{a.column.cpp()};\n"
        if a.test.startswith("%"):
            transition += f"t{i}%={limit};"
            checks.append(value + ("!=0" if a.test == "%!=" else "==0"))
        else:
            if a.test == ">=":
                transition += f"t{i}=min(t{i},{limit});"
            else:
                transition += f"if(t{i}>{limit})continue;"
            if a.test != "<=":
                checks.append(value + "==" + limit)
        transition += f"destination+=t{i}*{stride};\n"
        stride = f"({stride}*{width})"
    return setup, stride, transition, "&&".join(checks) or "true"


@dataclass(frozen=True)
class Quotient:
    length: str
    axes: tuple[Axis, ...]
    objective: Objective
    skip: int = 1
    take: int = 1
    readout: str = "direct"
    fallback: int = -1

    def describe(self):
        return {"learner": "subset-quotient", "topology": "scan", **asdict(self)}

    def evaluate(self, obj):
        # Keep raw totals here. Only generated code uses the quotient.
        o = self.objective
        n = obj[self.length]
        limits = [a.limit(obj, n) for a in self.axes]
        dp = {(0,) * len(self.axes): int(not o.optimize)}
        for i in range(n):
            after = {}
            weight = o.weight(obj, i)
            for key, v in dp.items():
                dest = tuple(t + a.column.value(obj, i) for a, t in zip(self.axes, key, strict=True))
                after[key] = o.merge(after.get(key), self.skip * v)
                after[dest] = o.merge(after.get(dest), v + weight if o.optimize else self.take * v)
            dp = after
        result = None
        for key, v in dp.items():
            if all(a.accepts(t, b) for a, t, b in zip(self.axes, key, limits, strict=True)):
                result = o.merge(result, v)
        return self.read(obj, result)

    def read(self, obj, result):
        if result is None:
            return self.fallback if self.objective.optimize else 0
        if self.readout == "direct":
            return result
        total = sum(self.objective.weight(obj, i) for i in range(obj[self.length]))
        return total - result * (2 if self.readout == "difference" else 1)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        o = self.objective
        if n >= 2**31 or not o.safe(schema, n):
            return
        if (
            o.algebra == Algebra.COUNT
            and not o.modulus
            and (self.skip + self.take) ** n >= 1 << (31 if schema.kind == "int" else 63)
        ):
            return
        cells = bounded_cells(self.axes, schema, n)
        if cells is None:
            return
        if len(self.axes) == 1 and self.axes[0].test == ">=" and o.algebra == Algebra.MIN:
            # Saturated states need not extend when all costs are nonnegative.
            goal = self.axes[0].maximum(schema, n)
            step = self.axes[0].column.maximum
            growing = min(n, (goal + step - 1) // step) if step else n
            updates = growing + step * growing * (growing - 1) // 2 + (n - growing) * goal
            yield Plan("saturated-min", "O(N (K+1))", updates + cells + n, cells, 8 * cells)
        yield Plan(
            "quotient-scan",
            "O((N+1) product of finite ranges)",
            (n + 1) * cells * (2 + len(self.axes)),
            2 * cells,
            16 * cells,
        )

    def cpp(self, plan):
        o = self.objective
        code = f"""Answer solve(const Input& x){{
            const int n=x.{self.length};
        """
        if self.axes[0].bound is None or isinstance(self.axes[0].bound, FractionBound):
            code += f"""
            // 全体の合計から、保持すべき範囲を求める。
            long long total=0;
            for(int i=0;i<n;++i)total+={self.axes[0].column.cpp()};
            """
        if plan.schedule == "saturated-min":
            axis = self.axes[0]
            return (
                code
                + f"""
                // 必要量に達した状態を一つにまとめ、使用済みの要素の合計まで調べる。
                const long long goal={axis.cpp_target()};
                vector<long long> dp(goal+1,-1);
                dp[0]=0;
                long long upper=0;
                for(int i=0;i<n;++i){{
                    const long long step={axis.column.cpp()},cost={o.cpp_weight()};
                    for(long long j=min(upper,goal-1);j>=0;--j){{
                        if(dp[j]<0)continue;
                        auto& v=dp[min(goal,j+step)];
                        {o.cpp_merge("v", "dp[j]+cost")}
                    }}
                    upper=min(goal,upper+step);
                }}
                return {"max(0LL,dp[goal])" if self.fallback == 0 else "dp[goal]"};
            }}"""
            )
        setup, stride, transition, accepted = bounded_indices(self.axes)
        code += setup
        leave = "dp[j]" if self.skip == 1 else f"dp[j]*{self.skip}LL"
        take = "dp[j]+weight" if o.optimize else ("dp[j]" if self.take == 1 else f"dp[j]*{self.take}LL")
        answer = "answer"
        if self.readout == "difference":
            answer = "total-2*answer"
        if self.readout == "complement":
            answer = "total-answer"
        if self.fallback == 0 and o.optimize:
            answer = f"answer<0?0:{answer}"
        return (
            code
            + f"""
            // 各合計は判定に必要な範囲、または剰余にまとめる。
            const long long cells={stride};
            vector<long long> dp(cells,{o.missing}),next(cells);
            dp[0]={int(not o.optimize)};
            for(int i=0;i<n;++i){{
                fill(next.begin(),next.end(),{o.missing});
                {"const long long weight=" + o.cpp_weight() + ";" if o.optimize else ""}
                for(long long j=0;j<cells;++j){{
                    if(dp[j]=={o.missing})continue;
                    // 選ばない遷移と選ぶ遷移を、それぞれの重みで加える。
                    {o.cpp_merge("next[j]", leave)}
                    long long destination=0;
                    {transition}
                    {o.cpp_merge("next[destination]", take)}
                }}
                dp.swap(next);
            }}
            long long answer={o.missing};
            for(long long j=0;j<cells;++j){{
                if(dp[j]=={o.missing}||!({accepted}))continue;
                {o.cpp_merge("answer", "dp[j]")}
            }}
            return {answer};
        }}"""
        )
