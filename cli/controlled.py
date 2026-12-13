"""Product of a learned choice machine and an indexed reduction."""

from dataclasses import asdict, dataclass, field

from indexed import Algebra, Column, Plan, combine
from residual import Control


@dataclass(frozen=True)
class ControlledScan:
    length: str
    bound: str
    weight: Column
    machine: Control
    algebra: Algebra
    modulus: int = 0
    vector: bool = False
    reward: Column | None = None
    unreachable: int = -1
    discovery: dict = field(default_factory=dict, compare=False)

    def describe(self):
        return {
            "topology": "scan",
            "learner": "history",
            "finite_states": len(self.machine.edges),
            "domain": "range",
            "readout": "prefix" if self.reward else "point",
            **asdict(self),
        }

    def combine(self, a, b):
        return combine(self.algebra, self.modulus, a, b)

    def evaluate(self, obj):
        # Sparse reference interpretation. Absence, zero multiplicity and
        # zero cost remain distinct even when several choices have weight 0.
        limit = obj[self.bound]
        counting = self.algebra in (Algebra.COUNT, Algebra.REACH)
        dp = {(0, 0): 1 if counting else self.machine.initial}
        for i in range(obj[self.length]):
            nxt = {}
            for (s, q), value in dp.items():
                for take, edge in enumerate(self.machine.edges[q]):
                    if edge is None:
                        continue
                    dest, cost = edge
                    t = s + (self.weight.value(obj, i) if take else 0)
                    if t > limit:
                        continue
                    score = self.reward.value(obj, i) if self.reward and take else 0
                    key = (t, dest)
                    candidate = value if counting else value + cost + score
                    nxt[key] = self.combine(nxt.get(key), candidate)
            dp = nxt
        answers = {}
        for (s, q), value in dp.items():
            cost = self.machine.final[q]
            if cost is None:
                continue
            k = limit if self.reward else s
            answers[k] = self.combine(answers.get(k), value if counting else value + cost)
        if self.vector:
            return [answers.get(k, self.unreachable) for k in range(1, limit + 1)]
        return answers.get(limit, self.unreachable)

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        k = schema.fields[self.bound]["max"]
        q = len(self.machine.edges)
        if max(n, k) >= 2**31 - 1:
            return
        upper = 2**31 - 1 if schema.kind == "int" else 2**63 - 1
        if self.algebra == Algebra.COUNT and not self.modulus and n >= upper.bit_length():
            return
        arcs = [edge for row in self.machine.edges for edge in row if edge]
        terminal = max(v for v in self.machine.final if v is not None)
        score = max((delta for _, delta in arcs), default=0) + (self.reward.maximum if self.reward else 0)
        if self.machine.initial + n * score + terminal > upper:
            return
        assumptions = (
            "nonnegative shifts",
            "future choices depend on the learned state and remaining capacity",
        )
        if self.algebra == Algebra.REACH and not self.vector:
            words = k // 64 + 1
            cells = 2 * q * words
            yield Plan(
                "history-bitset",
                "O(N q ceil((K+1)/64))",
                n * words * (q + len(arcs)),
                cells,
                8 * cells,
                "uint64",
                assumptions,
            )
        if self.reward:
            total = n * self.reward.maximum
            if total < 2**31 - 1:
                cells = 2 * q * (total + 1)
                yield Plan(
                    "history-value",
                    "O(N q (V+1))",
                    n * (total + 1) * (q + len(arcs)),
                    cells,
                    8 * cells,
                    "int64",
                    assumptions,
                )
        cells = 2 * q * (k + 1) + (k if self.vector else 0)
        yield Plan(
            "history", "O(N q (K+1))", n * (k + 1) * (q + len(arcs)), cells, 8 * cells, "int64", assumptions
        )

    def cpp(self, plan):
        m = self.machine
        q = len(m.edges)
        labels = ", ".join(f"{i} = {w or '空列'}" for i, w in enumerate(m.access))
        header = f"""Answer solve(const Input& x) {{
            const int limit = x.{self.bound};
            // 各状態を代表する選択履歴。0 は見送り、1 は選択を表す。
            // {labels}
"""
        if plan.schedule == "history-bitset":
            return header + self.bits_cpp()

        value_axis = plan.schedule == "history-value"
        counting = self.algebra in (Algebra.COUNT, Algebra.REACH)
        init = 1 if counting else m.initial
        zero = 0 if counting else -1

        def update(dest, value):
            if self.algebra == Algebra.COUNT:
                mod = f" % {self.modulus}LL" if self.modulus else ""
                return f"{dest}=({dest}+({value})){mod};"
            if self.algebra == Algebra.REACH:
                return f"{dest}=1;"
            op = "min" if value_axis or self.algebra == Algebra.MIN else "max"
            return f"if ({dest}<0) {dest}={value}; else {dest}={op}({dest}, {value});"

        if value_axis:
            header += f"""// 価値と履歴の組ごとに、必要な重さの最小値を保持する。
                int width=0;
                for(int i=0;i<x.{self.length};++i) width+={self.reward.cpp()};
            """
        else:
            header += "// 和と履歴が同じ選び方をまとめ、次の要素を処理する。\nconst int width=limit;\n"
        code = (
            header
            + f"""
        using Row=array<long long,{q}>;
        Row empty;
        empty.fill({zero});
        vector<Row> dp(width+1,empty),next(width+1);
        dp[0][0]={init};
        for(int i=0;i<x.{self.length};++i){{
            const long long weight={self.weight.cpp()};
"""
        )
        if self.reward:
            code += f"const long long value={self.reward.cpp()};\n"
        code += """
            fill(next.begin(),next.end(),empty);
            for(int s=0;s<=width;++s){
"""
        for take in (0, 1):
            shift = "value" if value_axis else "weight"
            if take:
                code += f"if({shift}<=width-s){{ auto& dest=next[s+{shift}];\n"
            else:
                code += "{ auto& dest=next[s];\n"
            for src, row in enumerate(m.edges):
                if row[take] is None:
                    continue
                target, cost = row[take]
                a = f"dp[s][{src}]"
                value = a
                guard = f"{a}!={zero}"
                if take and self.reward:
                    if value_axis:
                        guard += f" && weight<=limit-{a}"
                        value += "+weight"
                    else:
                        value += "+value"
                if cost:
                    value += f"+{cost}LL"
                code += f"if({guard}){{{update(f'dest[{target}]', value)}}}\n"
            code += "}\n"
        code += "}\ndp.swap(next);\n}\n"
        code += "// 最後まで条件を満たす状態だけを集計する。\n"
        if value_axis:
            accepted = " || ".join(f"dp[s][{i}]>=0" for i, c in enumerate(m.final) if c is not None)
            return (
                code + f"for(int s=width;s>=0;--s) if({accepted})return s;\nreturn {self.unreachable};\n}}\n"
            )
        code += f"long long answer={zero};\n"
        if self.vector:
            code += "Answer result(limit);\nfor(int s=1;s<=limit;++s){answer=" + str(zero) + ";\n"
        elif self.reward:
            code += "for(int s=0;s<=limit;++s){\n"
        else:
            code += "{const int s=limit;\n"
        for state, cost in enumerate(m.final):
            if cost is not None:
                a = f"dp[s][{state}]"
                value = a if not cost else f"{a}+{cost}LL"
                code += f"if({a}!={zero}){{{update('answer', value)}}}\n"
        if self.vector:
            return code + "result[s-1]=answer;\n}\nreturn result;\n}\n"
        code += "}\n"
        if self.reward and self.unreachable == 0:
            code += "if(answer<0)return 0;\n"
        return code + "return answer;\n}\n"

    def bits_cpp(self):
        q = len(self.machine.edges)
        body = f"""
        // 状態ごとに到達可能な和をビットで管理する。
        using Row=array<unsigned long long,{q}>;
        vector<Row> dp(limit/64+1),next(dp.size());
        dp[0][0]=1;
        for(int i=0;i<x.{self.length};++i){{
            const long long shift={self.weight.cpp()};
            const int bits=shift%64;
            fill(next.begin(),next.end(),Row{{}});
            for(int j=0;j<(int)dp.size();++j){{
"""
        for src, (skip, _) in enumerate(self.machine.edges):
            if skip:
                body += f"next[j][{skip[0]}] |= dp[j][{src}];\n"
        body += "if (shift>limit || j<shift/64) continue;\nint k=j-shift/64;\n"
        for src, (_, take) in enumerate(self.machine.edges):
            if take:
                body += f"""next[j][{take[0]}] |= dp[k][{src}]<<bits;
                    if(bits && k) next[j][{take[0]}] |= dp[k-1][{src}]>>(64-bits);
"""
        last = " | ".join(f"dp.back()[{i}]" for i, c in enumerate(self.machine.final) if c is not None)
        return body + "}\ndp.swap(next);\n}\n" + f"return (({last})>>(limit%64)) & 1;\n}}\n"
