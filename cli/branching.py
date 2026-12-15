"""Project live bits of a recursive register, then minimize its continuation graph."""

import math
import operator
import re
from dataclasses import dataclass

from continuations import NAME, Unsupported, check
from indexed import Plan
from recursive_ir import Parser, literal, number
from transducers import partition, table_cpp

FULL = (1 << 32) - 1
BINARY = {
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "<<": operator.lshift,
    ">>": operator.rshift,
}
TEST = {
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


def specialize(e, choice, low, high, register):
    """On an interval the edge must be independent of the exact choice."""
    if e == register:
        return e
    if e == choice:
        check(low == high)
        return str(low)
    if literal(e):
        check(not e.endswith("LL") and number(e) <= 2**31 - 1)
        return e
    check(isinstance(e, tuple))
    if e[0] == "?:":
        test = e[1]
        check(isinstance(test, tuple) and test[0] in TEST and test[1] == choice)
        c = number(test[2])
        check(low == high or not low <= c <= high)
        arm = e[2] if TEST[test[0]](low, c) else e[3]
        return specialize(arm, choice, low, high, register)
    check(e[0] in BINARY)
    a, b = (specialize(v, choice, low, high, register) for v in e[1:])
    if e[0] in ("<<", ">>"):
        check(number(b) < 32)
        if e[0] == "<<":
            # A signed constant shifted into its sign bit is not an unsigned
            # register; a later right shift would have different semantics.
            check(a == register or (literal(a) and (a.endswith("U") or number(a) << number(b) < 2**31)))
    return (e[0], a, b)


def live(e, bits):
    """Preimage of a demand on the low 32 output bits."""
    if literal(e):
        return 0
    if isinstance(e, str):
        return bits
    op, a, b = e
    if op == "<<":
        return live(a, bits >> number(b))
    if op == ">>":
        return live(a, (bits << number(b)) & FULL)
    if literal(a):
        a, b = b, a
    if literal(b) and op in ("&", "|"):
        bits &= number(b) if op == "&" else ~number(b)
    return live(a, bits) | live(b, bits)


def value(e, q):
    if isinstance(e, str):
        return number(e) if literal(e) else q
    op, a, b = e
    return BINARY[op](value(a, q), value(b, q)) & FULL


@dataclass(frozen=True)
class Branching:
    array: str
    first: int
    maximum: int
    seed: int
    register: str
    choice: str
    rule: tuple
    output: tuple
    normalized: bool
    modulus: int

    def oracle_caps(self, schema):
        col = schema.fields[self.array]
        maximum = max(col["element"]["min"], min(self.maximum, 16))
        depth = max(1, int(math.log(1_000_000, max(2, maximum + 1 - self.first))))
        return {self.array + "[*]": maximum, col["length"]: depth}

    def close(self, budget):
        # Enumerate short prefixes of the choice interval. A final interval
        # stands for all remaining choices only if specialization proves it.
        actions = []
        for d in range(self.first, self.maximum + 1):
            check(len(actions) < 128)
            try:
                edge = specialize(self.rule, self.choice, d, self.maximum, self.register)
            except Unsupported:
                edge = specialize(self.rule, self.choice, d, d, self.register)
                actions.append(edge)
            else:
                actions.append(edge)
                break
        reward = specialize(self.output, None, 0, 0, self.register)
        mask = live(reward, FULL)
        while True:
            before = mask
            for edge in actions:
                mask |= live(edge, mask)
            if mask == before:
                break
        states = [self.seed & mask]
        index = {states[0]: 0}
        rows = []
        terminal = []
        for q in states:
            budget.remaining()
            check(len(states) <= 2048 and len(states) * len(actions) <= 65536)
            terminal.append(value(reward, q) % self.modulus)
            row = []
            for edge in actions:
                v = value(edge, q) & mask
                if v not in index:
                    index[v] = len(states)
                    states.append(v)
                row.append(index[v])
            rows.append(row)

        def refine(i, classes):
            if i == 0:
                budget.remaining()
            return tuple(classes[v] for v in rows[i])

        out, go = partition(terminal, refine)
        return WeightedMachine(self, mask, len(states), out, go)


def branching(schema, f):
    check(schema.kind == "modular" and f.result == "void" and len(f.params) == 2)
    (t, pos), (u, q) = f.params
    check(t == "int" and u == "unsigned")
    mod = schema.output["modulus"]
    p = Parser(f.body, f)
    p.need("if", "(", pos, "==", f.input, ".")
    length = p.identifier()
    p.need(")", "{")
    acc = p.identifier()
    p.need("+=")
    output = p.expr()
    p.need(";", "return", ";", "}", "for", "(", "int")
    d = p.identifier()
    p.need("=")
    first = number(p.take())
    p.need(";", d, "<=", f.input, ".")
    array = p.identifier()
    p.need("[", pos, "]", ";")
    if p.match("++"):
        p.need(d)
    else:
        p.need(d, "++")
    p.need(")")
    block = p.match("{")
    edge = p.expr()
    p.need(";")
    if block:
        p.need("}")
    check(not p.tokens and isinstance(edge, tuple) and edge[:2] == ("child", ("+", pos, "1")))
    check(len({pos, q, acc, d, f.input, f.name, f.self_name}) == 7)
    col = schema.fields.get(array, {})
    check(col.get("type") == "array" and col["length"] == length and col["element"]["type"] == "int")
    a = col["element"]
    check(first in (0, 1) and first <= a["min"] and a["max"] < 2**31 - 1)
    pre = re.fullmatch(
        rf"using ({NAME}) = atcoder :: (?:static_modint < {mod} >|modint{mod}) ; \1 {acc} = 0"
        rf"(?: (?:,|; \1) ({NAME}) = 1 ; for \( int ({NAME}) : {f.input} \. {array} \) \2 \*= \3)? ;",
        f.prefix,
    )
    check(pre)
    normalized = bool(pre[2])
    answer = acc
    if normalized:
        check(pre[2] != pre[3] and first == 1 and a["max"] < mod)
        check(not any(mod % i == 0 for i in range(2, math.isqrt(mod) + 1)))
        answer = f"( {acc} / {pre[2]} )"
    result = rf"{re.escape(answer)}(?: \. val \( \))?"
    if normalized:
        result = rf"(?:{result}|{acc} / {pre[2]})"
    tail = re.fullmatch(rf"{f.name} \( {f.name} , 0 , (\d+U?) \) ; return {result} ;", f.tail)
    check(tail)
    return Branching(array, first, a["max"], number(tail[1]), q, d, edge[2], output, normalized, mod)


@dataclass(frozen=True)
class WeightedMachine:
    spec: Branching
    mask: int
    reachable: int
    terminal: tuple
    edges: tuple

    def describe(self):
        return {
            "topology": "branch-quotient",
            "live_bits": self.mask.bit_count(),
            "projection": self.mask,
            "reachable": self.reachable,
            "states": len(self.edges),
            "choice_intervals": len(self.edges[0]),
            "normalized": self.spec.normalized,
        }

    def plan(self, schema):
        n = schema.fields[schema.fields[self.spec.array]["length"]]["max"]
        k, m = len(self.edges), len(self.edges[0])
        cells = (m + 3) * k
        return Plan(
            "branch-quotient",
            "O(length × states × choice intervals)",
            n * k * (m + 2) + k + 64,
            cells,
            schema.input_bytes() + 4 * cells,
            "modint",
        )

    def evaluate(self, x):
        s = self.spec
        dp = [1] + [0] * (len(self.edges) - 1)
        total = 1
        for a in x[s.array]:
            total = total * a % s.modulus
            dest = [0] * len(dp)
            for ways, row in zip(dp, self.edges, strict=True):
                left = a - s.first + 1
                for j in row[:-1]:
                    if not left:
                        break
                    dest[j] += ways
                    left -= 1
                dest[row[-1]] += ways * left
            dp = [v % s.modulus for v in dest]
        answer = sum(w * v for w, v in zip(dp, self.terminal, strict=True))
        return answer * (pow(total, -1, s.modulus) if s.normalized else 1) % s.modulus

    def cpp(self, plan):
        s = self.spec
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{s.modulus}>;
            // 同じ続きを持つ状態をまとめ、各選択肢の遷移先を記録する。
            constexpr int k={len(self.edges)}, m={len(self.edges[0])};
            static constexpr int go[k][m]={{
            // clang-format off
        {table_cpp(self.edges)}
            // clang-format on
            }};
            static constexpr int weight[k]={{{", ".join(map(str, self.terminal))}}};
            array<Mint,k> dp{{1}};
            {"Mint total=1;" if s.normalized else ""}
            for(int a:x.{s.array}){{
                {"total*=a;" if s.normalized else ""}
                array<Mint,k> next{{}};
                // 最後の区間では遷移先が変わらないので、個数を掛けて加算する。
                int count=a-{s.first}+1, stop=min(count,m-1);
                for(int i=0;i<k;++i){{
                    for(int j=0;j<stop;++j) next[go[i][j]]+=dp[i];
                    next[go[i][m-1]]+=dp[i]*(count-stop);
                }}
                dp=next;
            }}
            Mint ans=0;
            for(int i=0;i<k;++i)ans+=dp[i]*weight[i];
            return {"(ans/total)" if s.normalized else "ans"}.val();
        }}
        """
