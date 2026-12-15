"""Bound reachable quotient keys by products of divisors, not by the input value."""

import re
from dataclasses import dataclass
from math import prod

from continuations import NAME, check
from indexed import Plan
from layer_ir import Step, bounds, field_ref, parse_block, tail
from recursive_ir import cpp, number, render


@dataclass(frozen=True)
class Divisions:
    f: object
    body: tuple
    seed: str
    count: int
    divisors: tuple
    work: int

    def plan(self, s):
        return Plan(
            "quotient-memo",
            "O(reachable quotients × calls × log(quotients))",
            self.count * self.work * self.count.bit_length(),
            self.count,
            s.input_bytes() + 128 * self.count + 65536,
            self.f.result,
            ("nonnegative integer division",),
        )

    def describe(self):
        return {
            "topology": "quotient DAG",
            "divisors": self.divisors,
            "states_at_most": self.count,
        }

    def cpp(self):
        t, k = self.f.params[0]
        result = self.f.result
        body = "\n".join(render(self.body, (0,), True))
        return f"""
        Answer solve(const Input& {self.f.input}){{
            // 除算で到達する引数だけを記録する。
            map<{t},{result}> n2_memo;
            auto n2_visit=[&](auto&& n2_self,{t} {k})->{result}{{
                if(auto it=n2_memo.find({k});it!=n2_memo.end())return it->second;
                auto n2_store=[&]({result} v){{n2_memo[{k}]=v;return v;}};
                {body}
            }};
            return n2_visit(n2_visit,{self.seed});
        }}
        """


def division(s, f):
    check(len(f.params) == 1)
    ((t, k),) = f.params
    check(t in ("int", "long long"))
    initial, finish = tail(f)
    seed = initial[0]
    check(finish == "return n2_answer;")
    spec = field_ref(s, f, seed)
    lo, n = bounds(spec)
    check(spec["type"] == ("int" if t == "int" else "int64") and lo >= 0)
    body = f.body
    prefix = f.prefix.removeprefix(f"if ( ! {seed.replace('.', ' . ')} ) return 0 ; ") if lo > 0 else f.prefix
    if prefix:
        decl = re.fullmatch(rf"map < {t} , {f.result} > ({NAME}) ;", prefix)
        check(decl)
        table = decl[1]
        guard = f"if ( {table} . count ( {k} ) ) return {table} [ {k} ] ; "
        store = f"return {table} [ {k} ] = "
        check(guard in body and store in body)
        body = body.replace(guard, "", 1).replace(store, "return ", 1)
        check(not re.search(rf"\b{table}\b", body))
    body = parse_block(body, f)
    check(body and body[0][0] == "if" and len(body[0][2]) == 1 and body[0][2][0][0] == "return")
    cond = body[0][1]
    zero = cond in (("u!", k), ("==", k, "0"))
    one = cond in (("<", k, "2"), ("<=", k, "1"))
    exact = cond == ("==", k, "1") and lo >= 1
    check(zero or one or exact)
    # Expand only constant ranges. Every edge still has to decrease strictly.
    expanded = []
    for stmt in body:
        if stmt[0] == "range":
            _, j, a, b, block = stmt
            check(isinstance(b, tuple) and b[:2] == ("<=", j))
            check(2 <= number(a) <= number(b[2]) <= 32)
            stmt = (
                "each",
                j,
                tuple(map(str, range(number(a), number(b[2]) + 1))),
                block,
            )
        expanded.append(stmt)
    step = Step(s, f, set(), tuple(expanded))
    check(step.edges and not step.reads)
    divisors = set()
    rounded = False
    for edge in step.edges:
        expr = edge.args[0]
        check(isinstance(expr, tuple) and expr[0] == "/")
        d = number(expr[2])
        check(2 <= d <= 2**30)
        if exact:
            check(("==", ("%", k, expr[2]), "0") in edge.guards)
        if expr[1] != k:
            check(one and expr[1] == ("+", k, str(d - 1)) and n + d - 1 < 2 ** (31 if t == "int" else 63))
            rounded = True
        divisors.add(d)

    def exponent(d):
        power = 1
        e = 1
        while power <= n:
            power *= d
            e += 1
        return e

    # A chain of floors/ceilings lands on one of the two nearest integers
    # to the initial value divided by the product along that path.
    # Factor small composite divisors to avoid counting the same product many times.
    factors = set()
    for d in divisors:
        for p in range(2, 33):
            while d % p == 0:
                factors.add(p)
                d //= p
        if d > 1:
            factors.add(d)
    count = 2 + (1 + rounded) * min(prod(exponent(v) for v in basis) for basis in (divisors, factors))
    return Divisions(f, step.body, cpp(seed), count, tuple(sorted(divisors)), step.work)
