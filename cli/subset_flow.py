"""Recover candidate expressions from GCC temporaries. Unsupported dataflow is forgotten."""

import re
from dataclasses import dataclass

from projection import primitive
from subset import Layout


@dataclass(frozen=True)
class Array:
    name: str


@dataclass(frozen=True)
class Element:
    name: str


@dataclass(frozen=True)
class Difference:
    key: str
    absolute: bool = False


@dataclass(frozen=True)
class Sum:
    # Polynomial in a selected-column sum and a scalar input parameter.
    terms: tuple
    accumulator: str = ""

    def mul(self, other):
        if len(self.terms) * len(other.terms) > 16:
            return None
        out = []
        for a, col, p in self.terms:
            for b, key, q in other.terms:
                if (col and key) or (p and q) or abs(a * b) >= 2**60:
                    return None
                out.append((a * b, col or key, p or q))
        return Sum(tuple(out))


class SubsetFlow:
    """A bounded abstract interpreter for local additive updates inside a mask loop."""

    def __init__(self, schema):
        self.schema = schema
        self.layout = Layout.from_schema(schema)
        self.env = {}
        self.root = ""
        self.equations = []
        self.distances = []
        self.updates = {}

    def reset(self, root):
        self.root = root
        self.env.clear()

    def load(self, token):
        if re.fullmatch(r"-?\d{1,16}", token):
            return Sum(((int(token), "", ""),))
        if token.startswith("*"):
            value = self.env.get(token[1:])
            return Element(value.name + "[$i]") if isinstance(value, Array) else None
        return self.env.get(token)

    def operation(self, a, op, b):
        if isinstance(a, Element) and isinstance(b, Element) and a == b and op == "-":
            return Difference(a.name)
        if isinstance(a, Element) and isinstance(b, Sum) and op == "+":
            a, b = b, a
        if isinstance(a, Sum) and a.accumulator and op == "+" and isinstance(b, Element):
            return Sum(((1, b.name, ""),), a.accumulator)
        if not isinstance(a, Sum) or not isinstance(b, Sum):
            return None
        if op == "*":
            return a.mul(b)
        if len(a.terms) + len(b.terms) > 16:
            return None
        sign = 1 if op == "+" else -1
        if op == "+" and a.accumulator and b.terms == ((1, "", ""),):
            return Sum(((1, "#", ""),), a.accumulator)
        return Sum(a.terms + tuple((sign * k, c, p) for k, c, p in b.terms))

    def rhs(self, expr):
        if m := re.fullmatch(r"&?([\w.]+)->(\w+)", expr):
            name, attr = m.groups()
            if name == self.root:
                if attr in self.layout.parameters:
                    return Sum(((1, "", attr),))
                if attr in self.schema.fields and self.schema.fields[attr]["type"] == "array":
                    return Array(attr)
            base = self.load(name)
            if isinstance(base, Array):
                key = base.name + "[$i]." + attr
                if key in self.schema.columns:
                    return Element(key)
        if m := re.search(r"::operator\[\] \(([\w.]+), ", expr):
            return self.load(m[1])
        if "std::popcount<" in expr:
            return Sum(((1, "#", ""),))
        if m := re.fullmatch(r"ABS_EXPR <([\w.]+)>", expr):
            value = self.load(m[1])
            if isinstance(value, Difference):
                return Difference(value.key, True)
        if m := re.fullmatch(r"([\w.-]+) ([+*-]) ([\w.-]+)", expr):
            return self.operation(self.load(m[1]), m[2], self.load(m[3]))
        return self.load(re.sub(r"^\([\w ]+\) ", "", expr))

    def visit(self, line):
        if not self.layout or not self.root:
            return
        comparison = re.match(r"\s*(?:if \(|[\w.]+ = )([\w.-]+) (==|!=|<=|>=|<|>) ([\w.-]+)[);]", line)
        if m := re.match(r"\s*([\w.]+) = (.*);", line):
            name, expr = m.groups()
            if expr == "0" and not name.startswith("_"):
                self.env[name] = Sum((), name)
                return
            value = self.rhs(expr)
            self.env[name] = value
            if (
                isinstance(value, Sum)
                and name == value.accumulator
                and value.terms
                and value.terms[0][1] != "#"
            ):
                self.updates[name] = value.terms[0][1]
        if m := comparison:
            a, b = self.load(m[1]), self.load(m[3])
            op = m[2]
            if isinstance(b, Difference):
                a, b = b, a
                op = {"<": ">", ">": "<", ">=": "<=", "<=": ">="}.get(op, op)
            if isinstance(a, Difference) and a.absolute and isinstance(b, Sum) and len(b.terms) == 1:
                k, c, p = b.terms[0]
                if not c and (not p or k == 1):
                    self.distances.append([a.key, op, p or k])
            if isinstance(a, Sum) and isinstance(b, Sum) and op in ("==", "!="):
                diff = self.operation(a, "-", b)
                if diff and any(key not in ("", "#") for _, key, _ in diff.terms):
                    eq = primitive(diff.terms)
                    if eq and eq not in self.equations:
                        self.equations.append(eq)

    def result(self):
        if not (self.equations or self.distances):
            return {}
        return {"equations": self.equations[:8], "distances": self.distances[:8], "accumulated": self.updates}
