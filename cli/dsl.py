"""Line-oriented input declarations, compiled to the same contract as YAML."""

import ast
import json
import math
import re
from itertools import pairwise

from contract import Failure
from inequalities import Inequalities
from templates import array

NAME = r"[A-Za-z][A-Za-z0-9_]*"
KEYWORDS = """alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t
char32_t class compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield
decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if
inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public
register reinterpret_cast requires return short signed sizeof static static_assert static_cast struct switch template
this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while
xor xor_eq Input Answer Action Record State main solve naive read_input print_answer cin cout vector string std"""
RESERVED = set(KEYWORDS.split())


def embedded(source, path):
    # Skip quoted and raw literals and comments before recognising the marker.
    blocks = []
    i = 0
    while i < len(source):
        if source.startswith("//", i):
            while True:
                end = source.find("\n", i)
                if end < 0:
                    i = len(source)
                    break
                i = end + 1
                if source[end - 1] != "\\":
                    break
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            marker = re.match(r"/\*\s*n2dp\b", source[i : i + 80])
            if marker:
                if end < 0:
                    raise Failure(
                        "InvalidSyntax",
                        f"{path}:{source.count(chr(10), 0, i) + 1}:1: close the n2dp comment",
                    )
                start = i + marker.end()
                blocks.append((source[start:end], source.count("\n", 0, start)))
            i = len(source) if end < 0 else end + 2
        elif source.startswith('R"', i) and (m := re.match(r'R"([^\s()\\]{0,16})\(', source[i : i + 20])):
            close = ")" + m[1] + '"'
            end = source.find(close, i + m.end())
            i = len(source) if end < 0 else end + len(close)
        elif source[i] == "'" and i and source[i - 1].isdigit() and source[i + 1 : i + 2].isdigit():
            i += 1
        elif source[i] in ("'", '"'):
            quote = source[i]
            i += 1
            while i < len(source) and source[i] != quote and source[i] != "\n":
                i += 2 if source[i] == "\\" else 1
            i += 1
        else:
            i += 1
    if len(blocks) > 1:
        raise Failure("AmbiguousSpec", f"{path}:{blocks[1][1] + 1}:1: keep only one n2dp block")
    return blocks[0] if blocks else None


def number(expr, real=False):
    expr = expr.strip()
    if (
        real
        and any(c in expr for c in ".eE")
        and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", expr)
    ):
        value = float(expr)
        if not math.isfinite(value):
            raise ValueError("nonfinite number")
        return value
    if len(expr) > 256 or not re.fullmatch(r"[0-9+*^()\s-]+", expr) or "**" in expr:
        raise ValueError("use +, -, *, ^ and parentheses")

    def read(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = read(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if not isinstance(node, ast.BinOp):
            raise TypeError("invalid constant")
        a, b = read(node.left), read(node.right)
        if isinstance(node.op, ast.Add):
            v = a + b
        elif isinstance(node.op, ast.Sub):
            v = a - b
        elif isinstance(node.op, ast.Mult):
            v = a * b
        elif isinstance(node.op, ast.Pow) and 0 <= b <= 256:
            v = a**b
        else:
            raise ValueError("unsupported expression or exponent")
        if v.bit_length() > 1024:
            raise ValueError("constant too large")
        return v

    return read(ast.parse(expr.replace("^", "**"), mode="eval").body)


def polynomial(expr, resolve):
    """Parse one named integer and constants. Only a final division is allowed."""
    if len(expr) > 256 or "**" in expr or not re.fullmatch(r"[\w+*/^().\s\[\]-]+", expr):
        raise ValueError("invalid bound expression")
    names = set()

    def variable(match):
        key, spec = resolve(match[0])
        if spec["type"] not in ("auto", "int", "int64"):
            raise ValueError("variable bounds require integers")
        names.add(key)
        return "x"

    expr = re.sub(rf"{NAME}(?:\[i\])?(?:\.{NAME})?", variable, expr)
    if len(names) != 1:
        raise ValueError("use one integer variable per bound expression")
    root = ast.parse(expr.replace("^", "**"), mode="eval").body
    divisor = 1
    if isinstance(root, ast.BinOp) and isinstance(root.op, ast.Div):
        divisor = number(ast.unparse(root.right))
        if divisor <= 0:
            raise ValueError("expected a positive divisor")
        root = root.left

    def read(node):
        if isinstance(node, ast.Name) and node.id == "x":
            return 0, 1, 0
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return 0, 0, node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return tuple((-v if isinstance(node.op, ast.USub) else v) for v in read(node.operand))
        if isinstance(node, ast.BinOp):
            a, b, c = read(node.left)
            d, e, f = read(node.right)
            if isinstance(node.op, ast.Add):
                return a + d, b + e, c + f
            if isinstance(node.op, ast.Sub):
                return a - d, b - e, c - f
            if isinstance(node.op, ast.Pow) and not a and (d, e, f) == (0, 0, 2):
                return b * b, 2 * b * c, c * c
            if isinstance(node.op, ast.Mult) and not (a * d or a * e + b * d):
                return a * f + b * e + c * d, b * f + c * e, c * f
        raise ValueError("expected a linear or quadratic bound")

    return names.pop(), (*read(root), divisor)


def output(text):
    if text in ("int", "int64", "bool", "string"):
        return {"type": text}
    if text == "bool yesno":
        return {"type": "bool", "labels": ["No", "Yes"]}
    if m := re.fullmatch(r"bool\s+([\w-]+)\s+([\w-]+)", text):
        return {"type": "bool", "labels": list(m.groups())}
    if m := re.fullmatch(r"mod\s+(.+)", text):
        return {"type": "modular", "modulus": number(m[1])}
    if m := re.fullmatch(r"real\s+abs=(\S+)\s+rel=(\S+)", text):
        return {
            "type": "real",
            "compare": "tolerance",
            "absolute_tolerance": number(m[1], True),
            "relative_tolerance": number(m[2], True),
        }
    if m := re.fullmatch(r"vector\[(2\^)?(\w+)\]\s+(real\s+abs=\S+\s+rel=\S+)(?:\s+line=(space))?", text):
        result = output(m[3])
        result.update(type="real_vector", length=int(m[2]) if m[2].isdigit() else m[2])
        if m[1]:
            result["power_of_two"] = True
        if m[4]:
            result["line"] = m[4]
        return result
    if m := re.fullmatch(r"vector\[(\w+)([+-]\d+)?\](?:\s+mod=(\S+))?(?:\s+line=(space))?", text):
        result = {"type": "vector", "length": int(m[1]) if m[1].isdigit() else m[1]}
        if m[2]:
            result["offset"] = int(m[2])
        if m[3]:
            result["modulus"] = number(m[3])
        if m[4]:
            result["line"] = m[4]
        return result
    if text == "string checker=common_subsequence":
        return {"type": "string", "checker": "common_subsequence"}
    raise ValueError("use @output int64 or specify the complete comparison contract")


def parse(text, path="input.n2dp", offset=0):
    fields = {}
    layout = []
    names = {}
    origin = {}
    dependencies = []
    words = {}
    pending_small = []
    oracle = {"small": {}}
    out = None
    restricted = False
    cases = None
    line = 1
    column = 1

    def fail(kind, message):
        raise Failure(kind, f"{path}:{line}:{column}: {message}")

    def name_ok(key, scope):
        if not re.fullmatch(NAME, key) or key in RESERVED or "__" in key or key.startswith("Record_"):
            fail("InvalidSyntax", f"choose another C++ identifier for {key}")
        if key in scope:
            fail("DuplicateField", f"duplicate {key}")

    def length(key):
        if key not in fields or fields[key]["type"] not in ("auto", "int", "int64"):
            fail("UnknownName", f"declare integer {key} before using it as a length")
        return key

    def resolve(key):
        key = key.strip()
        if "[i]" in key:
            ref, spec = resolve(key.replace("[i]", "", 1))
            if "[*]" not in ref or key != ref.replace("[*]", "[i]"):
                fail("InvalidBounds", f"expected an array at {key}")
            return ref, spec
        if key in names:
            return names[key]
        choices = [value for attr, value in names.items() if attr.endswith("." + key)]
        if len(choices) != 1:
            fail("UnknownName", f"unknown or ambiguous {key}, use a qualified field name")
        return choices[0]

    def register(key, ref, spec):
        names[key] = (ref, spec)
        origin[ref] = (line, column)

    def declare(key, spec):
        name_ok(key, fields)
        fields[key] = spec
        register(key, key, spec)

    def limit(spec, side, value):
        if spec["type"] not in ("auto", "int", "int64", "real"):
            fail("InvalidBounds", "expected a numeric field")
        spec[side] = (max if side == "min" else min)(value, spec.get(side, value))
        if "min" in spec and "max" in spec and spec["min"] > spec["max"]:
            fail("InvalidBounds", "empty range")

    def inequality(left, right):
        # Preserve literal bounds on real numbers and len(S).
        for literal, field, side in ((left, right, "min"), (right, left, "max")):
            if re.fullmatch(r"[0-9+*^().\sEe-]+", literal) and re.search(r"\d", literal):
                try:
                    value = number(literal, True)
                except ValueError:
                    continue
                _, spec = resolve(field)
                if type(value) is float and spec["type"] != "real":
                    fail("InvalidBounds", "integer bounds must be integral")
                limit(spec, side, value)
                return
        x, (p, q, r, s) = polynomial(left, resolve)
        y, (a, b, c, d) = polynomial(right, resolve)
        if (p, q, s) != (0, 1, 1) or x == cases or y == cases:
            fail(
                "InvalidBounds",
                "use an integer field, optionally with an offset, on the left",
            )
        rule = {"kind": "bound", "left": x, "right": y}
        if (a, b, c - r * d, d) != (0, 1, 0, 1):
            rule["coeff"] = [a, b, c - r * d, d]
        dependencies.append(rule)

    for line, raw in enumerate(text.splitlines(), 1 + offset):
        column = len(raw) - len(raw.lstrip()) + 1
        s = re.sub(
            r'"(?:[^"\\]|\\.)*"|#.*',
            lambda m: "" if m[0].startswith("#") else m[0],
            raw,
        ).strip()
        if not s:
            continue
        try:
            if s.startswith("@cases "):
                if fields or cases:
                    fail("InvalidSyntax", "put @cases T first")
                cases = s[7:].strip()
                name_ok(cases, fields)
                register(cases, cases, {"type": "int"})
                continue
            if s.startswith(("@", "distinct(")) or "<=" in s or " in " in s:
                restricted = True
            if s.startswith("@output "):
                if out:
                    fail("InvalidSyntax", "duplicate output")
                out = output(s[8:].strip())
            elif s == "@oracle step":
                oracle["function"] = "step"
            elif m := re.fullmatch(r"@timeout\s+(\d+)(ms|s)", s):
                oracle["per_case_timeout_ms"] = int(m[1]) * (1 if m[2] == "ms" else 1000)
            elif m := re.fullmatch(r"@small\s+(\S+)\s*(?:<=\s*(.+)|in\s+(.+)\.\.(.+))", s):
                ref, spec = resolve(m[1])
                pending_small.append(
                    (
                        ref,
                        spec,
                        None if m[2] else number(m[3]),
                        number(m[2] or m[4]),
                        line,
                        column,
                    )
                )
            elif m := re.fullmatch(
                r"@exists\s+(\w+)\s*:\s*permutation\[(\w+)\]\s+where\s+"
                r"\1\[(\w+)\.(\w+)\]\s*([-+^])\s*\1\[\3\.(\w+)\]\s*=\s*\3\.(\w+)",
                s,
            ):
                name_ok(m[1], fields)
                dependencies.append(
                    {
                        "kind": "witness",
                        "size": length(m[2]),
                        "array": m[3],
                        "left": m[4],
                        "op": m[5],
                        "right": m[6],
                        "value": m[7],
                    }
                )
            elif m := re.fullmatch(r"distinct\((\w+)\.(\w+),\s*\1\.(\w+)\)", s):
                rule = next(
                    (d for d in dependencies if d["kind"] == "witness" and d["array"] == m[1]),
                    None,
                )
                if rule is None or {m[2], m[3]} != {rule["left"], rule["right"]}:
                    fail(
                        "InvalidSyntax",
                        "place distinct on both endpoints after the permutation equation",
                    )
                rule["distinct"] = True
            elif m := re.fullmatch(r"tree\((\w+)\.(\w+),\s*\1\.(\w+)\)", s):
                dependencies.append({"kind": "edge_tree", "array": m[1], "left": m[2], "right": m[3]})
            elif m := re.fullmatch(r"distinct\((\w+)\)", s):
                dependencies.append({"kind": "distinct", "array": m[1]})
            elif m := re.fullmatch(r"(\w+)\[i\]\s*<=\s*(\w+)\[i\]", s):
                dependencies.append({"kind": "le", "left": m[1], "right": m[2]})
            elif m := re.fullmatch(r"sum\(len\((\w+)\)\)\s*<=\s*(.+)", s):
                if m[1] not in words:
                    fail("UnknownName", "expected an array of strings")
                fields[m[1]]["element"]["total"] = number(m[2])
            elif m := re.fullmatch(r"sum\(([^()]+)\)\s*=\s*(\w+)", s):
                terms = [resolve(key)[0].partition("[*].") for key in m[1].split("+")]
                if len({t[0] for t in terms}) != 1 or not all(t[1] for t in terms):
                    fail(
                        "InvalidSyntax",
                        "use columns from one record array, e.g. sum(items.a + items.b) = M",
                    )
                dependencies.append(
                    {
                        "kind": "column_sum",
                        "array": terms[0][0],
                        "members": [t[2] for t in terms],
                        "target": length(m[2]),
                    }
                )
            elif m := re.fullmatch(r"sum\((\w+\.\w+)\)\s*<=\s*(.+)", s):
                key, sep, member = resolve(m[1])[0].partition("[*].")
                if not sep:
                    fail("InvalidBounds", "expected a record column")
                dependencies.append(
                    {
                        "kind": "column_cap",
                        "array": key,
                        "members": [member],
                        "max": number(m[2]),
                    }
                )
            elif m := re.fullmatch(r"([a-zA-Z]\w*)\s*\*\s*([a-zA-Z]\w*)\s*<=\s*(.+)", s):
                dependencies.append(
                    {
                        "kind": "product_bound",
                        "terms": [length(m[1]), length(m[2])],
                        "max": number(m[3]),
                    }
                )
            elif m := re.fullmatch(r"sum\((\w+)\)\s*<=\s*(.+)", s):
                dependencies.append({"kind": "sum", "field": m[1], "max": number(m[2])})
            elif m := re.fullmatch(r"([A-Za-z]\w*(?:\s*\+\s*[A-Za-z]\w*)+)\s*<=\s*(.+)", s):
                terms = [resolve(key)[0] for key in m[1].split("+")]
                dependencies.append({"kind": "sum_bound", "terms": terms, "max": number(m[2])})
            elif m := re.fullmatch(r"(\S+)\s+in\s+(.+)", s):
                _, spec = resolve(m[1])
                alphabet = json.loads(m[2])
                if spec["type"] not in ("string", "word") or not isinstance(alphabet, str) or not alphabet:
                    fail("InvalidBounds", "expected a nonempty alphabet")
                spec["alphabet"] = "".join(
                    dict.fromkeys(c for c in alphabet if c in spec.get("alphabet", alphabet))
                )
            elif "<=" in s:
                parts = [part.strip().split(",") for part in s.split("<=")]
                for first, second in pairwise(parts):
                    for left in first:
                        for right in second:
                            inequality(left.strip(), right.strip())
            elif restricted:
                fail(
                    "InvalidSyntax",
                    "put declarations before constraints, check the directive",
                )
            elif m := re.fullmatch(r"(\w+)\[(\w+)([+-]\d+)?\]\s*:\s*\(([^()]+)\)", s):
                key, n = m[1], length(m[2])
                name_ok(key, fields)
                members = {}
                refs = []
                for attr in m[4].split():
                    name, _, typ = attr.partition(":")
                    name_ok(name, members)
                    if typ not in ("", "int", "int64", "real"):
                        fail("UnsupportedSchemaFeature", f"record member type {typ}")
                    members[name] = {"type": typ or "auto"}
                    register(key + "." + name, key + "[*]." + name, members[name])
                    refs.append(key + "[$i]." + name)
                if not members:
                    fail("InvalidSyntax", "empty record")
                fields[key] = array(n, {"type": "record", "fields": members})
                if m[3]:
                    fields[key]["offset"] = int(m[3])
                layout.append({"repeat": n, "read": refs})
            elif m := re.fullmatch(r"(\w+)\s*:\s*(\w+)\s*\[([^\]]+)\]", s):
                key, kind = m[1], m[2]
                name_ok(key, fields)
                args = [x.strip() for x in m[3].split(",")]
                base = 1
                if args[-1] in ("base=0", "base=1") and kind in (
                    "tree",
                    "dag",
                    "permutation",
                ):
                    base = int(args.pop()[-1])
                if len(args) != (2 if kind in ("grid", "dag") else 1):
                    fail("InvalidSyntax", f"wrong dimensions for {key}")
                n = length(args[0])
                if kind in ("tree", "dag"):
                    spec = {"type": kind, "vertices": n, "base": base}
                    if kind == "dag":
                        spec["edges"] = length(args[1])
                    fields[key] = spec
                    layout.append({"read": [key]})
                elif kind == "strings":
                    elem = {"type": "word"}
                    fields[key] = array(n, elem)
                    words[key] = {"type": "int"}
                    register("len(" + key + ")", "len(" + key + ")", words[key])
                    register(key, key + "[*]", elem)
                    layout.append({"repeat": n, "read": [key + "[$i]"]})
                elif kind == "string":
                    declare(key, {"type": "string", "length": n})
                    layout.append({"read": [key]})
                elif kind in ("int", "int64", "real", "grid", "permutation"):
                    if kind == "grid":
                        elem = {"type": "string", "length": length(args[1])}
                    elif kind == "permutation":
                        elem = {"type": "int"}
                        dependencies.append({"kind": "permutation", "array": key, "base": base})
                    else:
                        elem = {"type": kind}
                    fields[key] = array(n, elem)
                    register(key, key + "[*]", elem)
                    layout.append({"repeat": n, "read": [key + "[$i]"]})
                else:
                    fail("UnsupportedSchemaFeature", f"unknown collection {kind}")
            elif m := re.fullmatch(r"(\w+)\[(2\^)?(\w+)([+-]\d+)?\]", s):
                key, n = m[1], length(m[3])
                name_ok(key, fields)
                fields[key] = array(n, {"type": "auto"})
                if m[2]:
                    fields[key]["power_of_two"] = True
                if m[4]:
                    fields[key]["offset"] = int(m[4])
                register(key, key + "[*]", fields[key]["element"])
                layout.append({"repeat": n, "read": [key + "[$i]"]})
            elif m := re.fullmatch(r"(\w+)\s*:\s*string", s):
                key = m[1]
                n = "n2dpLength_" + key
                declare(n, {"type": "auto"})
                names["len(" + key + ")"] = names.pop(n)
                declare(key, {"type": "string", "length": n, "implicit_length": True})
                layout.append({"read": [key]})
            else:
                keys = []
                for part in re.sub(r"\s*:\s*", ":", s).split():
                    key, _, typ = part.partition(":")
                    if typ not in ("", "int", "int64", "real"):
                        fail("InvalidSyntax", f"unknown type {typ}")
                    declare(key, {"type": typ or "auto"})
                    keys.append(key)
                layout.append({"read": keys})
        except (ValueError, SyntaxError, OverflowError, TypeError) as error:
            fail("InvalidSyntax", str(error))
    if not fields:
        fail("InvalidSyntax", "declare input fields")
    if any(rule["kind"] in ("bound", "sum_bound", "product_bound") for rule in dependencies):
        specs = dict(names.values())
        try:
            ranges = Inequalities(dependencies, specs, fields).narrow({})
        except Failure as error:
            fail("InvalidBounds", str(error))
        if ranges is None:
            fail("InvalidBounds", "infeasible dependent bounds")
        for ref, (lo, hi) in ranges.items():
            if lo is None or hi is None:
                fail("MissingBounds", f"add lower and upper bounds for {ref}")
            specs[ref].update(min=lo, max=hi)
    for ref, spec, lo, hi, line, column in pending_small:
        if "min" not in spec or "max" not in spec:
            fail("MissingBounds", "place @small after full bounds")
        if lo is None:
            lo = spec["min"]
        if not spec["min"] <= lo <= hi <= spec["max"]:
            fail("InvalidBounds", f"@small outside {ref}")
        old = oracle["small"].get(ref, [lo, hi])
        oracle["small"][ref] = [max(old[0], lo), min(old[1], hi)]
    for rule in dependencies:
        if rule["kind"] == "permutation":
            spec = fields[rule["array"]]
            if "max" not in fields[spec["length"]]:
                fail("MissingBounds", "declare permutation length bounds")
            base = rule["base"]
            spec["element"].update(min=base, max=fields[spec["length"]]["max"] + base - 1)
    for ref, spec in names.values():
        line, column = origin[ref]
        if spec["type"] in ("string", "word"):
            if not spec.get("alphabet"):
                fail("MissingBounds", f'add {ref} in "..."')
            continue
        if "min" not in spec or "max" not in spec:
            fail("MissingBounds", f"add lower and upper bounds for {ref}")
        if spec["type"] == "real":
            continue
        if spec["type"] == "auto":
            spec["type"] = "int" if -(2**31) <= spec["min"] <= spec["max"] < 2**31 else "int64"
        bits = 31 if spec["type"] == "int" else 63
        if not -(2**bits) <= spec["min"] <= spec["max"] < 2**bits:
            fail("TypeOverflow", f"range for {ref} does not fit {spec['type']}")
    for key, width in words.items():
        spec = fields[key]["element"]
        spec.update(min_size=width["min"], max_size=width["max"])
        limited = oracle["small"].pop("len(" + key + ")", None)
        if limited is not None:
            spec["small_size"] = limited
    result = {"version": 1, "fields": fields, "input": layout, "oracle": oracle}
    if out:
        result["output"] = out
    if dependencies:
        result["constraints"] = dependencies
    if cases:
        result["cases"] = {"name": cases, **names[cases][1]}
    return result
