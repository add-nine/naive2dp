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
    if m := re.fullmatch(r"vector\[count\((\w+)\.(\w+),\s*(-?\d+)\)\](?:\s+mod=(\d+))?", text):
        out = {"type": "vector", "filter": {"array": m[1], "field": m[2], "value": int(m[3])}}
        if m[4]:
            out["modulus"] = number(m[4])
        return out
    if m := re.fullmatch(
        r"permutation\[(\w+)\]\s+score=(\w+)\s+([A-Za-z0-9_-]+)(?:\s+([A-Za-z0-9_-]+))?", text
    ):
        return {
            "type": "vector",
            "length": m[1],
            "line": "space",
            "scored_permutation": True,
            "score_target": m[2],
            "failure": m[3],
            "success": m[4] or "",
        }
    if m := re.fullmatch(r"permutation\[([A-Za-z_]\w*)\]\s+score", text):
        return {"type": "vector", "length": m[1], "line": "space", "scored_permutation": True}
    if m := re.fullmatch(r"mod(?:=|\s+)([A-Za-z_]\w*)", text):
        return {"type": "int64", "modulus_field": m[1]}
    if m := re.fullmatch(r"rows\[(\w+),\s*(\d+)\.\.(\d+)\]", text):
        return {"type": "rows", "height": m[1], "min_width": int(m[2]), "width": int(m[3])}
    if m := re.fullmatch(r"rows\[(\w+),\s*(\w+)\]", text):
        return {"type": "rows", "height": m[1], "width": int(m[2]) if m[2].isdigit() else m[2]}
    if m := re.fullmatch(r"rows\[(\w+)\](?:\s+(count))?", text):
        return {"type": "rows", "width": int(m[1]) if m[1].isdigit() else m[1], "count": bool(m[2])}
    if m := re.fullmatch(r"mod\s+(\S+)\s+missing=(-\d+)\s+label=([A-Za-z_][A-Za-z0-9_-]*)", text):
        return {"type": "modular", "modulus": number(m[1]), "missing": int(m[2]), "missing_label": m[3]}
    if m := re.fullmatch(r"mod\s+(\S+)\s+missing=(-\d+)", text):
        return {"type": "modular", "modulus": number(m[1]), "missing": int(m[2])}
    if m := re.fullmatch(r"vector\[(\w+)-(\w+)\+1\](?:\s+line=(space))?", text):
        result = {"type": "vector", "length": m[1], "start": m[2]}
        if m[3]:
            result["line"] = m[3]
        return result
    if m := re.fullmatch(r"(int|int64)\s+missing=(-?\d+)\s+label=([A-Za-z_][A-Za-z0-9_-]*)", text):
        return {"type": m[1], "missing": int(m[2]), "missing_label": m[3]}
    if text == "text any":
        return {"type": "text", "any_witness": True}
    if text == "string empty":
        return {"type": "string", "empty": True}
    if text in ("int", "int64", "bool", "string", "text"):
        return {"type": text}
    if m := re.fullmatch(r"indices\[(\w+)\]", text):
        return {"type": "indices", "length": m[1]}
    if m := re.fullmatch(r"vector\[(\w+)/(\w+)\](?:\s+line=(space))?", text):
        result = {"type": "vector", "length": m[1], "divisor": m[2]}
        if m[3]:
            result["line"] = m[3]
        return result
    if m := re.fullmatch(r"vector\[(\w+)\]\s+yesno", text):
        return {"type": "vector", "length": int(m[1]) if m[1].isdigit() else m[1], "labels": ["No", "Yes"]}
    if m := re.fullmatch(r"vector\[(\w+)\]\s+bool\s+([\w-]+)\s+([\w-]+)", text):
        return {"type": "vector", "length": int(m[1]) if m[1].isdigit() else m[1], "labels": [m[2], m[3]]}
    if text in ("bool yesno", "string yesno"):
        return {"type": text.split()[0], "labels": ["No", "Yes"]}
    if m := re.fullmatch(r"(bool|string)\s+([\w-]+)\s+([\w-]+)", text):
        return {"type": m[1], "labels": [m[2], m[3]]}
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
    if m := re.fullmatch(r"vector\[([3-9])\^(\w+)\](?:\s+line=(space))?", text):
        return {"type": "vector", "length": m[2], "power_base": int(m[1]), **({"line": m[3]} if m[3] else {})}
    if m := re.fullmatch(r"vector\[2\^(\w+)(-1)?\](?:\s+line=(space))?", text):
        return {
            "type": "vector",
            "length": m[1],
            "power_of_two": True,
            "offset": -1 if m[2] else 0,
            **({"line": m[3]} if m[3] else {}),
        }
    if m := re.fullmatch(
        rf"vector\[choose\(({NAME})([+-]\d+)?,\s*2\)([+-]\d+)?\](\s+mod=\S+(?:\s+line=space)?)", text
    ):
        result = output(f"vector[{m[1]}]{m[4]}")
        result["pair_shift"] = int(m[2] or 0)
        result["offset"] = int(m[3] or 0)
        return result
    if m := re.fullmatch(
        rf"vector\[([1-9]\d*)\s*\*\s*({NAME})([+-]\d+)?\]((?:\s+mod=\S+)?(?:\s+line=space)?)", text
    ):
        result = output(f"vector[{m[2]}{m[3] or ''}]{m[4]}")
        result["scale"] = int(m[1])
        return result
    if m := re.fullmatch(r"vector\[(\w+)([+-]\d+)?\](?:\s+mod=(\S+))?(?:\s+line=(space|head))?", text):
        result = {"type": "vector", "length": int(m[1]) if m[1].isdigit() else m[1]}
        if m[2]:
            result["offset"] = int(m[2])
        if m[3]:
            if m[3].isidentifier():
                result["modulus_field"] = m[3]
            else:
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
    groups = {}
    matrices = {}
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
        if key.endswith("[i][j]") and key[:-6] in matrices:
            key = key[:-6]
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
        if re.fullmatch(r"len\(\w+\)", left) and re.fullmatch(r"len\(\w+\)", right):
            a, b = resolve(left)[0], resolve(right)[0]
            if a not in fields or b not in fields:
                fail("InvalidBounds", "expected implicit string lengths")
            dependencies.append({"kind": "bound", "left": a, "right": b})
            return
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
        if m := re.fullmatch(r"([a-zA-Z_]\w*)\s*\+\s*([a-zA-Z_]\w*)\s*([+-]\s*\d+)?", right):
            a, b = length(m[1]), length(m[2])
            if "max" not in fields[a] or "max" not in fields[b]:
                fail("MissingBounds", "declare both upper bounds first")
            k = length(left)
            offset = int((m[3] or "0").replace(" ", ""))
            limit(fields[k], "max", fields[a]["max"] + fields[b]["max"] + offset)
            dependencies.append({"kind": "sum_upper", "left": k, "terms": [a, b], "offset": offset})
            return
        if power := re.fullmatch(r"(10|[2-9])\^(\w+)([+-]\d+)?", right.replace(" ", "")):
            x = resolve(left)[0]
            y = resolve(power[2])[0]
            if x == cases or y == cases:
                fail("InvalidBounds", "the case count cannot be an exponent")
            dependencies.append(
                {
                    "kind": "bound",
                    "left": x,
                    "right": y,
                    "coeff": [0, 0, int(power[3] or 0), 1],
                    "base": int(power[1]),
                }
            )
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
            if (
                s.startswith(
                    (
                        "@",
                        "permutation(",
                        "fifo(",
                        "disjoint(",
                        "cover(",
                        "same_multiset(",
                        "surjective(",
                        "symmetric(",
                        "simple(",
                        "connected(",
                        "noncollinear(",
                        "distinct(",
                        "count(",
                        "gcd(",
                        "prime(",
                        "balance(",
                        "ballot(",
                        "walk(",
                        "superincreasing(",
                        "increasing(",
                    )
                )
                or "!=" in s
                or "<=" in s
                or " in " in s
                or re.match(r"\w+\[[^]]+\]\s*=", s)
            ):
                restricted = True
            if s.startswith("@output "):
                if out:
                    fail("InvalidSyntax", "duplicate output")
                out = output(s[8:].strip())
            elif m := re.fullmatch(r'(\w+)\[\s*(\d+)\s*\]\s*=\s*(".*")', s):
                dependencies.append(
                    {"kind": "letter", "array": m[1], "index": int(m[2]), "letter": json.loads(m[3])}
                )
            elif m := re.fullmatch(r'(\w+)\[\s*(\w+)\s*,\s*(\w+)\s*\]\s*=\s*(".*")', s):
                dependencies.append(
                    {"kind": "cell", "array": m[1], "row": m[2], "col": m[3], "letter": json.loads(m[4])}
                )
            elif m := re.fullmatch(r'(\w+)\[([\w.,\s]+)\]\s*!=\s*(".*")', s):
                cells = [item.strip().split(".") for item in m[2].split(",")]
                if len(cells) not in (2, 3) or any(len(c) != 2 or c[0] != cells[0][0] for c in cells):
                    fail("InvalidSyntax", "use coordinates from a single record array")
                dependencies.append(
                    {
                        "kind": "query_cells",
                        "array": m[1],
                        "queries": cells[0][0],
                        "coords": [c[1] for c in cells],
                        "exclude": json.loads(m[3]),
                    }
                )
            elif m := re.fullmatch(r"gcd\((\w+)\)\s*=\s*(.+)", s):
                dependencies.append({"kind": "gcd", "array": m[1], "value": number(m[2])})
            elif m := re.fullmatch(r"ballot\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)", s):
                dependencies.append({"kind": "ballot", "array": m[1], "up": m[2], "down": m[3]})
            elif m := re.fullmatch(r"prime\((\w+)\)", s):
                dependencies.append({"kind": "prime", "field": m[1]})
            elif m := re.fullmatch(r"count\(\s*(\w+(?:\.\w+)?)\s*,\s*(-?\d+)\s*\)\s*<=\s*(.+)", s):
                key, _, member = m[1].partition(".")
                dependencies.append(
                    {
                        "kind": "occurrence_cap",
                        "array": key,
                        "member": member,
                        "value": int(m[2]),
                        "max": number(m[3]),
                    }
                )
            elif m := re.fullmatch(
                r'1\s*<=\s*count\(\s*(\w+)\s*,\s*(".*?")\s*\)\s*=\s*count\(\s*\1\s*,\s*(".*")\s*\)', s
            ):
                dependencies.append(
                    {"kind": "equal_counts", "array": m[1], "letters": [json.loads(m[2]), json.loads(m[3])]}
                )
            elif m := re.fullmatch(r'count\(\s*(\w+)\s*,\s*(".*")\s*\)\s*(=|<=)\s*(.+)', s):
                ratio = re.fullmatch(r"ceil\(\s*(\w+)\s*/\s*([1-9]\d*)\s*\)", m[4])
                if ratio and (m[3] != "<=" or ratio[1] not in fields):
                    fail("InvalidBounds", "use count(S, letter) <= ceil(N/d) with the word length N")
                axis = ratio[1] if ratio else m[4] if m[4] in fields else None
                extent = 1 if axis else number(m[4])
                dependencies.append(
                    {
                        "kind": "frequency",
                        **({"axis": axis} if axis else {}),
                        **({"divisor": number(ratio[2])} if ratio else {}),
                        "array": m[1],
                        "letter": json.loads(m[2]),
                        "min": extent if m[3] == "=" else 0,
                        "max": extent,
                    }
                )
            elif m := re.fullmatch(
                r'balance\(\s*([\w.]+)\s*,\s*([\w.]+)\s*,\s*(".*")\s*,\s*(".*")\s*\)\s*>=\s*0', s
            ):
                a, _, op = resolve(m[1])[0].partition("[*].")
                b, _, val = resolve(m[2])[0].partition("[*].")
                if not op or not val or a != b:
                    fail("InvalidBounds", "balance needs two columns in the same record")
                dependencies.append(
                    {
                        "kind": "balance",
                        "array": a,
                        "op": op,
                        "key": val,
                        "add": json.loads(m[3]),
                        "remove": json.loads(m[4]),
                    }
                )
            elif m := re.fullmatch(r"walk\((\w+)\.(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+)\)", s):
                dependencies.append(
                    {
                        "kind": "walk",
                        "array": m[1],
                        "move": m[2],
                        "start": [m[3], m[4]],
                        "shape": [m[5], m[6]],
                    }
                )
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
            elif m := re.fullmatch(r"increasing\(\s*(\w+)(?:\.(\w+))?\s*\)", s):
                dependencies.append({"kind": "increasing", "array": m[1], "member": m[2] or ""})
            elif m := re.fullmatch(r"superincreasing\(\s*(\w+)(?:\.(\w+))?\s*\)", s):
                dependencies.append({"kind": "superincreasing", "array": m[1], "member": m[2] or ""})
            elif m := re.fullmatch(r"noncollinear\((\w+)\.(\w+),\s*\1\.(\w+)\)", s):
                dependencies.append({"kind": "noncollinear", "array": m[1], "x": m[2], "y": m[3]})
            elif m := re.fullmatch(r"cover\((\w+)\.(\w+),\s*\1\.(\w+),\s*(\w+)\)", s):
                dependencies.append(
                    {
                        "kind": "cover",
                        "array": m[1],
                        "left": m[2],
                        "right": m[3],
                        "size": length(m[4]),
                        "distinct": False,
                    }
                )
            elif m := re.fullmatch(r"distinct\((\w+)\.(\w+),\s*\1\.(\w+)\)", s):
                rule = next(
                    (d for d in dependencies if d["kind"] in ("witness", "cover") and d["array"] == m[1]),
                    None,
                )
                if rule is None or {m[2], m[3]} != {rule["left"], rule["right"]}:
                    fail(
                        "InvalidSyntax",
                        "place distinct on both endpoints after the permutation equation or cover",
                    )
                rule["distinct"] = True
            elif m := re.fullmatch(r"permutation\((\w+(?:\s*,\s*\w+)+)\)", s):
                entries = [v.strip() for v in m[1].split(",")]
                dependencies.append({"kind": "joint_permutation", "arrays": entries, "fixed": []})
            elif m := re.fullmatch(r"(\w+)\[(\d+)\]\s*=\s*(\d+)", s):
                owner = next(
                    (t for t in dependencies if t["kind"] == "joint_permutation" and m[1] in t["arrays"]),
                    None,
                )
                if not owner:
                    fail("InvalidBounds", "declare the joint permutation before fixing its entries")
                owner["fixed"].append([m[1], int(m[2]), int(m[3])])
            elif m := re.fullmatch(r"permutation\((\w+)\.(\w+)\)", s):
                if m[2] not in fields.get(m[1], {}).get("element", {}).get("fields", {}):
                    fail("UnknownName", "expected a record column")
                rule = next(
                    (r for r in dependencies if r["kind"] == "permutation_columns" and r["array"] == m[1]),
                    None,
                )
                if rule is None:
                    rule = {"kind": "permutation_columns", "array": m[1], "members": []}
                    dependencies.append(rule)
                rule["members"].append(m[2])
            elif m := re.fullmatch(r"disjoint\((\w+)\.(\w+),\s*\1\.(\w+)\)", s):
                dependencies.append({"kind": "intervals", "array": m[1], "first": m[2], "second": m[3]})
            elif m := re.fullmatch(r"(permutation|fifo)\((\w+)\.(\w+),\s*\2\.(\w+)\)", s):
                dependencies.append(
                    {
                        "kind": "endpoints",
                        "array": m[2],
                        "first": m[3],
                        "second": m[4],
                        "ordered": m[1] == "fifo",
                    }
                )
            elif m := re.fullmatch(r"tree\((\w+)\.(\w+),\s*\1\.(\w+)\)", s):
                dependencies.append({"kind": "edge_tree", "array": m[1], "left": m[2], "right": m[3]})
            elif m := re.fullmatch(r"distinct\((\w+)\.(\w+)\)", s):
                dependencies.append({"kind": "distinct", "array": m[1], "member": m[2]})
            elif m := re.fullmatch(r"distinct\(\s*((?:\w+|-?\d+)(?:\s*,\s*(?:\w+|-?\d+))+)\s*\)", s):
                items = [t.strip() for t in m[1].split(",")]
                dependencies.append(
                    {
                        "kind": "disjoint",
                        "fields": [t for t in items if not t.lstrip("-").isdigit()],
                        "exclude": [int(t) for t in items if t.lstrip("-").isdigit()],
                    }
                )
            elif m := re.fullmatch(r"distinct\((\w+)\)", s):
                elem = fields.get(m[1], {}).get("element", {})
                dependencies.append(
                    {"kind": "distinct_words" if elem.get("type") == "string" else "distinct", "array": m[1]}
                )
            elif m := re.fullmatch(r"(\w+)\[i\]\s*<=\s*(\w+)\[i\]", s):
                dependencies.append({"kind": "le", "left": m[1], "right": m[2]})
            elif m := re.fullmatch(r"sum\(len\((\w+)\)\)\s*<=\s*(.+)", s):
                if fields.get(m[1], {}).get("type") == "string" or "pair_shift" in fields.get(m[1], {}):
                    dependencies.append({"kind": "string_total", "field": m[1], "max": number(m[2])})
                    continue
                if m[1] not in fields or m[1] not in words or fields[m[1]]["element"]["type"] != "word":
                    fail("UnknownName", "expected an array of strings")
                fields[m[1]]["element"]["total"] = number(m[2])
            elif m := re.fullmatch(r"sum\((\w+)\)\s*=\s*(\w+)\s*([+-])\s*(\d+)", s):
                dependencies.append(
                    {
                        "kind": "size_sum",
                        "array": m[1],
                        "members": [""],
                        "target": length(m[2]),
                        "offset": int(m[3] + m[4]),
                    }
                )
            elif m := re.fullmatch(r"sum\((\w+)\)\s*=\s*(\d+)", s):
                dependencies.append(
                    {"kind": "constant_sum", "array": m[1], "members": [""], "max": number(m[2])}
                )
            elif m := re.fullmatch(r"sum\((\w+)\)\s*=\s*(\w+)", s):
                dependencies.append(
                    {"kind": "column_sum", "array": m[1], "members": [""], "target": length(m[2])}
                )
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
                        "kind": "column_limit" if m[2] in fields else "column_cap",
                        "array": key,
                        "members": [member],
                        **({"target": length(m[2])} if m[2] in fields else {"max": number(m[2])}),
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
            elif m := re.fullmatch(r"sum\(\s*(\w+)\s*\*\s*(\w+)\s*\)\s*<=\s*(.+)", s):
                terms = [length(m[1]), length(m[2])]
                area_limit = number(m[3])
                dependencies.append({"kind": "total_product", "terms": terms, "max": area_limit})
                if terms[0] != terms[1]:
                    dependencies.append({"kind": "product_bound", "terms": terms, "max": area_limit})
            elif m := re.fullmatch(r"sum\((\w+)\)\s*<=\s*(.+)", s):
                if fields.get(m[1], {}).get("type") == "array":
                    dependencies.append(
                        {"kind": "column_cap", "array": m[1], "members": [""], "max": number(m[2])}
                    )
                else:
                    dependencies.append({"kind": "sum", "field": m[1], "max": number(m[2])})
            elif m := re.fullmatch(r"([A-Za-z]\w*(?:\s*\+\s*[A-Za-z]\w*)+)\s*<=\s*(.+)", s):
                terms = [resolve(key)[0] for key in m[1].split("+")]
                dependencies.append({"kind": "sum_bound", "terms": terms, "max": number(m[2])})
            elif m := re.fullmatch(r"(\S+)\s+in\s+(.+)", s):
                _, spec = resolve(m[1])
                alphabet = json.loads(m[2])
                if (
                    spec["type"] not in ("string", "word", "char", "group")
                    or not isinstance(alphabet, str)
                    or not alphabet
                ):
                    fail("InvalidBounds", "expected a nonempty alphabet")
                spec["alphabet"] = "".join(
                    dict.fromkeys(c for c in alphabet if c in spec.get("alphabet", alphabet))
                )
            elif m := re.fullmatch(r"same_multiset\((\w+),\s*(\w+)\)", s):
                dependencies.append({"kind": "same_multiset", "left": m[1], "right": m[2]})
            elif m := re.fullmatch(r"surjective\((\w+),\s*(\w+)\)", s):
                dependencies.append({"kind": "surjective", "array": m[1], "size": m[2]})
            elif m := re.fullmatch(r"symmetric\((\w+),\s*(-?\d+)\)", s):
                dependencies.append({"kind": "symmetric", "array": m[1], "diagonal": number(m[2])})
            elif m := re.fullmatch(r"simple\((\w+)\.(\w+),\s*\1\.(\w+),\s*(\w+)\)", s):
                dependencies.append({"kind": "simple", "array": m[1], "ends": [m[2], m[3]], "vertices": m[4]})
            elif m := re.fullmatch(r"connected\((\w+)\.(\w+),\s*\1\.(\w+),\s*(\w+)\)", s):
                dependencies.append(
                    {"kind": "connected", "array": m[1], "ends": [m[2], m[3]], "vertices": m[4]}
                )
            elif m := re.fullmatch(r"(\w+)\.(\w+)\s*!=\s*\1\.(\w+)", s):
                dependencies.append({"kind": "unequal", "array": m[1], "left": m[2], "right": m[3]})
            elif "i" not in fields and (
                m := re.fullmatch(r"(?:(.+?)\s*<=\s*)?(\w+)\[i\]\s*(<=|<)\s*i\s*([+-]\s*\d+)?", s)
            ):
                key = m[2]
                spec = fields.get(key, {})
                if spec.get("type") != "array" or spec.keys() - {"type", "length", "element"}:
                    fail("InvalidBounds", "an index bound needs an ordinary integer array")
                if m[1]:
                    inequality(m[1].strip(), key)
                offset = int((m[4] or "0").replace(" ", "")) - (m[3] == "<")
                inequality(key, spec["length"] + (f"{offset:+d}" if offset else ""))
                dependencies.append({"kind": "index_upper", "array": key, "offset": offset})
            elif m := re.fullmatch(r"1\s*<=\s*(\w+)\s*<=\s*sum\(choose\(len\((\w+)\)\s*\+\s*1,\s*2\)\)", s):
                key, words_key = m.groups()
                spec = fields.get(key, {}).get("element", {})
                if spec.get("type") not in ("auto", "int64") or "min" in spec or "max" in spec:
                    fail("InvalidBounds", "use an unbounded array of ranks")
                spec.update(min=1, max=2**63 - 1)
                dependencies.append({"kind": "substring_bound", "array": key, "words": words_key})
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
            elif m := re.fullmatch(r"(\w+)\[((?:2\^)?\w+)([+-]\d+)?\]\s*:\s*\(([^()]+)\)", s):
                power = m[2].startswith("2^")
                key, n = m[1], length(m[2].removeprefix("2^"))
                name_ok(key, fields)
                members = {}
                refs = []
                for attr in m[4].split():
                    raw, sep, guard = attr.partition("?")
                    name, _, typ = raw.partition(":")
                    name_ok(name, members)
                    if perm := re.fullmatch(r"permutation\[(\w+)\]", typ):
                        if guard:
                            fail("InvalidSyntax", "permutation rows must be present in every record")
                        matrices[key + "." + name] = length(perm[1])
                        typ = "int"
                        dependencies.append(
                            {"kind": "permutation_rows", "array": key, "member": name, "base": 1}
                        )
                    elif row := re.fullmatch(r"(?:row|int|int64)\[(\w+)\]", typ):
                        matrices[key + "." + name] = length(row[1])
                        typ = typ.partition("[")[0]
                        if typ == "row":
                            typ = ""
                    if typ not in ("", "int", "int64", "real", "char", "word"):
                        fail("UnsupportedSchemaFeature", f"record member type {typ}")
                    members[name] = {"type": typ or "auto"}
                    if sep:
                        tag = re.fullmatch(r"(\w+)=(-?\d+)", guard)
                        if not tag or tag[1] not in members or tag[1] == name:
                            fail(
                                "InvalidSyntax",
                                "use x?type=2 with an earlier integer field in the same record",
                            )
                        members[name]["when"] = {"field": tag[1], "value": int(tag[2])}
                    if typ == "word":
                        item = key + "." + name
                        words[item] = {"type": "int"}
                        register("len(" + item + ")", "len(" + item + ")", words[item])
                    register(key + "." + name, key + "[*]." + name, members[name])
                    refs.append(key + "[$i]." + name)
                if not members:
                    fail("InvalidSyntax", "empty record")
                fields[key] = array(n, {"type": "record", "fields": members})
                if power:
                    if m[3] or any(v["type"] not in ("auto", "int", "int64") for v in members.values()):
                        fail("InvalidSyntax", "use integer columns with 2^N records")
                    fields[key]["power_of_two"] = True
                if m[3]:
                    fields[key]["offset"] = int(m[3])
                layout.append({"repeat": n, "read": refs})
            elif m := re.fullmatch(r"(\w+)\s*:\s*upper\[(\w+)\]", s):
                key, n = m[1], length(m[2])
                name_ok(key, fields)
                elem = {"type": "auto", "upper": True}
                fields[key] = array(n, elem)
                register(key, key + "[*]", elem)
                matrices[key] = n
                layout.append({"repeat": n, "read": [key + "[$i]"]})
            elif m := re.fullmatch(
                r"(\w+)(?:\s*:\s*(matrix|int|int64))?\s*\[\s*(2\^)?(\w+)(-\d+)?\s*(?:,|\]\s*\[)\s*(\w+)(-\d+)?\s*\]",
                s,
            ):
                key, typ, power, h, dh, w, dw = m.groups()
                name_ok(key, fields)
                elem = {"type": typ if typ in ("int", "int64") else "auto"}
                fields[key] = array(length(h), elem)
                if dh:
                    fields[key]["offset"] = int(dh)
                if dw:
                    elem["offset"] = int(dw)
                if power:
                    fields[key]["power_of_two"] = True
                register(key, key + "[*]", elem)
                matrices[key] = length(w)
                layout.append({"repeat": h, "read": [key + "[$i]"]})
            elif m := re.fullmatch(r"(\w+)\s*:\s*(\w+)\s*\[([^\]]+)\]", s):
                key, kind = m[1], m[2]
                name_ok(key, fields)
                args = [x.strip() for x in m[3].split(",")]
                base = 1
                missing = None
                if kind == "permutation" and re.fullmatch(r"missing=-?\d+", args[-1]):
                    missing = number(args.pop().split("=")[1])
                    if not args:
                        fail("InvalidSyntax", "declare the permutation length before missing")
                if args[-1] in ("base=0", "base=1") and kind in (
                    "tree",
                    "parents",
                    "dag",
                    "permutation",
                    "permutations",
                ):
                    base = int(args.pop()[-1])
                arity = {}
                if (
                    kind == "parents"
                    and args
                    and re.fullmatch(r"(arity|max_children)=[1-9]\d{0,7}", args[-1])
                ):
                    option, count = args.pop().split("=")
                    arity = {option: int(count)}
                if missing is not None and len(args) != 1:
                    fail("InvalidSyntax", "missing is supported on one-dimensional permutations")
                if kind == "permutations" and len(args) != 2:
                    fail("InvalidSyntax", f"expected two dimensions for {key}")
                if kind in ("permutation", "permutations") and len(args) == 2:
                    h, w = map(length, args)
                    elem = {"type": "int"}
                    fields[key] = array(h, elem)
                    register(key, key + "[*]", elem)
                    matrices[key] = w
                    shape = "permutation_grid" if kind == "permutation" else "permutation_rows"
                    dependencies.append({"kind": shape, "array": key, "base": base})
                    layout.append({"repeat": h, "read": [key + "[$i]"]})
                    continue
                layers = length(args.pop(0)) if kind == "grid" and len(args) == 3 else None
                if len(args) != (2 if kind in ("grid", "dag") else 1):
                    fail("InvalidSyntax", f"wrong dimensions for {key}")
                factors = re.fullmatch(r"(\w+)\s*\*\s*(\w+)", args[0]) if kind == "tree" else None
                if factors:
                    args[0] = factors[1]
                exponent = re.fullmatch(r"([2-9])\^(\w+)(-1)?", args[0]) if kind == "string" else None
                shorter = re.fullmatch(r"(\w+)\s*-\s*1", args[0]) if kind == "string" else None
                scale = re.fullmatch(r"([1-9]\d{0,7})\s*\*\s*(\w+)", args[0]) if kind == "string" else None
                n = length(
                    exponent[2] if exponent else shorter[1] if shorter else scale[2] if scale else args[0]
                )
                if kind in ("tree", "dag"):
                    spec = {"type": kind, "vertices": n, "base": base}
                    if factors:
                        spec["factor"] = length(factors[2])
                    if kind == "dag":
                        spec["edges"] = length(args[1])
                    fields[key] = spec
                    layout.append({"read": [key]})
                elif kind == "parents":
                    elem = {"type": "int"}
                    fields[key] = array(n, elem) | {"offset": -1}
                    register(key, key + "[*]", elem)
                    dependencies.append({"kind": "parents", "array": key, "base": base, **arity})
                    layout.append({"repeat": n, "read": [key + "[$i]"]})
                elif kind in ("strings", "lists", "groups"):
                    elem = {"type": {"strings": "word", "groups": "group", "lists": "auto"}[kind]}
                    if kind == "groups":
                        groups[key] = {"type": "int"}
                        register("size(" + key + ")", "size(" + key + ")", groups[key])
                    fields[key] = array(n, elem)
                    words[key] = {"type": "int"}
                    register("len(" + key + ")", "len(" + key + ")", words[key])
                    register(key, key + "[*]", elem)
                    layout.append({"repeat": n, "read": [key + "[$i]"]})
                elif kind == "string":
                    declare(key, {"type": "string", "length": n})
                    if scale and int(scale[1]) > 1:
                        fields[key]["scale"] = int(scale[1])
                    if shorter:
                        fields[key]["offset"] = -1
                    if exponent:
                        fields[key]["power_base"] = int(exponent[1])
                        if exponent[3]:
                            fields[key]["offset"] = -1
                    layout.append({"read": [key]})
                elif kind in ("int", "int64", "real", "grid", "permutation"):
                    if kind == "grid":
                        elem = {"type": "string", "length": length(args[1])}
                    elif kind == "permutation":
                        elem = {"type": "int"}
                        if missing is None:
                            dependencies.append({"kind": "permutation", "array": key, "base": base})
                        else:
                            dependencies.append(
                                {
                                    "kind": "partial_permutation",
                                    "array": key,
                                    "base": base,
                                    "missing": missing,
                                }
                            )
                    else:
                        elem = {"type": kind}
                    fields[key] = array(n, elem)
                    if layers:
                        fields[key]["layers"] = layers
                    register(key, key + "[*]", elem)
                    layout.append({"repeat": n, "read": [key + "[$i]"]})
                else:
                    fail("UnsupportedSchemaFeature", f"unknown collection {kind}")
            elif m := re.fullmatch(r"(\w+)\[([a-zA-Z_]\w*)\s*\+\s*([a-zA-Z_]\w*)\s*([+-]\s*\d+)?\]", s):
                key, h, w = m[1], length(m[2]), length(m[3])
                name_ok(key, fields)
                fields[key] = array(h, {"type": "auto"}) | {
                    "add_length": w,
                    "offset": int((m[4] or "0").replace(" ", "")),
                }
                register(key, key + "[*]", fields[key]["element"])
                layout.append({"repeat": h, "read": [key + "[$i]"]})
            elif m := re.fullmatch(r"(\w+)\[([1-9]\d{0,7})\s*\*\s*(\w+)\]", s):
                key, n = m[1], length(m[3])
                name_ok(key, fields)
                fields[key] = array(n, {"type": "auto"})
                if int(m[2]) > 1:
                    fields[key]["scale"] = int(m[2])
                register(key, key + "[*]", fields[key]["element"])
                layout.append({"repeat": n, "read": [key + "[$i]"]})
            elif m := re.fullmatch(r"(\w+)\[choose\((\w+),\s*2\)\]", s):
                key, n = m[1], length(m[2])
                name_ok(key, fields)
                fields[key] = array(n, {"type": "auto"}) | {"pair_shift": 0}
                register(key, key + "[*]", fields[key]["element"])
                layout.append({"repeat": n, "read": [key + "[$i]"]})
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
    for rule in dependencies.copy():
        if rule["kind"] == "substring_bound":
            order = {"kind": "increasing", "array": rule["array"], "member": ""}
            rule["sorted"] = order in dependencies
            if order in dependencies:
                dependencies.remove(order)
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
        if rule["kind"] == "parents":
            spec = fields[rule["array"]]
            size = fields[spec["length"]]
            if size.get("min", 0) < 1 or "max" not in size:
                fail("MissingBounds", "declare a positive vertex count")
            if "min" in spec["element"] or "max" in spec["element"]:
                fail("InvalidBounds", "restrict the number of vertices instead of parent entries")
            spec["element"].update(min=rule["base"], max=rule["base"] + max(0, size["max"] - 2))
        if rule["kind"] == "joint_permutation":
            for key in rule["arrays"]:
                f = fields.get(key, {})
                v = f.get("element", {})
                limit = fields.get(f.get("length"), {}).get("max")
                if not limit or v.get("type") not in ("auto", "int", "int64") or "min" in v or "max" in v:
                    fail(
                        "InvalidBounds",
                        "declare the length bounds of each permutation array, not its entries",
                    )
                v.update(min=1, max=limit * len(rule["arrays"]))
        if rule["kind"] == "permutation_columns":
            f = fields[rule["array"]]
            high = fields[f["length"]].get("max")
            if not high:
                fail("MissingBounds", "declare permutation length bounds")
            for member in rule["members"]:
                item = f["element"]["fields"][member]
                if (
                    item.get("type") not in ("auto", "int", "int64")
                    or item.get("min", 1) != 1
                    or item.get("max", high) != high
                ):
                    fail("InvalidBounds", "a permutation column contains the integers 1 through its length")
                item.update(min=1, max=high)
        if rule["kind"] in ("permutation_grid", "permutation_rows"):
            key = rule["array"]
            elem = fields[key]["element"]
            matrix = key
            if member := rule.get("member"):
                matrix += "." + member
                elem = elem["fields"][member]
            sizes = [fields[t] for t in (fields[key]["length"], matrices[matrix])]
            if not all(t.get("min", 0) >= 1 and "max" in t for t in sizes):
                fail("MissingBounds", "declare positive permutation dimensions")
            if "min" in elem or "max" in elem:
                fail("InvalidBounds", "restrict permutation dimensions instead of entries")
            height = sizes[0]["max"] if rule["kind"] == "permutation_grid" else 1
            elem.update(min=rule["base"], max=height * sizes[1]["max"] + rule["base"] - 1)
        if rule["kind"] in ("permutation", "partial_permutation"):
            spec = fields[rule["array"]]
            if "max" not in fields[spec["length"]]:
                fail("MissingBounds", "declare permutation length bounds")
            base = rule["base"]
            high = fields[spec["length"]]["max"] + base - 1
            if "missing" in rule:
                v = rule["missing"]
                if base <= v <= high:
                    fail("InvalidBounds", "missing must lie outside the permutation values")
                spec["element"].update(min=min(base, v), max=max(high, v))
            else:
                spec["element"].update(min=base, max=high)
    for ref, spec in names.values():
        line, column = origin[ref]
        if spec["type"] in ("string", "word", "char", "group"):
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
    for key, width in matrices.items():
        path, elem = resolve(key)
        if any(path in (r.get("left"), r.get("right")) for r in dependencies):
            fail("UnsupportedSchemaFeature", "use constant element bounds for a matrix")
        elem.update(type="row", length=width, value_type=elem["type"])
    for key, width in groups.items():
        spec = fields[key]["element"]
        spec["count"] = {"min_size": width["min"], "max_size": width["max"]}
        limited = oracle["small"].pop("size(" + key + ")", None)
        if limited is not None:
            spec["count"]["small_size"] = limited
    for key, width in words.items():
        spec = resolve(key)[1]
        if spec["type"] not in ("word", "group"):
            spec.update(type="row", value_type=spec["type"])
        spec.update(min_size=width["min"], max_size=width["max"])
        limited = oracle["small"].pop("len(" + key + ")", None)
        if limited is not None:
            spec["small_size"] = limited
    result = {"version": 1, "fields": fields, "input": layout, "oracle": oracle}
    if out:
        if "filter" in out:
            key = out["filter"]["array"]
            if fields.get(key, {}).get("type") != "array":
                fail("UnknownName", "count needs a record array")
            out["length"] = fields[key]["length"]
        result["output"] = out
    if dependencies:
        result["constraints"] = dependencies
    if cases:
        result["cases"] = {"name": cases, **names[cases][1]}
    return result
