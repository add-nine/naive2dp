"""Observe actual calls of a left-to-right recursive sum, including memo hits."""

import re
from collections import Counter
from dataclasses import dataclass

from choice_source import Reader, declaration, nodes, part, text, unwrap
from continuations import check
from recursive_ir import extract, unpack_memo


def sequence(s):
    check(s.kind == "modular" and s.function == "naive" and not s.domain.constraints)
    check(len(s.lengths) == 1 and len(s.fields) in (2, 3))
    n = next(iter(s.lengths))
    keys = [k for k, f in s.fields.items() if f["type"] in ("array", "string")]
    check(len(keys) == 1)
    key = keys[0]
    spec = s.fields[key]
    check(spec.get("length") == n and not spec.get("offset") and not s.shifted and s.fields[n]["max"] < 2**30)
    low, high = s.small_bounds(n)
    check(low == s.fields[n]["min"] and 0 <= low <= 4 and high >= 3)
    if spec["type"] == "string":
        letters = tuple(spec["alphabet"])
        check(all(33 <= ord(a) < 127 for a in letters))
    else:
        item = spec["element"]
        check(item["type"] in ("int", "int64"))
        a, b = s.small_bounds(key + "[$i]")
        check(-(2**31) < a <= b < 2**31 and b - a < 32 and (a, b) == (item["min"], item["max"]))
        letters = tuple(range(a, b + 1))
    check(2 <= len(letters) <= 32)
    param = next((k for k in s.fields if k not in (n, key)), None)
    if param:
        field = s.fields[param]
        check(field["type"] in ("int", "int64") and 0 <= field["min"] <= field["max"] < 2**40)
    return n, key, letters, param


def instrument(s, source, layout):
    n, key, _, param = layout
    reader = Reader(s, source)
    f = extract(s, source)
    check(len(reader.body) in (2, 3) and 2 <= len(f.params) <= 5)
    check(f.result in ("int", "long long") and all(t in ("int", "long long") for t, _ in f.params))
    names = [k for _, k in f.params]
    i = names[0]
    start = " , ".join([f.name, "0"] + [r"-?\d+"] * (len(names) - 1))
    check(re.fullmatch(rf"return {f.name} \( {start} \) ;", f.tail))
    # Check that every input read is local. Depth may only index this symbol,
    # terminate the scan, form a complete memo key or advance a recursive call.
    seq = f"{f.input} . {key}"
    size = f"{seq} . size ( )"
    bounds = (f"{f.input} . {n}", size, f"int ( {size} )", f"ssize ( {seq} )", f"std :: ssize ( {seq} )")
    guards = (f"if ( {i} {op} {bound} )" for op in ("==", ">=") for bound in bounds)
    guard = next((g for g in guards if f.body.startswith(g)), None)
    check(guard and "n2_" not in source)
    body = f.body[len(guard) :]
    memo = None
    if f.prefix:
        memo, clean = unpack_memo(f)
        check(clean.startswith(guard))
        body = clean[len(guard) :]
    recur = f"{f.self_name} ( {f.self_name} , {i} + 1 , "
    check(recur in body)
    body = body.replace(recur, "").replace(f"{f.input} . {key} [ {i} ]", "")
    if param:
        # A free parameter can control the size of the choice set.
        bound = f"{f.input} . {param}"
        check(bound in body)
        body = re.sub(rf"(?:<|<=) {re.escape(bound)}(?: [+-] [12])? ;", ";", body)
    check(not re.search(rf"\b(?:{i}|{f.input}|{f.self_name}|static|thread_local|goto)\b", body))

    ty, name, lam = declaration(reader.body[-2])
    check(ty == "auto" and name == f.name and lam.type == "lambda_expression")
    block = part(lam, "body")
    edits = [(reader.body[-2].start_byte, "int n2_calls=0;\n")]
    tests = []
    seen = set()

    def watch(cond):
        cond = unwrap(cond)
        if cond in seen:
            return
        seen.add(cond)
        check(cond.type != "declaration" and len(tests) < 63)
        edits.extend([(cond.start_byte, f"n2_test({len(tests)},static_cast<bool>("), (cond.end_byte, "))")])
        tests.append(re.sub(r"\s+", "", text(cond)))

    todo = [block]
    while todo:
        node = todo.pop()
        check(node.type not in ("lambda_expression", "throw_statement", "try_statement", "preproc_if"))
        if node.type == "call_expression":
            method = re.sub(r"\s+", "", text(part(node, "function")))
            check(
                method in (f.self_name, "tuple", "ssize", "std::ssize", "int", f"{f.input}.{key}.size")
                or (memo and method == memo.split("(")[0])
            )
            if method == f.self_name:
                # Require a direct return or a simple accumulator update.
                parent = node.parent
                check(
                    parent.type in ("return_statement", "init_declarator")
                    or (
                        parent.type == "assignment_expression"
                        and text(part(parent, "operator")) == "+="
                        and part(parent, "right") == node
                        and parent.parent.type == "expression_statement"
                    )
                )
        if node.type in ("if_statement", "while_statement", "for_statement", "conditional_expression"):
            watch(part(node, "condition"))
        if node.type == "binary_expression" and text(part(node, "operator")) in ("&&", "||"):
            # Observe operands in place. An unevaluated RHS sets neither bit.
            watch(part(node, "left"))
            watch(part(node, "right"))
        todo.extend(reversed(nodes(node)))
    check(not memo or tests.count(memo) == 1)
    snapshot = "".join(f"const auto n2_arg{j}={name};" for j, name in enumerate(names))
    params = " << ' ' << ".join(f"n2_arg{j}" for j in range(len(names)))
    edits.extend(
        [
            (
                block.start_byte + 1,
                f"""
        if(++n2_calls>32768) std::exit(123);
        {snapshot}
        unsigned long long n2_yes=0,n2_no=0;
        auto n2_test=[&](int j,bool b){{(b?n2_yes:n2_no)|=1ULL<<j;return b;}};
        auto n2_result=[&]() -> {f.result} {{
        """,
            ),
            (
                block.end_byte - 1,
                f"""
        }}();
        std::cout << {params} << ' ' << n2_result << ' ' << n2_yes << ' ' << n2_no << '\\n';
        return n2_result;
        """,
            ),
        ]
    )
    buf = source.encode()
    # Apply inner opening delimiters first at shared byte offsets.
    edits.sort(key=lambda e: e[0])
    for at, insert in reversed(edits):
        buf = buf[:at] + insert.encode() + buf[at:]
    return buf.decode(), names, tests, 1 << tests.index(memo) if memo else 0


@dataclass
class Frame:
    value: int
    children: Counter
    yes: int
    no: int


def decode(lines, expected, n, arity, mod, memo):
    """Rebuild the call forest in postorder. Do not count a memo hit as a leaf."""
    check(0 < len(lines) <= 32768)
    stack = []
    frames = {}
    hits = 0
    coverage = [0, 0]
    for line in lines:
        fields = list(map(int, line.split()))
        check(len(fields) == arity + 3)
        i, *args, value, yes, no = fields
        check(0 <= i <= n and value >= 0 and yes >= 0 and no >= 0)
        coverage[0] |= yes
        coverage[1] |= no
        state = tuple(args)
        children = Counter()
        total = 0
        while stack and stack[-1][0] > i:
            depth, q, y = stack.pop()
            check(depth == i + 1)
            children[q] += 1
            total += y
        prev = frames.get((i, state))
        if yes & memo:
            check(prev and not children and prev.value == value)
            hits += 1
        else:
            if i == n:
                check(not children)
            elif value % mod != total % mod:
                raise ValueError("nonadditive calls")
            row = Frame(value, children, yes, no)
            check(not prev or prev == row)
            frames[i, state] = row
        stack.append((i, state, value))
    check(len(stack) == 1 and stack[0][0] == 0 and stack[0][2] == expected)
    return stack[0][1], frames, hits, coverage
