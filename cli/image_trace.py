"""Read finite images of insertion-only collectors on bounded oracle queries."""

import re
from itertools import islice

from choice_source import Reader, ident, nodes, part, returned, text, unwrap
from continuations import Unsupported, check
from contract import Failure
from experiments import Observations
from image_count import fit
from image_words import alphabet, infer, infer_parents, parent_layout


def collector(schema, source, *, pair=None):
    """Observe the final set without rewriting any of its operations."""
    body = Reader(schema, source).body
    check(len(body) >= 3)
    sets = [
        n
        for n in body
        if n.type == "declaration" and text(part(n, "type")).removeprefix("std::").startswith("set")
    ]
    check(len(sets) == 1)
    decl = sets[0]
    check(len(nodes(decl)) == 2)
    key = part(decl, "declarator")
    name = ident(key)
    typ = re.sub(r"std::|\s+", "", text(part(decl, "type")))
    vec = r"vector<(?:int|long|longlong)>"
    if pair is None:
        pair = len(schema.fields) == 3
    check(
        re.fullmatch(f"set<pair<{vec},{vec}>>" if pair else f"set<{vec}>", typ)
        or (typ == "set<string>" and not pair and schema.lengths)
    )
    result = unwrap(returned(body[-1]))
    if result.type == "binary_expression" and text(part(result, "operator")) == "%":
        check(text(part(result, "right")).replace("'", "") == str(schema.output.get("modulus")))
        result = unwrap(part(result, "left"))
    nonempty = result.type == "binary_expression"
    if nonempty:
        check(
            not pair
            and schema.lengths
            and text(part(result, "operator")) == "-"
            and text(part(result, "right")) == "1"
        )
        result = unwrap(part(result, "left"))
    check(result.type == "call_expression")
    added = observed = False
    todo = body.copy()
    while todo:
        node = todo.pop()
        if node.type == "lambda_capture_specifier":
            check(text(node) == "[&]")
        if node.type == "return_statement" and node != body[-1]:
            check(not nodes(node))
        if node.type == "identifier" and text(node) == name and node != key:
            p = node.parent
            check(
                node.start_byte > decl.end_byte
                and p.type == "field_expression"
                and part(p, "argument") == node
            )
            use = p.parent
            check(use.type == "call_expression" and part(use, "function") == p)
            method = text(part(p, "field"))
            arity = len(nodes(part(use, "arguments")))
            if use == result:
                check(method == "size" and not arity)
                observed = True
            else:
                check(
                    use.parent.type == "expression_statement"
                    and arity
                    and (method == "emplace" or (method == "insert" and arity == 1))
                )
                added = True
        todo.extend(nodes(node))
    check(added and observed)
    values = ("item.first", "item.second") if pair else ("item",)
    dump = "".join(
        f"std::cout << {v}.size() << ' '; for(auto y : {v}) std::cout << +y << ' ';" for v in values
    )
    if nonempty:
        dump = "if(item.empty())continue;" + dump
    at = body[-1].start_byte
    buf = source.encode()
    code = f"for(const auto& item : {name}){{{dump} std::cout << '\\n';}}\n"
    return (buf[:at] + code.encode() + buf[at:]).decode()


def read_image(lines, arity, expected, mod, *, allow_empty=False):
    if isinstance(lines, str):
        lines = lines.splitlines()
        check(lines and int(lines.pop()) == expected)
    check(len(lines) <= 4096)
    check(expected == (len(lines) % mod if mod else len(lines)))
    image = set()
    for line in lines:
        row = iter(map(int, line.split()))
        words = []
        for _ in range(arity):
            n = next(row)
            check(int(not allow_empty) <= n <= 64)
            word = tuple(islice(row, n))
            check(len(word) == n)
            words.append(word)
        check(next(row, None) is None)
        image.add(tuple(words))
    check(len(image) == len(lines))
    return image


def probes(schema):
    # Vary each coordinate independently, including singleton faces.
    base = {k: 2 for k in schema.fields}
    yield base
    for k in base:
        for i in (1, 3):
            yield {**base, k: i}


def observe(schema, oracle, source, compile_unit, make_source, record):
    if (
        "set" not in source
        or schema.function != "naive"
        or len(schema.fields) not in (1, 2, 3)
        or schema.domain.constraints
    ):
        return []
    sequence = alphabet(schema)
    parents = parent_layout(schema)
    if not (sequence or parents) and (
        schema.kind != "modular"
        or any(
            f["type"] not in ("int", "int64") or f["min"] < 0 or f["max"] >= 2**61
            for f in schema.fields.values()
        )
        or any(not (a <= 1 and 3 <= b <= 128) for a, b in map(schema.small_bounds, schema.fields))
    ):
        return []

    try:
        fragment = collector(schema, source)
        binary = compile_unit(make_source(schema, fragment), "image")
        arity = max(1, len(schema.fields) - 1)
        trace = record["image"] = {"arity": arity, "observations": 0, "elements": 0, "queries": []}

        def decode(x, lines, y):
            image = read_image(
                lines, arity, y, schema.output.get("modulus"), allow_empty=len(schema.fields) == 1
            )
            trace["queries"].append({"input": x, "elements": len(image)})
            trace["elements"] += len(image)
            trace["observations"] += 1
            return image

        probe = Observations(schema, oracle, binary, "Image", 1 << 17, decode)
        if len(schema.fields) == 1:
            from image_words import infer_level_words

            return infer_level_words(schema, probe)
        if sequence or parents:
            models = infer_parents(schema, parents, probe) if parents else []
            if not models and sequence:
                models = infer(schema, sequence, probe)
            # Recheck every competing rule against the union of its probes,
            # including observations originally requested by another rule.
            live = [m for m in models if all(m.words(x) == rows for x, rows in probe.cache.values())]
            check(len(live) == 1)
            return live
        samples = [(x, probe(x)) for x in probes(schema)]

        def append(x):
            samples.append((x, probe(x)))

        check(all(image for _, image in samples))
        sizes = []
        for i in range(arity):
            keys = [
                k
                for k in schema.fields
                if all(all(len(row[i]) == x[k] for row in image) for x, image in samples)
            ]
            check(len(keys) == 1)
            sizes.extend(keys)
        check(len(set(sizes)) == arity and all(schema.fields[k]["min"] >= 1 for k in sizes))
        bound = next(k for k in schema.fields if k not in sizes)
        if arity == 1:
            n = sizes[0]
            end = min(8, schema.small_bounds(n)[1])
            if end > 3:
                append({n: end, bound: 2})
        else:
            append({sizes[0]: 3, sizes[1]: 2, bound: 3})
            append({sizes[0]: 2, sizes[1]: 3, bound: 3})
        models = fit(schema, tuple(sizes), bound, samples)
        if not models:
            trace["declined"] = "no unique image"
        return models
    except Failure as e:
        if e.kind not in (
            "ImageError",
            "ImageTimeout",
            "ImageOutputLimit",
            "ImageMemoryLimit",
            "CompileError",
        ):
            raise
        record.setdefault("image", {})["declined"] = e.kind
    except (Unsupported, ValueError, StopIteration, RecursionError):
        if "image" in record:
            record["image"]["declined"] = "unsupported"
    return []
