"""Extract optional search hints from GCC's original tree dump, never proof obligations."""

import re

from process import STATE
from subset_flow import SubsetFlow


def source_hints(schema):
    path = STATE / "original.tree"
    if not path.exists():
        return {}
    body = []
    collecting = False
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith(";; Function "):
                if collecting:
                    break
                collecting = f" {schema.function}(const Input&)" in line
            elif collecting:
                body.append(line)
    text = "".join(body)
    hints = dependencies(schema)
    if " >> " in text and "& 1" in text:
        hints["choice"] = "binary"
    for name in ("min", "max"):
        if re.search(r"std::" + name + r"(?:<|\s*\()", text):
            hints["algebra"] = name + "-plus"
    for key in sorted(schema.lengths):
        pattern = r"->" + re.escape(key) + r"\s*(?:==|>|<|>=|<=)\s*(\d+)"
        lengths = sorted({int(n) for n in re.findall(pattern, text)})
        if lengths:
            hints["thresholds"] = lengths[:16]
    return hints


def dependencies(schema):
    """Propagate field origins through GCC's lowered temporaries and local aliases.

    Only the selected entry point and its lambda bodies contribute. The result
    ranks hypotheses and never licenses an otherwise unchecked transformation.
    """
    path = STATE / "flow.tree"
    if not path.exists():
        return {}
    subset = SubsetFlow(schema)
    fields = set(schema.fields)
    members = {ref.rsplit(".", 1)[-1]: ref for ref in schema.columns if "]." in ref}
    word = re.compile(r"\b(?:D\.\d+|[A-Za-z_]\w*(?:\.\d+(?:_\d+)?)?)\b")
    start = re.compile(r"^[^ ]+.*\b" + re.escape(schema.function) + r" \(const struct Input & (\w+)\)")
    origins = {}
    tests, reductions, loops, recursive = set(), set(), 0, False
    labels = set()
    selected = False
    local = set()
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.strip() and not line.startswith((" ", "{", "}")):
                entry = start.search(line)
                subset.reset(entry[1] if entry else "")
                selected = bool(entry or schema.function + "(const Input&)::<lambda" in line)
                origins.clear()
                labels.clear()
            if not selected:
                continue
            subset.visit(line)
            if len(local) > 512:
                return {}
            label = re.fullmatch(r"\s*<(D\.\d+)>:\s*", line)
            if label:
                labels.add(label[1])
            loops += sum(t in labels for t in re.findall(r"goto <(D\.\d+)>", line))
            recursive |= schema.function + " (" in line and line.startswith(" ") or "operator() (" in line
            assignment = re.match(r"\s*([\w.]+) = (.*);", line)
            rhs = assignment[2] if assignment else line
            used = set()
            for token in word.findall(rhs):
                used.update(origins.get(token, ()))
            for attr in re.findall(r"->(\w+)", rhs):
                if attr in fields:
                    used.add(attr)
                elif attr in members:
                    used.add(members[attr])
            if assignment:
                name = assignment[1]
                origins[name] = used
                if " + " in rhs and any("[$i]" in k or k in fields for k in used):
                    local.update(used)
            if "if (" in line and used:
                tests.update(used)
            if re.search(r"std::(min|max)<", rhs):
                reductions.update(used)
    flow = {
        "guards": sorted(tests),
        "objectives": sorted(reductions),
        "accumulated": sorted(local),
        "back_edges": loops,
        "recursive_calls": recursive,
    }
    hints = {"flow": flow} if any(flow.values()) else {}
    if result := subset.result():
        hints["subset"] = result
    return hints


def priority(model, hints):
    flow = hints.get("flow", {})

    def field(c):
        return c.array + "[$i]." + c.attr if c.attr else c.array

    weight = getattr(model, "weight", None)
    reward = getattr(model, "reward", None)
    return (
        int(getattr(model, "algebra", None) == hints.get("algebra", "")),
        int(hasattr(weight, "attr") and field(weight) in flow.get("guards", ())),
        int(hasattr(reward, "attr") and field(reward) in flow.get("objectives", ())),
    )
