"""One checked input layout for C++, generators, comparisons and reduction."""

import json
import math
import re
from pathlib import Path


class Failure(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def require(condition, message):
    if not condition:
        raise Failure("InvalidContract", message)


def load_yaml(path):
    text = Path(path).read_text()
    if text.lstrip().startswith("{"):

        def unique(pairs):
            result = dict(pairs)
            require(len(result) == len(pairs), "duplicate key in schema")
            return result

        try:
            return json.loads(text, object_pairs_hook=unique)
        except json.JSONDecodeError:
            pass
    try:
        import yaml
    except ImportError:
        raise Failure("MissingDependency", "Install PyYAML, or use n2dp init with JSON.") from None

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            data = super().construct_mapping(node, deep)
            require(len(data) == len(node.value), "duplicate key in schema")
            return data

    try:
        return yaml.load(text, Loader=Loader)
    except yaml.YAMLError as exc:
        raise Failure("InvalidContract", str(exc)) from exc


def identifier(s):
    require(isinstance(s, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", s), f"invalid identifier {s!r}")
    return s


def bounds(spec, path, small):
    low, high = spec["min"], spec["max"]
    if path in small:
        lo, hi = small[path]
        require(low <= lo <= hi <= high, f"small range outside {path}")
        return lo, hi
    return low, high


TYPES = {
    "row": "vector<int>",
    "word": "string",
    "group": "vector<string>",
    "char": "char",
    "int": "int",
    "int64": "long long",
    "real": "long double",
    "string": "string",
    "text": "string",
    "bool": "bool",
    "modular": "long long",
    "vector": "vector<long long>",
    "real_vector": "vector<long double>",
    "indices": "vector<long long>",
    "rows": "vector<vector<long long>>",
}


def cpp_char(c):
    return f"'{c}'" if c.isalnum() else str(ord(c))


def vertices(spec, obj):
    return obj[spec["vertices"]] * (obj[spec["factor"]] if "factor" in spec else 1)


def extent(spec, n):
    if "pair_shift" in spec:
        total = n + spec["pair_shift"]
        return total * (total - 1) // 2 + spec.get("offset", 0)
    if "power_base" in spec:
        return spec["power_base"] ** n + spec.get("offset", 0)
    return ((1 << n) if spec.get("power_of_two") else spec.get("scale", 1) * n) + spec.get("offset", 0)


class Schema:
    def __init__(self, data):
        require(isinstance(data, dict) and data.get("version") == 1, "expected schema version 1")
        self.data = data
        self.fields = data["fields"]
        self.output = data["output"]
        self.oracle = data.get("oracle", {})
        self.function = identifier(self.oracle.get("function", "naive"))
        self.small = dict(self.oracle.get("small", {}))
        self.kind = self.output["type"]
        require(
            self.kind in TYPES and self.kind not in ("word", "group", "row", "char"),
            "unsupported answer type",
        )
        if self.kind == "text":
            require(not data.get("cases"), "text has variable boundaries and needs a single case")
        self.missing = self.output.get("missing")
        if self.kind == "modular" and "missing" in self.output:
            require(
                type(self.missing) is int
                and -(1 << 63) <= self.missing < 0
                and (
                    "missing_label" not in self.output
                    or (
                        isinstance(self.output["missing_label"], str)
                        and re.fullmatch("[A-Za-z_][A-Za-z0-9_-]*", self.output["missing_label"])
                    )
                ),
                "a missing modular value must be negative",
            )
        elif "missing" in self.output or "missing_label" in self.output:
            bits = 31 if self.kind == "int" else 63
            label = self.output.get("missing_label")
            require(
                self.kind in ("int", "int64")
                and type(self.missing) is int
                and -(1 << bits) <= self.missing < 1 << bits
                and isinstance(label, str)
                and re.fullmatch("[A-Za-z_][A-Za-z0-9_-]*", label),
                "invalid missing value or label",
            )
        if self.kind == "rows":
            w = self.output["width"]
            require("min_width" not in self.output or "height" in self.output, "variable rows need a height")
            if "height" in self.output:
                h = self.fields.get(self.output["height"], {})
                require(
                    h.get("type") in ("int", "int64")
                    and h["min"] >= 0
                    and (
                        "min_width" not in self.output
                        or (
                            type(w) is int
                            and type(self.output["min_width"]) is int
                            and 1 <= self.output["min_width"] <= w
                        )
                    )
                    and not self.output.get("count"),
                    "expected a row count and a positive width range",
                )
            require(
                (type(w) is int and 1 <= w < 2**31)
                or (
                    isinstance(w, str)
                    and self.fields.get(w, {}).get("type") in ("int", "int64")
                    and self.fields[w]["min"] >= 1
                ),
                "rows need a positive width",
            )
            require(
                not data.get("cases") or self.output.get("count") or "height" in self.output,
                "declare the height or put count after rows[...] for multiple cases",
            )
        self.labels = self.output.get("labels")
        if self.labels is not None:
            require(
                (
                    self.kind in ("bool", "string")
                    or self.kind == "vector"
                    and not {"modulus", "modulus_field", "line"}.intersection(self.output)
                )
                and "checker" not in self.output
                and isinstance(self.labels, list)
                and len(self.labels) == 2
                and all(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in self.labels)
                and len(set(self.labels)) == 2,
                "invalid output labels",
            )
        self.scored = self.output.get("scored_permutation", False)
        self.target = self.output.get("score_target")
        if self.target is not None:
            failure, success = self.output.get("failure"), self.output.get("success")
            require(
                self.scored
                and self.fields.get(self.target, {}).get("type") in ("int", "int64")
                and self.target != self.output.get("length")
                and self.fields.get(self.output.get("length"), {}).get("min", 0) >= 1
                and isinstance(failure, str)
                and isinstance(success, str)
                and re.fullmatch(r"[A-Za-z0-9_-]+", failure)
                and (not success or re.fullmatch(r"[A-Za-z0-9_-]+", success))
                and failure != success
                and (success or not failure.isdecimal() or int(failure) == 0),
                "expected an integer target and unambiguous failure and success labels",
            )
        if self.scored:
            require(
                self.kind == "vector"
                and self.function == "naive"
                and self.scored is True
                and self.fields.get(self.output.get("length"), {}).get("type") in ("int", "int64")
                and set(self.output)
                <= {"type", "length", "line", "scored_permutation"}
                | ({"score_target", "failure", "success"} if self.target else set()),
                "a scored permutation requires a single integer length",
            )
        self.witness = self.output.get("checker")
        self.vector = self.kind in ("vector", "real_vector", "indices")
        self.floating = self.kind in ("real", "real_vector")
        if self.witness:
            require(
                self.kind == "string"
                and self.witness == "common_subsequence"
                and sum(x["type"] == "string" for x in self.fields.values()) == 2,
                "string output needs two strings and the common_subsequence checker",
            )
        if "modulus_field" in self.output:
            name = self.output["modulus_field"]
            spec = self.fields.get(identifier(name), {})
            require(
                self.kind in ("vector", "int64")
                and self.missing is None
                and "modulus" not in self.output
                and name != self.output.get("length")
                and spec.get("type") in ("int", "int64")
                and 2 <= spec.get("min", 0) <= spec.get("max", 0) < 2**31,
                "a variable modulus must be a separate integer input in [2, 2^31-1]",
            )
        if self.kind == "modular" or "modulus" in self.output:
            require(
                self.kind in ("modular", "vector")
                and type(self.output["modulus"]) is int
                and 2 <= self.output["modulus"] <= 2**31 - 1,
                "invalid modulus",
            )
        if self.floating:
            require(self.output.get("compare") == "tolerance", "real output requires tolerance")
            require(all(math.isfinite(x) and x >= 0 for x in self.tolerances), "invalid tolerance")
        else:
            require(self.output.get("compare", "exact") == "exact", "expected exact output comparison")
        self.columns = {}
        self.lengths = set()
        self.graphs = {}
        for name, spec in self.fields.items():
            identifier(name)
            if "scale" in spec:
                require(
                    (
                        spec["type"] == "string"
                        or (spec["type"] == "array" and spec["element"]["type"] in ("int", "int64"))
                    )
                    and type(spec["scale"]) is int
                    and spec["scale"] >= 2
                    and not any(
                        spec.get(t)
                        for t in ("power_base", "power_of_two", "offset", "implicit_length", "spaced")
                    )
                    and spec["scale"] * self.fields[spec["length"]]["max"] < 2**31,
                    "invalid length multiplier",
                )
            require("power_base" not in spec or spec["type"] == "string", "invalid exponential length")
            if spec["type"] in ("tree", "dag"):
                self.graphs[name] = spec
                self.columns[name] = spec
                self.lengths.add(identifier(spec["vertices"]))
                if factor := spec.get("factor"):
                    self.lengths.add(identifier(factor))
                    require(
                        spec["type"] == "tree"
                        and spec["vertices"] != factor
                        and self.fields[factor]["min"] >= 1,
                        "invalid tree factor",
                    )
                require(
                    spec.get("base", 1) in (0, 1) and type(spec.get("base", 1)) is int, "invalid vertex base"
                )
                require(self.fields[spec["vertices"]]["min"] >= 1, "graph must have vertices")
                if spec["type"] == "dag":
                    edges = self.fields[identifier(spec["edges"])]
                    require(edges["type"] == "int" and edges["min"] >= 0, "invalid edge count")
            elif spec["type"] == "array":
                self.lengths.add(identifier(spec["length"]))
                element = spec["element"]
                axis = self.fields[spec["length"]]
                offset = spec.get("offset", 0)
                if "pair_shift" in spec:
                    require(
                        set(spec) == {"type", "length", "element", "pair_shift"}
                        and spec["pair_shift"] == 0
                        and 2 <= axis["min"]
                        and extent(spec, axis["max"]) < 2**31
                        and element["type"] in ("int", "int64"),
                        "choose(N,2) needs an integer array and N >= 2",
                    )
                if layers := spec.get("layers"):
                    self.lengths.add(identifier(layers))
                    depth = self.fields[layers]
                    require(
                        set(spec) == {"length", "element", "type", "layers"}
                        and element["type"] == "string"
                        and depth["min"] > 0
                        and axis["min"] > 0
                        and self.fields[element["length"]]["min"] > 0
                        and depth["max"] * axis["max"] < 2**31,
                        "invalid layered grid",
                    )
                if other := spec.get("add_length"):
                    self.lengths.add(identifier(other))
                    require(
                        not spec.get("power_of_two") and element["type"] in ("int", "int64"),
                        "invalid sum length",
                    )
                    axis = {a: axis[a] + self.fields[other][a] for a in ("min", "max")}
                if spec.get("power_of_two"):
                    require(
                        not offset
                        and 0 <= axis["min"] <= axis["max"] <= 30
                        and element["type"] in ("int", "int64", "real", "row", "record"),
                        "invalid power-of-two length",
                    )
                require(
                    type(offset) is int
                    and -(2**31) < offset < 2**31
                    and 0 <= axis["min"] + offset
                    and axis["max"] + offset < 2**63,
                    "invalid array length",
                )
                if element["type"] == "word":
                    lo, hi = element["min_size"], element["max_size"]
                    require(
                        type(lo) is int
                        and type(hi) is int
                        and 1 <= lo <= hi < 2**31
                        and re.fullmatch(r"[!-~]+", element["alphabet"]),
                        "expected nonempty strings",
                    )
                    small_lo, small_hi = self.word_bounds(element, False)
                    require(lo <= small_lo <= small_hi <= hi, "invalid small string lengths")
                    require(
                        "total" not in element or element["total"] >= (axis["max"] + offset) * lo,
                        "string length budget too small",
                    )
                if element["type"] == "record":
                    for attr, item in element["fields"].items():
                        self.columns[name + "[$i]." + identifier(attr)] = item
                else:
                    self.columns[name + "[$i]"] = element
            else:
                self.columns[name] = spec
        for ref, spec in self.columns.items():
            kind = spec["type"]
            if ref in self.graphs:
                continue
            if kind == "char":
                require(
                    "[$i]." in ref
                    and isinstance(spec.get("alphabet"), str)
                    and re.fullmatch(r"[!-~]+", spec["alphabet"])
                    and ref.replace("$i", "*") not in self.small,
                    "expected a character column with a visible ASCII alphabet",
                )
                continue
            if kind in ("word", "group"):
                require("[$i]" in ref and re.fullmatch(r"[!-~]+", spec["alphabet"]), "expected a word column")
                for t in (spec, spec["count"]) if kind == "group" else (spec,):
                    a, b = self.word_bounds(t, False)
                    require(
                        1 <= t["min_size"] <= a <= b <= t["max_size"] < 2**31, "invalid word or group size"
                    )
                continue
            if kind == "row":
                if spec.get("upper"):
                    parent = self.fields[ref.partition("[")[0]]
                    require(
                        spec.get("length") == parent["length"]
                        and not parent.get("offset")
                        and not parent.get("power_of_two")
                        and not spec.get("positive_sum"),
                        "upper triangle must be square",
                    )
                item_type = spec.get("value_type", "int")
                limit = 2 ** (31 if item_type == "int" else 63)
                require(
                    "[$i]" in ref
                    and item_type in ("int", "int64")
                    and type(spec["min"]) is type(spec["max"]) is int
                    and spec["min"] >= -limit
                    and spec["max"] < limit
                    and spec["min"] <= spec["max"],
                    "invalid integer row",
                )
                bounds(spec, ref.replace("$i", "*"), self.small)
                if "length" in spec:
                    self.lengths.add(identifier(spec["length"]))
                    require(
                        -self.fields[spec["length"]]["min"] <= spec.get("offset", 0) <= 0
                        and not (spec.get("upper") and spec.get("offset")),
                        "invalid matrix width",
                    )
                else:
                    require(0 <= spec["min_size"] <= spec["max_size"] < 2**31, "invalid row size")
                    a, b = self.word_bounds(spec, False)
                    require(spec["min_size"] <= a <= b <= spec["max_size"], "invalid small row length")
                continue
            if kind == "string":
                if "power_base" in spec:
                    base = spec["power_base"]
                    axis = self.fields[spec["length"]]
                    require(
                        ref in self.fields
                        and type(base) is int
                        and 2 <= base <= 9
                        and 0 <= axis["min"] <= axis["max"] <= 30
                        and base ** axis["max"] < 2**31
                        and not any(spec.get(k) for k in ("implicit_length", "spaced", "power_of_two")),
                        "invalid exponential string length",
                    )
                require(
                    spec.get("offset", 0) in (0, -1)
                    and self.fields[spec["length"]]["min"] + spec.get("offset", 0) >= 0,
                    "invalid string offset",
                )
                require(
                    not (spec.get("implicit_length") and (spec.get("spaced") or spec.get("offset"))),
                    "ambiguous string layout",
                )
                self.lengths.add(identifier(spec["length"]))
                require(re.fullmatch(r"[!-~]+", spec["alphabet"]), "expected visible ASCII alphabet")
                continue
            require(kind in ("int", "int64", "real"), f"unsupported type at {ref}")
            path = ref.replace("$i", "*")
            for limits in ({}, self.small):
                lo, hi = bounds(spec, path, limits)
                require(lo <= hi and math.isfinite(lo) and math.isfinite(hi), f"bad bounds at {ref}")
                if kind != "real":
                    size = 31 if kind == "int" else 63
                    require(
                        type(lo) is int and type(hi) is int and -(2**size) <= lo <= hi < 2**size,
                        f"integer bounds out of range at {ref}",
                    )
        valid_paths = {
            x.replace("$i", "*")
            for x in self.columns
            if self.columns[x]["type"] in ("int", "int64", "real", "row")
        }
        require(set(self.small) <= valid_paths, "unknown oracle.small path")
        if self.target:
            self.lengths.add(self.output["length"])
        for key in self.lengths:
            require(
                self.fields[key]["type"] in ("int", "int64") and 0 <= self.fields[key]["min"],
                "length must be a nonnegative integer",
            )
            spec = self.fields[key]
            self.small.setdefault(key, [spec["min"], min(spec["max"], max(10, spec["min"]))])
        self.derived = {}
        for ref, col in self.columns.items():
            if col.get("implicit_length"):
                length = col["length"]
                require(
                    ref in self.fields and col["type"] == "string" and self.fields[length]["min"] > 0,
                    "implicit length requires a nonempty string",
                )
                require(length not in self.derived, "duplicate implicit length")
                self.derived[length] = ref
        self.conditional = {}
        self.filtered = self.output.get("filter")
        seen = set()
        for row in data["input"]:
            repeat = row.get("repeat")
            require(repeat is None or repeat in seen, "read length before repeat")
            for ref in row["read"]:
                require(ref in self.columns and ref not in seen, f"unknown or duplicate field {ref}")
                name = ref.split("[")[0]
                if ref in self.graphs:
                    graph = self.graphs[ref]
                    require(
                        row["read"] == [ref]
                        and graph["vertices"] in seen
                        and ("factor" not in graph or graph["factor"] in seen)
                        and (graph["type"] == "tree" or graph["edges"] in seen),
                        "read graph dimensions first",
                    )
                expected = self.fields[name]["length"] if "[$i]" in ref else None
                require(repeat == expected, f"incorrect repeat for {ref}")
                if other := self.fields[name].get("add_length") or self.fields[name].get("layers"):
                    require(other in seen and len(row["read"]) == 1, "read both lengths first")
                if repeat:
                    require(
                        self.row_spec(row).get("scale") == self.fields[name].get("scale")
                        and self.row_offset(row) == self.fields[name].get("offset", 0)
                        and self.row_spec(row).get("power_of_two") == self.fields[name].get("power_of_two"),
                        "different lengths in one row",
                    )
                if self.columns[ref]["type"] == "row" and "length" in self.columns[ref]:
                    require(self.columns[ref]["length"] in seen, "read row size first")
                if self.columns[ref]["type"] == "string":
                    length = self.columns[ref]["length"]
                    if self.derived.get(length) == ref:
                        require(length not in seen, "implicit length cannot be read")
                        seen.add(length)
                    require(length in seen, "read string length first")
                if "when" in self.columns[ref]:
                    guard = self.columns[ref]["when"]
                    tag = name + "[$i]." + guard["field"]
                    require(
                        tag in seen
                        and tag in row["read"]
                        and self.columns[ref]["type"] in ("int", "int64")
                        and self.valid_tag(tag, guard["value"])
                        and all(
                            r.get("array") != name
                            and (
                                r["kind"] == "bound"
                                or ref.replace("$i", "*") not in (r.get("left"), r.get("right"))
                            )
                            for r in data.get("constraints", [])
                        ),
                        "conditional values require an earlier integer tag and compatible bounds",
                    )
                    self.conditional[ref] = (name, guard["field"], guard["value"])
                seen.add(ref)
        require(seen == set(self.columns), "incomplete layout")
        if self.filtered is not None:
            filt = self.filtered
            key = filt["array"]
            spec = self.fields.get(key, {})
            require(
                self.kind == "vector"
                and set(self.output) <= {"type", "length", "modulus", "filter"}
                and spec.get("length") == self.output.get("length")
                and not any(a in spec for a in ("offset", "scale", "power_of_two", "add_length"))
                and self.valid_tag(key + "[$i]." + filt["field"], filt["value"]),
                "count needs an unconditional integer tag in a record",
            )
        if self.vector:
            k = self.output["length"]
            shift = self.output.get("offset", 0)
            if "start" in self.output:
                start = self.output["start"]
                require(
                    self.kind == "vector"
                    and not shift
                    and "divisor" not in self.output
                    and type(k) is str
                    and start in self.fields
                    and self.fields[start]["type"] in ("int", "int64")
                    and self.fields[start]["min"] >= 1
                    and {"kind": "bound", "left": start, "right": k} in self.data.get("constraints", []),
                    "output range start requires 1 <= start <= length",
                )
            if "divisor" in self.output:
                divisor = self.fields.get(identifier(self.output["divisor"]), {})
                require(
                    self.kind == "vector"
                    and type(k) is str
                    and not shift
                    and divisor.get("type") in ("int", "int64")
                    and divisor["min"] >= 1,
                    "expected a positive integer output length divisor",
                )
            if self.kind == "indices":
                require(type(k) is str and not shift, "indices require an integer field as the bound")
            require(type(shift) is int and -(2**31) < shift < 2**31, "invalid output offset")
            if type(k) is int:
                require(0 <= k < 2**31 and not shift, "invalid fixed output length")
            else:
                require(
                    k in self.fields
                    and self.fields[k]["type"] in ("int", "int64")
                    and (
                        "pair_shift" in self.output
                        or "scale" in self.output
                        or self.fields[k]["min"] + shift >= 0
                    ),
                    "unknown vector length",
                )
            if "scale" in self.output:
                require(
                    self.kind == "vector"
                    and type(k) is str
                    and set(self.output)
                    <= {"type", "length", "scale", "offset", "modulus", "modulus_field", "line"}
                    and type(self.output["scale"]) is int
                    and 1 <= self.output["scale"] < 2**31
                    and self.fields[k]["min"] >= 0
                    and extent(self.output, self.fields[k]["min"]) >= 0
                    and extent(self.output, self.fields[k]["max"]) < 2**31,
                    "invalid linear output length",
                )
            if "pair_shift" in self.output:
                require(
                    self.kind == "vector"
                    and type(k) is str
                    and set(self.output)
                    <= {"type", "length", "pair_shift", "offset", "modulus", "modulus_field", "line"}
                    and type(self.output["pair_shift"]) is int
                    and self.fields[k]["min"] + self.output["pair_shift"] >= 0
                    and extent(self.output, self.fields[k]["min"]) >= 0
                    and extent(self.output, self.fields[k]["max"]) < 2**31,
                    "invalid pair count in output length",
                )
        self.exponential = any(f.get("power_of_two") or f.get("power_base") for f in self.fields.values())
        if self.output.get("power_base"):
            base = self.output["power_base"]
            require(
                self.kind == "vector"
                and type(base) is int
                and 2 <= base <= 9
                and type(k) is str
                and self.fields[k]["max"] <= 30
                and base ** self.fields[k]["max"] < 2**31
                and not shift
                and not self.output.get("power_of_two"),
                "invalid exponential output length",
            )
            self.exponential = True
        if self.output.get("power_of_two"):
            require(
                type(k) is str
                and self.fields[k]["max"] <= 30
                and (
                    (self.kind == "real_vector" and not shift) or (self.kind == "vector" and shift in (0, -1))
                ),
                "invalid power-of-two output length",
            )
        self.shifted = (
            bool(self.conditional)
            or self.filtered is not None
            or self.exponential
            or any(
                "scale" in f
                or "layers" in f
                or "pair_shift" in f
                or (f.get("power_of_two") and f.get("element", {}).get("type") == "record")
                for f in self.fields.values()
            )
            or any(f.get("offset") for f in self.fields.values() if f["type"] == "array")
            or (
                self.kind == "vector"
                and (
                    isinstance(self.output["length"], int)
                    or bool(self.output.get("offset"))
                    or "start" in self.output
                    or "scale" in self.output
                    or "pair_shift" in self.output
                    or "divisor" in self.output
                )
            )
        )
        from domains import Domain

        self.domain = Domain(self)
        for graph in self.graphs.values():
            if "factor" in graph:
                self.shifted = True
                a, b = graph["vertices"], graph["factor"]
                cap = self.fields[a]["max"] * self.fields[b]["max"]
                for pair in ((a, b), (b, a)):
                    cap = min(cap, self.domain.bounds.products.get(pair, cap))
                require(cap < 2**31, "tree size needs a product bound")
        if self.domain.witness:
            key = self.domain.witness.relation.size
            self.lengths.add(key)
            spec = self.fields[key]
            self.small.setdefault(key, [spec["min"], min(spec["max"], max(7, spec["min"]))])
        if self.domain.bounds.order:
            small = self.domain.bounds.window(self.small)
            require(small is not None, "infeasible dependent bounds in oracle.small")
            self.small = small
        timeout = self.oracle.get("per_case_timeout_ms", 200)
        require(0 < timeout <= 2147483647, "invalid oracle timeout")

    def valid_tag(self, ref, value):
        field = self.columns.get(ref, {})
        return (
            field.get("type") in ("int", "int64")
            and type(value) is int
            and "when" not in field
            and field["min"] <= value <= field["max"]
        )

    def absent(self, ref, obj, i):
        if ref not in self.conditional:
            return False
        name, tag, value = self.conditional[ref]
        return obj[name][i][tag] != value

    def integer_sequence(self, max_parameters=0, *, constraints=()):
        """One integer per position, plus independent scalar inputs if allowed."""
        if (
            len(self.lengths) != 1
            or self.shifted
            or self.domain.cases
            or len(self.fields) > 2 + max_parameters
            or any(rule["kind"] not in constraints for rule in self.domain.constraints)
        ):
            return None
        n = next(iter(self.lengths))
        arrays = [k for k, f in self.fields.items() if f["type"] == "array"]
        if len(arrays) != 1 or self.fields[arrays[0]]["element"]["type"] not in ("int", "int64"):
            return None
        key = arrays[0]
        parameters = tuple(k for k in self.fields if k not in (n, key))
        if any(self.fields[k]["type"] not in ("int", "int64") for k in parameters):
            return None
        return n, key, parameters

    def answer_size(self, obj=None):
        if not self.vector:
            return 1
        if self.filtered and obj is not None:
            f = self.filtered
            return sum(row[f["field"]] == f["value"] for row in obj[f["array"]])
        k = self.output["length"]
        if type(k) is int:
            return k
        if "start" in self.output:
            first = self.output["start"]
            return (
                obj[k] - obj[first] + 1
                if obj is not None
                else self.small_bounds(k)[1] - self.small_bounds(first)[0] + 1
            )
        if "divisor" in self.output:
            d = self.output["divisor"]
            return obj[k] // obj[d] if obj is not None else self.small_bounds(k)[1] // self.small_bounds(d)[0]
        return extent(self.output, obj[k] if obj is not None else self.small_bounds(k)[1]) + int(
            self.kind == "indices"
        )

    def output_limit(self, obj, memory):
        # A signed int64 plus its separator takes at most 21 bytes. Also
        # reserve space for tokenization and conversion in the driver.
        if self.kind in ("text", "string"):
            return max(1 << 20, memory // 32)
        if self.kind == "rows":
            return max(1024, memory // 128)
        count = self.answer_size(obj)
        if self.vector and count * 160 > memory:
            raise Failure("ProductionTooLarge", "answer would exceed driver memory budget")
        return max(1 << 20, (48 if self.floating else 21) * count + 2)

    def row_spec(self, row):
        return self.fields[row["read"][0].partition("[")[0]]

    def row_offset(self, row):
        return self.row_spec(row).get("offset", 0)

    @staticmethod
    def word_bounds(spec, production):
        lo, hi = spec["min_size"], spec["max_size"]
        return (lo, hi) if production else spec.get("small_size", (lo, max(lo, min(10, hi))))

    def within_small(self, obj):
        for key, spec in self.fields.items():
            if (
                spec["type"] == "array"
                and spec["element"]["type"] in ("word", "row")
                and "max_size" in spec["element"]
            ):
                lo, hi = self.word_bounds(spec["element"], False)
                if any(not lo <= len(s) <= hi for s in obj[key]):
                    return False
            if spec["type"] != "array":
                continue
            e = spec["element"]
            if e["type"] == "group":
                a, b = self.word_bounds(e["count"], False)
                l, h = self.word_bounds(e, False)
                if any(not a <= len(row) <= b or any(not l <= len(t) <= h for t in row) for row in obj[key]):
                    return False
            if e["type"] == "record":
                for attr, f in e["fields"].items():
                    if f["type"] == "word":
                        a, b = self.word_bounds(f, False)
                        if any(not a <= len(row[attr]) <= b for row in obj[key]):
                            return False
        for key in self.derived:
            lo, hi = self.small_bounds(key)
            if not lo <= obj[key] <= hi:
                return False
        for i, refs in self.refs(obj):
            for ref in refs:
                path = ref.replace("$i", "*")
                if path not in self.small or self.absent(ref, obj, i):
                    continue
                name, _, attr = ref.partition("[$i]")
                value = obj[name] if name == ref else obj[name][i]
                if attr:
                    value = value[attr[1:]]
                lo, hi = self.small[path]
                if self.columns[ref]["type"] == "row":
                    start = i + 1 if self.columns[ref].get("upper") else 0
                    if any(not lo <= v <= hi for v in value[start:]):
                        return False
                elif not lo <= value <= hi:
                    return False
        return True

    def input_bytes(self, small=False):
        # Conservative estimate for constructing the test in the Python driver.
        def maximum(name):
            return self.small_bounds(name)[1] if small else self.fields[name]["max"]

        size = 0
        for spec in self.fields.values():
            if spec["type"] in ("array", "string"):
                count = extent(spec, maximum(spec["length"])) + (
                    maximum(spec["add_length"]) if "add_length" in spec else 0
                )
                if spec["type"] == "string":
                    size += 4 * count
                elif spec["element"]["type"] == "group":
                    e = spec["element"]
                    size += count * (
                        128
                        + self.word_bounds(e["count"], not small)[1]
                        * (128 + 4 * self.word_bounds(e, not small)[1])
                    )
                elif spec["element"]["type"] == "word":
                    elem = spec["element"]
                    total = count * self.word_bounds(elem, not small)[1]
                    size += count * 160 + 4 * min(total, elem.get("total", total))
                elif spec["element"]["type"] == "string":
                    axes = spec["length"], spec["element"]["length"]
                    cells = count * maximum(axes[1])
                    if not spec.get("offset") and not spec.get("power_of_two"):
                        for key in (axes, axes[::-1]):
                            cells = min(cells, self.domain.bounds.products.get(key, cells))
                    size += (count * 128 + 4 * cells) * (maximum(spec["layers"]) if "layers" in spec else 1)
                else:
                    cols = spec["element"].get("fields", {})
                    size += count * (
                        160
                        + 128 * len(cols)
                        + 4
                        * sum(self.word_bounds(c, not small)[1] for c in cols.values() if c["type"] == "word")
                    )
            elif spec["type"] in ("tree", "dag"):
                count = maximum(spec.get("edges", spec["vertices"]))
                if "factor" in spec:
                    count *= maximum(spec["factor"])
                    axes = (spec["vertices"], spec["factor"])
                    for pair in (axes, axes[::-1]):
                        count = min(count, self.domain.bounds.products.get(pair, count))
                size += 320 * count
        for ref, spec in self.columns.items():
            if spec["type"] == "row":
                width = maximum(spec["length"]) if "length" in spec else spec["max_size"]
                outer = self.fields[ref.partition("[")[0]]
                cells = width * extent(outer, maximum(outer["length"]))
                if "length" in spec and not outer.get("power_of_two") and not outer.get("offset"):
                    axes = outer["length"], spec["length"]
                    for pair in (axes, axes[::-1]):
                        cells = min(cells, self.domain.bounds.products.get(pair, cells))
                size += 40 * cells
        return size

    @property
    def tolerances(self):
        return float(self.output.get("absolute_tolerance", 1e-9)), float(
            self.output.get("relative_tolerance", 1e-9)
        )

    def small_bounds(self, name):
        return bounds(self.columns[name], name.replace("$i", "*"), self.small)

    def refs(self, obj):
        for row in self.data["input"]:
            n = 1
            if "repeat" in row:
                spec = self.row_spec(row)
                n = extent(spec, obj[row["repeat"]]) + obj.get(spec.get("add_length"), 0)
                if layers := spec.get("layers"):
                    n *= obj[layers]
            for i in range(n):
                yield i, row["read"]

    def _build(self, get):
        obj = {}
        for i, refs in self.refs(obj):
            for ref in refs:
                spec = self.columns[ref]
                if self.absent(ref, obj, i):
                    name, _, member = ref.partition("[$i].")
                    obj[name][i][member] = 0
                    continue
                value = get(ref, spec, obj, i)
                if ref in self.graphs:
                    from graphs import graph_ok

                    require(graph_ok(spec, obj, value), "invalid graph")
                elif spec["type"] == "row":
                    start = i + 1 if spec.get("upper") else 0
                    width = extent(spec, obj[spec["length"]]) if "length" in spec else None
                    require(
                        (
                            len(value) == width
                            if width is not None
                            else spec["min_size"] <= len(value) <= spec["max_size"]
                        )
                        and not any(value[:start])
                        and all(spec["min"] <= v <= spec["max"] for v in value[start:])
                        and (not spec.get("positive_sum") or sum(value) > 0),
                        "invalid integer row",
                    )
                elif spec["type"] == "char":
                    require(
                        isinstance(value, str) and len(value) == 1 and value in spec["alphabet"],
                        f"illegal character at {ref}",
                    )
                elif spec["type"] == "group":
                    a, b = self.word_bounds(spec["count"], True)
                    require(
                        a <= len(value) <= b
                        and all(
                            spec["min_size"] <= len(t) <= spec["max_size"] and set(t) <= set(spec["alphabet"])
                            for t in value
                        ),
                        "invalid group of words",
                    )
                elif spec["type"] == "word":
                    require(
                        spec["min_size"] <= len(value) <= spec["max_size"]
                        and set(value) <= set(spec["alphabet"]),
                        f"invalid string at {ref}",
                    )
                elif spec["type"] == "string":
                    if spec.get("implicit_length"):
                        key = spec["length"]
                        obj[key] = len(value)
                        require(
                            self.fields[key]["min"] <= len(value) <= self.fields[key]["max"],
                            "invalid string length",
                        )
                    require(
                        len(value) == extent(spec, obj[spec["length"]])
                        and set(value) <= set(spec["alphabet"]),
                        f"illegal string at {ref}",
                    )
                else:
                    require(spec["min"] <= value <= spec["max"], f"out of range at {ref}")
                name, _, attr = ref.partition("[$i]")
                if ref == name:
                    obj[name] = value
                else:
                    values = obj.setdefault(name, [])
                    if attr:
                        if i == len(values):
                            values.append({})
                        values[i][attr[1:]] = value
                    else:
                        values.append(value)
        for name, spec in self.fields.items():
            if spec["type"] == "array":
                obj.setdefault(name, [])
                elem = spec["element"]
                if elem["type"] == "word" and "total" in elem:
                    require(sum(map(len, obj[name])) <= elem["total"], "total string length exceeded")
        return obj

    def parse(self, text):
        tokens = iter(text.split())
        obj = self.read_case(tokens)
        require(next(tokens, None) is None, "extra input tokens")
        return obj

    def read_case(self, tokens):

        def get(ref, spec, obj, i):
            if ref in self.graphs:
                count = vertices(spec, obj) - 1 if spec["type"] == "tree" else obj[spec["edges"]]
                try:
                    return [(int(next(tokens)), int(next(tokens))) for _ in range(count)]
                except (StopIteration, ValueError):
                    raise Failure("InvalidContract", "invalid edge list") from None
            if spec["type"] == "group":
                raw = next(tokens, "")
                require(
                    raw.isascii()
                    and raw.isdigit()
                    and len(raw) <= 10
                    and int(raw) <= spec["count"]["max_size"],
                    "invalid group size",
                )
                result = []
                for _ in range(int(raw)):
                    w = next(tokens, None)
                    require(w is not None, "truncated group")
                    result.append(w)
                return result
            if spec["type"] == "row":
                width = extent(spec, obj[spec["length"]]) if "length" in spec else int(next(tokens, "-1"))
                require(0 <= width <= spec.get("max_size", 2**31 - 1), "invalid row width")
                start = i + 1 if spec.get("upper") else 0
                values = [0] * start
                for _ in range(start, width):
                    token = next(tokens, None)
                    require(token is not None, "truncated row")
                    try:
                        values.append(int(token))
                    except ValueError as error:
                        raise Failure("InvalidContract", f"invalid integer in {ref}") from error
                return values
            if spec.get("spaced"):
                parts = []
                for _ in range(extent(spec, obj[spec["length"]])):
                    part = next(tokens, "")
                    require(len(part) == 1, "expected a single character")
                    parts.append(part)
                return "".join(parts)
            if (
                spec["type"] == "string"
                and not spec.get("implicit_length")
                and not (extent(spec, obj[spec["length"]]))
            ):
                return ""
            token = next(tokens, None)
            require(token is not None, f"missing input at {ref}")
            if spec["type"] in ("word", "string", "char"):
                return token
            try:
                return (float if spec["type"] == "real" else int)(token)
            except ValueError:
                raise Failure("InvalidContract", f"invalid number at {ref}") from None

        obj = self._build(get)
        require(self.domain.legal(obj), "violated dependent constraints")
        return obj

    def encode(self, obj):
        rows = []
        for i, refs in self.refs(obj):
            tokens = []
            for ref in refs:
                if self.absent(ref, obj, i):
                    continue
                if ref in self.graphs:
                    tokens.extend(f"{u} {v}\n" for u, v in obj[ref])
                    continue
                name, _, attr = ref.partition("[$i]")
                value = obj[name] if name == ref else obj[name][i]
                col = self.columns[ref]
                if attr:
                    value = value[attr[1:]]
                if col["type"] in ("row", "group") or col.get("spaced"):
                    if "length" not in col:
                        tokens.append(str(len(value)))
                    tokens.extend(map(str, value[i + 1 :] if col.get("upper") else value))
                else:
                    tokens.append(str(value))
            rows.append(" ".join(tokens).strip())
        return "\n".join(rows) + "\n"

    def draw(self, rng, trial, production=False, size=None):
        remaining = {}

        def pick(ref, i, lo, hi, real=False):
            step = self.domain.arities.get(ref, 1)
            if step > 1:
                lo += (1 - lo) % step
                hi -= (hi - 1) % step
                require(lo <= hi, "no full tree in this range")
            if ref in self.lengths and size is not None:
                t = min(max(size, lo), hi)
                return t - (t - lo) % step
            if production and ref in self.fields:
                return hi
            if trial < 2:
                return (lo, hi)[trial]
            if trial == 2:
                return (lo, hi)[i % 2]
            if real:
                return max(lo, min(hi, round(rng.uniform(lo, hi), 8)))
            return rng.randrange(lo, hi + 1, step)

        relations = self.domain.bounds
        if relations.order:
            choose = relations.draw({} if production else self.small, pick)

        sizes = self.domain.sizes_for_counts(pick, production)

        def get(ref, spec, obj, i):
            if ref in sizes:
                return sizes[ref]
            if (
                spec["type"] != "row"
                and relations.order
                and (key := ref.replace("$i", "*")) in relations.limits
            ):
                return choose(key, i)
            if ref in self.graphs:
                from graphs import make_edges

                if spec["type"] == "dag":
                    n = obj[spec["vertices"]]
                    m = spec["edges"]
                    obj[m] = min(obj[m], n * (n - 1) // 2)
                    require(obj[m] >= self.fields[m]["min"], "infeasible graph dimensions")
                return make_edges(spec, obj, rng, trial)
            if spec["type"] == "row":
                width = (
                    extent(spec, obj[spec["length"]])
                    if "length" in spec
                    else (spec["max_size"] if production else rng.randint(*self.word_bounds(spec, False)))
                )
                lo, hi = (spec["min"], spec["max"]) if production else self.small_bounds(ref)
                if "length" not in spec:
                    hi = relations.upper(ref.replace("$i", "*"), obj, hi)
                start = i + 1 if spec.get("upper") else 0
                values = [0] * start + [
                    rng.randint(lo, hi) if trial > 1 else (lo, hi)[trial] for _ in range(start, width)
                ]
                if spec.get("positive_sum") and sum(values) <= 0:
                    require(width and hi > 0, "infeasible positive row")
                    values[:] = [hi] * width
                return values
            if spec["type"] == "char":
                chars = spec["alphabet"]
                return chars[-trial] if trial < 2 else rng.choice(chars)
            if spec["type"] == "group":

                def width(t):
                    l, h = self.word_bounds(t, production)
                    return h if production or trial == 1 else l if trial == 0 else rng.randint(l, h)

                letters = spec["alphabet"]
                return [
                    letters[-trial] * width(spec)
                    if trial < 2
                    else "".join(rng.choices(letters, k=width(spec)))
                    for _ in range(width(spec["count"]))
                ]
            if spec["type"] == "word":
                array = self.fields[ref.split("[")[0]]
                count = obj[array["length"]] + array.get("offset", 0)
                lo, hi = self.word_bounds(spec, production)
                budget = remaining.get(ref, spec.get("total", count * hi))
                require(budget >= (count - i) * lo, "small string lengths exceed total")
                hi = min(hi, budget - (count - i - 1) * lo)
                width = hi if production or trial == 1 else lo if trial == 0 else rng.randint(lo, hi)
                remaining[ref] = budget - width
                alphabet = spec["alphabet"]
                return alphabet[-trial] * width if trial < 2 else "".join(rng.choices(alphabet, k=width))
            if spec["type"] == "string":
                chars = spec["alphabet"]
                if spec.get("implicit_length"):
                    key = spec["length"]
                    obj[key] = get(key, self.fields[key], obj, 0)
                n = extent(spec, obj[spec["length"]])
                if trial < 2:
                    return chars[-trial] * n
                if trial == 2:
                    return (chars * (n // len(chars) + 1))[:n]
                return "".join(rng.choices(chars, k=n))
            lo, hi = bounds(spec, ref.replace("$i", "*"), {} if production else self.small)
            return pick(ref, i, lo, hi, spec["type"] == "real")

        return self.domain.construct(self._build(get), rng, trial, production)

    def reductions(self, obj):
        for smaller in self._reductions(obj):
            if self.domain.legal(smaller):
                yield smaller

    def _reductions(self, obj):
        if self.shifted or any(
            c["type"] in ("row", "word") or c.get("offset") for c in self.columns.values()
        ):
            return
        if self.graphs:
            for key, graph in self.graphs.items():
                if graph["type"] == "dag":
                    m = graph["edges"]
                    if obj[m] > self.fields[m]["min"]:
                        for i in range(obj[m]):
                            yield {**obj, key: obj[key][:i] + obj[key][i + 1 :], m: obj[m] - 1}
                else:
                    from collections import Counter

                    n = graph["vertices"]
                    if "factor" in graph:
                        continue
                    if obj[n] > self.fields[n]["min"]:
                        for v, d in Counter(v for edge in obj[key] for v in edge).items():
                            if d == 1:
                                edges = [
                                    tuple(x - (x > v) for x in edge) for edge in obj[key] if v not in edge
                                ]
                                yield {**obj, key: edges, n: obj[n] - 1}
            return
        for key in sorted(self.lengths):
            n = obj[key]
            for i in range(n):
                if n <= self.fields[key]["min"]:
                    break
                reduced = dict(obj, **{key: n - 1})
                for field, spec in self.fields.items():
                    if spec.get("length") == key:
                        reduced[field] = obj[field][:i] + obj[field][i + 1 :]
                    if spec["type"] == "array" and spec["element"].get("length") == key:
                        reduced[field] = [s[:i] + s[i + 1 :] for s in reduced[field]]
                yield reduced
        for i, refs in self.refs(obj):
            for ref in refs:
                if ref in self.lengths:
                    continue
                spec = self.columns[ref]
                name, _, attr = ref.partition("[$i]")
                value = obj[name] if name == ref else obj[name][i]
                value = value[attr[1:]] if attr else value
                if spec["type"] in ("string", "char"):
                    first = spec["alphabet"][0]
                    simpler = (value[:j] + first + value[j + 1 :] for j, x in enumerate(value) if x != first)
                else:
                    target = max(spec["min"], min(0, spec["max"]))
                    simpler = [target] if value != target else []
                for x in simpler:
                    reduced = obj.copy()
                    if name == ref:
                        reduced[name] = x
                    else:
                        reduced[name] = obj[name].copy()
                        reduced[name][i] = {**obj[name][i], attr[1:]: x} if attr else x
                    yield reduced

    def answer(self, text, obj):
        values = text.split()
        if self.target:
            if values == [self.output["failure"]]:
                return []
            if self.output["success"]:
                if not values or values[0] != self.output["success"]:
                    raise Failure(
                        "InvalidOutput", "expected the failure label or success followed by a permutation"
                    )
                values = values[1:]
        if self.kind == "text":
            if not values:
                raise Failure("InvalidOutput", "expected at least one token")
            return " ".join(values)
        if self.kind == "string" and self.output.get("empty") and not values and text:
            return ""
        if self.kind == "string" and self.labels:
            if values == [self.labels[0]]:
                return ""
            if len(values) == 2 and values[0] == self.labels[1]:
                return values[1]
            raise Failure("InvalidOutput", "expected the failure label or the success label and a word")
        if self.witness:
            word = text.strip()
            for key, spec in self.fields.items():
                if spec["type"] == "string":
                    it = iter(obj[key])
                    if not all(c in it for c in word):
                        raise Failure("InvalidOutput", "witness is not a common subsequence")
            return len(word)
        if self.kind == "rows":
            w = self.output["width"]
            width = w if type(w) is int else obj[w]
            lines = text.strip().splitlines()
            if self.output.get("count"):
                if not lines or len(lines[0].split()) != 1:
                    raise Failure("InvalidOutput", "expected the row count on its own line")
                lines = lines[1:]
            if "height" in self.output and len(lines) != obj[self.output["height"]]:
                raise Failure("InvalidOutput", "wrong number of rows")
            if "min_width" in self.output:
                # Keep row boundaries in comparisons, even when the flat tokens coincide.
                result = []
                for row in lines:
                    items = row.split()
                    if not self.output["min_width"] <= len(items) <= width:
                        raise Failure("InvalidOutput", "wrong number of values in a row")
                    try:
                        cells = list(map(int, items))
                    except ValueError as e:
                        raise Failure("InvalidOutput", "expected rows of integers") from e
                    if any(not -(1 << 63) <= v < 1 << 63 for v in cells):
                        raise Failure("InvalidOutput", "invalid row value")
                    result.extend((len(cells), *cells))
                return result
            if any(len(row.split()) != width for row in lines):
                raise Failure("InvalidOutput", "wrong number of values in a row")
            try:
                cells = list(map(int, values))
            except ValueError as e:
                raise Failure("InvalidOutput", "expected rows of integers") from e
            if self.output.get("count"):
                if not cells or cells[0] * width != len(cells) - 1:
                    raise Failure("InvalidOutput", "wrong row count")
                cells = cells[1:]
            if len(cells) % width or any(not -(1 << 63) <= v < 1 << 63 for v in cells):
                raise Failure("InvalidOutput", "invalid row width or value")
            return cells
        expected = self.answer_size(obj)
        if self.kind == "indices":
            try:
                size, *indices = map(int, values)
            except ValueError:
                raise Failure("InvalidOutput", "expected a count followed by increasing indices") from None
            if size != len(indices) or any(
                i <= 0 or i >= expected or j and i <= indices[j - 1] for j, i in enumerate(indices)
            ):
                raise Failure("InvalidOutput", "invalid size, order or index")
            return indices
        if len(values) != expected:
            raise Failure("InvalidOutput", f"expected {expected} tokens, got {len(values)}")
        try:
            if self.kind == "string":
                return values[0]
            if self.floating:
                xs = list(map(float, values))
                if not all(map(math.isfinite, xs)):
                    raise ValueError
                return xs if self.vector else xs[0]
            if self.kind == "vector":
                if self.labels:
                    return [self.labels.index(v) for v in values]
                items = list(map(int, values))
                if self.scored and not self.permutation(obj, items):
                    raise Failure("InvalidOutput", "expected a permutation of 1 to the declared length")
                mod = (
                    obj[self.output["modulus_field"]]
                    if "modulus_field" in self.output
                    else self.output.get("modulus")
                )
                if mod and any(not 0 <= v < mod for v in items):
                    raise ValueError
                if any(not -(2**63) <= v < 2**63 for v in items):
                    raise ValueError
                return items
            if self.labels:
                return self.labels.index(values[0])
            if "missing_label" in self.output and values[0] == self.output["missing_label"]:
                return self.missing
            x = int(values[0])
            if "modulus_field" in self.output and not 0 <= x < obj[self.output["modulus_field"]]:
                raise ValueError
            if x == self.missing:
                if self.kind == "modular" and "missing_label" not in self.output:
                    return x
                raise ValueError
            if self.kind in ("int", "int64"):
                bits = 31 if self.kind == "int" else 63
                if not -(2**bits) <= x < 2**bits:
                    raise ValueError
            if self.kind == "bool" and x not in (0, 1):
                raise ValueError
            if self.kind == "modular" and not 0 <= x < self.output["modulus"]:
                raise ValueError
            return x
        except ValueError:
            raise Failure("InvalidOutput", "invalid or non-finite answer") from None

    def permutation(self, obj, p):
        n = self.answer_size(obj)
        return len(p) == n and len(set(p)) == n and all(type(i) is int and 1 <= i <= n for i in p)

    def agrees(self, obj, expected, actual):
        if not self.scored:
            return self.same(expected, actual)
        if self.target:
            if not expected or not actual:
                return expected == actual == []
            return (
                self.permutation(obj, expected)
                and self.permutation(obj, actual)
                and self.compare_scores(obj, expected, actual)
            )
        if not self.permutation(obj, expected) or not self.permutation(obj, actual):
            return False
        return expected == actual or self.compare_scores(obj, expected, actual)

    def same(self, x, y):
        if self.floating:
            absolute, relative = self.tolerances
            if self.vector:
                return len(x) == len(y) and all(
                    math.isclose(a, b, abs_tol=absolute, rel_tol=relative) for a, b in zip(x, y)
                )
            return math.isclose(x, y, abs_tol=absolute, rel_tol=relative)
        return x == y

    def header(self):
        lines = ["#include <bits/stdc++.h>", "using namespace std;", "struct Input {"]
        for name, spec in self.fields.items():
            if name in self.graphs:
                typ = "vector<pair<int,int>>"
            elif spec["type"] != "array":
                typ = TYPES[spec["type"]]
            else:
                item = spec["element"]
                if item["type"] == "record":
                    item_type = f"Record_{name}"
                    lines.append("struct " + item_type + " {")
                    for attr, col in item["fields"].items():
                        typ = (
                            "vector<long long>"
                            if col["type"] == "row" and col.get("value_type") == "int64"
                            else TYPES[col["type"]]
                        )
                        lines.append(f"{typ} {attr};")
                    lines.append("};")
                else:
                    item_type = (
                        "vector<long long>"
                        if item["type"] == "row" and item.get("value_type") == "int64"
                        else TYPES[item["type"]]
                    )
                typ = f"vector<{item_type}>"
            lines.append(f"{typ} {name};")
        lines.extend(["};", f"using Answer = {TYPES[self.kind]};", "Input read_input() {", "Input x{};"])
        for row in self.data["input"]:
            if "repeat" in row:
                offset = self.row_offset(row)
                n = row["repeat"] + (f"{offset:+d}LL" if offset else "")
                n = f"(1LL << x.{n})" if self.row_spec(row).get("power_of_two") else "x." + n
                if scale := self.row_spec(row).get("scale"):
                    n = f"({scale}LL*{n})"
                if "pair_shift" in self.row_spec(row):
                    n = f"(1LL*{n}*({n}-1)/2)"
                if layers := self.row_spec(row).get("layers"):
                    n = f"({n}*1LL*x.{layers})"
                if other := self.row_spec(row).get("add_length"):
                    n = f"({n}+1LL*x.{other})"
                for key in dict.fromkeys(ref.partition("[")[0] for ref in row["read"]):
                    lines.append(f"x.{key}.resize({n});")
                lines.append(f"for (long long i = 0; i < {n}; ++i) {{")
            for ref in row["read"]:
                spec = self.columns[ref]
                if ref in self.conditional:
                    key, tag, value = self.conditional[ref]
                    member = ref.replace("$i", "i")
                    lines.append(f"if(x.{key}[i].{tag}=={value}LL)cin>>x.{member};else x.{member}=0;")
                    continue
                if ref in self.graphs:
                    count = spec["vertices"] + "-1" if spec["type"] == "tree" else spec["edges"]
                    if "factor" in spec:
                        count = f"{spec['vertices']}*x.{spec['factor']}-1"
                    lines.append(f"x.{ref}.resize(x.{count}); for(auto& [u,v] : x.{ref}) cin >> u >> v;")
                    continue
                if spec["type"] in ("row", "group") or spec.get("spaced"):
                    target = "x." + ref.replace("$i", "i")
                    width = "x." + spec["length"] if "length" in spec else "width"
                    if spec.get("upper"):
                        lines.append(
                            f"{target}.resize({width});for(long long j=i+1;j<{width};++j)cin>>{target}[j];"
                        )
                        continue
                    lines.append("{")
                    if width == "width":
                        lines.append("size_t width;cin>>width;")
                    lines.append(
                        f"{target}.resize({width}{spec.get('offset', 0):+d});for(auto& v:{target})cin>>v;}}"
                    )
                    continue
                if spec.get("power_base"):
                    lines.append(f"cin >> x.{ref};")
                    continue
                if spec.get("implicit_length"):
                    lines.append(f"cin >> x.{ref}; x.{spec['length']}=x.{ref}.size();")
                    continue
                prefix = (
                    f"if (x.{spec['length']}{spec.get('offset', 0):+d}) " if spec["type"] == "string" else ""
                )
                lines.append(prefix + "cin >> x." + ref.replace("$i", "i") + ";")
            if "repeat" in row:
                lines.append("}")
        lines.extend(["return x;", "}", "void print_answer(const Answer& answer) {"])
        if self.target:
            lines.append(f'if(answer.empty()){{cout<<"{self.output["failure"]}"<<char(10);return;}}')
            if self.output["success"]:
                lines.append(f'cout<<"{self.output["success"]}"<<char(10);')
        if self.floating and self.vector:
            lines.append("cout<<setprecision(20);")
        if "missing_label" in self.output:
            value = "LLONG_MIN" if self.missing == -(1 << 63) else f"{self.missing}LL"
            lines.append(
                f'if (answer=={value}) cout<<"{self.output["missing_label"]}"<<char(10); else cout<<answer<<char(10);'
            )
        elif self.kind == "string" and self.labels:
            lines.append(
                f'if (answer.empty()) cout<<"{self.labels[0]}"<<char(10); else cout<<"{self.labels[1]}"<<char(10)<<answer<<char(10);'
            )
        elif self.kind == "vector" and self.labels:
            lines.append(
                f'for(auto v:answer)cout<<(v==0?"{self.labels[0]}":v==1?"{self.labels[1]}":"?")<<char(10);'
            )
        elif self.labels:
            lines.append(f'cout<<(answer?"{self.labels[1]}":"{self.labels[0]}")<<char(10);')
        elif self.kind == "rows":
            if self.output.get("count"):
                lines.append("cout<<answer.size()<<char(10);")
            lines.append(
                "for(const auto& row:answer){for(size_t i=0;i<row.size();++i){if(i)cout<<' ';cout<<row[i];}cout<<char(10);}"
            )
        elif self.kind == "indices":
            lines.append("""cout<<answer.size()<<char(10);
            for(size_t i=0;i<answer.size();++i){if(i)cout<<' ';cout<<answer[i];}cout<<char(10);""")
        elif self.vector and self.output.get("line") == "head":
            lines.append(
                """for(size_t i=0;i<answer.size();++i){
                if(i)cout<<(i==1?char(10):' ');
                cout<<answer[i];
                }
                cout<<char(10);"""
            )
        elif self.vector and self.output.get("line") == "space":
            lines.append(
                """for(size_t i=0;i<answer.size();++i){if(i)cout<<' ';cout<<answer[i];}cout<<char(10);"""
            )
        elif self.vector:
            lines.append(r"for (auto x : answer) cout << x << '\n';")
        else:
            lines.append(r"cout << setprecision(20) << answer << '\n';")
        return "\n".join(lines + ["}", ""])
