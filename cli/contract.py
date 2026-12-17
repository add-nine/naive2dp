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
    "int": "int",
    "int64": "long long",
    "real": "long double",
    "string": "string",
    "bool": "bool",
    "modular": "long long",
    "vector": "vector<long long>",
    "real_vector": "vector<long double>",
}


def cpp_char(c):
    return f"'{c}'" if c.isalnum() else str(ord(c))


def extent(spec, n):
    return (1 << n) if spec.get("power_of_two") else n + spec.get("offset", 0)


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
        require(self.kind in TYPES and self.kind not in ("word", "row"), "unsupported answer type")
        self.labels = self.output.get("labels")
        if self.labels is not None:
            require(
                self.kind == "bool"
                and isinstance(self.labels, list)
                and len(self.labels) == 2
                and all(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in self.labels)
                and len(set(self.labels)) == 2,
                "invalid Boolean labels",
            )
        self.witness = self.output.get("checker")
        self.vector = self.kind in ("vector", "real_vector")
        self.floating = self.kind in ("real", "real_vector")
        if self.witness:
            require(
                self.kind == "string"
                and self.witness == "common_subsequence"
                and sum(x["type"] == "string" for x in self.fields.values()) == 2,
                "string output needs two strings and the common_subsequence checker",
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
            if spec["type"] in ("tree", "dag"):
                self.graphs[name] = spec
                self.columns[name] = spec
                self.lengths.add(identifier(spec["vertices"]))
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
                if spec.get("power_of_two"):
                    require(
                        not offset
                        and 0 <= axis["min"] <= axis["max"] <= 30
                        and element["type"] in ("int", "int64", "real"),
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
            if kind == "word":
                require(ref.endswith("[$i]"), "expected an array of strings")
                continue
            if kind == "row":
                require(
                    "[$i]" in ref
                    and spec["min"] >= -(2**31)
                    and spec["max"] < 2**31
                    and spec["min"] <= spec["max"],
                    "invalid integer row",
                )
                if "length" in spec:
                    self.lengths.add(identifier(spec["length"]))
                else:
                    require(0 <= spec["min_size"] <= spec["max_size"] < 2**31, "invalid row size")
                continue
            if kind == "string":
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
            x.replace("$i", "*") for x in self.columns if self.columns[x]["type"] in ("int", "int64", "real")
        }
        require(set(self.small) <= valid_paths, "unknown oracle.small path")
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
                        and (graph["type"] == "tree" or graph["edges"] in seen),
                        "read graph dimensions first",
                    )
                expected = self.fields[name]["length"] if "[$i]" in ref else None
                require(repeat == expected, f"incorrect repeat for {ref}")
                if repeat:
                    require(
                        self.row_offset(row) == self.fields[name].get("offset", 0)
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
                seen.add(ref)
        require(seen == set(self.columns), "incomplete layout")
        if self.vector:
            k = self.output["length"]
            shift = self.output.get("offset", 0)
            require(type(shift) is int and -(2**31) < shift < 2**31, "invalid output offset")
            if type(k) is int:
                require(0 <= k < 2**31 and not shift, "invalid fixed output length")
            else:
                require(
                    k in self.fields
                    and self.fields[k]["type"] in ("int", "int64")
                    and self.fields[k]["min"] + shift >= 0,
                    "unknown vector length",
                )
        self.exponential = any(f.get("power_of_two") for f in self.fields.values())
        if self.output.get("power_of_two"):
            require(
                self.kind == "real_vector" and type(k) is str and not shift and self.fields[k]["max"] <= 30,
                "invalid power-of-two output length",
            )
        self.shifted = (
            self.exponential
            or any(f.get("offset") for f in self.fields.values() if f["type"] == "array")
            or (
                self.kind == "vector"
                and (isinstance(self.output["length"], int) or bool(self.output.get("offset")))
            )
        )
        from domains import Domain

        self.domain = Domain(self)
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
        k = self.output["length"]
        if type(k) is int:
            return k
        return extent(self.output, obj[k] if obj is not None else self.small_bounds(k)[1])

    def output_limit(self, obj, memory):
        # A signed int64 plus its separator takes at most 21 bytes. Also
        # reserve space for tokenization and conversion in the driver.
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
            if spec["type"] == "array" and spec["element"]["type"] == "word":
                lo, hi = self.word_bounds(spec["element"], False)
                if any(not lo <= len(s) <= hi for s in obj[key]):
                    return False
        for key in self.derived:
            lo, hi = self.small_bounds(key)
            if not lo <= obj[key] <= hi:
                return False
        for i, refs in self.refs(obj):
            for ref in refs:
                path = ref.replace("$i", "*")
                if path not in self.small:
                    continue
                name, _, attr = ref.partition("[$i]")
                value = obj[name] if name == ref else obj[name][i]
                if attr:
                    value = value[attr[1:]]
                lo, hi = self.small[path]
                if not lo <= value <= hi:
                    return False
        return True

    def input_bytes(self, small=False):
        # Conservative estimate for constructing the test in the Python driver.
        def maximum(name):
            return self.small_bounds(name)[1] if small else self.fields[name]["max"]

        size = 0
        for spec in self.fields.values():
            if spec["type"] in ("array", "string"):
                count = extent(spec, maximum(spec["length"]))
                if spec["type"] == "string":
                    size += 4 * count
                elif spec["element"]["type"] == "word":
                    elem = spec["element"]
                    total = count * self.word_bounds(elem, not small)[1]
                    size += count * 160 + 4 * min(total, elem.get("total", total))
                elif spec["element"]["type"] == "string":
                    size += count * (128 + 4 * maximum(spec["element"]["length"]))
                else:
                    size += count * (160 + 128 * len(spec["element"].get("fields", {})))
            elif spec["type"] in ("tree", "dag"):
                size += 320 * maximum(spec.get("edges", spec["vertices"]))
        for ref, spec in self.columns.items():
            if spec["type"] == "row":
                width = maximum(spec["length"]) if "length" in spec else spec["max_size"]
                size += 40 * width * maximum(self.fields[ref.partition("[")[0]]["length"])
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
            for i in range(extent(self.row_spec(row), obj[row["repeat"]]) if "repeat" in row else 1):
                yield i, row["read"]

    def _build(self, get):
        obj = {}
        for i, refs in self.refs(obj):
            for ref in refs:
                spec = self.columns[ref]
                value = get(ref, spec, obj, i)
                if ref in self.graphs:
                    from graphs import graph_ok

                    require(graph_ok(spec, obj, value), "invalid graph")
                elif spec["type"] == "row":
                    width = obj[spec["length"]] if "length" in spec else None
                    require(
                        (
                            len(value) == width
                            if width is not None
                            else spec["min_size"] <= len(value) <= spec["max_size"]
                        )
                        and all(spec["min"] <= v <= spec["max"] for v in value)
                        and (not spec.get("positive_sum") or sum(value) > 0),
                        "invalid integer row",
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
                        len(value) == obj[spec["length"]] + spec.get("offset", 0)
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
                count = obj[spec["vertices"]] - 1 if spec["type"] == "tree" else obj[spec["edges"]]
                try:
                    return [(int(next(tokens)), int(next(tokens))) for _ in range(count)]
                except (StopIteration, ValueError):
                    raise Failure("InvalidContract", "invalid edge list") from None
            if spec["type"] == "row":
                width = obj[spec["length"]] if "length" in spec else int(next(tokens, "-1"))
                require(0 <= width <= spec.get("max_size", 2**31 - 1), "invalid row width")
                values = []
                for _ in range(width):
                    token = next(tokens, None)
                    require(token is not None, "truncated row")
                    values.append(int(token))
                return values
            if spec.get("spaced"):
                parts = []
                for _ in range(obj[spec["length"]] + spec.get("offset", 0)):
                    part = next(tokens, "")
                    require(len(part) == 1, "expected a single character")
                    parts.append(part)
                return "".join(parts)
            if (
                spec["type"] == "string"
                and not spec.get("implicit_length")
                and not (obj[spec["length"]] + spec.get("offset", 0))
            ):
                return ""
            token = next(tokens, None)
            require(token is not None, f"missing input at {ref}")
            if spec["type"] in ("word", "string"):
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
                if ref in self.graphs:
                    tokens.extend(f"{u} {v}\n" for u, v in obj[ref])
                    continue
                name, _, attr = ref.partition("[$i]")
                value = obj[name] if name == ref else obj[name][i]
                col = self.columns[ref]
                if attr:
                    value = value[attr[1:]]
                if col["type"] == "row" or col.get("spaced"):
                    if "length" not in col:
                        tokens.append(str(len(value)))
                    tokens.extend(map(str, value))
                else:
                    tokens.append(str(value))
            rows.append(" ".join(tokens).strip())
        return "\n".join(rows) + "\n"

    def draw(self, rng, trial, production=False, size=None):
        remaining = {}

        def pick(ref, i, lo, hi, real=False):
            if ref in self.lengths and size is not None:
                return min(max(size, lo), hi)
            if production and ref in self.fields:
                return hi
            if trial < 2:
                return (lo, hi)[trial]
            if trial == 2:
                return (lo, hi)[i % 2]
            if real:
                return max(lo, min(hi, round(rng.uniform(lo, hi), 8)))
            return rng.randint(lo, hi)

        relations = self.domain.bounds
        if relations.order:
            choose = relations.draw({} if production else self.small, pick)

        def get(ref, spec, obj, i):
            if relations.order and (key := ref.replace("$i", "*")) in relations.limits:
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
                    obj[spec["length"]]
                    if "length" in spec
                    else (spec["max_size"] if production else rng.randint(spec["min_size"], spec["max_size"]))
                )
                values = [
                    rng.randint(spec["min"], spec["max"]) if trial > 1 else (spec["min"], spec["max"])[trial]
                    for _ in range(width)
                ]
                if spec.get("positive_sum") and sum(values) <= 0:
                    require(width and spec["max"] > 0, "infeasible positive row")
                    values[:] = [spec["max"]] * width
                return values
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
                n = obj[spec["length"]] + spec.get("offset", 0)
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
                if spec["type"] == "string":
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
        if self.witness:
            word = text.strip()
            for key, spec in self.fields.items():
                if spec["type"] == "string":
                    it = iter(obj[key])
                    if not all(c in it for c in word):
                        raise Failure("InvalidOutput", "witness is not a common subsequence")
            return len(word)
        expected = self.answer_size(obj)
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
                items = list(map(int, values))
                if "modulus" in self.output and any(not 0 <= v < self.output["modulus"] for v in items):
                    raise ValueError
                if any(not -(2**63) <= v < 2**63 for v in items):
                    raise ValueError
                return items
            if self.labels:
                return self.labels.index(values[0])
            x = int(values[0])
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
                        lines.append(f"{TYPES[col['type']]} {attr};")
                    lines.append("};")
                else:
                    item_type = TYPES[item["type"]]
                typ = f"vector<{item_type}>"
            lines.append(f"{typ} {name};")
        lines.extend(["};", f"using Answer = {TYPES[self.kind]};", "Input read_input() {", "Input x{};"])
        for row in self.data["input"]:
            if "repeat" in row:
                offset = self.row_offset(row)
                n = row["repeat"] + (f"{offset:+d}LL" if offset else "")
                n = f"(1LL << x.{n})" if self.row_spec(row).get("power_of_two") else "x." + n
                for key in dict.fromkeys(ref.partition("[")[0] for ref in row["read"]):
                    lines.append(f"x.{key}.resize({n});")
                lines.append(f"for (long long i = 0; i < {n}; ++i) {{")
            for ref in row["read"]:
                spec = self.columns[ref]
                if ref in self.graphs:
                    count = spec["vertices"] + "-1" if spec["type"] == "tree" else spec["edges"]
                    lines.append(f"x.{ref}.resize(x.{count}); for(auto& [u,v] : x.{ref}) cin >> u >> v;")
                    continue
                if spec["type"] == "row" or spec.get("spaced"):
                    target = "x." + ref.replace("$i", "i")
                    width = "x." + spec["length"] if "length" in spec else "width"
                    lines.append("{")
                    if width == "width":
                        lines.append("size_t width;cin>>width;")
                    lines.append(
                        f"{target}.resize({width}{spec.get('offset', 0):+d});for(auto& v:{target})cin>>v;}}"
                    )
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
        if self.floating and self.vector:
            lines.append("cout<<setprecision(20);")
        if self.labels:
            lines.append(f'cout<<(answer?"{self.labels[1]}":"{self.labels[0]}")<<char(10);')
        elif self.vector and self.output.get("line") == "space":
            lines.append(
                """for(size_t i=0;i<answer.size();++i){if(i)cout<<' ';cout<<answer[i];}cout<<char(10);"""
            )
        elif self.vector:
            lines.append(r"for (auto x : answer) cout << x << '\n';")
        else:
            lines.append(r"cout << setprecision(20) << answer << '\n';")
        return "\n".join(lines + ["}", ""])
