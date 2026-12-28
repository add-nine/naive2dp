"""Construction and validation of dependent input domains."""

from itertools import pairwise
from math import gcd

from contract import extent, require
from inequalities import Inequalities


def gcd_range(schema, rule, ranges):
    key, g = rule["array"], rule["value"]
    length = schema.fields[key]["length"]
    lo, hi = ranges.get(key + "[*]", schema.small_bounds(key + "[$i]"))
    a, b = (lo + g - 1) // g, hi // g
    n = ranges.get(length, schema.small_bounds(length))[0]
    return a <= b and (a == 1 or (n >= 2 and a < b))


DIRECTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def follow_walk(x, rule, rng=None):
    h, w = (x[k] for k in rule["shape"])
    i, j = (x[k] for k in rule["start"])
    if not (1 <= i <= h and 1 <= j <= w):
        return False
    for row in x[rule["array"]]:
        op = rule["move"]
        di, dj = DIRECTIONS[row[op]]
        if not (1 <= i + di <= h and 1 <= j + dj <= w):
            if rng is None:
                return False
            legal = [c for c, (a, b) in DIRECTIONS.items() if 1 <= i + a <= h and 1 <= j + b <= w]
            row[op] = rng.choice(legal)
            di, dj = DIRECTIONS[row[op]]
        i += di
        j += dj
    return True


def prime_in_range(lo, hi, start):
    from series_product import prime

    for v in range(start, hi + 1):
        if prime(v):
            return v
    for v in range(start - 1, lo - 1, -1):
        if prime(v):
            return v
    return None


def query_cells(x, rule, schema):
    for rec in x[rule["queries"]]:
        *plane, i, j = (rec[k] - 1 for k in rule["coords"])
        if plane:
            i += plane[0] * x[schema.fields[rule["array"]]["length"]]
        yield i, j


class Domain:
    def __init__(self, schema):
        self.schema = schema
        self.cases = schema.data.get("cases")
        self.constraints = schema.data.get("constraints", [])
        self.structural = [
            r for r in self.constraints if r["kind"] not in ("bound", "sum_bound", "product_bound")
        ]
        columns = {k.replace("$i", "*"): v for k, v in schema.columns.items()}
        self.bounds = Inequalities(self.constraints, columns, schema.fields)
        self.total = {}
        self.string_total = {}
        self.area = {}
        self.witness = None
        self.trees = {}
        self.arities = {}
        if self.cases:
            require(
                1 <= self.cases["min"] <= self.cases["max"] < 2**31
                and self.cases["name"] not in schema.fields,
                "declare positive bounds for the case count",
            )
        self.dominance = None
        self.pins = {}
        self.counts = {}
        self.relative_counts = set()
        self.count_divisors = {}
        used = set()
        capped = {}
        self.ordered_columns = {}
        self.unequal_columns = set()
        for rule in self.structural:
            kind = rule["kind"]
            if kind == "prime":
                key = rule["field"]
                spec = schema.fields.get(key, {})
                require(
                    key not in used
                    and key not in self.bounds.limits
                    and key not in schema.lengths
                    and spec.get("type") in ("int", "int64")
                    and 2 <= spec["min"] <= spec["max"] < 1 << 31
                    and not any(
                        t is not rule and key in (*t.get("fields", ()), t.get("field"))
                        for t in self.structural
                    ),
                    "prime needs an independent positive integer between 2 and 2^31-1",
                )
                lo, hi = schema.small_bounds(key)
                require(prime_in_range(lo, hi, lo) is not None, "no prime in observation range")
                used.add(key)
                continue
            if kind == "substring_bound":
                key, words = rule["array"], rule["words"]
                queries = schema.fields.get(key, {})
                strings = schema.fields.get(words, {})
                elem = strings.get("element", {})
                require(
                    len(self.constraints) == 1
                    and set(queries) == {"type", "length", "element"}
                    and set(strings) == {"type", "length", "element"}
                    and queries["length"] != strings["length"]
                    and queries["element"]["type"] == "int64"
                    and elem.get("type") == "word"
                    and elem["min_size"] >= 1
                    and schema.fields[strings["length"]]["min"] >= 1
                    and key + "[*]" not in schema.small,
                    "use independent word and rank arrays with positive word lengths",
                )
                if rule["sorted"]:
                    n, q = strings["length"], queries["length"]
                    # Drawing distinct ranks can shorten Q. Other fields must keep their shape.
                    axes = ("length", "add_length", "layers", "vertices", "factor", "edges")
                    require(
                        not schema.conditional
                        and all(
                            q != spec.get(axis)
                            for name, field in schema.fields.items()
                            if name != key
                            for spec in (field, field.get("element", {}))
                            for axis in axes
                        ),
                        "use a separate count for increasing ranks",
                    )
                    for production in (False, True):
                        a = schema.word_bounds(elem, production)[0]
                        low = schema.fields[n]["min"] if production else schema.small_bounds(n)[0]
                        need = schema.fields[q]["min"] if production else schema.small_bounds(q)[0]
                        require(
                            need <= low * a * (a + 1) // 2,
                            "too many distinct ranks for the shortest inputs",
                        )
                continue
            if kind == "query_cells":
                key, queries = rule["array"], rule["queries"]
                f = schema.fields.get(key, {})
                q = schema.fields.get(queries, {})
                e = f.get("element", {})
                cols = q.get("element", {}).get("fields", {})
                axes = ([f["layers"]] if "layers" in f else []) + [f.get("length"), e.get("length")]
                refs = rule["coords"]
                c = rule["exclude"]
                require(
                    len(self.structural) == 1
                    and set(f) <= {"type", "length", "element", "layers"}
                    and set(e) == {"type", "length", "alphabet"}
                    and e["type"] == "string"
                    and isinstance(c, str)
                    and len(c) == 1
                    and c in e["alphabet"]
                    and len(e["alphabet"]) > 1
                    and len(refs) == len(axes)
                    and len(set(refs)) == len(refs)
                    and not schema.conditional
                    and all(
                        schema.fields[axis]["min"] >= 1
                        and cols.get(k, {}).get("min", 0) >= 1
                        and {"kind": "bound", "left": queries + "[*]." + k, "right": axis} in self.constraints
                        for k, axis in zip(refs, axes, strict=True)
                    ),
                    "use one record array with 1-based coordinates bounded by the grid dimensions",
                )
                continue
            if kind == "joint_permutation":
                keys = rule["arrays"]
                pins = rule["fixed"]
                size = schema.fields.get(keys[0], {}).get("length")
                low = schema.fields.get(size, {}).get("min", 0)
                require(
                    low >= 1
                    and len(set(keys)) == len(keys)
                    and all(
                        k not in used
                        and k not in self.bounds.rows
                        and k + "[*]" not in schema.small
                        and schema.fields.get(k, {}).get("length") == size
                        and set(schema.fields[k]) == {"type", "length", "element"}
                        and schema.fields[k]["type"] == "array"
                        and schema.fields[k]["element"]["type"] in ("int", "int64")
                        for k in keys
                    )
                    and len({(k, i) for k, i, v in pins}) == len(pins)
                    and len({v for k, i, v in pins}) == len(pins)
                    and all(k in keys and 1 <= i <= low and 1 <= v <= low * len(keys) for k, i, v in pins),
                    "joint permutation needs independent arrays of equal length and distinct valid fixed entries",
                )
                used.update(keys)
                continue
            if kind == "partial_permutation":
                key = rule["array"]
                spec = schema.fields.get(key, {})
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and key + "[*]" not in schema.small
                    and spec.get("type") == "array"
                    and spec["element"]["type"] == "int"
                    and type(rule["missing"]) is int
                    and rule["base"] in (0, 1)
                    and schema.fields[spec["length"]]["min"] >= 1
                    and not rule["base"]
                    <= rule["missing"]
                    < rule["base"] + schema.fields[spec["length"]]["max"],
                    "use a distinct sentinel and restrict the permutation length instead of its elements",
                )
                used.add(key)
                continue
            if kind == "index_upper":
                key = rule["array"]
                ref = key + "[*]"
                spec = schema.fields.get(key, {})
                require(
                    key not in used
                    and spec.get("type") == "array"
                    and spec["element"]["type"] in ("int", "int64")
                    and spec["element"]["min"] <= rule["offset"] + 1
                    and schema.small_bounds(key + "[$i]")[0] <= rule["offset"] + 1
                    and ref not in self.bounds.floors
                    and len(self.bounds.parents.get(ref, ())) == 1,
                    "index bounds require an independent array with a feasible first value",
                )
                used.add(key)
                continue
            if kind == "same_multiset":
                a, b = rule["left"], rule["right"]

                def ranges(ref, parents=self.bounds.parents):
                    return sorted((v.right, v.a, v.b, v.c, v.d, v.base) for v in parents.get(ref + "[*]", ()))

                require(
                    a != b
                    and a not in used
                    and b not in used
                    and schema.fields.get(a, {}).get("element", {}).get("type") in ("int", "int64")
                    and schema.fields[a] == schema.fields.get(b)
                    and ranges(a) == ranges(b)
                    and all(
                        t + "[*]" not in self.bounds.floors and t + "[*]" not in schema.small for t in (a, b)
                    ),
                    "same_multiset requires two integer arrays of equal length and bounds",
                )
                used.update((a, b))
                continue
            if kind == "equal_counts":
                key = rule["array"]
                item = schema.fields.get(key, {})
                a, b = rule["letters"]
                require(
                    key not in used
                    and item.get("type") == "string"
                    and len(item["alphabet"]) >= 3
                    and a != b
                    and all(len(t) == 1 and t in item["alphabet"] for t in (a, b))
                    and schema.fields[item["length"]]["min"] >= 2
                    and not any(item.get(k) for k in ("scale", "offset", "power_base", "power_of_two"))
                    and not any(t.get("array") == key and t is not rule for t in self.structural),
                    "equal positive counts require two distinct letters, a spare letter and length at least 2",
                )
                used.add(key)
                continue
            if kind == "distinct_words":
                key = rule["array"]
                arr = schema.fields.get(key, {})
                row = arr.get("element", {})
                n, w = arr.get("length"), row.get("length")
                require(
                    key not in used
                    and row.get("type") == "string"
                    and w in schema.fields
                    and len(row["alphabet"]) ** schema.fields[w]["max"] < 2**63
                    and not any(
                        f.get(t)
                        for f in (arr, row)
                        for t in ("offset", "scale", "power_of_two", "power_base")
                    )
                    and any(
                        edge.base == len(row["alphabet"]) and edge.right == w and edge.c <= 0
                        for edge in self.bounds.parents.get(n, ())
                    ),
                    "distinct grid rows require an explicit N <= B^K for alphabet size B",
                )
                used.add(key)
                continue
            if kind == "surjective":
                key, k = rule["array"], rule["size"]
                arr = schema.fields.get(key, {})
                n = arr.get("length")
                ref = key + "[*]"
                col = columns.get(ref, {})
                require(
                    key not in used
                    and col.get("type") == "int"
                    and col["min"] == 1
                    and ref not in schema.small
                    and schema.fields.get(k, {}).get("min", 0) >= 1
                    and not (arr.get("offset") or arr.get("scale") or arr.get("power_of_two"))
                    and all(
                        any(
                            e.right == b and (e.a, e.b, e.c, e.d) == (0, 1, 0, 1)
                            for e in self.bounds.parents.get(a, ())
                        )
                        for a, b in ((ref, k), (k, n))
                    )
                    and ref not in self.bounds.floors
                    and len(self.bounds.parents[ref]) == 1,
                    "surjective requires 1 <= A <= K and K <= N",
                )
                used.add(key)
                continue
            if kind == "symmetric":
                key = rule["array"]
                arr = schema.fields.get(key, {})
                row = arr.get("element", {})
                require(
                    key not in used
                    and row.get("type") == "row"
                    and row.get("length") == arr.get("length")
                    and not (
                        row.get("upper") or row.get("offset") or arr.get("offset") or arr.get("power_of_two")
                    )
                    and row["min"] <= rule["diagonal"] <= row["max"],
                    "expected a square integer matrix with an admissible diagonal",
                )
                used.add(key)
                continue
            if kind == "simple":
                key, n = rule["array"], rule["vertices"]
                arr = schema.fields.get(key, {})
                m = arr.get("length")
                refs = [key + "[*]." + v for v in rule["ends"]]
                require(
                    key not in used
                    and len(set(refs)) == 2
                    and m != n
                    and schema.fields.get(n, {}).get("min", 0) > 0
                    and not arr.get("offset")
                    and all(
                        columns.get(r, {}).get("min") == 1
                        and r not in schema.small
                        and len(self.bounds.parents.get(r, ())) == 1
                        and r not in self.bounds.floors
                        and {"kind": "bound", "left": r, "right": n} in self.constraints
                        for r in refs
                    )
                    and not any(e.right in refs for edges in self.bounds.parents.values() for e in edges)
                    and any(
                        e.right == n and (e.a, e.b, e.c, e.d) == (1, -1, 0, 2)
                        for e in self.bounds.parents.get(m, ())
                    ),
                    "simple requires 1 <= u,v <= N and M <= N*(N-1)/2",
                )
                used.add(key)
                continue
            if kind == "connected":
                key, n = rule["array"], rule["vertices"]
                spec = schema.fields.get(key, {})
                m = spec.get("length")
                a, b = rule["ends"]
                first, second = (key + "[*]." + v for v in (a, b))
                parents = self.bounds.parents

                def bounded(ref, high, parents=parents):
                    es = parents.get(ref, [])
                    return (
                        len(es) == 1
                        and es[0].right == high
                        and (es[0].a, es[0].b, es[0].c, es[0].d) == (0, 1, 0, 1)
                    )

                require(
                    key not in used
                    and a != b
                    and m in schema.fields
                    and n in schema.fields
                    and m != n
                    and not spec.get("offset")
                    and schema.fields[n].get("min", 0) >= 1
                    and any(e.right == m and (e.a, e.b, e.c, e.d) == (0, 1, 1, 1) for e in parents.get(n, []))
                    and all(
                        columns.get(r, {}).get("min") == 1
                        and columns[r]["max"] == schema.fields[n]["max"]
                        and not columns[r].get("when")
                        and r not in schema.small
                        for r in (first, second)
                    )
                    and (bounded(first, n) or bounded(first, second))
                    and bounded(second, n)
                    and not any(
                        e.right in (first, second) and e.left != first
                        for edges in parents.values()
                        for e in edges
                    ),
                    "connected needs N <= M+1 and 1-based endpoints bounded by N",
                )
                used.add(key)
                continue
            if kind == "unequal":
                key = rule["array"]
                refs = [key + "[*]." + rule[v] for v in ("left", "right")]
                fields = [columns.get(r, {}) for r in refs]
                require(
                    len(set(refs)) == 2
                    and not self.unequal_columns.intersection(refs)
                    and all(f.get("type") in ("int", "int64") and not f.get("when") for f in fields)
                    and fields[0] == fields[1]
                    and fields[0]["min"] < fields[0]["max"]
                    and all("[*]" not in e.right for r in refs for e in self.bounds.parents.get(r, ()))
                    and not any(e.right in refs for edges in self.bounds.parents.values() for e in edges)
                    and not any(
                        t.get("array") == key
                        and t is not rule
                        and (
                            t["kind"] not in ("distinct", "increasing")
                            or key + "[*]." + t.get("member", "") in refs
                        )
                        for t in self.structural
                    ),
                    "expected separate integer fields of the same record with matching ranges",
                )
                self.unequal_columns.update(refs)
                continue
            if kind == "permutation_columns":
                key = rule["array"]
                spec = schema.fields.get(key, {})
                cols = spec.get("element", {}).get("fields", {})
                members = rule["members"]
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and not spec.get("offset")
                    and members
                    and len(set(members)) == len(members)
                    and all(
                        col in cols
                        and cols[col]["type"] in ("int", "int64")
                        and cols[col]["min"] == 1
                        and cols[col]["max"] == schema.fields[spec["length"]]["max"]
                        and f"{key}[*].{col}" not in schema.small
                        for col in members
                    ),
                    "expected independent permutation columns",
                )
                used.add(key)
                continue
            if kind in ("permutation_grid", "permutation_rows"):
                key = rule["array"]
                spec = schema.fields.get(key, {})
                row = spec.get("element", {})
                path = f"{key}[*]"
                if member := rule.get("member"):
                    row = row.get("fields", {}).get(member, {})
                    path += "." + member
                require(
                    (path if rule.get("member") else key) not in used
                    and row.get("type") == "row"
                    and "length" in row
                    and path not in schema.small
                    and not row.get("offset")
                    and not spec.get("offset")
                    and schema.fields[spec["length"]]["min"] >= 1
                    and schema.fields[row["length"]]["min"] >= 1
                    and row["min"] == rule["base"]
                    and row["max"]
                    == rule["base"]
                    - 1
                    + (schema.fields[spec["length"]]["max"] if kind == "permutation_grid" else 1)
                    * schema.fields[row["length"]]["max"],
                    "expected permutation over positive matrix dimensions",
                )
                used.add(path if rule.get("member") else key)
                continue
            if kind == "disjoint":
                keys = rule["fields"]
                fixed = rule["exclude"]
                require(
                    keys and len(fixed) == len(set(fixed)), "distinct needs fields and distinct constants"
                )
                ranges = set()
                size = 0
                for key in keys:
                    spec = schema.fields.get(key, {})
                    elem = spec.get("element", spec)
                    require(
                        key not in used
                        and key not in schema.lengths
                        and key not in self.bounds.scalars
                        and key not in self.bounds.rows
                        and spec.get("type") in ("array", "int", "int64")
                        and elem.get("type") in ("int", "int64"),
                        "distinct requires independent integer fields",
                    )
                    used.add(key)
                    size += (
                        extent(spec, schema.fields[spec["length"]]["max"]) if spec["type"] == "array" else 1
                    )
                    ranges.add((elem["min"], elem["max"]))
                require(len(ranges) == 1, "joint distinct fields must use the same range")
                lo, hi = ranges.pop()
                require(
                    size <= hi - lo + 1 - sum(lo <= v <= hi for v in fixed),
                    "too few values for distinct fields",
                )
                continue
            if kind == "intervals":
                key = rule["array"]
                spec = schema.fields.get(key, {})
                row = spec.get("element", {}).get("fields", {})
                a, b = rule["first"], rule["second"]
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and a != b
                    and a in row
                    and b in row
                    and row[a]["type"] in ("int", "int64")
                    and row[a] == row[b]
                    and spec.get("length") in schema.fields
                    and not any(spec.get(k) for k in ("offset", "scale", "add_length", "power_of_two")),
                    "disjoint requires two independent endpoint columns with identical integer ranges",
                )
                n = spec["length"]
                low, high = schema.small_bounds(key + "[$i]." + a)
                require(
                    (low, high) == tuple(schema.small_bounds(key + "[$i]." + b))
                    and high - low + 1 >= schema.small_bounds(n)[1]
                    and row[a]["max"] - row[a]["min"] + 1 >= schema.fields[n]["max"],
                    "provide at least one value per interval and equal endpoint ranges",
                )
                used.add(key)
                continue
            if kind == "endpoints":
                key = rule["array"]
                fields = schema.fields.get(key, {})
                row = fields.get("element", {}).get("fields", {})
                a, b = rule["first"], rule["second"]
                n = fields.get("length")
                require(
                    key not in used
                    and a != b
                    and a in row
                    and b in row
                    and n in schema.fields
                    and not fields.get("offset")
                    and not fields.get("power_of_two")
                    and not fields.get("add_length"),
                    "two endpoint columns of a record array required",
                )
                used.add(key)
                for c in (a, b):
                    ref = key + "[*]." + c
                    bounds = [r for r in self.constraints if r.get("left") == ref and r["kind"] == "bound"]
                    require(
                        row[c]["type"] == "int"
                        and row[c]["min"] == 1
                        and row[c]["max"] == 2 * schema.fields[n]["max"]
                        and bounds == [{"kind": "bound", "left": ref, "right": n, "coeff": [0, 2, 0, 1]}],
                        "specify 1 <= endpoints <= 2 * length",
                    )
                    require(
                        ref not in schema.oracle.get("small", {}),
                        "restrict the length instead of individual endpoints",
                    )
                continue
            if kind == "superincreasing":
                from superincreasing import Dominance

                self.dominance = Dominance.read(schema, rule, self.constraints)
                continue
            if kind == "gcd":
                key = rule["array"]
                spec = schema.fields.get(key, {})
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and spec.get("type") == "array"
                    and spec["element"]["type"] in ("int", "int64")
                    and not any(item in spec for item in ("offset", "scale", "power_of_two", "add_length"))
                    and schema.fields[spec["length"]]["min"] >= 1
                    and spec["element"]["min"] >= 1
                    and type(rule["value"]) is int
                    and rule["value"] >= 1
                    and gcd_range(schema, rule, schema.small)
                    and (
                        schema.fields[spec["length"]]["min"] >= 2 or spec["element"]["min"] <= rule["value"]
                    ),
                    "gcd needs a positive integer array and a feasible gcd",
                )
                used.add(key)
                continue
            if kind == "walk":
                key = rule["array"]
                op = schema.fields.get(key, {}).get("element", {}).get("fields", {}).get(rule["move"], {})
                require(
                    key not in used and op.get("type") == "char" and set(op["alphabet"]) == DIRECTIONS.keys(),
                    "walk needs a UDLR direction column",
                )
                for start, axis in zip(rule["start"], rule["shape"], strict=True):
                    require(
                        start in schema.fields
                        and axis in schema.fields
                        and schema.fields[start].get("min") == 1
                        and schema.fields[axis].get("min", 0) >= 2
                        and {"kind": "bound", "left": start, "right": axis} in self.constraints,
                        "use 1-based start coordinates bounded by grid dimensions of at least two",
                    )
                used.add(key)
                continue
            if kind == "ballot":
                key, up, down = (rule[k] for k in ("array", "up", "down"))
                spec = schema.fields.get(key, {})
                elem = spec.get("element", {})
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and key + "[*]" not in schema.small
                    and up != down
                    and spec.get("type") == "array"
                    and {spec.get("length"), spec.get("add_length")} == {up, down}
                    and not spec.get("offset")
                    and elem.get("type") in ("int", "int64")
                    and elem["max"] == elem["min"] + 1
                    and any(
                        b["kind"] == "bound"
                        and b["left"] == down
                        and b["right"] == up
                        and b.get("coeff", [0, 1, 0, 1]) in ([0, 1, 0, 1], [0, 1, -1, 1])
                        for b in self.constraints
                    ),
                    "ballot needs two consecutive values, length A+B and B <= A or B <= A-1",
                )
                used.add(key)
                continue
            if kind == "balance":
                key = rule["array"]
                row = schema.fields.get(key, {}).get("element", {}).get("fields", {})
                op = row.get(rule["op"], {})
                a, b = rule["add"], rule["remove"]
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and op.get("type") == "char"
                    and row.get(rule["key"], {}).get("type") in ("int", "int64")
                    and all(isinstance(c, str) and len(c) == 1 and c in op["alphabet"] for c in (a, b))
                    and a != b,
                    "invalid operation or key for balance",
                )
                used.add(key)
                continue
            if kind == "sum_upper":
                key = rule["left"]
                a, b = rule["terms"]
                require(
                    key not in schema.lengths
                    and key not in (a, b)
                    and all(schema.fields[n]["type"] in ("int", "int64") for n in (key, a, b))
                    and schema.fields[key]["min"]
                    <= schema.fields[a]["min"] + schema.fields[b]["min"] + rule["offset"]
                    and key not in self.bounds.limits,
                    "expected an independent scalar below two dimensions",
                )
                continue
            if kind == "letter":
                key, c = rule["array"], rule["letter"]
                spec = schema.fields.get(key, {})
                require(
                    key not in self.pins
                    and key not in self.counts
                    and key not in used
                    and spec.get("type") == "string"
                    and len(c) == 1
                    and c in spec["alphabet"]
                    and not any(spec.get(k) for k in ("offset", "scale", "power_base", "power_of_two"))
                    and 1 <= rule["index"] <= schema.fields[spec["length"]]["min"],
                    "fixed character must be present for every allowed length",
                )
                self.pins[key] = rule
                used.add(key)
                continue
            if kind == "cell":
                key, c = rule["array"], rule["letter"]
                spec = schema.fields.get(key, {})
                elem = spec.get("element", {})
                require(
                    key not in self.pins
                    and key not in self.counts
                    and elem.get("type") == "string"
                    and not any(
                        t.get(f) for t in (spec, elem) for f in ("offset", "power_of_two", "power_base")
                    )
                    and isinstance(c, str)
                    and len(c) == 1
                    and c in elem["alphabet"],
                    "expected one fixed grid cell",
                )
                for name, axis in ((rule["row"], spec["length"]), (rule["col"], elem["length"])):
                    if isinstance(name, str) and name.isdigit():
                        require(
                            1 <= int(name) <= schema.fields[axis]["min"], "fixed cell lies outside a grid"
                        )
                        continue
                    dim = schema.fields.get(name, {})
                    require(
                        dim.get("type") in ("int", "int64")
                        and dim["min"] >= 1
                        and (
                            name == axis
                            or dim["max"] <= schema.fields[axis]["min"]
                            or {"kind": "bound", "left": name, "right": axis} in self.constraints
                        ),
                        "cell index must be within the declared dimension",
                    )
                self.pins[key] = rule
                continue
            if kind == "frequency":
                key, c = rule["array"], rule["letter"]
                spec = schema.fields.get(key, {})
                elem = spec.get("element", spec)
                require(key not in self.pins, "cell and frequency constraints conflict")
                bounds = self.counts.setdefault(key, {})
                if "axis" in rule:
                    require(
                        spec.get("type") == "string"
                        and rule["axis"] == spec["length"]
                        and (not bounds or key in self.relative_counts),
                        "character counts must share the length parameter",
                    )
                    self.relative_counts.add(key)
                    if "divisor" in rule:
                        d = rule["divisor"]
                        require(
                            type(d) is int and d > 0 and rule["min"] == 0 and rule["max"] == 1,
                            "invalid divisor in a character count",
                        )
                        self.count_divisors[key, c] = d
                else:
                    require(key not in self.relative_counts, "all character bounds must use the same unit")
                require(
                    elem.get("type") == "string"
                    and not any(
                        f.get(flag) for f in (spec, elem) for flag in ("offset", "power_base", "power_of_two")
                    )
                    and isinstance(c, str)
                    and len(c) == 1
                    and c in elem["alphabet"]
                    and c not in bounds
                    and type(rule["min"]) is int
                    and type(rule["max"]) is int
                    and 0 <= rule["min"] <= rule["max"],
                    "invalid or duplicate character count",
                )
                bounds[c] = (rule["min"], rule["max"])
                continue
            if kind == "total_product":
                a, b = rule["terms"]
                limit = rule["max"]
                require(
                    self.cases
                    and a in schema.lengths
                    and b in schema.lengths
                    and (a, b) not in self.area
                    and type(limit) is int
                    and schema.fields[a]["min"] >= 1
                    and schema.fields[b]["min"] >= 1
                    and self.cases["min"] * schema.fields[a]["min"] * schema.fields[b]["min"] <= limit,
                    "a total product needs positive dimensions and a feasible case count",
                )
                require(
                    (a == b and schema.fields[a]["max"] ** 2 <= limit)
                    or self.bounds.products.get((a, b), limit + 1) <= limit,
                    "tighten the single-case product limit",
                )
                self.area[a, b] = limit
                continue
            if kind == "string_total":
                key = rule["field"]
                f = schema.fields.get(key, {})
                require(
                    self.cases
                    and (f.get("type") == "string" or "pair_shift" in f)
                    and key not in self.string_total,
                    "sum of lengths requires @cases and a string or array of pair values",
                )
                a = schema.fields[f["length"]]
                low = extent(f, a["min"])
                require(
                    extent(f, a["max"]) + (self.cases["min"] - 1) * low <= rule["max"],
                    "tighten the length upper bound to fit the total",
                )
                self.string_total[key] = rule["max"]
                continue
            if kind == "sum":
                key = rule["field"]
                require(
                    self.cases
                    and schema.fields.get(key, {}).get("type") in ("int", "int64")
                    and schema.fields[key]["min"] >= 0
                    and key not in self.total,
                    "sum requires @cases and a nonnegative integer field",
                )
                self.total[key] = rule["max"]
                require(
                    schema.fields[key]["min"] * self.cases["min"] <= rule["max"],
                    "infeasible total size",
                )
                require(
                    schema.fields[key]["max"]
                    <= rule["max"] - (self.cases["min"] - 1) * schema.fields[key]["min"],
                    "tighten the field upper bound to fit the total",
                )
                continue
            if kind == "occurrence_cap":
                key, member = rule["array"], rule["member"]
                spec = schema.fields.get(key, {})
                ref = key + "[$i]" + ("." + member if member else "")
                col = schema.columns.get(ref, {})
                path = ref.replace("$i", "*")
                # A cap can change this column's value. Other dependent
                # columns must not use that value as an upper bound.
                require(
                    (key not in used or (key in capped and member not in capped[key]))
                    and not any(
                        r["kind"] == "bound"
                        and (r["right"] == path or (r["left"] == path and "[*]" in r["right"]))
                        for r in self.constraints
                    )
                    and spec.get("type") == "array"
                    and col.get("type") in ("int", "int64")
                    and type(rule["max"]) is int
                    and rule["max"] >= 0
                    and type(rule["value"]) is int
                    and col["min"] <= rule["value"] <= col["max"],
                    "expected an integer-array value and a nonnegative count limit",
                )
                used.add(key)
                capped.setdefault(key, set()).add(member)
                lo, hi = schema.small_bounds(ref)
                if path in self.bounds.parents:
                    require(
                        lo != rule["value"] and col["min"] != rule["value"],
                        "a dependent column needs an alternative at its lower bound",
                    )
                require(
                    lo != hi
                    or lo != rule["value"]
                    or extent(spec, schema.small_bounds(spec["length"])[1]) <= rule["max"],
                    "count limit infeasible for the small input range",
                )
                require(
                    col["min"] != col["max"]
                    or extent(spec, schema.fields[spec["length"]]["max"]) <= rule["max"],
                    "count limit infeasible for the input range",
                )
                continue
            if kind == "size_sum":
                key = rule["array"]
                spec = schema.fields.get(key, {})
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and rule["members"] == [""]
                    and type(rule.get("offset")) is int
                    and spec.get("type") == "array"
                    and spec.get("length") == rule["target"]
                    and not any(t in spec for t in ("offset", "scale", "power_of_two", "power_base"))
                    and spec["element"]["type"] in ("int", "int64"),
                    "size-based total needs an independent integer array with that length",
                )
                for production in (False, True):
                    low, high = self.column_limits(rule, production)
                    lengths = schema.fields[rule["target"]]
                    limits = (
                        (lengths["min"], lengths["max"])
                        if production
                        else schema.small_bounds(rule["target"])
                    )
                    require(
                        all(n * low[0] <= n + rule["offset"] <= n * high[0] for n in limits),
                        "infeasible size-based sum",
                    )
                used.add(key)
                continue
            if kind in ("column_sum", "column_limit", "constant_sum", "column_cap"):
                key, target = rule["array"], rule.get("target")
                spec = schema.fields.get(key, {})
                names = rule["members"]
                require(
                    key not in used
                    and target not in used
                    and (
                        target not in self.bounds.scalars
                        or (
                            target not in self.bounds.parents
                            and not any(target in keys for keys in (*self.bounds.sums, *self.bounds.products))
                        )
                    )
                    and key not in self.bounds.rows
                    and target not in schema.lengths
                    and spec.get("type") == "array"
                    and (
                        spec["element"]["type"] == "record"
                        or (names == [""] and spec["element"]["type"] in ("int", "int64"))
                    )
                    and not spec.get("offset")
                    and not spec.get("power_of_two")
                    and names
                    and len(set(names)) == len(names)
                    and (
                        (
                            kind in ("column_cap", "constant_sum")
                            and target is None
                            and type(rule.get("max")) is int
                        )
                        or (
                            kind in ("column_sum", "column_limit")
                            and schema.fields.get(target, {}).get("type") in ("int", "int64")
                        )
                    ),
                    "expected independent integer columns and an integer total",
                )
                used.add(key)
                if target:
                    used.add(target)
                for attr in names:
                    col = spec["element"].get("fields", {"": spec["element"]}).get(attr, {})
                    require(
                        col.get("type") in ("int", "int64") and col["min"] >= 0,
                        "column sums require nonnegative integer columns",
                    )
                for production in (False, True):
                    lo, hi = self.column_limits(rule, production)

                    def bounds(k, full=production):
                        if full:
                            return schema.fields[k]["min"], schema.fields[k]["max"]
                        return schema.small_bounds(k)

                    n, m = bounds(spec["length"])
                    a, b = bounds(target) if target else (0, rule["max"])
                    if kind == "constant_sum":
                        require(
                            not spec.get("scale") and rule["max"] >= 0,
                            "expected a nonnegative constant sum on an unscaled array",
                        )
                        a = b
                    # A sum used as an upper bound can be raised without
                    # breaking dependent inequalities, but never lowered.
                    if kind == "column_limit":
                        require(m * sum(lo) <= b and not spec.get("scale"), "infeasible column limit")
                        continue
                    if target in self.bounds.scalars:
                        require(n * sum(hi) >= b, "dependent sum must allow the full upper bound")
                    require(
                        m * sum(lo) <= b and n * sum(hi) >= a,
                        "infeasible column sum at a length boundary",
                    )
                continue
            if kind == "noncollinear":
                key = rule["array"]
                spec = schema.fields.get(key, {})
                attrs = spec.get("element", {}).get("fields", {})
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and spec.get("type") == "array"
                    and rule["x"] != rule["y"]
                    and all(attrs.get(rule[j], {}).get("type") in ("int", "int64") for j in ("x", "y")),
                    "noncollinear needs two independent integer coordinates",
                )
                used.add(key)
                continue
            if kind == "cover":
                key = rule["array"]
                fi = schema.fields.get(key, {})
                n = rule["size"]
                m = fi.get("length")
                links = key + "[*]."
                l, r = links + rule["left"], links + rule["right"]
                require(
                    key not in used
                    and fi.get("type") == "array"
                    and not fi.get("offset")
                    and fi["element"].get("type") == "record"
                    and n in schema.fields
                    and n != m
                    and schema.fields[n]["min"] >= 1
                    and schema.fields[m]["min"] >= 1
                    and all(
                        c in columns and columns[c].get("min") == 1 and columns[c]["type"] in ("int", "int64")
                        for c in (l, r)
                    )
                    and all(
                        {"kind": "bound", "left": x, "right": y} in self.constraints
                        for x, y in ((l, r), (r, n))
                    ),
                    "cover requires ordered endpoints between 1 and the declared length",
                )
                if rule["distinct"]:
                    size = schema.fields[n]["min"]
                    require(
                        schema.fields[m]["max"] <= size * (size + 1) // 2
                        or {"kind": "bound", "left": m, "right": n, "coeff": [1, 1, 0, 2]}
                        in self.constraints,
                        "distinct intervals require M <= N*(N+1)/2",
                    )
                used.add(key)
                continue
            if kind == "parents":
                key, base = rule["array"], rule["base"]
                f = schema.fields.get(key, {})
                require(
                    key not in used
                    and key not in self.bounds.rows
                    and base in (0, 1)
                    and f.get("type") == "array"
                    and f.get("offset") == -1
                    and not any(k in f for k in ("power_of_two", "scale", "add_length"))
                    and schema.fields[f["length"]]["min"] >= 1
                    and f["element"].get("type") == "int"
                    and f["element"].get("min") == base
                    and f["element"].get("max") == base + max(0, schema.fields[f["length"]]["max"] - 2)
                    and key + "[*]" not in schema.small,
                    "expected an array of earlier parent indices",
                )
                if "max_children" in rule:
                    require(
                        type(rule["max_children"]) is int
                        and rule["max_children"] > 0
                        and "arity" not in rule,
                        "use a positive bound on the number of children",
                    )
                if "arity" in rule:
                    n = f["length"]
                    d = rule["arity"]
                    require(
                        type(d) is int and 1 <= d < 2**31 and self.arities.setdefault(n, d) == d,
                        "expected a common positive arity",
                    )
                    lo, hi = schema.small_bounds(n)
                    require(lo + (1 - lo) % d <= hi, "no full tree in the declared size range")
                used.add(key)
                continue
            if kind == "edge_tree":
                key = rule["array"]
                spec = schema.fields.get(key, {})
                require(
                    key not in used
                    and spec.get("offset") == -1
                    and spec.get("type") == "array"
                    and spec["element"]["type"] == "record",
                    "tree endpoints require N-1 records",
                )
                used.add(key)
                size = spec["length"]
                require(
                    rule["left"] != rule["right"],
                    "two distinct endpoint columns required",
                )
                for attr in (rule["left"], rule["right"]):
                    col = spec["element"]["fields"].get(attr, {})
                    require(
                        col.get("type") in ("int", "int64")
                        and col["min"] <= 1
                        and col["max"] >= schema.fields[size]["max"]
                        and f"{key}[*].{attr}" not in schema.small,
                        "tree endpoints must cover 1..N, restrict N instead",
                    )
                self.trees[key] = {"type": "tree", "vertices": size}
                continue
            if kind == "witness":
                from assignments import Witness

                require(
                    self.witness is None
                    and rule["array"] not in used
                    and rule["array"] not in self.bounds.rows,
                    "overlapping permutation constraints",
                )
                self.witness = Witness(schema, rule)
                used.add(rule["array"])
                continue
            require(kind in ("distinct", "increasing", "permutation", "le"), "unsupported dependency")
            keys = [rule["left"], rule["right"]] if kind == "le" else [rule["array"]]
            for key in keys:
                require(key not in used, "overlapping dependencies are unsupported")
                used.add(key)
                col = schema.fields.get(key, {})
                elem = col.get("element", {})
                if member := rule.get("member"):
                    require(kind in ("distinct", "increasing"), "expected an integer column")
                    ref = key + "[*]." + member
                    # A distinct lower endpoint can be drawn first. Then resample
                    # its dependent upper endpoint within the remaining range.
                    edges = self.bounds.parents.get(ref, [])
                    if any("[*]" in edge.right for edge in edges):
                        edge = edges[0]
                        require(
                            len(edges) == 1
                            and all("[*]" not in v.right for v in self.bounds.parents.get(edge.right, ()))
                            and not any(
                                v.right == edge.right and v != edge
                                for group in self.bounds.parents.values()
                                for v in group
                            ),
                            "expected a single independent upper endpoint",
                        )
                        self.ordered_columns[key] = edge
                    require(
                        not any(v.right == ref for group in self.bounds.parents.values() for v in group),
                        "the distinct field cannot also bound another field",
                    )
                    elem = elem.get("fields", {}).get(member, {})
                require(
                    col.get("type") == "array" and elem.get("type") in ("int", "int64"),
                    "expected an integer array or record column",
                )
            if kind == "le":
                a, b = (schema.fields[k] for k in keys)
                require(
                    a["length"] == b["length"] and a["element"]["min"] <= b["element"]["max"],
                    "incompatible array comparison",
                )
            else:
                require(
                    elem["max"] - elem["min"] + 1 >= schema.fields[col["length"]]["max"],
                    "too few distinct values",
                )
                if kind == "permutation":
                    require(
                        rule["base"] in (0, 1)
                        and elem["min"] == rule["base"]
                        and key + "[*]" not in schema.small,
                        "restrict the permutation length instead of its elements",
                    )

        for key, limits in self.counts.items():
            elem, axes = self.count_shape(key)
            require(
                all(k not in self.bounds.scalars and schema.fields[k]["min"] >= 1 for k in axes),
                "character counts require independent positive dimensions",
            )
            if any((key, c) in self.count_divisors for c in limits):
                require(set(elem["alphabet"]) - limits.keys(), "leave a free character for rounded bounds")
            volume = small = elem.get("scale", 1)
            for k in () if key in self.relative_counts else axes:
                volume *= schema.fields[k]["max"]
                small *= schema.small_bounds(k)[1]
            require(
                sum(a for a, _ in limits.values()) <= small
                and (set(elem["alphabet"]) - limits.keys() or sum(b for _, b in limits.values()) >= volume),
                "infeasible character counts",
            )

    def count_shape(self, key):
        f = self.schema.fields[key]
        if f["type"] == "string":
            return f, [f["length"]]
        return f["element"], [f["length"], f["element"]["length"]]

    def can_fill(self, ranges):
        for n, d in self.arities.items():
            lo, hi = ranges.get(n, self.schema.small_bounds(n))
            if lo + (1 - lo) % d > hi:
                return False
        for rule in self.structural:
            if rule["kind"] == "prime":
                field = rule["field"]
                lo, hi = ranges.get(field, self.schema.small_bounds(field))
                if prime_in_range(lo, hi, lo) is None:
                    return False
            if rule["kind"] == "gcd" and not gcd_range(self.schema, rule, ranges):
                return False
            if rule["kind"] == "intervals":
                key = rule["array"]
                n = self.schema.fields[key]["length"]
                ends = [
                    tuple(ranges.get(key + "[*]." + c, self.schema.small_bounds(key + "[$i]." + c)))
                    for c in (rule["first"], rule["second"])
                ]
                lo, hi = ends[0]
                if ends[0] != ends[1] or hi - lo + 1 < ranges.get(n, self.schema.small_bounds(n))[1]:
                    return False
            if rule["kind"] != "disjoint":
                continue
            size = 0
            bounds = set()
            for key in rule["fields"]:
                spec = self.schema.fields[key]
                column = key
                if spec["type"] == "array":
                    length = spec["length"]
                    size += extent(spec, ranges.get(length, self.schema.small_bounds(length))[1])
                    column += "[$i]"
                else:
                    size += 1
                bounds.add(tuple(ranges.get(column.replace("$i", "*"), self.schema.small_bounds(column))))
            if len(bounds) != 1:
                return False
            lo, hi = bounds.pop()
            if size + sum(lo <= v <= hi for v in rule["exclude"]) > hi - lo + 1:
                return False
        for key, limits in self.counts.items():
            if key in self.relative_counts:
                continue
            elem, axes = self.count_shape(key)
            volume = elem.get("scale", 1)
            for k in axes:
                volume *= ranges.get(k, self.schema.small_bounds(k))[1]
            if volume < sum(a for a, _ in limits.values()):
                return False
        return True

    def sizes_for_counts(self, pick, production):
        if self.dominance:
            return self.dominance.sizes(self.schema, pick, production)
        sizes = {}
        for key, limits in self.counts.items():
            if key in self.relative_counts:
                continue
            elem, axes = self.count_shape(key)
            caps = {}
            total = elem.get("scale", 1)
            for k in axes:
                spec = self.schema.fields[k]
                lo, hi = (spec["min"], spec["max"]) if production else self.schema.small_bounds(k)
                if k not in sizes:
                    sizes[k] = pick(k, 0, lo, hi)
                total *= sizes[k]
                caps[k] = hi
            need = sum(a for a, _ in limits.values())
            for k in axes:
                if total >= need:
                    break
                other = total // sizes[k]
                sizes[k] = min(caps[k], (need + other - 1) // other)
                total = sizes[k] ** 2 if len(axes) == 2 and axes[0] == axes[1] else other * sizes[k]
            require(total >= need, "too few cells for required characters")
        return sizes

    def count_limits(self, key, x):
        limits = self.counts[key]
        if key not in self.relative_counts:
            return limits
        n = x[self.schema.fields[key]["length"]]

        def upper(c, b):
            d = self.count_divisors.get((key, c), 1)
            return (b * n + d - 1) // d

        return {c: (a * n, upper(c, b)) for c, (a, b) in limits.items()}

    def fill_counts(self, x, rng, trial, production):
        for key in self.counts:
            limits = self.count_limits(key, x)
            elem, axes = self.count_shape(key)
            width = extent(elem, x[axes[-1]])
            total = width * (x[axes[0]] if len(axes) == 2 else 1)
            free = [c for c in elem["alphabet"] if c not in limits]
            low = sum(a for a, _ in limits.values())
            high = total * bool(free) + sum(b for _, b in limits.values())
            chars = []
            for c, (a, b) in limits.items():
                low -= a
                high -= b
                left = total - len(chars)
                l, r = max(a, left - high), min(b, left - low)
                t = r if production or trial == 1 else l if trial == 0 else rng.randint(l, r)
                chars.extend([c] * t)
            if len(chars) < total:
                chars.extend(rng.choices(free, k=total - len(chars)))
            if trial >= 2:
                rng.shuffle(chars)
            word = "".join(chars)
            x[key] = word if len(axes) == 1 else [word[i : i + width] for i in range(0, total, width)]

    def column_limits(self, rule, production):
        def limits(c):
            ref = rule["array"] + "[$i]" + ("." + c if c else "")
            v = self.schema.columns[ref]
            return (v["min"], v["max"]) if production else self.schema.small_bounds(ref)

        return tuple(zip(*(limits(c) for c in rule["members"]), strict=True))

    def legal(self, x):
        for key in self.counts:
            limits = self.count_limits(key, x)
            text = "".join(x[key]) if isinstance(x[key], list) else x[key]
            if any(not a <= text.count(c) <= b for c, (a, b) in limits.items()):
                return False
        if not self.bounds.legal(x):
            return False
        for rule in self.structural:
            kind = rule["kind"]
            if kind == "same_multiset":
                if sorted(x[rule["left"]]) != sorted(x[rule["right"]]):
                    return False
                continue
            if kind == "distinct_words":
                rows = x[rule["array"]]
                if len(set(rows)) != len(rows):
                    return False
                continue
            if kind == "surjective":
                if len(set(x[rule["array"]])) != x[rule["size"]]:
                    return False
                continue
            if kind == "symmetric":
                mat = x[rule["array"]]
                if any(
                    row[i] != rule["diagonal"] or any(row[j] != mat[j][i] for j in range(i))
                    for i, row in enumerate(mat)
                ):
                    return False
                continue
            if kind == "simple":
                a, b = rule["ends"]
                pairs = {(r[a], r[b]) for r in x[rule["array"]]}
                if len(pairs) != len(x[rule["array"]]) or any(u >= v for u, v in pairs):
                    return False
                continue
            if kind == "connected":
                a, b = rule["ends"]
                n = x[rule["vertices"]]
                parent = list(range(n + 1))

                def root(i, parent=parent):
                    while parent[i] != i:
                        parent[i] = parent[parent[i]]
                        i = parent[i]
                    return i

                components = n
                for e in x[rule["array"]]:
                    u, v = root(e[a]), root(e[b])
                    if u != v:
                        parent[u] = v
                        components -= 1
                if components != 1:
                    return False
                continue
            if kind == "unequal":
                if any(row[rule["left"]] == row[rule["right"]] for row in x[rule["array"]]):
                    return False
                continue
            if kind == "permutation_columns":
                rows = x[rule["array"]]
                for column in rule["members"]:
                    values = {r[column] for r in rows}
                    if len(values) != len(rows) or any(not 1 <= y <= len(rows) for y in values):
                        return False
                continue
            if kind == "permutation_rows":
                grid = x[rule["array"]]
                if member := rule.get("member"):
                    grid = [r[member] for r in grid]
                expected = set(range(rule["base"], rule["base"] + len(grid[0])))
                if any(set(row) != expected for row in grid):
                    return False
                continue
            if kind == "permutation_grid":
                grid = x[rule["array"]]
                seen = bytearray(len(grid) * len(grid[0]))
                for row in grid:
                    for v in row:
                        t = v - rule["base"]
                        if t < 0 or t >= len(seen) or seen[t]:
                            return False
                        seen[t] = 1
                continue
            if kind == "disjoint":
                values = rule["exclude"].copy()
                for key in rule["fields"]:
                    values.extend(x[key] if isinstance(x[key], list) else [x[key]])
                if len(set(values)) != len(values):
                    return False
                continue
            if kind == "intervals":
                rows = x[rule["array"]]
                a, b = rule["first"], rule["second"]
                if any(r[a] > r[b] for r in rows) or any(u[b] >= v[a] for u, v in pairwise(rows)):
                    return False
                continue
            if kind == "endpoints":
                rows = x[rule["array"]]
                seen = bytearray(2 * len(rows) + 1)
                last_l = last_r = 0
                for item in rows:
                    a, b = item[rule["first"]], item[rule["second"]]
                    for v in (a, b):
                        if v < 1 or v >= len(seen) or seen[v]:
                            return False
                        seen[v] = 1
                    if rule["ordered"] and not (last_l < a < b and last_r < b):
                        return False
                    last_l, last_r = a, b
                continue
            if kind == "superincreasing":
                if not self.dominance.legal(x):
                    return False
                continue
            if kind == "gcd":
                if gcd(*x[rule["array"]]) != rule["value"]:
                    return False
                continue
            if kind == "prime":
                from series_product import prime

                if not prime(x[rule["field"]]):
                    return False
                continue
            if kind == "equal_counts":
                word = x[rule["array"]]
                a, b = rule["letters"]
                if not word.count(a) == word.count(b) > 0:
                    return False
                continue
            if kind == "walk":
                if not follow_walk(x, rule):
                    return False
                continue
            if kind == "ballot":
                key = rule["array"]
                plus = self.schema.fields[key]["element"]["min"]
                height = 0
                for step in x[key]:
                    height += 1 if step == plus else -1
                    if height < 0:
                        return False
                if height != x[rule["up"]] - x[rule["down"]]:
                    return False
                continue
            if kind == "balance":
                count = {}
                for row in x[rule["array"]]:
                    op, v = row[rule["op"]], row[rule["key"]]
                    count[v] = count.get(v, 0) + (op == rule["add"]) - (op == rule["remove"])
                    if count[v] < 0:
                        return False
                continue
            if kind == "sum_upper":
                if x[rule["left"]] > sum(x[n] for n in rule["terms"]) + rule["offset"]:
                    return False
                continue
            if kind == "letter":
                if x[rule["array"]][rule["index"] - 1] != rule["letter"]:
                    return False
                continue
            if kind == "substring_bound":
                a = x[rule["array"]]
                cap = sum(len(w) * (len(w) + 1) // 2 for w in x[rule["words"]])
                if any(not 1 <= i <= cap for i in a) or (
                    rule["sorted"] and any(i >= j for i, j in pairwise(a))
                ):
                    return False
                continue
            if kind == "query_cells":
                if any(
                    x[rule["array"]][i][j] == rule["exclude"] for i, j in query_cells(x, rule, self.schema)
                ):
                    return False
                continue
            if kind == "cell":
                i, j = self.cell(x, rule)
                if x[rule["array"]][i][j] != rule["letter"]:
                    return False
                continue
            if kind in ("sum", "frequency", "total_product", "string_total"):
                continue
            if kind == "joint_permutation":
                keys = rule["arrays"]
                a = [v for k in keys for v in x[k]]
                if (
                    len(set(a)) != len(a)
                    or min(a) != 1
                    or max(a) != len(a)
                    or any(x[k][i - 1] != v for k, i, v in rule["fixed"])
                ):
                    return False
                continue
            if kind == "partial_permutation":
                row = x[rule["array"]]
                vals = [v - rule["base"] for v in row if v != rule["missing"]]
                if len(set(vals)) != len(vals) or any(not 0 <= v < len(row) for v in vals):
                    return False
                continue
            if kind == "index_upper":
                if any(v > i + rule["offset"] for i, v in enumerate(x[rule["array"]], 1)):
                    return False
                continue
            if kind == "occurrence_cap":
                c = rule["member"]
                if sum((r[c] if c else r) == rule["value"] for r in x[rule["array"]]) > rule["max"]:
                    return False
                continue
            if kind == "size_sum":
                if sum(x[rule["array"]]) != x[rule["target"]] + rule["offset"]:
                    return False
                continue
            if kind in ("column_sum", "column_limit", "constant_sum", "column_cap"):
                total = sum(row[c] if c else row for row in x[rule["array"]] for c in rule["members"])
                if kind == "column_sum":
                    invalid = total != x[rule["target"]]
                elif kind == "column_limit":
                    invalid = total > x[rule["target"]]
                elif kind == "constant_sum":
                    invalid = total != rule["max"]
                else:
                    invalid = total > rule["max"]
                if invalid:
                    return False
                continue
            if kind == "noncollinear":
                from plane import general_position

                if not general_position([(row[rule["x"]], row[rule["y"]]) for row in x[rule["array"]]]):
                    return False
                continue
            if kind == "cover":
                pairs = sorted((item[rule["left"]], item[rule["right"]]) for item in x[rule["array"]])
                if rule["distinct"] and len(set(pairs)) != len(pairs):
                    return False
                end = 0
                for l, r in pairs:
                    if l < 1 or l > r or l > end + 1:
                        return False
                    end = max(end, r)
                if end != x[rule["size"]]:
                    return False
                continue
            if kind == "parents":
                if any(not rule["base"] <= p <= i + rule["base"] for i, p in enumerate(x[rule["array"]])):
                    return False
                if "max_children" in rule:
                    from collections import Counter

                    if any(v > rule["max_children"] for v in Counter(x[rule["array"]]).values()):
                        return False
                if "arity" in rule:
                    from collections import Counter

                    if any(v != rule["arity"] for v in Counter(x[rule["array"]]).values()):
                        return False
                continue
            if kind == "edge_tree":
                from graphs import graph_ok

                key = rule["array"]
                if not graph_ok(
                    self.trees[key],
                    x,
                    [(r[rule["left"]], r[rule["right"]]) for r in x[key]],
                ):
                    return False
                continue
            if kind == "witness":
                if not self.witness.legal(x):
                    return False
                continue
            if kind == "le":
                if any(a > b for a, b in zip(x[rule["left"]], x[rule["right"]], strict=True)):
                    return False
                continue
            values = x[rule["array"]]
            if member := rule.get("member"):
                values = [row[member] for row in values]
            if kind == "increasing" and any(a >= b for a, b in pairwise(values)):
                return False
            if len(values) != len(set(values)):
                return False
            if (
                kind == "permutation"
                and values
                and (min(values) != rule["base"] or max(values) >= rule["base"] + len(values))
            ):
                return False
        return True

    @staticmethod
    def cell(x, rule):
        return tuple((int(k) if k.isdigit() else x[k]) - 1 for k in (rule["row"], rule["col"]))

    @staticmethod
    def pin(x, rule):
        grid = x[rule["array"]]
        i, j = Domain.cell(x, rule)
        grid[i] = grid[i][:j] + rule["letter"] + grid[i][j + 1 :]

    def construct(self, x, rng, trial, production):
        self.fill_counts(x, rng, trial, production)

        def limits(key, member=None):
            ref = key + "[$i]" + ("." + member if member else "")
            item = self.schema.columns[ref]
            lo, hi = (item["min"], item["max"]) if production else self.schema.small_bounds(ref)
            name = ref.replace("$i", "*")
            return self.bounds.lower(name, x, lo), self.bounds.upper(name, x, hi)

        for rule in self.structural:
            kind = rule["kind"]
            if kind == "same_multiset":
                items = x[rule["left"]].copy()
                if trial == 1:
                    items.reverse()
                elif trial > 1:
                    rng.shuffle(items)
                x[rule["right"]] = items
                continue
            if kind == "distinct_words":
                key = rule["array"]
                rows = x[key]
                spec = self.schema.fields[key]["element"]
                alphabet = spec["alphabet"]
                w = x[spec["length"]]
                base = len(alphabet)
                count = base**w
                if trial < 2 or production:
                    codes = range(len(rows)) if trial != 1 else range(count - 1, count - len(rows) - 1, -1)
                else:
                    codes = rng.sample(range(count), len(rows))
                for j, v in enumerate(codes):
                    chars = []
                    for _ in range(w):
                        v, r = divmod(v, base)
                        chars.append(alphabet[r])
                    rows[j] = "".join(reversed(chars))
                continue
            if kind == "surjective":
                a, k = x[rule["array"]], x[rule["size"]]
                a[:k] = range(1, k + 1)
                if trial == 1:
                    a.reverse()
                elif trial > 1:
                    rng.shuffle(a)
                continue
            if kind == "symmetric":
                mat = x[rule["array"]]
                for i, row in enumerate(mat):
                    row[i] = rule["diagonal"]
                    for j in range(i):
                        row[j] = mat[j][i]
                continue
            if kind == "simple":
                a, b = rule["ends"]
                n = x[rule["vertices"]]
                rows = x[rule["array"]]
                capacity = n * (n - 1) // 2
                ranks = range(len(rows)) if trial < 2 else rng.sample(range(capacity), len(rows))
                for row, t in zip(rows, ranks, strict=True):
                    u, v = triangle(t)
                    row[a], row[b] = u, v + 1
                continue
            if kind == "connected":
                a, b = rule["ends"]
                n = x[rule["vertices"]]
                rows = x[rule["array"]]
                ordered = self.bounds.parents[rule["array"] + "[*]." + a][0].right != rule["vertices"]
                labels = list(range(1, n + 1))
                if trial > 1:
                    rng.shuffle(labels)
                for i in range(1, n):
                    j = rng.randrange(i) if trial > 1 else (0 if trial == 0 else i - 1)
                    u, v = labels[j], labels[i]
                    rows[i - 1][a], rows[i - 1][b] = sorted((u, v)) if ordered else (u, v)
                if trial > 1:
                    rng.shuffle(rows)
                continue
            if kind == "unequal":
                key = rule["array"]
                a, b = rule["left"], rule["right"]
                for r in x[key]:
                    if r[a] == r[b]:
                        for name in (b, a):
                            lo, hi = limits(key, name)
                            if lo < hi:
                                r[name] = lo + (r[name] - lo + 1) % (hi - lo + 1)
                                break
                continue
            if kind == "permutation_columns":
                rows = x[rule["array"]]
                for j, column in enumerate(rule["members"]):
                    values = list(range(1, len(rows) + 1))
                    if trial >= 2:
                        rng.shuffle(values)
                    elif trial == 1 and j % 2 == 0:
                        values.reverse()
                    for row, v in zip(rows, values, strict=True):
                        row[column] = v
                continue
            if kind == "permutation_rows":
                rows = x[rule["array"]]
                for i, row in enumerate(rows):
                    if member := rule.get("member"):
                        row = row[member]
                    row[:] = range(rule["base"], rule["base"] + len(row))
                    if trial == 1 or (trial == 2 and i % 2):
                        row.reverse()
                    elif trial >= 3:
                        rng.shuffle(row)
                continue
            if kind == "permutation_grid":
                rows = x[rule["array"]]
                w = len(rows[0])
                base = rule["base"]
                vals = list(range(base, base + w * len(rows)))
                if trial == 1:
                    vals.reverse()
                elif trial >= 2:
                    rng.shuffle(vals)
                for i in range(len(rows)):
                    rows[i] = vals[i * w : (i + 1) * w]
                continue
            if kind == "disjoint":
                keys = rule["fields"]
                bounds = set()
                for key in keys:
                    if isinstance(x[key], list):
                        bounds.add(limits(key))
                    else:
                        f = self.schema.fields[key]
                        bounds.add((f["min"], f["max"]) if production else self.schema.small_bounds(key))
                require(len(bounds) == 1, "use the same small range on jointly distinct fields")
                lo, hi = bounds.pop()
                skip = sorted(v for v in rule["exclude"] if lo <= v <= hi)
                size = sum(len(x[key]) if isinstance(x[key], list) else 1 for key in keys)
                width = hi - lo + 1 - len(skip)
                require(size <= width, "not enough distinct values in small range")
                if trial < 2:
                    order = range(size) if trial == 0 else range(width - 1, width - size - 1, -1)
                else:
                    # Partial Fisher-Yates also works if the range exceeds ssize_t.
                    perm = {}
                    order = []
                    for j in range(size):
                        k = rng.randrange(j, width)
                        order.append(perm.get(k, k))
                        perm[k] = perm.get(j, j)

                def restore(v, lo=lo, skip=skip):
                    v += lo
                    for e in skip:
                        if v < e:
                            break
                        v += 1
                    return v

                values = map(restore, order)
                for key in keys:
                    x[key] = [next(values) for _ in x[key]] if isinstance(x[key], list) else next(values)
                continue
            if kind == "intervals":
                key = rule["array"]
                rows = x[key]
                a, b = rule["first"], rule["second"]
                lo, hi = limits(key, a)
                top = hi - len(rows) + 1
                if trial < 2:
                    points = [(lo, top)[trial]] * (2 * len(rows))
                else:
                    points = sorted(rng.randint(lo, top) for _ in range(2 * len(rows)))
                for i, r in enumerate(rows):
                    r[a] = points[2 * i] + i
                    r[b] = points[2 * i + 1] + i
                continue
            if kind == "endpoints":
                rows = x[rule["array"]]
                left, right = paired_points(len(rows), rule["ordered"], rng, trial)
                for r, a, b in zip(rows, left, right, strict=True):
                    r[rule["first"]] = a
                    r[rule["second"]] = b
                continue
            if kind == "superincreasing":
                self.dominance.fill(x, limits, rng, trial)
                continue
            if kind == "gcd":
                key, g = rule["array"], rule["value"]
                a = x[key]
                lo, hi = limits(key)
                low, high = (lo + g - 1) // g, hi // g
                if g != 1:
                    a[:] = [max(low, v // g) * g for v in a]
                if gcd(*a) != g:
                    if len(a) == 1 or low == high:
                        a[0] = g
                    else:
                        start = low if trial == 0 else high - 1 if trial == 1 else rng.randint(low, high - 1)
                        i, j = rng.sample(range(len(a)), 2)
                        a[i], a[j] = start * g, (start + 1) * g
                continue
            if kind == "prime":
                field = rule["field"]
                spec = self.schema.fields[field]
                lo, hi = (spec["min"], spec["max"]) if production else self.schema.small_bounds(field)
                x[field] = prime_in_range(lo, hi, x[field])
                continue
            if kind == "equal_counts":
                key = rule["array"]
                a, b = rule["letters"]
                rest = [t for t in self.schema.fields[key]["alphabet"] if t not in (a, b)]
                length = len(x[key])
                count = 1 if trial == 0 else length // 2 if trial == 1 else rng.randint(1, length // 2)
                chars = list(a * count + b * count) + rng.choices(rest, k=length - 2 * count)
                if trial == 1:
                    chars.reverse()
                elif trial > 1:
                    rng.shuffle(chars)
                x[key] = "".join(chars)
                continue
            if kind == "walk":
                require(follow_walk(x, rule, rng), "invalid start position")
                continue
            if kind == "ballot":
                key = rule["array"]
                plus = self.schema.fields[key]["element"]["min"]
                a, b = x[rule["up"]], x[rule["down"]]
                if trial == 1:
                    x[key] = [plus, plus + 1] * b + [plus] * (a - b)
                    continue
                word = [plus] * a + [plus + 1] * b
                if trial >= 2:
                    # Rotate after a global minimum to keep every prefix nonnegative.
                    rng.shuffle(word)
                    height = lowest = start = 0
                    for i, step in enumerate(word, 1):
                        height += 1 if step == plus else -1
                        if height < lowest:
                            lowest, start = height, i
                    word = word[start:] + word[:start]
                x[key] = word
                continue
            if kind == "balance":
                live = []
                for row in x[rule["array"]]:
                    op, key = rule["op"], rule["key"]
                    if row[op] == rule["remove"]:
                        if live:
                            j = rng.randrange(len(live))
                            row[key] = live[j]
                            live[j] = live[-1]
                            live.pop()
                        else:
                            row[op] = rule["add"]
                    if row[op] == rule["add"]:
                        live.append(row[key])
                continue
            if kind == "sum_upper":
                k = rule["left"]
                hi = sum(x[n] for n in rule["terms"]) + rule["offset"]
                lo = self.schema.fields[k]["min"] if production else self.schema.small_bounds(k)[0]
                require(lo <= hi, "incompatible sum limit")
                if x[k] > hi:
                    x[k] = hi if trial < 2 or production else rng.randint(lo, hi)
                continue
            if kind == "letter":
                k, i = rule["array"], rule["index"] - 1
                x[k] = x[k][:i] + rule["letter"] + x[k][i + 1 :]
                continue
            if kind == "substring_bound":
                key = rule["array"]
                q = self.schema.fields[key]["length"]
                cap = sum(len(w) * (len(w) + 1) // 2 for w in x[rule["words"]])
                if rule["sorted"]:
                    x[q] = min(x[q], cap)
                    x[key] = (
                        sorted(rng.sample(range(1, cap + 1), x[q]))
                        if trial >= 2
                        else list(range(1, x[q] + 1))
                    )
                else:
                    x[key] = [rng.randint(1, cap) for _ in range(x[q])]
                if trial == 1 and x[q]:
                    x[key][-1] = cap
                continue
            if kind == "query_cells":
                board = x[rule["array"]]
                choices = self.schema.fields[rule["array"]]["element"]["alphabet"].replace(
                    rule["exclude"], ""
                )
                rows = {}
                for i, j in query_cells(x, rule, self.schema):
                    if board[i][j] == rule["exclude"]:
                        if i not in rows:
                            rows[i] = list(board[i])
                        if rows[i][j] == rule["exclude"]:
                            rows[i][j] = rng.choice(choices)
                for i, row in rows.items():
                    board[i] = "".join(row)
                continue
            if kind == "cell":
                self.pin(x, rule)
                continue
            if kind in ("sum", "frequency", "total_product", "string_total"):
                continue
            if kind == "joint_permutation":
                keys = rule["arrays"]
                fixed = {(k, i - 1): v for k, i, v in rule["fixed"]}
                used = set(fixed.values())
                n = len(x[keys[0]])
                free = [v for v in range(1, len(keys) * n + 1) if v not in used]
                if trial == 0:
                    free.reverse()
                if trial >= 2:
                    rng.shuffle(free)
                for k in keys:
                    x[k] = [fixed[k, i] if (k, i) in fixed else free.pop() for i in range(n)]
                continue
            if kind == "partial_permutation":
                key = rule["array"]
                size = len(x[key])
                row = list(range(rule["base"], rule["base"] + size))
                if trial >= 2:
                    rng.shuffle(row)
                holes = size if trial == 0 else 0 if trial == 1 else rng.randrange(size + 1)
                for i in rng.sample(range(size), holes):
                    row[i] = rule["missing"]
                x[key] = row
                continue
            if kind == "index_upper":
                key = rule["array"]
                lo, _ = limits(key)
                for j, v in enumerate(x[key]):
                    high = j + 1 + rule["offset"]
                    if v > high:
                        x[key][j] = high if trial < 2 else rng.randint(lo, high)
                continue
            if kind == "occurrence_cap":
                key, c, v = rule["array"], rule["member"], rule["value"]
                lo, hi = limits(key, c)
                if not lo <= v <= hi or lo == hi:
                    continue
                rows = x[key]
                cap = min(rule["max"], len(rows))
                count = cap if production or trial == 1 else 0 if trial == 0 else rng.randint(0, cap)
                chosen = set(rng.sample(range(len(rows)), count))
                for i, row in enumerate(rows):
                    if i in chosen:
                        u = v
                    elif (row[c] if c else row) == v:
                        u = rng.randrange(lo, hi)
                        u += u >= v
                    else:
                        continue
                    if c:
                        row[c] = u
                    else:
                        rows[i] = u
                continue
            if kind in ("column_sum", "column_limit", "constant_sum", "column_cap", "size_sum"):
                rows = x[rule["array"]]
                target = rule.get("target")
                low, high = self.column_limits(rule, production)
                left, right = len(rows) * sum(low), len(rows) * sum(high)
                if kind == "size_sum":
                    need = len(rows) + rule["offset"]
                    require(left <= need <= right, "infeasible size-based sum")
                elif kind == "constant_sum":
                    need = rule["max"]
                elif kind == "column_limit":
                    x[target] = max(left, x[target])
                    cap = min(x[target], right)
                    need = cap if production or trial == 1 else left if trial == 0 else rng.randint(left, cap)
                elif target:
                    need = x[target] = max(left, min(right, x[target]))
                else:
                    cap = min(right, rule["max"])
                    require(left <= cap, "infeasible column total")
                    need = cap if production or trial == 1 else left if trial == 0 else rng.randint(left, cap)
                for i, row in enumerate(rows):
                    for c, a, b in zip(rule["members"], low, high, strict=True):
                        left -= a
                        right -= b
                        l, r = max(a, need - right), min(b, need - left)
                        if trial == 0:
                            v = r
                        elif trial == 1:
                            v = min(r, max(l, i + 1))
                        else:
                            v = rng.randint(l, r)
                        if c:
                            row[c] = v
                        else:
                            rows[i] = v
                        need -= v
                if trial >= 2:
                    rng.shuffle(rows)
                continue
            if kind == "noncollinear":
                from plane import draw_points

                key, u, v = rule["array"], rule["x"], rule["y"]
                pts = draw_points(len(x[key]), limits(key, u), limits(key, v), rng, trial)
                for row, (a, b) in zip(x[key], pts, strict=True):
                    row[u], row[v] = a, b
                continue
            if kind == "cover":
                make_cover(x, rule, rng, trial)
                continue
            if kind == "parents":
                p = x[rule["array"]]
                if "arity" in rule:
                    p[:] = full_tree(len(p) + 1, rule["arity"], rng, trial, rule["base"])
                    continue
                if "max_children" in rule:
                    bound = rule["max_children"]
                    active = [0]
                    count = [0] * (len(p) + 1)
                    for i in range(len(p)):
                        k = rng.randrange(len(active)) if trial >= 2 else 0
                        u = active[k]
                        p[i] = rule["base"] + (i // bound if trial == 0 else i if trial == 1 else u)
                        count[u] += 1
                        if count[u] == bound:
                            active[k] = active[-1]
                            active.pop()
                        active.append(i + 1)
                    continue
                for i in range(len(p)):
                    p[i] = rule["base"] + (0 if trial == 0 else i if trial == 1 else rng.randrange(i + 1))
                continue
            if kind == "edge_tree":
                from graphs import make_edges

                key = rule["array"]
                edges = make_edges(self.trees[key], x, rng, trial)
                for r, (a, b) in zip(x[key], edges, strict=True):
                    r[rule["left"]] = a
                    r[rule["right"]] = b
                continue
            if kind == "witness":
                self.witness.construct(x, rng, trial, production)
                continue
            if kind == "le":
                left, right = rule["left"], rule["right"]
                lo, high = limits(left)[0], limits(right)[1]
                require(lo <= high, "infeasible small order domain")
                for i, (a, b) in enumerate(zip(x[left], x[right], strict=True)):
                    if a > b:
                        x[left][i] = max(lo, b)
                        x[right][i] = max(lo, b)
                continue
            key = rule["array"]
            n = len(x[key])
            member = rule.get("member")
            edge = self.ordered_columns.get(key)
            if edge:
                upper = edge.right.split(".")[-1]
                start, stop = limits(key, upper)
                ref = edge.left.replace("*", "$i")
                item = self.schema.columns[ref]
                lo, hi = (item["min"], item["max"]) if production else self.schema.small_bounds(ref)
                hi = min(hi, edge.upper(stop))
            else:
                lo, hi = limits(key, member)
            if kind == "permutation":
                hi = lo + n - 1
            require(n <= hi - lo + 1, "not enough distinct values in small range")
            if trial < 2:
                data = list(range(lo, lo + n)) if trial == 0 else list(range(hi, hi - n, -1))
            elif hi - lo < 2**63 - 1:
                data = rng.sample(range(lo, hi + 1), n)
            else:
                values = set()
                while len(values) < n:
                    values.add(rng.randint(lo, hi))
                data = sorted(values)
                rng.shuffle(data)
            if kind == "increasing":
                data.sort()
            if member:
                for row, v in zip(x[key], data, strict=True):
                    row[member] = v
                    if edge:
                        lower = max(start, edge.lower(v, start, stop))
                        row[upper] = rng.randint(lower, stop) if trial >= 2 else (lower, stop)[trial]
            else:
                x[key] = data
        require(self.legal(x), "could not construct a legal input")
        return x

    def split(self, text):
        tokens = iter(text.split())
        count = int(next(tokens, "-1"))
        require(self.cases["min"] <= count <= self.cases["max"], "invalid case count")
        values = [self.schema.read_case(tokens) for _ in range(count)]
        require(next(tokens, None) is None, "trailing sample tokens")
        for key, limit in self.total.items():
            require(sum(v[key] for v in values) <= limit, "sum across cases exceeded")
        for k, cap in self.string_total.items():
            require(sum(len(x[k]) for x in values) <= cap, "total string length exceeded")
        for (a, b), cap in self.area.items():
            require(sum(v[a] * v[b] for v in values) <= cap, "total product exceeded")
        return values


def paired_points(n, ordered, rng, trial):
    if trial == 0:
        return range(1, n + 1), range(n + 1, 2 * n + 1)
    if trial == 1:
        return range(1, 2 * n + 1, 2), range(2, 2 * n + 1, 2)
    if not ordered:
        data = list(range(1, 2 * n + 1))
        if trial == 2:
            return data[:n], data[n:][::-1]
        rng.shuffle(data)
        return data[::2], data[1::2]
    left, right = [], []
    for t in range(1, 2 * n + 1):
        opening = len(left) < n and (len(left) == len(right) or rng.randrange(2))
        (left if opening else right).append(t)
    return left, right


def triangle(t):
    """Zero-based rank among pairs 1 <= l <= r, ordered by r then l."""
    from math import isqrt

    r = (isqrt(8 * t + 1) + 1) // 2
    return t - r * (r - 1) // 2 + 1, r


def make_cover(x, rule, rng, trial):

    rows = x[rule["array"]]
    n, m = x[rule["size"]], len(rows)
    # First partition the range. Sample the remaining intervals by their
    # triangular ranks, so a sparse cover never needs a quadratic table.
    pieces = (1, min(n, m))[trial] if trial < 2 else rng.randint(1, min(n, m))
    cuts = [0, *sorted(rng.sample(range(1, n), pieces - 1)), n]
    pairs = [(a + 1, b) for a, b in pairwise(cuts)]
    capacity = n * (n + 1) // 2
    if rule["distinct"]:
        known = set(pairs)
        for t in rng.sample(range(capacity), m):
            if len(pairs) == m:
                break
            l, r = triangle(t)
            if (l, r) not in known:
                pairs.append((l, r))
    else:
        for _ in range(m - pieces):
            l = rng.randint(1, n)
            pairs.append((l, rng.randint(l, n)))
    if trial >= 2:
        rng.shuffle(pairs)
    for row, (a, b) in zip(rows, pairs, strict=True):
        row[rule["left"]], row[rule["right"]] = a, b


def full_tree(n, arity, rng, trial, base=0):
    """Assign earlier parents without forcing siblings to have consecutive labels."""
    if n == 1:
        return []
    require((n - 1) % arity == 0, "infeasible full tree order")
    if trial == 0:
        return [base + i // arity for i in range(n - 1)]
    slots = [base] * arity
    remaining = (n - 1) // arity - 1
    parents = []
    for v in range(1, n):
        j = len(slots) - 1 if trial == 1 else rng.randrange(len(slots))
        parents.append(slots[j])
        slots[j] = slots[-1]
        slots.pop()
        if remaining and (not slots or trial == 1 or rng.randrange(n - v) < remaining):
            slots.extend([base + v] * arity)
            remaining -= 1
    return parents
