"""Construction and validation of dependent input domains."""

from contract import require
from inequalities import Inequalities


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
        self.witness = None
        self.trees = {}
        if self.cases:
            require(
                1 <= self.cases["min"] <= self.cases["max"] < 2**31
                and self.cases["name"] not in schema.fields,
                "declare positive bounds for the case count",
            )
        used = set()
        for rule in self.structural:
            kind = rule["kind"]
            if kind == "sum":
                key = rule["field"]
                require(
                    self.cases and key in schema.lengths and key not in self.total,
                    "sum requires @cases and a length",
                )
                self.total[key] = rule["max"]
                require(
                    schema.fields[key]["min"] * self.cases["min"] <= rule["max"],
                    "infeasible total size",
                )
                require(
                    schema.fields[key]["max"]
                    <= rule["max"] - (self.cases["min"] - 1) * schema.fields[key]["min"],
                    "tighten the length upper bound to fit the total",
                )
                continue
            if kind in ("column_sum", "column_cap"):
                key, target = rule["array"], rule.get("target")
                spec = schema.fields.get(key, {})
                names = rule["members"]
                require(
                    key not in used
                    and target not in used
                    and target not in self.bounds.scalars
                    and key not in self.bounds.rows
                    and target not in schema.lengths
                    and spec.get("type") == "array"
                    and spec["element"]["type"] == "record"
                    and not spec.get("offset")
                    and names
                    and len(set(names)) == len(names)
                    and (
                        (kind == "column_cap" and target is None and type(rule.get("max")) is int)
                        or (
                            kind == "column_sum"
                            and schema.fields.get(target, {}).get("type") in ("int", "int64")
                        )
                    ),
                    "expected independent record columns and an integer total",
                )
                used.add(key)
                if target:
                    used.add(target)
                for attr in names:
                    col = spec["element"]["fields"].get(attr, {})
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
                    require(
                        m * sum(lo) <= b and n * sum(hi) >= a,
                        "infeasible column sum at a length boundary",
                    )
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
            require(kind in ("distinct", "permutation", "le"), "unsupported dependency")
            keys = [rule["left"], rule["right"]] if kind == "le" else [rule["array"]]
            for key in keys:
                require(key not in used, "overlapping dependencies are unsupported")
                used.add(key)
                col = schema.fields.get(key, {})
                require(
                    col.get("type") == "array" and col["element"]["type"] in ("int", "int64"),
                    "expected an integer array",
                )
            if kind == "le":
                a, b = (schema.fields[k] for k in keys)
                require(
                    a["length"] == b["length"] and a["element"]["min"] <= b["element"]["max"],
                    "incompatible array comparison",
                )
            else:
                elem = col["element"]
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

    def column_limits(self, rule, production):
        def limits(c):
            ref = rule["array"] + "[$i]." + c
            v = self.schema.columns[ref]
            return (v["min"], v["max"]) if production else self.schema.small_bounds(ref)

        return tuple(zip(*(limits(c) for c in rule["members"]), strict=True))

    def legal(self, x):
        if not self.bounds.legal(x):
            return False
        for rule in self.structural:
            kind = rule["kind"]
            if kind == "sum":
                continue
            if kind in ("column_sum", "column_cap"):
                total = sum(row[c] for row in x[rule["array"]] for c in rule["members"])
                if total > rule["max"] if kind == "column_cap" else total != x[rule["target"]]:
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
            if len(values) != len(set(values)):
                return False
            if (
                kind == "permutation"
                and values
                and (min(values) != rule["base"] or max(values) >= rule["base"] + len(values))
            ):
                return False
        return True

    def construct(self, x, rng, trial, production):
        def limits(key):
            item = self.schema.fields[key]["element"]
            lo, hi = (item["min"], item["max"]) if production else self.schema.small_bounds(key + "[$i]")
            return lo, self.bounds.upper(key + "[*]", x, hi)

        for rule in self.structural:
            kind = rule["kind"]
            if kind == "sum":
                continue
            if kind in ("column_sum", "column_cap"):
                rows = x[rule["array"]]
                target = rule.get("target")
                low, high = self.column_limits(rule, production)
                left, right = len(rows) * sum(low), len(rows) * sum(high)
                if target:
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
                        row[c] = v
                        need -= v
                if trial >= 2:
                    rng.shuffle(rows)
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
            lo, hi = limits(key)
            if kind == "permutation":
                hi = lo + n - 1
            require(n <= hi - lo + 1, "not enough distinct values in small range")
            if trial < 2:
                x[key] = list(range(lo, lo + n)) if trial == 0 else list(range(hi, hi - n, -1))
            elif hi - lo < 2**63 - 1:
                x[key] = rng.sample(range(lo, hi + 1), n)
            else:
                values = set()
                while len(values) < n:
                    values.add(rng.randint(lo, hi))
                x[key] = sorted(values)
                rng.shuffle(x[key])
        require(self.legal(x), "could not construct a legal input")
        return x

    def split(self, text):
        tokens = iter(text.split())
        count = int(next(tokens, "-1"))
        require(self.cases["min"] <= count <= self.cases["max"], "invalid case count")
        values = [self.schema.read_case(tokens) for _ in range(count)]
        require(next(tokens, None) is None, "trailing sample tokens")
        for key, limit in self.total.items():
            require(sum(v[key] for v in values) <= limit, "total length exceeded")
        return values
