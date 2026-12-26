"""Compose a global count or input bound with extrema of equal-length interval sums."""

from dataclasses import asdict, dataclass, replace
from itertools import accumulate, chain, combinations
from random import Random

from contract import cpp_char
from identify import identify, observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from sliding import sliding_cpp


@dataclass(frozen=True)
class WindowFold:
    field: str
    alphabet: tuple
    parameter: str
    counted: tuple
    scored: tuple
    circular: bool
    coefficients: tuple = ()

    def describe(self):
        return {"topology": "scan", "operator": "window-extrema", **asdict(self)}

    def features(self, x):
        a = x[self.field]
        k = x[self.parameter] if self.parameter else sum(v in self.counted for v in a)
        totals = tuple(a.count(c) for c in self.alphabet) if self.alphabet else (len(a), sum(a))
        if self.parameter:
            totals += (k,)
        # Use prefix differences here, independently of the generated sliding sum.
        values = [int(v in self.scored) for v in a] if self.scored else a
        if self.circular and k:
            values = values + values[: k - 1]
        prefix = list(accumulate(values, initial=0))
        sums = [prefix[i] - prefix[i - k] for i in range(k, len(prefix))]
        return (1, *totals, min(sums), max(sums))

    def evaluate(self, x):
        return sum(c * t for c, t in zip(self.coefficients, self.features(x), strict=True))

    def plans(self, schema):
        field = schema.fields[self.field]
        n = schema.fields[field["length"]]["max"]
        limit = 2**31 if schema.kind == "int" else 2**63
        magnitude = 1
        if not self.alphabet:
            elem = field["element"]
            magnitude = max(1, abs(elem["min"]), abs(elem["max"]))
        # Include intermediate sums and products even if the final answer cancels.
        size = n * magnitude
        cost = abs(self.coefficients[0]) + size * sum(map(abs, self.coefficients[1:]))
        if n >= 2**30 or size >= 2**63 or cost >= limit:
            return
        yield Plan(
            "window-extrema",
            "O(N)",
            n * (16 + len(self.alphabet) + 3 * len(self.scored)),
            6 + len(self.alphabet),
            schema.input_bytes() + 65536,
            "int64",
            ("fixed width per input", "additive position scores"),
        )

    def cpp(self, plan):
        def literal(value):
            return cpp_char(value) if isinstance(value, str) else str(value)

        declarations = []
        totals = []
        if self.alphabet:
            for i, c in enumerate(self.alphabet):
                name = "k" if self.counted == (c,) else f"count{i}"
                if c in self.counted or self.coefficients[1 + i]:
                    declarations.append(f"const long long {name}=count(a.begin(),a.end(),{literal(c)});")
                totals.append(name)
        else:
            totals = ["n", "total"]
            if self.coefficients[2]:
                declarations.append("const long long total=accumulate(a.begin(),a.end(),0LL);")
        if self.parameter:
            width = "x." + self.parameter
            totals.append("k")
        else:
            width = "+".join(t for c, t in zip(self.alphabet, totals, strict=True) if c in self.counted)
        if width != "k":
            declarations.append(f"const long long k={width};")
        if self.scored:
            condition = "||".join("v==" + literal(c) for c in self.scored)
            declarations.append(f"auto score=[](auto v){{ return {condition}; }};")

        def term(i):
            return f"score(a[{i}])" if self.scored else f"a[{i}]"

        init, update = "", ""
        for name, op, coefficient in zip(
            ("low", "high"), ("min", "max"), self.coefficients[-2:], strict=True
        ):
            if coefficient:
                init += f"long long {name}=sum;"
                update += f"{name}={op}({name},sum);"
        result = linear_cpp(self.coefficients, ("1", *totals, "low", "high"))
        loop = sliding_cpp({"sum": term}, init, update, circular=self.circular)
        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            const int n=int(a.size());
            {" ".join(declarations)}
            {loop}
            return {result};
        }}
        """


def candidates(schema):
    if (
        schema.kind not in ("int", "int64")
        or schema.shifted
        or schema.exponential
        or schema.domain.cases
        or len(schema.lengths) != 1
        or len(schema.fields) not in (2, 3)
        or any(rule["kind"] != "bound" for rule in schema.domain.constraints)
    ):
        return
    n = next(iter(schema.lengths))
    arrays = [k for k, f in schema.fields.items() if f["type"] in ("string", "array")]
    if len(arrays) != 1:
        return
    key = arrays[0]
    field = schema.fields[key]
    param = next((k for k in schema.fields if k not in (n, key)), "")
    if param:
        spec = schema.fields[param]
        if spec["type"] not in ("int", "int64") or spec["min"] < 0 or spec["min"] == spec["max"]:
            return
        if spec["max"] > schema.fields[n]["min"] and not any(
            edge.right == n and edge.a == 0 and edge.b <= edge.d and edge.c <= 0
            for edge in schema.domain.bounds.parents.get(param, ())
        ):
            return
    if field["type"] == "string":
        alphabet = tuple(dict.fromkeys(field["alphabet"]))
    elif schema.integer_sequence(1, constraints=("bound",)):
        spec = field["element"]
        if param:
            # A one-sided sample cannot distinguish raw sums from clamped
            # ones on a signed production domain, even on the direct path.
            lo, hi = schema.small_bounds(key + "[$i]")
            if spec["min"] < 0 < spec["max"] and not lo < 0 < hi:
                return
            for circle in (False, True):
                yield WindowFold(key, (), param, (), (), circle)
            return
        if spec["max"] - spec["min"] > 3 or abs(spec["min"]) >= 2**31:
            return
        alphabet = tuple(range(spec["min"], spec["max"] + 1))
    else:
        return
    if not 2 <= len(alphabet) <= 4:
        return
    subsets = [s for i in range(1, len(alphabet)) for s in combinations(alphabet, i)]
    # Complementing the scoring set replaces each sum by k - sum. On a
    # circle, complementary widths also describe the same partitions.
    for circle in (False, True):
        for counted in [()] if param else subsets:
            if circle and alphabet[0] in counted:
                continue
            for scored in subsets:
                if alphabet[0] not in scored:
                    yield WindowFold(key, alphabet, param, counted, scored, circle)


def infer_windows(schema, oracle, seed, log):
    shapes = list(candidates(schema))
    if not shapes:
        return []
    n = next(iter(schema.lengths))
    low, high = schema.small_bounds(n)
    if low > 10 or high < 6:
        return []
    rng = Random(seed ^ 0xC349)

    def probes(count):
        for i in range(count):
            yield schema.draw(rng, i + 3, size=rng.randint(max(4, low), min(10, high)))

    # A reversal preserves all interval extrema. Rule out other scans cheaply.
    key = shapes[0].field
    for x in probes(2):
        if oracle.ask(x) != oracle.ask({**x, key: x[key][::-1]}):
            return []

    def patterns(split):
        # Alternation excites both extrema. A block straddling the boundary
        # distinguishes a cyclic scan from a scan with two ends.
        size = min(high, max(low, 6))
        for a, b in combinations(shapes[0].alphabet, 2):
            if split:
                seq = [b] + [a] * (size // 2) + [b] * (size - size // 2 - 1)
            else:
                seq = ([a, b] * size)[:size]
            obj = {n: size, key: "".join(seq) if isinstance(a, str) else seq}
            if param := shapes[0].parameter:
                obj[param] = size // 2
                if not (schema.small_bounds(param)[0] <= obj[param] <= schema.small_bounds(param)[1]):
                    continue
            if schema.within_small(obj) and schema.domain.legal(obj):
                yield obj

    for x in patterns(False):
        oracle.ask(x)
    for x in probes(24):
        oracle.ask(x)
    data = list(observations(schema, oracle))
    pool = []
    for shape in shapes:
        oracle.budget.remaining()
        weights = fit_integer(((shape.features(x), y) for x, y in data), unique=True)
        # Leave answers that ignore order to simpler models.
        if weights and any(weights[-2:]):
            pool.append(replace(shape, coefficients=weights))
    return identify(schema, oracle, pool, chain(patterns(True), probes(32)), log)
