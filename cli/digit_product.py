"""Recover membership by finite differences and compose digit scans."""

from dataclasses import asdict, dataclass
from math import lcm, prod
from random import Random

from factorization import Readout, factorizations
from identify import observations
from indexed import Plan

DIGITS = "0123456789ABCDEF"
MAX_ENUMERATION = 50000


def digits(n, base):
    word = ""
    while n:
        n, d = divmod(n, base)
        word = DIGITS[d] + word
    return word or "0"


@dataclass(frozen=True)
class Domain:
    field: str
    length: str
    parameter: str
    base: int
    limit: int
    mod: int

    def input(self, n, k):
        obj = {}
        if self.length:
            s = digits(n, self.base)
            obj.update({self.field: s, self.length: len(s)})
        else:
            obj[self.field] = n
        if self.parameter:
            obj[self.parameter] = k
        return obj

    def decode(self, obj):
        v = obj[self.field]
        return (int(v, self.base) if self.length else v), obj.get(self.parameter)


def digit_width(schema, length):
    """Largest width whose entire radix domain fits the difference learner."""
    if (
        schema.kind not in ("int", "int64", "modular")
        or schema.fields[length]["min"] != 1
        or not 2 <= len(schema.fields) <= 3
        or any(f["type"] not in ("int", "int64", "string") for f in schema.fields.values())
    ):
        return
    words = [f for f in schema.fields.values() if f["type"] == "string"]
    if len(words) != 1 or words[0]["length"] != length or words[0].get("offset"):
        return
    alphabet = words[0]["alphabet"]
    base = len(alphabet)
    if base < 2 or alphabet != DIGITS[:base]:
        return
    width = 1
    while base ** (width + 1) - 1 <= MAX_ENUMERATION:
        width += 1
    return width


def layout(schema):
    fields = schema.fields
    mod = schema.output.get("modulus", 0)
    if schema.kind not in ("modular", "int64", "int") or mod >= 2**31:
        return
    bound = 2 ** (31 if schema.kind == "int" else 63)
    if len(fields) == 1:
        key, spec = next(iter(fields.items()))
        if spec["type"] not in ("int", "int64") or spec["min"] not in (0, 1):
            return
        lo, hi = schema.small_bounds(key)
        if lo <= 1 and 64 <= hi <= MAX_ENUMERATION and (mod or spec["max"] < bound):
            return Domain(key, "", "", 10, len(str(spec["max"])), mod), hi
        return
    strings = [key for key, f in fields.items() if f["type"] == "string"]
    if len(strings) != 1 or len(fields) > 3:
        return
    key = strings[0]
    spec = fields[key]
    length = spec["length"]
    base = len(spec["alphabet"])
    width = digit_width(schema, length)
    if width is None:
        return
    lo, hi = schema.small_bounds(length)
    limit = fields[length]["max"]
    if lo != 1 or hi > width or base**hi - 1 < 64:
        return
    if not mod and (limit > 63 or base**limit > bound):
        return
    param = next(iter(fields.keys() - {key, length}), "")
    if param and fields[param]["type"] not in ("int", "int64"):
        return
    return Domain(key, length, param, base, limit, mod), base**hi - 1


@dataclass(frozen=True)
class Observation:
    value: int
    parameter: int | None
    mask: int
    total: int
    nonzero: int

    @classmethod
    def of(cls, n, k, base):
        mask = total = nz = 0
        v = n
        while v:
            v, d = divmod(v, base)
            mask |= 1 << d
            total += d
            nz += d != 0
        return cls(n, k, mask, total, nz)


@dataclass(frozen=True)
class Predicate:
    kind: str
    arg: int | str
    residue: int = 0

    def test(self, x):
        if self.kind == "remainder":
            return x.value % self.arg == self.residue
        if self.kind == "contains":
            return bool(x.mask & (1 << self.arg))
        if self.kind == "distinct":
            return x.mask.bit_count() == (x.parameter if self.arg == "parameter" else self.arg)
        return x.value % getattr(x, self.arg) == self.residue

    def cpp(self, domain, groups):
        if self.kind == "remainder":
            return f"r % {self.arg} == {self.residue}"
        if self.kind == "contains":
            return f"used(code, {groups.index((self.arg,))}) > 0"
        if self.kind == "distinct":
            k = "x." + domain.parameter if self.arg == "parameter" else self.arg
            return f"distinct == {k}"
        return f"r % target == {self.residue}"


def predicates(domain):
    if domain.parameter:
        yield Predicate("distinct", "parameter")
    for m in range(2, 13):
        for r in range(m if m <= 6 else 1):
            yield Predicate("remainder", m, r)
    for d in range(domain.base):
        yield Predicate("contains", d)
    for n in range(1, domain.base + 1):
        yield Predicate("distinct", n)
    # Bind a residue modulus to the final value of another additive scan.
    for weight in ("total", "nonzero"):
        for r in (0, 1):
            yield Predicate("dependent-remainder", weight, r)


@dataclass(frozen=True)
class DigitProduct:
    domain: Domain
    factors: tuple[Predicate, ...]
    readout: Readout

    @property
    def modulus(self):
        return lcm(*(p.arg for p in self.factors if p.kind == "remainder"))

    @property
    def weight(self):
        return next((p.arg for p in self.factors if p.kind == "dependent-remainder"), None)

    @property
    def distinct(self):
        return any(p.kind == "distinct" for p in self.factors)

    def groups(self):
        # In a loose prefix, permutations within each class preserve all future outputs.
        marked = {p.arg for p in self.factors if p.kind == "contains"}
        parts = {}
        for d in range(self.domain.base):
            key = d if d in marked or self.weight else -1 - d % self.modulus
            parts.setdefault(key, []).append(d)
        return tuple(tuple(g) for g in parts.values())

    def capacities(self):
        marked = {p.arg for p in self.factors if p.kind == "contains"}
        return tuple(len(g) if self.distinct or g[0] in marked else 0 for g in self.groups())

    def describe(self):
        return {
            "topology": "digit-scan",
            "operator": "factorization",
            **asdict(self),
            "digit_classes": self.groups(),
            "states_per_counter": [k + 1 for k in self.capacities()],
            "fixed_modulus": self.modulus,
        }

    def plans(self, schema):
        n, b = self.domain.limit, self.domain.base
        caps = self.capacities()
        m = self.modulus * prod(k + 1 for k in caps)
        # Each target t needs (t + 1) partial sums and t times as many residues.
        t = n * (b - 1 if self.weight == "total" else 1) if self.weight else 0
        largest = m * t * (t + 1) if t else m
        states = m * t * (t + 1) * (t + 2) // 3 if t else m
        if largest * b >= 2**31 or n >= 2**31:
            return
        work = n * ((states + max(1, t)) * (len(caps) + sum(k > 0 for k in caps)) + b * max(1, t))
        yield Plan(
            "digit-product", "O(L (G sum_t Q_t + B T))", work, 2 * (largest + 1), 16 * (largest + 1) + n
        )

    def accepts(self, n, k):
        x = Observation.of(n, k, self.domain.base)
        return self.readout(p.test(x) for p in self.factors)

    def evaluate(self, obj):
        n, k = self.domain.decode(obj)
        ans = sum(self.accepts(v, k) for v in range(1, n + 1))
        return ans % self.domain.mod if self.domain.mod else ans

    def consistent(self, schema, oracle):
        # Replay original totals too, including earlier counterexamples and padded words.
        by_parameter = {}
        for obj, answer in observations(schema, oracle):
            n, k = self.domain.decode(obj)
            by_parameter.setdefault(k, []).append((n, answer))
        for k, totals in by_parameter.items():
            pos = count = 0
            for n, expected in sorted(totals):
                oracle.budget.remaining()
                count += sum(self.accepts(v, k) for v in range(pos + 1, n + 1))
                if (count % self.domain.mod if self.domain.mod else count) != expected:
                    return False
                pos = n
        return True

    def cpp(self, plan):
        domain = self.domain
        groups, caps = self.groups(), self.capacities()
        b = domain.base
        upper = f"x.{domain.field}" if domain.length else f"to_string(x.{domain.field})"
        which = [next(i for i, group in enumerate(groups) if d in group) for d in range(b)]
        radix = prod(k + 1 for k in caps)
        inputs = self.readout.cpp(p.cpp(domain, groups) for p in self.factors)
        add = f"to = (to + value) % {domain.mod};" if domain.mod else "to += value;"

        def array(values):
            return "{" + ", ".join(map(str, values)) + "}"

        begin = f"constexpr int mod = {self.modulus};"
        code = "s / mod"
        decode = "const int code = s / mod, r = s % mod;"
        encode = "code * mod + r"
        filter_target = update = end = ""
        if self.weight:
            limit, contribution = (b - 1, "digit") if self.weight == "total" else (1, "(digit != 0)")
            begin = f"""
                // 最終的な重みの和を仮定し、その値を法とする余りも追跡する。
                for (int target = 1; target <= {limit} * int(upper.size()); ++target) {{
                const int mod = {self.modulus} * target;
            """
            code = "s / (target + 1) / mod"
            decode = """
                const int sum = s % (target + 1);
                const int code = s / (target + 1) / mod, r = s / (target + 1) % mod;
            """
            encode = "(code * mod + r) * (target + 1) + sum"
            filter_target = "if (sum != target) return false;"
            update = f"sum += {contribution}; if (sum > target) return -1;"
            end = "}"
        count = ""
        if self.distinct:
            count = """
                int distinct = 0;
                for (int g = 0; g < groups; ++g) distinct += used(code, g);
            """
        accept_decode = decode
        if not any(caps):
            accept_decode = accept_decode.replace(f"code = {code}, ", "")
        if self.modulus == 1 and not self.weight:
            accept_decode = accept_decode.replace(", r = s % mod", "")
        # The tight prefix is unique. Keep its exact letter set even when loose
        # prefixes are represented only by their orbit under letter permutations.
        return f"""Answer solve(const Input& x) {{
            const auto& upper = {upper};
            constexpr string_view alphabet = "{DIGITS[:b]}";
            constexpr int groups = {len(groups)};
            constexpr int group[] = {array(which)};
            constexpr int first[] = {array(g[0] for g in groups)};
            constexpr int sizeOf[] = {array(map(len, groups))};
            constexpr int cap[] = {array(caps)};
            constexpr int stride[] = {array(prod(k + 1 for k in caps[:i]) for i in range(len(caps)))};
            {self.readout.declaration()}
            auto used = [&](int code, int g) {{ return code / stride[g] % (cap[g] + 1); }};
            auto add = [](long long& to, long long value) {{ {add} }};
            long long ans = 0;
            {begin}
            // empty は先頭の 0 だけを読んだ状態。数の途中の 0 は通常の桁として扱う。
            const int empty = {radix} * mod {"* (target + 1)" if self.weight else ""};
            auto advance = [&](int s, int g, bool fresh) {{
                if (s == empty) s = 0;
                const int digit = first[g];
                {decode.replace("const int", "int")}
                {update}
                if (fresh && cap[g]) code += stride[g];
                r = (r * {b} + digit) % mod;
                return {encode};
            }};
            auto accept = [&](int s) {{
                if (s < 0 || s == empty) return false;
                {accept_decode}
                {filter_target}
                {count}
                return {inputs};
            }};
            vector<long long> dp(empty + 1), next(empty + 1);
            int tight = empty, seen = 0;
            for (char c : upper) {{
                fill(next.begin(), next.end(), 0);
                // 上限より小さい接頭辞は、同じ働きの桁を既出と未出に分けてまとめる。
                for (int q = 0; q <= empty; ++q) if (dp[q]) {{
                    const int s = q == empty ? 0 : q;
                    const int code = {code};
                    if (q == empty) add(next[empty], dp[q]);
                    for (int g = 0; g < groups; ++g) {{
                        const int old = used(code, g);
                        const int fresh = sizeOf[g] - old - (q == empty && group[0] == g);
                        auto push = [&](bool isNew, int ways) {{
                            if (ways == 0) return;
                            const int to = advance(q, g, isNew);
                            if (to >= 0) add(next[to], dp[q] * ways);
                        }};
                        push(false, old);
                        push(true, fresh);
                    }}
                }}
                // 上限と一致する接頭辞だけは、実際に現れた桁の集合を持つ。
                if (tight >= 0) {{
                    const int hi = alphabet.find(c);
                    for (int d = 0; d <= hi; ++d) {{
                        const bool padding = tight == empty && d == 0;
                        const int to = padding ? empty : advance(tight, group[d], !(seen >> d & 1));
                        if (d < hi) {{
                            if (to >= 0) add(next[to], 1);
                        }} else {{
                            tight = to;
                            if (!padding) seen |= 1 << d;
                        }}
                    }}
                }}
                dp.swap(next);
            }}
            for (int s = 0; s < empty; ++s) if (accept(s)) add(ans, dp[s]);
            if (accept(tight)) add(ans, 1);
            {end}
            return ans;
        }}"""


def probes(domain, upper, schema):
    rng = Random(8803)
    base = domain.base
    values = [1, upper, base, base + 1, base**2 - 1]
    values.extend(range(2, 3 * base + 1))
    for d in range(base):
        values.extend([d * (1 + base + base**2), base**2 + base * d + 2, d * base**2 + 1])
    values.extend(rng.randint(1, upper) for _ in range(64))
    head, tail = values[:5], values[5:]
    rng.shuffle(tail)
    for i, v in enumerate(dict.fromkeys(head + tail)):
        if i >= upper // 3:
            break
        if not 1 <= v <= upper:
            continue
        if not domain.parameter:
            yield v, None
            continue
        lo, hi = schema.small_bounds(domain.parameter)
        count = Observation.of(v, None, base).mask.bit_count()
        k = max(lo, min(hi, count))
        yield v, k if i % 2 == 0 else rng.randint(lo, hi)
        if i < 8:
            yield v, hi if k == lo else lo


def infer_digits(schema, oracle, log):
    spec = layout(schema)
    if not spec:
        return []
    domain, upper = spec
    queries = list(dict.fromkeys(probes(domain, upper, schema)))
    # Probe a few long and short prefixes before paying for wider products.
    for i, (n, k) in enumerate(queries, 1):
        diff = oracle.ask(domain.input(n, k))
        if n > 1:
            diff -= oracle.ask(domain.input(n - 1, k))
        if (diff % domain.mod if domain.mod else diff) not in (0, 1):
            return []
        width = 3 if i == len(queries) else {16: 1, 36: 2, 68: 3}.get(i)
        if width and (models := fit(domain, schema, oracle, log, width)):
            return models
    return []


def fit(domain, schema, oracle, log, max_width):
    totals = {domain.decode(obj): y for obj, y in observations(schema, oracle)}
    points, labels = [], []
    for (n, k), y in totals.items():
        if n == 0 or (n != 1 and (n - 1, k) not in totals):
            continue
        delta = y - totals.get((n - 1, k), 0)
        if domain.mod:
            delta %= domain.mod
        if delta not in (0, 1):
            return []
        points.append(Observation.of(n, k, domain.base))
        labels.append(delta)
    columns = {p: [p.test(x) for x in points] for p in predicates(domain)}
    models = []
    for factors, readout in factorizations(columns, labels, oracle.budget, max_width):
        if len({p.arg for p in factors if p.kind == "dependent-remainder"}) > 1:
            continue
        model = DigitProduct(domain, factors, readout)
        if model.consistent(schema, oracle):
            models.append(model)
    if models:
        log(
            "factorization",
            operator="digit-scan",
            differences=len(points),
            widths=sorted({len(m.factors) for m in models}),
            candidates=len(models),
        )
    return models
