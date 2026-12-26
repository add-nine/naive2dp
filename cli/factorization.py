"""Learn a Boolean readout of independently observed or synthesized factors."""

from dataclasses import asdict, dataclass
from itertools import combinations, product
from random import Random

from history import matches_observations
from identify import observations
from indexed import Plan
from residual import Control, Unobservable, Unsupported, discover


@dataclass(frozen=True)
class Readout:
    # The first factor is the low bit of the table index.
    table: tuple[int, ...]

    def __call__(self, values):
        return self.table[sum(int(x) << i for i, x in enumerate(values))]

    def cpp(self, conditions):
        terms = [f"(int({x}) << {i})" for i, x in enumerate(conditions)]
        return "accepted[" + " | ".join(terms) + "]"

    def declaration(self):
        return "constexpr bool accepted[] = {" + ", ".join(map(str, self.table)) + "};"


def factorizations(columns, labels, budget, max_width=3):
    """Find small sets separating every pair with different observed answers."""
    if not all(len(col) == len(labels) for col in columns.values()):
        raise ValueError("unaligned factor observations")
    mask = (1 << len(labels)) - 1
    ones = sum(int(y) << i for i, y in enumerate(labels))
    if ones in (0, mask):
        return
    bits = {key: sum(int(x) << i for i, x in enumerate(col)) for key, col in columns.items()}
    keys = [key for key, b in bits.items() if b not in (0, mask)]
    for width in range(1, max_width + 1):
        for attempt, subset in enumerate(combinations(keys, width)):
            if attempt % 512 == 0:
                budget.remaining()
            cells = (mask,)
            for key in subset:
                col = bits[key]
                cells = tuple(c & ~col for c in cells) + tuple(c & col for c in cells)
                if 0 in cells:  # Never guess the value of an unobserved cell.
                    break
            else:
                if any(c & ones and c & ~ones for c in cells):
                    continue
                table = tuple(int(bool(c & ones)) for c in cells)
                if all(any(y != table[i ^ (1 << j)] for i, y in enumerate(table)) for j in range(width)):
                    yield subset, Readout(table)


def conjunctions(universe, columns, conflict, budget, *, forbidden=0, max_width=3, limit=4096):
    """Recover irredundant intersections from grouped observations.

    conflict returns None if further deletions cannot work, zero for a fit,
    or a set of bits at least one of which must be removed. Branch only on
    factors that can repair that particular observation.
    """
    aliases = {}
    for key, bits in columns.items():
        active = bits & universe
        if active != universe and conflict(active) is not None:
            aliases.setdefault(active, []).append(key)
    visited = set()
    remaining = limit

    def extend(active, chosen):
        nonlocal remaining
        if chosen in visited:
            return
        visited.add(chosen)
        remaining -= 1
        if remaining < 0:
            raise Unsupported("intersection search limit")
        budget.remaining()
        bad = conflict(active)
        if bad is None:
            return
        if not bad:
            if not chosen:
                return
            # Removing any one factor must change at least one observation.
            for drop in chosen:
                rest = universe
                for bits in chosen:
                    if bits != drop:
                        rest &= bits
                if not conflict(rest):
                    return
            for keys in product(*(aliases[bits] for bits in sorted(chosen))):
                remaining -= 1
                if remaining < 0:
                    raise Unsupported("ambiguous intersections")
                yield keys
        elif len(chosen) < max_width:
            if rejected := active & forbidden:
                # Prefer a witness with an inclusion-minimal set of repairs:
                # retain each factor whenever some rejected bit survives it.
                for bits in aliases:
                    if kept := rejected & bits:
                        rejected = kept
                bad = rejected & -rejected
            for bits in aliases:
                if not bad & ~bits:
                    continue
                child = active & bits
                # With one factor left it must resolve every outstanding conflict.
                if len(chosen) + 1 == max_width and (child & forbidden or conflict(child) != 0):
                    continue
                yield from extend(child, chosen | {bits})

    yield from extend(universe, frozenset())


@dataclass(frozen=True)
class Projection:
    field: str
    alphabet: str
    machine: Control

    def evaluate(self, x):
        return self.machine.predict(tuple(self.alphabet.index(c) for c in x[self.field])) is not None

    def cpp(self, name):
        rows = [
            "{" + ", ".join(str(edge[0] if edge else -1) for edge in row) + "}" for row in self.machine.edges
        ]
        final = ", ".join(str(int(y is not None)) for y in self.machine.final)
        alphabet = ", ".join(map(str, map(ord, self.alphabet)))
        return f"""
        const bool {name} = [&]() {{
            constexpr int go[][{len(self.alphabet)}] = {{{", ".join(rows)}}};
            constexpr bool final[] = {{{final}}};
            constexpr int alphabet[] = {{{alphabet}}};
            int q = 0;
            for (unsigned char c : x.{self.field}) {{
                const int a = find(begin(alphabet), end(alphabet), c) - begin(alphabet);
                q = go[q][a];
                if (q < 0) return false;
            }}
            return final[q];
        }}();
        """


@dataclass(frozen=True)
class Parallel:
    factors: tuple[Projection, ...]
    readout: Readout

    def describe(self):
        return {"topology": "parallel", "operator": "residual-factors", **asdict(self)}

    def evaluate(self, x):
        return self.readout(f.evaluate(x) for f in self.factors)

    def plans(self, schema):
        work = sum(
            schema.fields[schema.fields[f.field]["length"]]["max"] * len(f.alphabet) for f in self.factors
        )
        cells = sum(len(f.machine.edges) * (len(f.alphabet) + 1) for f in self.factors)
        yield Plan("parallel-residual", "O(sum(N_i B_i))", work, cells, 4 * cells)

    def cpp(self, plan):
        names = [f"ok{i}" for i in range(len(self.factors))]
        scans = "".join(f.cpp(name) for f, name in zip(self.factors, names, strict=True))
        return f"""Answer solve(const Input& x){{
            // 各文字列を独立に読み、終状態の判定を組み合わせる。
            {scans}
            {self.readout.declaration()}
            return {self.readout.cpp(names)};
        }}"""


def infer_parallel(schema, oracle, log):
    """Hold other fields fixed to expose one residual language at a time."""
    if schema.kind != "bool":
        return []
    fields = {k: v for k, v in schema.fields.items() if v["type"] == "string"}
    if not 2 <= len(fields) <= 3 or len(schema.fields) != 2 * len(fields):
        return []
    lengths = [f["length"] for f in fields.values()]
    if len(set(lengths)) != len(fields):
        return []
    rng = Random(3719)
    axes, samples = [], []
    for key, f in fields.items():
        lo, hi = schema.small_bounds(f["length"])
        chars = f["alphabet"]
        if f.get("offset") or lo != 1 or hi < 4 or not 2 <= len(chars) <= 8:
            return []
        axes.append((key, chars, hi))
        pool = [chars[0], chars[1], chars[:2], chars[1] + chars[0]]
        for n in (2, 3, min(hi, 6)):
            pool.append("".join(rng.choices(chars, k=n)))
        samples.append(tuple(dict.fromkeys(pool)))

    def obj(row):
        return dict(zip(fields, row, strict=True)) | dict(zip(lengths, map(len, row), strict=True))

    previous = [x for x, _ in observations(schema, oracle)]
    rows = list(product(*samples))
    grid = {row: oracle.ask(obj(row)) for row in rows}
    columns, factors = {}, []
    for i, (key, chars, hi) in enumerate(axes):

        def replace(row, w, i=i):
            return (*row[:i], w, *row[i + 1 :])

        # If three distinct rows exist, a single bit cannot summarize this field.
        contexts = list(dict.fromkeys(replace(row, "") for row in rows))
        signatures = {w: tuple(grid[replace(c, w)] for c in contexts) for w in samples[i]}
        if len(set(signatures.values())) != 2:
            return []
        anchor = next(c for c in contexts if len({grid[replace(c, w)] for w in samples[i]}) == 2)
        columns[key] = [grid[replace(anchor, row[i])] for row in rows]

        def query(word, chars=chars, hi=hi, anchor=anchor, replace=replace):
            if not word:
                return None
            if len(word) > hi:
                raise Unobservable("projection outside the word contract")
            w = "".join(chars[j] for j in word)
            return 0 if oracle.ask(obj(replace(anchor, w))) else None

        probes = [
            tuple(chars.index(c) for c in w)
            for w in dict.fromkeys([*samples[i], *(x[key] for x in previous)])
        ]
        probes.extend(tuple(rng.randrange(len(chars)) for _ in range(1 + j % min(hi, 12))) for j in range(32))
        try:
            machine, _ = discover(query, probes, lambda *_: None, arity=len(chars))
        except Unsupported:
            return []
        factors.append(Projection(key, chars, machine))

    for keys, readout in factorizations(columns, list(grid.values()), oracle.budget):
        if len(keys) != len(fields):
            continue
        model = Parallel(tuple(factors), readout)
        if matches_observations(schema, model, oracle):
            log(
                "factorization",
                operator="parallel",
                states=[len(f.machine.edges) for f in factors],
                table=readout.table,
            )
            return [model]
    return []
