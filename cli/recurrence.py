"""Discover sparse modular recurrences from a table of short output vectors."""

from dataclasses import asdict, dataclass
from itertools import combinations
from math import gcd

from history import matches_observations
from indexed import Plan


def eliminate(rows, width, mod):
    """Retain equivalent equations using only invertible pivots, including for composite moduli."""
    pivots = {}
    for raw in rows:
        row = [x % mod for x in raw]
        for j, prior in pivots.items():
            if scale := row[j]:
                row = [(a - scale * b) % mod for a, b in zip(row, prior, strict=True)]
        if not any(row):
            continue
        pivot = next((j for j in range(width) if gcd(row[j], mod) == 1), None)
        if pivot is None:
            return None
        inverse = pow(row[pivot], -1, mod)
        pivots[pivot] = [x * inverse % mod for x in row]
    return pivots


def sparse_laws(equations, mod, budget, max_terms=4):
    """Enumerate short supports. Each surviving support must have unique coefficients."""
    width = len(equations[0]) - 1
    full = eliminate(equations, width, mod)
    if not full or not any(row[-1] for row in full.values()):
        return
    # Eliminate once in the full space before searching projections. This keeps
    # the cost of testing each support independent of the number of samples.
    reduced = tuple(full.values())
    for count in range(1, min(max_terms, len(full)) + 1):
        for attempt, cols in enumerate(combinations(range(width), count)):
            if attempt % 128 == 0:
                budget.remaining()
            selected = ([row[j] for j in cols] + [row[-1]] for row in reduced)
            solved = eliminate(selected, count, mod)
            if solved is None or len(solved) != count:
                continue
            coeff = [0] * count
            for j, row in reversed(solved.items()):
                coeff[j] = (row[-1] - sum(a * b for a, b in zip(row[:-1], coeff, strict=True))) % mod
            if all(coeff):
                yield tuple(zip(cols, coeff, strict=True))


@dataclass(frozen=True)
class Reference:
    row: str
    shift: int = 0
    parameter: bool = False
    factor: str = "1"

    def read(self, table, i, j, m):
        if self.row == "cycle":
            return table[i][j - 1 if j > 1 else i]
        if self.row == "constant":
            return 1
        r = {"i-1": i - 1, "i-j": i - j, "i": i}[self.row]
        k = j + self.shift - (m if self.parameter else 0)
        value = table[r][k] if 0 <= k <= r else 0
        return value * {"1": 1, "i": i, "j": j, "m": m}[self.factor]

    def cpp(self, rolling):
        if self.row == "constant":
            return "Mint(1)"
        col = "j" + (f"{self.shift:+d}" if self.shift else "") + ("-m" if self.parameter else "")
        if self.row == "i":
            expr = f"cur[{col}]"
        elif rolling:
            expr = f"get(prev,{col})"
        else:
            expr = f"get(dp[{self.row}],{col})"
        return expr if self.factor == "1" else f"{expr}*{self.factor}"


def references(minimum, variable):
    yield Reference("i-1", -1)
    yield Reference("i-1")
    yield Reference("i", -1)
    yield Reference("cycle")
    yield Reference("i-1", 1)
    yield Reference("constant")
    rows = ["i-1"]
    if minimum == 1:
        rows.append("i-j")
        for d in (0, -1, 1):
            yield Reference("i-j", d)
    if variable:
        for r in rows:
            for d in (0, -1, 1):
                yield Reference(r, d, True)
    for factor in ("j", "i", "m") if variable else ("j", "i"):
        for d in (-1, 0):
            yield Reference("i-1", d, factor=factor)


def regular_cycle(a, lo, hi, mod):
    # Closing a row of length i divides by 1-a^i. A zero divisor is just
    # as much a reason to decline the recurrence as a zero denominator.
    if not a:
        return True
    power = pow(a, lo - 1, mod)
    for _ in range(lo, hi + 1):
        power = power * a % mod
        if gcd(1 - power, mod) != 1:
            return False
    return True


def residue_cpp(value, mod):
    """Use a small fraction only when the denominator is a unit in this ring."""
    if value <= 32:
        return str(value)
    for d in range(1, 17):
        r = value * d % mod
        if r > mod // 2:
            r -= mod
        if abs(r) <= 32 and gcd(d, mod) == 1:
            return str(r) if d == 1 else f"Mint({r})/{d}"
    return str(value)


def weighted_sum(terms, mod):
    text = ""
    for coeff, expr in terms:
        if coeff > mod // 2:
            coeff -= mod
        text += "-" if coeff < 0 else "+" if text else ""
        if abs(coeff) != 1:
            text += str(abs(coeff)) + "*"
        text += expr
    return text or "Mint(0)"


@dataclass(frozen=True)
class Triangle:
    length: str
    parameter: str
    mod: int
    initial: tuple
    terms: tuple
    cycle: int

    def describe(self):
        return {"topology": "triangular-recurrence", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        m = x.get(self.parameter, 0)
        lo = len(self.initial)
        table = {0: [1], lo: [0, *self.initial]}
        for i in range(lo + 1, n + 1):
            row = table[i] = [0] * (i + 1)
            for j in range(1, i + 1):
                val = sum(w * ref.read(table, i, j, m) for ref, w in self.terms)
                row[j] = (val + self.cycle * row[j - 1]) % self.mod
            if self.cycle:
                power = pow(self.cycle, i, self.mod)
                tail = row[i] * pow(1 - power, -1, self.mod) % self.mod
                for j in range(1, i + 1):
                    tail = tail * self.cycle % self.mod
                    row[j] = (row[j] + tail) % self.mod
        return table[n][1:]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if n > 50000:
            return
        full = any(ref.row == "i-j" for ref, _ in self.terms)
        operations = n * (n + 1) // 2 * (2 * len(self.terms) + 2 + 5 * bool(self.cycle))
        if self.cycle:
            operations += 100 * n
        cells = (n + 1) * (n + 2) // 2 if full else 2 * (n + 1)
        schedule = "triangle" if full else "cyclic-rows" if self.cycle else "rolling-rows"
        yield Plan(
            schedule,
            "O(N²)",
            operations,
            cells,
            4 * cells + 8 * n + 32 * (n + 1),
            "modint",
            (
                "stationary sparse recurrence",
                "zero extension outside each row",
                *([f"1 - {self.cycle}^i is invertible for all computed rows"] if self.cycle else []),
            ),
        )

    def cpp(self, plan):
        rolling = plan.schedule != "triangle"
        seed = ", ".join(residue_cpp(v, self.mod) for v in (0, *self.initial))
        initial = f"vector<Mint> prev={{{seed}}};"
        prepare = "vector<Mint> cur(i+1);"
        finish = "prev.swap(cur);"
        final = "prev"
        if not rolling:
            initial = f"vector<vector<Mint>> dp(n+1); dp[0]={{1}}; dp[{len(self.initial)}]={{{seed}}};"
            prepare = "auto& cur=dp[i]; cur.resize(i+1);"
            finish = ""
            final = "dp[n]"
        parameter = f"const long long m=x.{self.parameter};" if self.parameter else ""
        terms = [
            (1, "a*" + ref.cpp(rolling)) if w == self.cycle else (w, ref.cpp(rolling))
            for ref, w in self.terms
        ]
        solve = ""
        if self.cycle:
            terms.append((1, "a*cur[j-1]"))
            solve = """
            // 行末から先頭に戻る寄与を等比級数の式で求める。
            Mint carry=cur[i]/(1-a.pow(i));
            for(int j=1;j<=i;++j){
                carry*=a;
                cur[j]+=carry;
            }"""
        cycle = f"const Mint a={residue_cpp(self.cycle, self.mod)};" if self.cycle else ""
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const int n=x.{self.length};
            {parameter}
            {cycle}
            {initial}
            auto get=[](const vector<Mint>& row,long long j){{
                return 0<=j && j<ssize(row) ? row[j] : Mint(0);
            }};
            // 小さい行から順に、復元した漸化式で各列を埋める。
            for(int i={len(self.initial) + 1};i<=n;++i){{
                {prepare}
                for(int j=1;j<=i;++j)cur[j]={weighted_sum(terms, self.mod)};
                {solve}
                {finish}
            }}
            Answer ans(n);
            for(int j=1;j<=n;++j)ans[j-1]={final}[j].val();
            return ans;
        }}
        """


def infer_triangle(schema, oracle, log):
    if schema.kind != "vector" or schema.shifted or len(schema.fields) not in (1, 2):
        return []
    mod = schema.output.get("modulus")
    if not mod or not 1 < mod < 2**31 or any(v["type"] != "int" for v in schema.fields.values()):
        return []
    length = schema.output["length"]
    lo, hi = schema.small_bounds(length)
    limit = schema.fields[length]["max"]
    if lo not in (1, 2) or lo != schema.fields[length]["min"] or not lo + 4 <= hi <= 256 or limit > 50000:
        return []
    param = next((k for k in schema.fields if k != length), "")
    if param:
        a, b = schema.small_bounds(param)
        if a < 0 or b - a < 3:
            return []
        params = (a, a + 1, a + 2, b)
        stop = min(hi - 1, 12)
    else:
        params = (0,)
        stop = min(hi - 2, 12)
    refs = tuple(references(lo, bool(param)))
    seed = None
    equations = []
    for m in params:
        table = {0: [1]}
        for i in range(lo, stop + 1):
            obj = {length: i}
            if param:
                obj[param] = m
            row = oracle.ask(obj)
            table[i] = [0, *row]
            if i == lo:
                if seed is not None and seed != tuple(row):
                    return []
                seed = tuple(row)
            else:
                for j in range(1, i + 1):
                    equations.append([ref.read(table, i, j, m) for ref in refs] + [row[j - 1]])
    if len(equations) < 10:
        return []
    for law in sparse_laws(equations, mod, oracle.budget):
        terms = tuple((refs[k], w) for k, w in law if refs[k].row != "cycle")
        cycle = next((w for k, w in law if refs[k].row == "cycle"), 0)
        if cycle and any(r.row == "i" for r, _ in terms):
            continue
        if not regular_cycle(cycle, lo + 1, limit, mod):
            continue
        model = Triangle(length, param, mod, seed, terms, cycle)
        if matches_observations(schema, model, oracle):
            log("recurrence", terms=len(law), equations=len(equations), cycle=cycle)
            return [model]
    return []
