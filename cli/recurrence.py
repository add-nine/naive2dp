"""Discover sparse modular recurrences from a table of short output vectors."""

from dataclasses import asdict, dataclass
from itertools import combinations, pairwise
from math import comb, gcd

from history import matches_observations
from indexed import Plan
from linear_fit import back_substitute, modular_basis, solve_mod


def sparse_laws(equations, mod, budget, max_terms=4):
    """Enumerate short supports. Each surviving support must have unique coefficients."""
    if not equations or max_terms <= 0:
        return
    budget.remaining()
    width = len(equations[0]) - 1
    basis = modular_basis(equations, mod, augmented=True)
    if not basis:
        return
    _, full = basis
    if not any(row[-1] for row in full.values()):
        return
    # Every solution on a subset extends by zeros to a solution of the full
    # system. With a unique solution there is only one possible support.
    if len(full) == width:
        law = tuple((j, c) for j, c in enumerate(back_substitute(full, mod)) if c)
        if len(law) <= max_terms:
            yield law
        return
    # Eliminate once in the full space before searching projections. This keeps
    # the cost of testing each support independent of the number of samples.
    reduced = tuple(full.values())
    active = [j for j in range(width) if any(row[j] for row in reduced)]
    for count in range(1, min(max_terms, len(full)) + 1):
        for attempt, cols in enumerate(combinations(active, count)):
            if attempt % 128 == 0:
                budget.remaining()
            selected = ([row[j] for j in cols] + [row[-1]] for row in reduced)
            coeff = solve_mod(selected, mod)
            if coeff and all(coeff):
                yield tuple(zip(cols, coeff, strict=True))


@dataclass(frozen=True)
class Reference:
    row: str
    shift: int = 0
    parameter: bool = False
    factor: str = "1"
    scale: int = 1

    def read(self, table, i, j, m):
        if self.row == "cycle":
            return table[i][j - 1 if j > 1 else i]
        if self.row == "constant":
            return 1
        r = {"i-1": i - 1, "i-j": i - j, "i": i}[self.row]
        k = self.scale * j + self.shift - (m if self.parameter else 0)
        value = table[r][k] if 0 <= k <= r else 0
        if self.factor == "blocks":
            return value * ((i - 1) // m)
        return value * {"1": 1, "i": i, "j": j, "m": m}[self.factor]

    def cpp(self, rolling):
        if self.row == "constant":
            return "Mint(1)"
        col = (
            ("j" if self.scale == 1 else f"{self.scale}*j")
            + (f"{self.shift:+d}" if self.shift else "")
            + ("-m" if self.parameter else "")
        )
        if self.row == "i":
            expr = f"get(cur,{col})"
        elif rolling:
            expr = f"get(prev,{col})"
        else:
            expr = f"get(dp[{self.row}],{col})"
        if self.factor == "blocks":
            return f"{expr}*((i-1)/m)"
        return expr if self.factor == "1" else f"{expr}*{self.factor}"


def references(minimum, variable, dependent=False):
    yield Reference("i-1", -1)
    yield Reference("i-1")
    yield Reference("i", -1)
    yield Reference("cycle")
    yield Reference("i-1", 1)
    yield Reference("constant")
    rows = ["i-1"]
    if minimum == 1 and not dependent:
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

    if dependent:
        for d in (-1, 0):
            yield Reference("i-1", d, factor="blocks")
    # Acyclic edges to larger columns require a right-to-left traversal.
    for scale, offset in ((1, 1), (2, 0), (2, 1)):
        yield Reference("i", offset, scale=scale)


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
    coordinate: str = ""

    @property
    def reverse(self):
        return any(ref.row == "i" and (ref.scale > 1 or ref.shift > 0) for ref, _ in self.terms)

    def describe(self):
        return {"topology": "triangular-recurrence", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        m = x.get(self.parameter, 0)
        lo = len(self.initial)
        table = {0: [1], lo: [0, *self.initial]}
        for i in range(lo + 1, n + 1):
            row = table[i] = [0] * (i + 1)
            for j in range(i, 0, -1) if self.reverse else range(1, i + 1):
                val = sum(w * ref.read(table, i, j, m) for ref, w in self.terms)
                row[j] = (val + self.cycle * row[j - 1]) % self.mod
            if self.cycle:
                power = pow(self.cycle, i, self.mod)
                tail = row[i] * pow(1 - power, -1, self.mod) % self.mod
                for j in range(1, i + 1):
                    tail = tail * self.cycle % self.mod
                    row[j] = (row[j] + tail) % self.mod
        return table[n][x[self.coordinate]] if self.coordinate else table[n][1:]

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
        result = (
            f"return {final}[x.{self.coordinate}].val();"
            if self.coordinate
            else f"""
            Answer ans(n);
            for(int j=1;j<=n;++j)ans[j-1]={final}[j].val();
            return ans;"""
        )
        loop = "int j=i;j>0;--j" if self.reverse else "int j=1;j<=i;++j"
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
                for({loop})cur[j]={weighted_sum(terms, self.mod)};
                {solve}
                {finish}
            }}
            {result}
        }}
        """


def infer_triangle(schema, oracle, log):
    """Join observable rows, or query a whole row by varying the output coordinate."""
    if schema.kind == "modular" and len(schema.fields) in (2, 3) and schema.domain.constraints:
        from joint_digits import interval_models

        result = interval_models(schema, oracle, log)
        if result:
            return result
    if schema.kind not in ("modular", "vector") or schema.shifted or len(schema.fields) not in (1, 2):
        return []
    mod = schema.output.get("modulus")
    if not mod or not 1 < mod < 2**31 or any(v["type"] != "int" for v in schema.fields.values()):
        return []
    rules = schema.domain.constraints
    coordinate = ""
    if schema.vector:
        length = schema.output["length"]
    elif len(rules) == 1 and rules[0]["kind"] == "bound":
        length = rules[0]["right"]
        coordinate = rules[0]["left"]
    else:
        return []
    other = next((k for k in schema.fields if k != length), "")
    if rules and rules != [{"kind": "bound", "left": other, "right": length}]:
        return []
    lo, hi = schema.small_bounds(length)
    limit = schema.fields[length]["max"]
    if lo not in (1, 2) or lo != schema.fields[length]["min"] or not lo + 4 <= hi <= 256 or limit > 50000:
        return []
    param = "" if coordinate else other
    dependent = bool(param and rules)
    if param:
        a, b = schema.small_bounds(param)
        if a < 0 or b - a < 3 or (dependent and (schema.fields[param]["min"] < 1 or a > lo)):
            return []
        stop = min(hi - 1, 12)
        params = (a, a + 1, a + 2, min(stop - 1, b) if dependent else b)
    else:
        params = (0,)
        stop = min(hi - 2, 12)
    if coordinate:
        left, right = schema.small_bounds(coordinate)
        if schema.fields[coordinate]["min"] != 1 or left != 1 or right < stop:
            return []
    refs = tuple(references(lo, bool(param), dependent))
    seed = None
    equations = []
    for m in dict.fromkeys(params):
        table = {0: [1]}
        # A row below the legal parameter boundary is latent. Do not invent
        # its values or send an out-of-domain query to fill the gap.
        for i in range(max(lo, m) if dependent else lo, stop + 1):
            obj = {length: i}
            if param:
                obj[param] = m
            row = (
                [oracle.ask({**obj, coordinate: j}) for j in range(1, i + 1)]
                if coordinate
                else oracle.ask(obj)
            )
            table[i] = [0, *row]
            if i == lo:
                if seed is not None and seed != tuple(row):
                    return []
                seed = tuple(row)
            elif i - 1 in table:
                for j in range(1, i + 1):
                    equations.append([ref.read(table, i, j, m) for ref in refs] + [row[j - 1]])
    if seed is None or len(equations) < 10:
        return []
    for law in sparse_laws(equations, mod, oracle.budget):
        terms = tuple((refs[k], w) for k, w in law if refs[k].row != "cycle")
        cycle = next((w for k, w in law if refs[k].row == "cycle"), 0)
        model = Triangle(length, param, mod, seed, terms, cycle, coordinate)
        same_row = [r for r, _ in terms if r.row == "i"]
        if (cycle and same_row) or (model.reverse and any(r.shift < 0 for r in same_row)):
            continue
        if not regular_cycle(cycle, lo + 1, limit, mod):
            continue
        # Also predict every visible first row. This checks the initialization
        # and propagation through the missing rows for each parameter.
        if matches_observations(schema, model, oracle):
            log(
                "recurrence",
                terms=len(law),
                equations=len(equations),
                cycle=cycle,
                reverse=model.reverse,
                coordinate=coordinate,
            )
            return [model]
    return []


@dataclass(frozen=True)
class CoefficientRows:
    length: str
    start: int
    offset: int
    modulus: int | str
    seeds: tuple
    taps: tuple
    source: tuple
    boundary: tuple = ()

    def describe(self):
        return {"topology": "coefficient recurrence", **asdict(self)}

    def evaluate(self, x):
        mod = x[self.modulus] if isinstance(self.modulus, str) else self.modulus
        rows = [[c % mod for c in row] for row in self.seeds]
        for i in range(self.start + len(rows), x[self.length] + 1):
            row = [0] * (i + self.offset)
            for j, c in self.source:
                if -len(row) <= j < len(row):
                    row[j] += c
            for j, degree, c in self.boundary:
                if -len(row) <= j < len(row):
                    row[j] += c * comb(i, degree)
            for lag, shift, w in self.taps:
                for k, v in enumerate(rows[-lag]):
                    if k + shift < len(row):
                        row[k + shift] += w * v
            rows.append([v % mod for v in row])
        return rows[x[self.length] - self.start]

    def plans(self, s):
        n = s.fields[self.length]["max"]
        m = n + self.offset
        size = (len(self.seeds) + 3) * (m + 1)
        yield Plan(
            "coefficient-rows",
            "O(order × width × N²)",
            (m + 1) * n * (1 + len(self.taps)) // 2 + (10 + 8 * len(self.boundary)) * n,
            size,
            8 * size + 4096,
            "modint",
            ("truncated row identity with fixed boundary source",),
        )

    def cpp(self, plan, *, read=None, guard=""):
        if read is None:
            read = f"""Answer ans;
            for(auto v:rows[min(n-{self.start},{len(self.seeds) - 1})])ans.push_back(v.val());
            return ans;"""
        if isinstance(self.modulus, str):
            init = f"using Mint=atcoder::modint; Mint::set_mod(x.{self.modulus});"
        else:
            init = f"using Mint=atcoder::static_modint<{self.modulus}>;"
        d = len(self.seeds)

        def row(values):
            return "{" + ", ".join(map(str, values)) + "}"

        seeds = ",\n".join(map(row, self.seeds))
        bias = "".join(
            f"if(m>{j})cur[{j}]+={c};" if j >= 0 else f"if(m>={-j})cur[m{j}]+={c};" for j, c in self.source
        )
        for j, degree, c in self.boundary:
            z = ("1", "i", "(1LL*i*(i-1)/2)", "(1LL*i*(i-1)*(i-2)/6)")[degree]
            pos = str(j) if j >= 0 else f"m{j}"
            bias += f"cur[{pos}]+=Mint({z})*({c});"
        steps = []
        for lag, k, w in self.taps:
            weight = "" if abs(w) == 1 else f"*{abs(w)}"
            steps.append(f"""for(int j=0;j<min<int>(m-{k},ssize(rows[{d - lag}]));++j)
                    cur[j+{k}]{"+" if w > 0 else "-"}=rows[{d - lag}][j]{weight};""")
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            {init}
            const int n=x.{self.length};{guard}
            deque<vector<Mint>> rows={{{seeds}}};
            // 出力範囲の端から入る項を加え、過去の行を次数ごとにずらす。
            for(int i={self.start + d};i<=n;++i){{
                const int m=i{self.offset:+d};
                vector<Mint> cur(m);
                {bias}
                {"".join(steps)}
                rows.pop_front();
                rows.push_back(move(cur));
            }}
            {read}
        }}"""


def row_equations(rows, first, order, taps, edge):
    for i in range(order, len(rows)):
        for j, y in enumerate(rows[i]):
            features = []
            for lag, k in taps:
                a = rows[i - lag]
                features.append(a[j - k] if 0 <= j - k < len(a) else 0)
            features.extend(
                comb(i + first, d) if (j if pos >= 0 else j - len(rows[i])) == pos else 0 for pos, d in edge
            )
            yield [*features, y]


def stencil_system(rows, order, degree, edge):
    taps = [(lag, k) for lag in range(1, order + 1) for k in range(degree + 1)]
    return row_equations(rows, 0, order, taps, [(j, 0) for j in edge])


def common_coefficients(observations, bound):
    # Each row must determine a unique vector in its own field. Restrict
    # integer lifting to an explicit box with diameter below the CRT period.
    if len(observations) == 1:
        return observations[0][1]
    period = 1
    result = [0] * len(observations[0][1])
    for mod, row in observations:
        inv = pow(period, -1, mod)
        result = [v + period * ((w - v) * inv % mod) for v, w in zip(result, row, strict=True)]
        period *= mod
    result = [v - period if v > period // 2 else v for v in result]
    if period > 2 * bound and all(abs(v) <= bound for v in result):
        return result


def sample_fields(s, param):
    from series_product import prime

    if param:
        a, b = s.small_bounds(param)
        mods = []
        period = 1
        for p in range(b, max(a - 1, b - 512), -1):
            if prime(p):
                mods.append(p)
                if len(mods) >= 3 and period > 2**31:
                    break
                period *= p
        else:
            return
        spare = mods.pop()
    else:
        mods = [s.output["modulus"]]
        spare = mods[0]
    return mods, spare


def infer_stencil(s, oracle, log):

    n = s.output["length"]
    param = s.output.get("modulus_field")
    if (
        not isinstance(n, str)
        or set(s.fields) != ({n, param} if param else {n})
        or s.domain.constraints
        or s.domain.cases
        or s.fields[n]["type"] not in ("int", "int64")
    ):
        return []
    lo, hi = s.small_bounds(n)
    offset = s.output.get("offset", 0)
    if not (
        s.fields[n]["min"] == lo
        and 1 <= lo + offset <= 12
        and 5 <= hi - lo <= 128
        and s.fields[n]["max"] <= 20000
    ):
        return []
    fields = sample_fields(s, param)
    if not fields:
        return []
    mods, spare = fields
    end = min(hi - 1, lo + 10)

    def case(i, p):
        return {n: i, **({param: p} if param else {})}

    tables = [(p, [oracle.ask(case(i, p)) for i in range(lo, end + 1)]) for p in mods]
    if not any(any(row) for row in tables[0][1]):
        return []
    for order in range(1, min(4, end - lo - 1) + 1):
        seeds = []
        for j in range(order):
            values = common_coefficients([(p, rows[j]) for p, rows in tables], 2**30 - 1)
            if values is None:
                return []
            seeds.append(tuple(values))
        for degree in range(5):
            # Each lag may have lost coefficients at either edge when
            # a row was truncated. Include both sources on short rows.
            spans = range(1 + max(order, degree))
            for left, right in sorted(
                ((l, r) for l in spans for r in spans), key=lambda pair: (sum(pair), pair[1])
            ):
                edge = tuple(range(left)) + tuple(range(-1, -right - 1, -1))
                oracle.budget.remaining()
                fits = []
                for p, rows in tables:
                    law = solve_mod(stencil_system(rows, order, degree, edge), p)
                    if not law:
                        break
                    fits.append((p, law))
                if len(fits) != len(mods) or not (law := common_coefficients(fits, 2**15 - 1)):
                    continue
                width = degree + 1
                taps = tuple((i // width + 1, i % width, c) for i, c in enumerate(law[: order * width]) if c)
                if not taps or max(lag for lag, _, _ in taps) < order:
                    continue
                m = CoefficientRows(
                    n,
                    lo,
                    offset,
                    param or mods[0],
                    tuple(seeds),
                    taps,
                    tuple((j, c) for j, c in zip(edge, law[order * width :], strict=True) if c),
                )
                if not matches_observations(s, m, oracle):
                    continue
                checks = [case(end + 1, spare), case(end + 1, mods[0])]
                if param:
                    checks.extend(case(i, spare) for i in (lo, lo + order))
                if all(m.evaluate(x) == oracle.ask(x) for x in checks):
                    log(
                        "coefficient-rows",
                        order=order,
                        degree=degree,
                        boundary=edge,
                        moduli=mods,
                        **(
                            {"seed_bound": 2**30 - 1, "coefficient_bound": 2**15 - 1, "spare": spare}
                            if param
                            else {}
                        ),
                    )
                    return [m]
    return []


@dataclass(frozen=True)
class BalancedRows:
    length: str
    bound: str
    mod: str | int
    gap: int
    shift: int
    empty: int

    def describe(self):
        return {"topology": "relative positions", "operator": "equal sums", **asdict(self)}

    def evaluate(self, x):
        n, k = x[self.length], x[self.bound] + self.shift
        mod = x[self.mod] if isinstance(self.mod, str) else self.mod
        rows = [{0: 1}]
        for i in range(n - 1):
            v = 1 + i * self.gap
            nxt = {}
            for j, w in rows[-1].items():
                for h in range(0, k * v + 1, v):
                    nxt[j + h] = nxt.get(j + h, 0) + w
            rows.append(nxt)
        return [
            ((k + 1) * sum(w * b.get(j, 0) for j, w in a.items()) - self.empty) % mod
            for a, b in zip(rows, reversed(rows), strict=True)
        ]

    def bounded_evaluate(self, x):
        if x[self.length] <= 10 and x[self.bound] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        k = s.fields[self.bound]["max"] + self.shift
        # The shorter side limits the largest degree ever needed on either side.
        h = (n - 1) // 2
        cells = n * (1 + k * (h + self.gap * h * (h - 1) // 2))
        if k >= 2**30:
            return
        yield Plan(
            "balanced-rows",
            "O(N² K (1+N D))",
            cells * 6,
            cells,
            s.input_bytes() + 4 * cells + 128 * n + 65536,
            "modint",
        )

    def cpp(self, plan):
        from component_laws import modular_setup

        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            {modular_setup(self.mod)}
            int n=x.{self.length},k=x.{self.bound}{self.shift:+d},h=(n-1)/2;
            int limit=k*(h+{self.gap}LL*h*(h-1)/2);
            vector<vector<Mint>> dp(n);
            dp[0]={{1}};
            for(int i=1;i<n;++i){{
                // 各重みを 0 個から k 個まで加える遷移を剰余類ごとの窓で集計する。
                int w=1+{self.gap}*(i-1);
                auto& prev=dp[i-1];
                auto& row=dp[i];
                row.resize(min<long long>(limit+1,ssize(prev)+1LL*k*w));
                for(int j=0;j<ssize(row);++j){{
                    if(j<ssize(prev))row[j]+=prev[j];
                    if(j>=w)row[j]+=row[j-w];
                    if(j>=1LL*w*(k+1))row[j]-=prev[j-w*(k+1)];
                }}
            }}
            Answer ans;
            // 左右で合計が等しくなる選び方を数え、中央の選択肢を掛ける。
            for(int i=0;i<n;++i){{
                const auto& a=dp[i];
                const auto& b=dp[n-1-i];
                Mint ways=0;
                for(int j=0;j<min(ssize(a),ssize(b));++j)ways+=a[j]*b[j];
                ans.push_back((ways*(k+1)-{self.empty}).val());
            }}
            return ans;
        }}"""


def infer_balance(s, oracle, seed, log):
    from identify import identify

    if (
        s.kind != "vector"
        or s.domain.cases
        or s.domain.constraints
        or s.lengths
        or s.output.get("offset")
        or s.output.get("start")
    ):
        return []
    n = s.output["length"]
    mod = s.output.get("modulus_field") or s.output.get("modulus")
    if not mod or n not in s.fields or len(s.fields.keys() - {n, mod}) != 1:
        return []
    (k,) = s.fields.keys() - {n, mod}
    if any(s.fields[t]["type"] != "int" or s.fields[t]["min"] < 1 for t in (n, k)):
        return []
    l, h = s.small_bounds(n)
    a, b = s.small_bounds(k)
    if l != 1 or a != 1 or not 5 <= h <= 16 or not 3 <= b <= 16:
        return []
    fixed = {mod: s.small_bounds(mod)[1]} if isinstance(mod, str) else {}
    if (fixed[mod] if fixed else mod) < 1000:
        return []

    def point(i, j):
        return {n: i, k: j, **fixed}

    if oracle.ask(point(1, 2))[0] - oracle.ask(point(1, 1))[0] != 1:
        return []
    models = [BalancedRows(n, k, mod, d, v, z) for d in range(4) for v in (-1, 0, 1) for z in (0, 1)]
    probes = [point(i, j) for i in range(1, min(6, h) + 1) for j in range(1, 4)]
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class TriangleEntry:
    series: CoefficientRows
    coordinate: str
    first: int
    prefix: int | None

    def describe(self):
        return dict(topology="triangle entry", **asdict(self))

    def evaluate(self, x):
        j = x[self.coordinate] - self.first
        s = self.series
        p = x[s.modulus] if isinstance(s.modulus, str) else s.modulus
        if self.prefix is None:
            return s.evaluate(x)[j]
        if not j:
            return self.prefix % p
        return (self.prefix + sum(s.evaluate(x)[:j])) % p

    def bounded_evaluate(self, x):
        if x[self.series.length] < 100:
            return self.evaluate(x)

    def plans(self, s):
        from dataclasses import replace

        for plan in self.series.plans(s):
            yield replace(
                plan,
                schedule="triangle-entry",
                assumptions=("triangular row recurrence with polynomial boundary terms",),
            )

    def cpp(self, plan):
        j = f"(x.{self.coordinate}-{self.first})"
        selected = f"rows[min(n-{self.series.start},int(rows.size())-1)]"
        if self.prefix is None:
            return self.series.cpp(plan, read=f"return {selected}[{j}].val();")
        return self.series.cpp(
            plan,
            guard=f"if(!{j})return Mint({self.prefix}).val();",
            read=f"""
            // 隣り合う列の差から元の値を戻す。
            Mint ans={self.prefix};
            for(int j=0;j<{j};++j)ans+={selected}[j];
            return ans.val();""",
        )


def fit_boundaries(tables, start, budget):
    # Every lag t sees t+1 possible shifts inside the triangle. A clipped
    # row can also receive independent contributions at either boundary.
    for order in range(1, 5):
        taps = [(i, j) for i in range(1, order + 1) for j in range(i + 1)]
        r = tables[0][1]
        if len(r) < order + 3:
            break
        count = sum(map(len, r[order:]))
        sides = [(w, d) for w in range(1, order + 1) for d in range(min(4, len(r) - order - 1))]
        sides.insert(0, (0, 0))
        layouts = []
        for l, a in sides:
            for h, b in sides:
                width = l * (1 + a) + h * (1 + b)
                if width + len(taps) + 2 <= count:
                    layouts.append((width, l, h, a, b))
        for _, l, h, a, b in sorted(layouts):
            budget.remaining()
            edge = [(j, d) for j in range(l) for d in range(a + 1)]
            edge.extend((-j - 1, d) for j in range(h) for d in range(b + 1))
            systems = []
            for p, rows in tables:
                sol = solve_mod(row_equations(rows, start, order, taps, edge), p)
                if not sol:
                    break
                systems.append((p, sol))
            if len(systems) != len(tables) or not (law := common_coefficients(systems, 2**15 - 1)):
                continue
            kernel = tuple((*t, c) for t, c in zip(taps, law) if c)
            if not kernel or max(i for i, j, c in kernel) != order:
                continue
            source = tuple((*t, c) for t, c in zip(edge, law[len(taps) :], strict=True) if c)
            seeds = tuple(
                common_coefficients([(p, rows[i]) for p, rows in tables], 2**30 - 1) for i in range(order)
            )
            if all(seeds):
                return tuple(map(tuple, seeds)), kernel, source


def infer_entry(s, oracle, log):
    from series_product import prime

    param = s.output.get("modulus_field")
    if (
        s.kind not in ("int64", "modular")
        or not (param or s.output.get("modulus"))
        or s.missing is not None
        or s.domain.cases
        or len(s.domain.constraints) != 1
        or len(s.fields) != 2 + bool(param)
        or any(t["type"] not in ("int", "int64") for t in s.fields.values())
    ):
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "bound":
        return []
    n, k = rule["right"], rule["left"]
    if param in (n, k) or n == k:
        return []
    offset = rule.get("coeff", [0, 1, 0, 1])
    lo, hi = s.small_bounds(n)
    u, v = s.small_bounds(k)
    if (
        offset[:2] != [0, 1]
        or offset[3] != 1
        or lo != s.fields[n]["min"]
        or u != s.fields[k]["min"]
        or lo < 1
        or u < 0
        or not 0 <= lo + offset[2] - u <= 5
        or abs(offset[2]) > 20000
        or v < hi + offset[2]
        or hi - lo < 7 + int(not param)
        or s.fields[n]["max"] > 20000
        or not (sample := sample_fields(s, param))
    ):
        return []
    mods, spare = sample
    if not all(prime(p) and p > 100 for p in mods):
        return []

    def ask(i, j, p):
        return oracle.ask({n: i, k: j, **({param: p} if param else {})})

    stop = min(hi - int(not param), lo + 10)
    tables = [
        (p, [[ask(i, j, p) for j in range(u, i + offset[2] + 1)] for i in range(lo, stop + 1)]) for p in mods
    ]
    for diff in (False, True):
        base = None
        data = tables
        skip = int(diff and len(tables[0][1][0]) == 1)
        if diff:
            if any(any(row[0] != rows[0][0] for row in rows) for p, rows in tables):
                continue
            lead = common_coefficients([(p, rows[0][:1]) for p, rows in tables], 2**30 - 1)
            if not lead:
                continue
            base = lead[0]
            data = [
                (p, [[(b - a) % p for a, b in pairwise(row)] for row in rows[skip:]]) for p, rows in tables
            ]
        if fit := fit_boundaries(data, lo + skip, oracle.budget):
            seeds, taps, edge = fit
            series = CoefficientRows(
                n, lo + skip, 1 - u + offset[2] - diff, param or mods[0], seeds, taps, (), edge
            )
            model = TriangleEntry(series, k, u, base)
            if not matches_observations(s, model, oracle):
                continue
            # Keep an unseen modulus or a full extra row out of the fit.
            end = min(stop + 1, hi)
            if all(
                model.evaluate({n: end, k: j, **({param: spare} if param else {})}) == ask(end, j, spare)
                for j in range(u, end + offset[2] + 1)
            ):
                log("identify", model=model.describe(), moduli=mods, spare=spare)
                return [model]
    return []
