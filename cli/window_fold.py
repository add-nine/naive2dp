"""Compose a global count or input bound with extrema of equal-length interval sums."""

from dataclasses import asdict, dataclass, replace
from itertools import accumulate, chain, combinations, pairwise
from random import Random

from contract import cpp_char
from identify import identify, observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from residual import Control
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
    if len(schema.fields) == 4:
        return infer_periodic_loss(schema, oracle, log)
    if result := infer_choice_window(schema, oracle, seed, log):
        return result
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


@dataclass(frozen=True)
class PeriodicLoss:
    field: str
    period: str
    modulus: str
    direction: int
    weight: int
    target: int
    slope: int

    def describe(self):
        return dict(topology="overlapping windows", operator="cyclic loss", **asdict(self))

    def evaluate(self, x):
        m, k = x[self.modulus], x[self.period]

        def cost(u, v):
            if self.direction:
                return ((v - u) * self.direction) % m
            return min((v - u) % m, (u - v) % m)

        states = {0: 0}
        for i in range(k):
            losses = [sum(cost(u, v) for u in x[self.field][i::k]) for v in range(m)]
            states = {j: min(w + losses[(j - a) % m] for a, w in states.items()) for j in range(m)}
        return self.weight * states[(self.target + self.slope * (k - 1)) % m]

    def bounded_evaluate(self, x):
        if x[self.modulus] <= 25 and len(x[self.field]) <= 60:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        m = s.fields[self.modulus]["max"]
        if max(n, m) >= 2**29 or n * m * self.weight >= 2**61:
            return
        yield Plan(
            "cyclic-loss",
            "O(N M + L M²)",
            n * m * (8 + 3 * m),
            3 * m,
            65536 + s.input_bytes() + 24 * m,
            "int64",
            ("all windows have the same residue", "independent position losses"),
        )

    def cpp(self, plan):
        delta = {1: "(v-u+m)%m", -1: "(u-v+m)%m", 0: "min(abs(u-v),m-abs(u-v))"}[self.direction]
        return f"""Answer solve(const Input& x){{
            int m=x.{self.modulus},k=x.{self.period};
            vector<long long> dp(m,LLONG_MAX),next(m),loss(m);
            dp[0]=0;
            // 隣り合う区間の和の差から、k 個離れた値の余りは等しくなる。
            for(int i=0;i<k;++i){{
                fill(loss.begin(),loss.end(),0);
                for(int j=i;j<ssize(x.{self.field});j+=k){{
                    int u=x.{self.field}[j];
                    for(int v=0;v<m;++v)loss[v]+={delta};
                }}
                // 同じ位置の組をまとめ、最初の区間の和の余りを更新する。
                fill(next.begin(),next.end(),LLONG_MAX);
                for(int a=0;a<m;++a)if(dp[a]!=LLONG_MAX)
                    for(int b=0;b<m;++b)next[(a+b)%m]=min(next[(a+b)%m],dp[a]+loss[b]);
                dp.swap(next);
            }}
            long long target={self.target}LL+({self.slope}LL)*(k-1);
            return dp[(target%m+m)%m]*{self.weight}LL;
        }}"""


def infer_periodic_loss(s, oracle, log):
    if (
        len(s.fields) != 4
        or s.kind != "int64"
        or s.domain.cases
        or s.shifted
        or len(s.domain.constraints) != 2
        or len(s.lengths) != 1
    ):
        return []
    n = next(iter(s.lengths))
    f = next((k for k, a in s.fields.items() if a["type"] == "array"), None)
    if not f or s.fields[f]["element"]["type"] != "int" or s.fields[f]["element"]["min"] != 0:
        return []
    params = s.fields.keys() - {n, f}
    rules = s.domain.constraints
    m = next(
        (
            r["right"]
            for r in rules
            if r["kind"] == "bound" and r["left"] == f + "[*]" and r.get("coeff") == [0, 1, -1, 1]
        ),
        None,
    )
    if m not in params:
        return []
    (k,) = params - {m}
    if (
        {"kind": "bound", "left": k, "right": n} not in rules
        or any(s.fields[t]["type"] != "int" or s.fields[t]["min"] != 1 for t in (n, m, k))
        or not 5 <= s.small_bounds(n)[1] <= 16
        or not 4 <= s.small_bounds(m)[1] <= 12
    ):
        return []

    def case(mod, width, seq):
        return {n: len(seq), m: mod, k: width, f: list(seq)}

    def query(x):
        return oracle.ask(x) if s.within_small(x) and s.domain.legal(x) else None

    # Width one measures the whole distance profile. A second width
    # isolates the shift of the target independently of its intercept.
    rows = [[query(case(4, t, [v] + [0] * (t - 1))) for v in range(4)] for t in (1, 2)]
    if any(None in row or row.count(0) != 1 for row in rows):
        return []
    y, z = (row.index(0) for row in rows)
    cost = [rows[0][(y + i) % 4] for i in range(4)]
    w = min(cost[1:])
    direction = {(w, 2 * w, 3 * w): -1, (3 * w, 2 * w, w): 1, (w, 2 * w, w): 0}.get(tuple(cost[1:]))
    if direction is None or w <= 0:
        return []

    def signed(t):
        return (t + 2) % 4 - 2

    model = PeriodicLoss(f, k, m, direction, w, signed(y), signed(z - y))

    def probes():
        for width in (2, 3, 1, 4):
            for a, b in ((0, 1), (1, 2), (2, 0), (1, 1), (2, 2)):
                x = case(3, width, [a, 0, (-a) % 3, b, 1])
                if s.within_small(x) and s.domain.legal(x):
                    yield x

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class ChoiceWindow:
    field: str
    width: str
    control: Control
    extend: bool
    missing: int
    scale: int
    offset: int

    def describe(self):
        return dict(topology="controlled intervals", operator="min-plus product", **asdict(self))

    def evaluate(self, x):
        a = x[self.field]
        k = x[self.width]
        best = None
        for i in range(len(a) - k + 1):
            row = {0: 0}
            for j in range(i, len(a) if self.extend else i + k):
                nxt = {}
                for q, cost in row.items():
                    for bit, edge in enumerate(self.control.edges[q]):
                        if edge:
                            v = cost + bit * a[j]
                            p = edge[0]
                            nxt[p] = min(nxt.get(p, v), v)
                row = nxt
                if j + 1 >= i + k:
                    for q, v in row.items():
                        if self.control.final[q] is not None and (best is None or v < best):
                            best = v
        return self.missing if best is None else self.offset + self.scale * best

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 80:
            return self.evaluate(x)

    def plans(self, s):
        f = s.fields[self.field]
        n = s.fields[f["length"]]["max"]
        w = len(self.control.edges)
        if n >= 2**28 or f["element"]["max"] * n * self.scale + abs(self.offset) >= 2 ** (
            30 if s.kind == "int" else 59
        ):
            return
        cells = w * (n * (1 + self.extend) + 2 * w + 4)
        yield Plan(
            "window-control",
            "O(N S²)",
            n * (8 * w * w + 6 * w),
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "int64",
            ("nonnegative additive cost", "upward-closed activation masks"),
        )

    def cpp(self, plan):
        terminal = ", ".join("inf" if v is None else "0" for v in self.control.final)
        transposed = []
        forward = []
        for i, row in enumerate(self.control.edges):
            for b, e in enumerate(row):
                if e:
                    j = e[0]
                    add = "+v" if b else ""
                    transposed.append(f"out[{i}]=min(out[{i}],in[{j}]{add});")
                    forward.append(f"out[{j}]=min(out[{j}],in[{i}]{add});")
        extension = (
            """
            // 必要な長さを読んだ後は、ここで終えるか、さらに右へ延ばす。
            vector<Row> tail(n+1,finish);
            for(int i=n-1;i>=0;--i)backward(tail[i],tail[i+1],a[i]);"""
            if self.extend
            else ""
        )
        result = linear_cpp((self.offset, self.scale), ("1", "best"))
        return f"""Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            int n=a.size(),k=x.{self.width};
            if(k>n)return {self.missing}LL;
            constexpr int d={len(self.control.edges)};
            constexpr long long inf=1LL<<60;
            using Row=array<long long,d>;
            using Matrix=array<Row,d>;
            Row finish={{{terminal}}};
            auto backward=[](Row& out,const Row& in,long long v){{
                {"".join(transposed)}
            }};
            auto forward=[](Row& out,const Row& in,long long v){{
                {"".join(forward)}
            }};
            {extension}
            Matrix unit;
            for(int i=0;i<d;++i){{unit[i].fill(inf);unit[i][i]=0;}}
            long long best=inf;
            vector<Row> left(k);
            // 長さ k の窓を、ブロックの末尾と次のブロックの先頭に分ける。
            for(int l=0;l+k<=n;l+=k){{
                Matrix back=unit;
                for(int j=k-1;j>=0;--j){{
                    for(auto& in:back){{
                        Row out;out.fill(inf);
                        backward(out,in,a[l+j]);
                        in=out;
                    }}
                    for(int t=0;t<d;++t)left[j][t]=back[t][0];
                }}
                Matrix front=unit;
                for(int j=0;j<k && l+j+k<=n;++j){{
                    const Row& end={"tail[l+j+k]" if self.extend else "finish"};
                    for(int t=0;t<d;++t)for(int u=0;u<d;++u)
                        best=min(best,left[j][t]+front[t][u]+end[u]);
                    if(l+j+k==n)break;
                    for(auto& in:front){{
                        Row out;out.fill(inf);
                        forward(out,in,a[l+j+k]);
                        in=out;
                    }}
                }}
            }}
            return {result};
        }}"""


def infer_choice_window(s, oracle, seed, log):
    from history import challenges
    from residual import Unsupported, membership, trimmable, upward

    if (
        s.kind not in ("int", "int64")
        or len(s.lengths) != 1
        or len(s.fields) != 3
        or s.shifted
        or s.exponential
    ):
        return []
    (n,) = s.lengths
    f = next((k for k, v in s.fields.items() if v["type"] == "array"), "")
    if not f:
        return []
    (k,) = s.fields.keys() - {n, f}
    e = s.fields[f]["element"]
    if (
        s.fields[k]["type"] != "int"
        or s.fields[k]["min"] != 1
        or s.fields[n]["min"] != 1
        or e["type"] not in ("int", "int64")
        or e["min"] < 0
    ):
        return []
    constrained = False
    for rule in s.domain.constraints:
        if rule == {"kind": "bound", "left": k, "right": n}:
            constrained = True
        elif rule["kind"] != "sum" or rule["field"] != n:
            return []
    if s.small_bounds(n)[0] != 1 or s.small_bounds(k)[0] != 1:
        return []
    hi = min(s.small_bounds(n)[1], s.small_bounds(k)[1], 12)
    low, b = s.small_bounds(f + "[$i]")
    a = max(low, 1)
    high = min(b, a * hi + 1)
    if hi < 6 or high <= a * hi or high >= 2**51:
        return []

    def case(row, width):
        return {n: len(row), k: width, f: row}

    y = oracle.ask(case([a], 1))
    scale = oracle.ask(case([a + 1], 1)) - y
    bias = y - a * scale
    if (
        scale <= 0
        or oracle.ask(case([a + 1, a], 1)) != y
        or oracle.ask(case([high], 1)) != bias + scale * high
    ):
        return []
    missing = oracle.ask(case([a], 2)) if not constrained else 0

    def allowed(w):
        if not w:
            return False
        # Even the total price of all cheap items is below one expensive
        # item. Equality of width and length forces the entire interval.
        z = oracle.ask(case([a if c == "1" else high for c in w], len(w)))
        if not bias <= z <= bias + scale * len(w) * high:
            raise Unsupported("inconsistent costs")
        return z <= bias + scale * len(w) * a

    try:
        machine, ev = membership(allowed, hi, challenges(hi, seed), monotone=True)
    except Unsupported:
        return []
    if not upward(machine, 1):
        return []
    trim = trimmable(machine)
    log("history", mode="window", states=len(machine.edges), trim=trim, implied=ev["implied_histories"])
    models = [
        ChoiceWindow(f, k, machine, t, missing, scale, bias) for t in ([False] if trim else [False, True])
    ]
    rng = Random(seed ^ 0xB058)

    def probes():
        for i in range(52):
            m = rng.randint(2, hi)
            row = [rng.randint(a, high) for _ in range(m)]
            yield case(row, rng.randint(1, m - 1))

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class BatchCarry:
    size: str
    name: str
    width: int
    carry: int
    score: tuple

    def describe(self):
        return {"topology": "window", "operator": "carry-histogram", **asdict(self)}

    def evaluate(self, x):
        a = x[self.name]
        w, h = self.width, self.carry
        dp = {tuple(sorted(a[:h])): 0}
        for t in range(x[self.size] - 1):
            nxt = {}
            for state, v in dp.items():
                pool = state + tuple(a[h + t * w : h + (t + 1) * w])
                for kept in combinations(range(w + h), h):
                    after = tuple(sorted(pool[i] for i in kept))
                    count = len({u for i, u in enumerate(pool) if i not in kept})
                    z = v + self.score[count]
                    if after not in nxt or z > nxt[after]:
                        nxt[after] = z
            dp = nxt
        return max(
            v + self.score[len(set(key) | set(a[(x[self.size] - 1) * w + h :]))] for key, v in dp.items()
        )

    def bounded_evaluate(self, x):
        if x[self.size] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        w = self.width
        if max(map(abs, self.score)) * n >= (1 << 30 if s.kind == "int" else 1 << 58):
            return
        cells = (n + 1) ** self.carry + 4 * w * (n + 1)
        yield Plan(
            "carry-histogram",
            "O(N^H B²)",
            (4 * w * w + 6) * n**self.carry,
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "int64",
            ("score nonincreasing in distinct count",),
        )

    def cpp(self, plan):
        pair = self.carry == 2
        both = (
            """
                // 新しい要素を二つ残す場合、古い二つの一致と残りの集合への所属を調べる。
                for(int k=0;k<j;++k){
                    auto rest=distinct(start,j,k);
                    int t=rest.size();
                    long long v=max(all+pay[t+2],equal+pay[t+1]);
                    for(int a:rest){
                        v=max(v,best[a]+pay[t+1]);
                        for(int b:rest)v=max(v,dp[a][b]+pay[t]);
                    }
                    updates.emplace_back(x0,key[start+k],v);
                }"""
            if pair
            else ""
        )
        return f"""
        Answer solve(const Input& x){{
            constexpr int w={self.width},h={self.carry};
            constexpr long long pay[]={{{", ".join(map(str, self.score))}}},neg=-(1LL<<61);
            int n=x.{self.size};
            const auto& key=x.{self.name};
            auto distinct=[&](int start,int u,int v){{
                vector<int> a;
                for(int j=0;j<w;++j)if(j!=u && j!=v)a.push_back(key[start+j]);
                sort(a.begin(),a.end());
                a.erase(unique(a.begin(),a.end()),a.end());
                return a;
            }};
            vector dp({"n+1" if pair else "1"},vector<long long>(n+1,neg));
            vector<long long> best(n+1,neg);
            long long shift=0,all=neg,equal=neg;
            auto relax=[&](int a,int b,long long v){{
                dp[a][b]=max(dp[a][b],v);
                best[a]=max(best[a],v);
                {"dp[b][a]=dp[a][b];best[b]=max(best[b],v);all=max(all,v);if(a==b)equal=max(equal,v);" if pair else ""}
            }};
            relax({"key[0],key[1]" if pair else "0,key[0]"},0);
            for(int start=h;start+w<=n*w;start+=w){{
                vector<tuple<int,int,long long>> updates;
                long long gain=pay[distinct(start,-1,-1).size()];
                for(int j=0;j<w;++j){{
                    int x0=key[start+j];
                    auto rem=distinct(start,j,-1);
                    int cnt=rem.size();
                    // 一つ入れ替える場合、残りと同じ値を捨てれば種類数が増えない。
                    for(int a={"1" if pair else "0"};a<={"n" if pair else "0"};++a){{
                        long long v=best[a]+pay[cnt+1];
                        for(int b:rem)v=max(v,dp[a][b]+pay[cnt]);
                        updates.emplace_back(a,x0,v);
                    }}
                    {both}
                }}
                // 持ち越しを変えないときの加点は全状態に共通なので、まとめて管理する。
                shift+=gain;
                for(auto [a,b,v]:updates)relax(a,b,v-gain);
            }}
            long long ans=neg;
            for(int a={"1" if pair else "0"};a<={"n" if pair else "0"};++a)for(int b=1;b<=n;++b){{
                if(dp[a][b]<neg/2)continue;
                int cnt={"a!=b?2:1" if pair else "1"};
                for(int j=n*w-w+h;j<n*w;++j)
                    if(key[j]!=a && key[j]!=b && find(key.begin()+n*w-w+h,key.begin()+j,key[j])==key.begin()+j)++cnt;
                ans=max(ans,dp[a][b]+shift+pay[cnt]);
            }}
            return ans;
        }}"""


def infer_batches(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64")
        or s.missing is not None
        or s.domain.cases
        or len(s.fields) != 2
        or len(s.lengths) != 1
    ):
        return []
    (n,) = s.lengths
    (a,) = s.fields.keys() - {n}
    spec = s.fields[a]
    w = spec.get("scale", 0)
    if (
        spec["type"] != "array"
        or not 3 <= w <= 5
        or s.fields[n]["min"] != 1
        or s.fields[n]["type"] != "int"
        or s.domain.constraints != [{"kind": "bound", "left": a + "[*]", "right": n}]
        or spec["element"]["min"] != 1
        or s.small_bounds(a + "[$i]")[0] != 1
        or s.small_bounds(n)[0] != 1
        or not w <= s.small_bounds(n)[1] <= 10
        or s.small_bounds(a + "[$i]")[1] < w
    ):
        return []

    def point(a0):
        return {a: a0, n: len(a0) // w}

    score = [0]
    for i in range(1, w + 1):
        v = oracle.ask(point(list(range(1, i + 1)) + [1] * ((w - 1) * i)))
        score.append(v - ((i - 1) * score[1] if i > 1 else 0))
    if score[1] == score[-1] or any(a < b for a, b in pairwise(score[1:])):
        return []
    rng = Random(seed)
    probes = []
    for i in range(28):
        size = rng.randint(2, w)
        probes.append(point([rng.randint(1, size) for j in range(size * w)]))
    return identify(s, oracle, [BatchCarry(n, a, w, h, tuple(score)) for h in (1, 2)], probes, log)
