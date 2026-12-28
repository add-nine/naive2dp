"""Quotient repeated word projections by the numbers of adjacent pair types."""

from dataclasses import asdict, dataclass
from itertools import pairwise, permutations, product
from pathlib import Path

from choice_source import Reader, nodes, part, text
from continuations import check
from experiments import image_observer
from history import matches_observations
from indexed import Plan
from linear_fit import solve_mod
from recurrence import weighted_sum
from series_product import prime


def instrument(s, source, length=None):
    # Observe either every pass of the inner loop or the terminal contribution.
    # The outer recursive enumeration and all return values stay unchanged.
    check("n2_" not in source)
    reader = Reader(s, source)
    work = reader.body.copy()
    found = []
    event = "lambda_expression" if length else "while_statement"
    while work:
        stmt = work.pop()
        if stmt.type == event:
            found.append(stmt)
        work.extend(nodes(stmt))
    check(len(found) == 1)
    node = found[0]
    block = part(node, "body")
    check(block.type == "compound_statement")
    while node is not None and node.type != "lambda_expression":
        node = node.parent
    check(node is not None)
    args = nodes(part(part(node, "declarator"), "parameters"))
    words = [
        text(part(a, "declarator")).strip("& ") for a in args if "vector<int>" in text(a).replace(" ", "")
    ]
    check(len(words) == 1 and words[0].isidentifier())
    word = words[0]
    if length:
        buf = source.encode()
        stack = [block]
        changes = []
        while stack:
            stmt = stack.pop()
            if stmt.type == "return_statement":
                values = nodes(stmt)
                check(len(values) == 1)
                e = values[0]
                changes.append((e.start_byte, e.end_byte))
            stack.extend(nodes(stmt))
        check(changes)
        for i, j in sorted(changes, reverse=True):
            buf = buf[:i] + b"n2_log(" + buf[i:j] + b")" + buf[j:]
        pos = block.start_byte + 1
        name = reader.input
        code = f"""
        auto n2_log=[&](auto result){{
            if({word}.size()==size_t({name}.{length})){{
                for(auto n2_v:{word})std::cout<<n2_v<<' ';
                std::cout<<+result<<char(10);
            }}
            return result;
        }};
        """
        return (buf[:pos] + code.encode() + buf[pos:]).decode()
    pos = block.start_byte + 1
    code = f"""
        for(auto n2_v:{words[0]})std::cout<<n2_v<<' ';
        std::cout<<char(10);
    """
    buf = source.encode()
    return (buf[:pos] + code.encode() + buf[pos:]).decode()


def project(row, equal):
    return row[:1] + tuple(b for a, b in pairwise(row) if (a == b) == equal)


def match(rows, n, k, equal):
    # Check that all words occur once as roots and every trajectory
    # follows the same elementary rule, up to and including its fixed point.
    roots = set()
    expected = None
    colors = set()
    for word in rows:
        if expected is None:
            if len(word) != n or word in roots:
                return False
            roots.add(word)
            colors.update(word)
        elif word != expected:
            return False
        nxt = project(word, equal)
        expected = nxt if nxt != word else None
    return expected is None and len(roots) == k**n and len(colors) == k


def totals(length, colors, equal):
    steps = size = dropped = 0
    for row in product(range(colors), repeat=length):
        while (nxt := project(row, equal)) != row:
            steps += 1
            size += len(row)
            dropped += len(row) - len(nxt)
            row = nxt
    return steps, size, dropped


@dataclass(frozen=True)
class WordLayers:
    length: str
    colors: str
    equal: bool
    weights: tuple
    mod: int

    def describe(self):
        return dict(topology="iterated projection", operator="pair orbit preimages", **asdict(self))

    def evaluate(self, x):
        features = totals(x[self.length], x[self.colors], self.equal)
        return sum(v * w for v, w in zip(features, self.weights, strict=True)) % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] <= 10 and x[self.colors] ** x[self.length] <= 30000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n >= 1 << 20:
            return
        yield Plan(
            "word-preimages",
            "O(N³)",
            8 * (n + 1) ** 3,
            4 * (n + 1) ** 2,
            24 * (n + 1) ** 2 + 65536,
            "modint",
            ("all initial words once", "same test at every adjacent pair", "affine cost per strict step"),
        )

    def cpp(self, plan):
        cost = weighted_sum(
            [(w, t) for w, t in zip(self.weights, ("Mint(1)", "Mint(m)", "Mint(r)"), strict=True) if w],
            self.mod,
        )
        body = Path(__file__).with_name("word_layers.cpp.in").read_text()
        return (
            body.replace("@MOD", str(self.mod))
            .replace("@LENGTH", "x." + self.length)
            .replace("@COLORS", "x." + self.colors)
            .replace("@EQUAL", str(self.equal).lower())
            .replace("@COST", cost)
        )


@image_observer("word_layers", optional_output=True, declined=(KeyError,))
def observe(s, oracle, source, measure, log):
    if s.lengths:
        return infer_segments(s, oracle, source, measure, log)
    if any(t["kind"] == "prime" for t in s.domain.constraints):
        return infer_prefix_orders(s, oracle, source, measure, log)
    if "while" not in source:
        return []
    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or s.domain.constraints
        or s.domain.cases
        or s.missing is not None
        or any(f["type"] not in ("int", "int64") or f["min"] < 1 for f in s.fields.values())
    ):
        return []
    mod = s.output["modulus"]
    if mod < 5 or not prime(mod):
        return []
    layouts = []
    for n, k in permutations(s.fields):
        l, h = s.small_bounds(n)
        a, b = s.small_bounds(k)
        if l <= 3 and 4 <= h <= 10 and a <= 2 and b >= 3 and b**h <= 50000:
            layouts.append((n, k))
    if not layouts:
        return []
    code = instrument(s, source)

    def read(x, lines, y, query):
        query.update({"iterations": len(lines)})
        return [tuple(map(int, line.split())) for line in lines]

    probe = measure(code, read)
    models = []
    for n, k in layouts:
        snapshots = [(i, j, probe({n: i, k: j})) for i, j in ((3, 2), (4, 3))]
        for equal in (True, False):
            if not all(match(rows, i, j, equal) for i, j, rows in snapshots):
                continue
            data = [
                [*totals(i, j, equal), oracle.ask({n: i, k: j})] for i, j in ((3, 2), (4, 3), (4, 2), (3, 3))
            ]
            weights = solve_mod(data, mod)
            if not weights or not any(weights):
                continue
            model = WordLayers(n, k, equal, weights, mod)
            if matches_observations(s, model, oracle):
                models.append(model)
    if len(models) == 1:
        log("word-layers", **models[0].describe())
        return models
    return []


def split_word(word, pattern):
    """Split at the first occurrence of the current delimiter. The last is absent."""
    blocks = []
    start = 0
    for i, c in enumerate(pattern):
        end = next((j for j in range(start, len(word)) if word[j] == c), -1)
        if i + 1 == len(pattern):
            if end != -1:
                return None
            blocks.append((0, word[start:], None))
        elif end == -1:
            return None
        else:
            d = pattern[i + 1]
            blocks.append((1 + int(c != d), word[start:end], d))
            start = end + 1
    return blocks


def matches_gap(rule, word, next_color, free):
    count, tail = rule
    need = free if count < 0 else count
    seen = set()
    i = 0
    while i < len(word) and len(seen) < need:
        seen.add(word[i])
        i += 1
    if len(seen) < need:
        return False
    if tail == "hit":
        return next_color in word[i:]
    return tail == "free" or i < len(word)


@dataclass(frozen=True)
class GapProduct:
    length: str
    width: str
    colors: str
    letters: str
    rules: tuple
    mod: int

    def describe(self):
        return dict(topology="word factorization", operator="first visits", **asdict(self))

    def evaluate(self, x):
        n, k, a = x[self.length], x[self.colors], x[self.letters]
        total = 0
        for w in product(range(1, k + 1), repeat=n):
            segments = split_word(w, a)
            if segments and all(matches_gap(self.rules[t], block, c, k - 1) for t, block, c in segments):
                total += 1
        return total % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] <= 12 and x[self.colors] ** x[self.length] <= 20000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n < 1 << 27:
            yield Plan(
                "word-factors",
                "O(N²)",
                3 * n * n + 15 * n,
                4 * n,
                64 * n + 65536,
                "modint",
                ("greedy delimiters", "independent segments", "first visits followed by free choices"),
            )

    def cpp(self, plan):
        counts = ", ".join("b" if c < 0 else str(c) for c, _ in self.rules)
        tails = ", ".join(str(("free", "extra", "hit").index(t)) for _, t in self.rules)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length},m=x.{self.width},b=x.{self.colors}-1;
            const auto& a=x.{self.letters};
            const int kinds[]={{{counts}}},tail[]={{{tails}}};
            // 区切りに使う文字を除き、各区間で初めて現れる文字の選び方を掛ける。
            int left=n-(m-1);
            Mint ways=1;
            vector<int> repeat;
            for(int i=0;i<m;++i){{
                int t=i+1==m?0:1+(a[i]!=a[i+1]);
                left-=kinds[t]+(tail[t]!=0);
                if(left<0)return 0;
                for(int j=0;j<kinds[t];++j){{
                    ways*=b-j;
                    if(j)repeat.push_back(j);
                }}
                if(tail[t]==1)ways*=b;
                if(tail[t]==2)repeat.push_back(b-1);
                repeat.push_back(b);
            }}
            // 何文字でも入れられる隙間ごとに、自由な長さの寄与を加える。
            vector<Mint> dp(left+1);
            dp[0]=ways;
            for(int r:repeat)
                for(int i=1;i<=left;++i)dp[i]+=dp[i-1]*r;
            return dp[left].val();
        }}"""


def infer_segments(s, oracle, source, measure, log):
    if (
        s.kind != "modular"
        or s.shifted
        or s.domain.cases
        or len(s.fields) != 4
        or len(s.lengths) != 1
        or s.missing is not None
        or s.function != "naive"
    ):
        return []
    (m,) = s.lengths
    arrays = [
        k for k, f in s.fields.items() if f["type"] == "array" and f["element"]["type"] in ("int", "int64")
    ]
    check(len(arrays) == 1)
    (a,) = arrays
    edges = {
        r["left"]: r["right"] for r in s.domain.constraints if r["kind"] == "bound" and not r.get("coeff")
    }
    check(len(edges) == len(s.domain.constraints) == 3 and m in edges and a + "[*]" in edges)
    n, k = edges[m], edges[a + "[*]"]
    check(edges.get(k) == n and {n, k, m, a} == s.fields.keys() and s.fields[a]["element"]["min"] == 1)
    check(all(s.fields[t]["type"] in ("int", "int64") and s.fields[t]["min"] >= 1 for t in (n, k, m)))
    size = min(s.small_bounds(n)[1], 7)
    check(size >= 6 and s.small_bounds(n)[0] <= 5 and s.fields[k]["min"] >= 2 and s.fields[m]["min"] >= 2)
    check(s.small_bounds(n)[1] <= 10 and s.small_bounds(k)[1] ** s.small_bounds(n)[1] <= 50000)

    def read(x, lines, y, query):
        table = {}
        for line in lines:
            *w, v = map(int, line.split())
            check(len(w) == x[n] and all(1 <= i <= x[k] for i in w) and v in (0, 1) and tuple(w) not in table)
            table[tuple(w)] = v
        check(len(table) == x[k] ** x[n] and sum(table.values()) % s.output["modulus"] == y)
        query.update(words=len(table), accepted=sum(table.values()))
        return table

    probe = measure(instrument(s, source, n), read)
    # Each negative word rules out a whole family of
    # factorizations, without fitting the aggregate counts.
    choices = [(q, t) for q in (0, 1, -1) for t in ("free", "extra") if q or t == "free"]
    changed = choices + [(q, "hit") for q in (0, 1, -1)]
    live = list(product(choices, choices, changed))
    for colors in (3, 2):
        for pat in ((1, 1), (1, 2)):
            for length in (size, size - 1):
                x = {n: length, k: colors, m: len(pat), a: list(pat)}
                check(s.within_small(x) and s.domain.legal(x))
                for w, ok in probe(x).items():
                    pieces = split_word(w, pat)
                    if pieces is None:
                        check(not ok)
                        continue
                    accepted = [
                        (t, {rule for rule in changed if matches_gap(rule, part, c, colors - 1)})
                        for t, part, c in pieces
                    ]
                    live = [r for r in live if all(r[t] in valid for t, valid in accepted) == ok]
                    check(live)
    check(len(live) == 1)
    model = GapProduct(n, m, k, a, live[0], s.output["modulus"])
    check(matches_observations(s, model, oracle))
    log("word-factors", **model.describe())
    return [model]


def avoid_zero(word, p, reorder):
    if not reorder:
        acc = 0
        for t in word:
            acc = (acc + t) % p
            if not acc:
                return False
        return True
    # Normalize each possible majority step to +1. Other nonzero steps
    # have negative representatives, so a total >= p must pass through p.
    if sum(word) % p == 0:
        return False
    for step in set(word) - {0}:
        inv = pow(step, -1, p)
        if sum(1 - (1 - t * inv) % p for t in word if t) >= p:
            return False
    return True


@dataclass(frozen=True)
class PrefixOrders:
    length: str
    period: str
    mod: int
    zero: bool
    reorder: bool
    accept: int
    reject: int

    def describe(self):
        return {
            "topology": "cyclic walk",
            "operator": "permutation closure" if self.reorder else "ordered",
            **asdict(self),
        }

    def evaluate(self, x):
        from collections import Counter
        from functools import cache
        from itertools import combinations_with_replacement
        from math import factorial

        p, n = x[self.period], x[self.length]
        if not self.reorder:
            good = (p - 1) * pow(p - 2 + self.zero, n - 1, self.mod)
        else:

            @cache
            def ok(t):
                return not t or (
                    sum(t) % p
                    and any(ok(t[:i] + t[i + 1 :]) for i in range(len(t)) if i == 0 or t[i] != t[i - 1])
                )

            good = 0
            for t in combinations_with_replacement(range(0 if self.zero else 1, p), n):
                if ok(t):
                    k = factorial(n)
                    for v in Counter(t).values():
                        k //= factorial(v)
                    good += k
        return (
            self.reject * pow(p - 1 + self.zero, n, self.mod) + (self.accept - self.reject) * good
        ) % self.mod

    def bounded_evaluate(self, x):
        if x[self.length] <= 9 and x[self.period] <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        cost = 10 * n * n + 32 * n if self.reorder else 256
        if n < self.mod:
            yield Plan(
                "prefix-orders",
                "O(N²)" if self.reorder else "O(log N)",
                cost,
                4 * n + 10,
                65536 + 20 * n,
                "modint",
                (
                    "all nonzero residues occur once in the alphabet",
                    "prime cycle length",
                    "constant contribution within each class of words",
                ),
            )

    def cpp(self, plan):
        core = f"Mint good=Mint(p-1)*Mint(p-{1 if self.zero else 2}).pow(n-1);"
        if self.reorder:
            core = f"""
            // 0 以外の文字数 k を固定する。0 は最後にまとめて置ける。
            vector<Mint> inv(n+1,1);
            for(int i=2;i<=n;++i)inv[i]=-Mint({self.mod}/i)*inv[{self.mod}%i];
            int limit=max(0,n-p-1);
            vector<Mint> dp(limit+1),next(limit+1);
            dp[0]=1;
            Mint good=0,ways=1,nonzero=0,choose=1;
            for(int k=1;k<=n;++k){{
                ways*=p-1;
                nonzero=ways-nonzero;
                choose*=Mint(n-k+1)*inv[k];
                // 多数を占める文字を 1 とすると、一文字による差は 0 または 2 以上 p 未満。
                Mint window=0;
                for(int j=0;j<=limit;++j){{
                    if(j>=2)window+=dp[j-2];
                    if(j>=p)window-=dp[j-p];
                    next[j]=dp[j]+window;
                }}
                dp.swap(next);
                Mint blocked=0;
                for(int j=0;j<k-p;++j)if((k-j)%p)blocked+=dp[j];
                if({"true" if self.zero else "k==n"})good+=choose*(nonzero-Mint(p-1)*blocked);
            }}"""
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int p=x.{self.period},n=x.{self.length};
            {core}
            Mint total=Mint(p-{0 if self.zero else 1}).pow(n);
            return (good*{self.accept}+(total-good)*{self.reject}).val();
        }}"""


def infer_prefix_orders(s, oracle, source, measure, log):
    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or len(s.domain.constraints) != 1
        or s.domain.cases
        or s.missing is not None
    ):
        return []
    period = s.domain.constraints[0]["field"]
    n = next(t for t in s.fields if t != period)
    p = s.output["modulus"]
    a, b = s.small_bounds(period)
    if (
        s.fields[n]["type"] not in ("int", "int64")
        or s.small_bounds(n)[0] != 1
        or not 6 <= s.small_bounds(n)[1] <= 9
        or a != 2
        or not 5 <= b <= 7
        or not prime(p)
    ):
        return []
    code = instrument(s, source, n)

    def read(x, lines, y, query):
        words = {}
        for line in lines:
            *w, cost = map(int, line.split())
            check(len(w) == x[n] and all(0 <= t < x[period] for t in w) and tuple(w) not in words)
            words[tuple(w)] = cost % p
        query.update(words=len(words))
        check(sum(words.values()) % p == y)
        return words

    probe = measure(code, read)
    one = probe({n: 1, period: 3})
    two = probe({n: 2, period: 3})
    zero = (0,) in one
    good = one[1,]
    bad = two[1, 2]
    check(good != bad)
    live = [True, False]
    for size, r in ((1, 3), (2, 3), (3, 3), (4, 3), (4, 2), (3, 5), (6, 5)):
        words = probe({n: size, period: r})
        check(len(words) == (r - 1 + zero) ** size and (zero or all(0 not in w for w in words)))
        live = [
            order
            for order in live
            if all(cost == (good if avoid_zero(w, r, order) else bad) for w, cost in words.items())
        ]
        check(live)
    check(len(live) == 1)
    model = PrefixOrders(n, period, p, zero, live[0], good, bad)
    if matches_observations(s, model, oracle):
        log("prefix-orders", **model.describe())
        return [model]
    return []
