"""Recover local game moves from actual calls, and add independent game values."""

from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import ceil, comb, floor
from random import Random

from choice_source import Reader, declaration, nodes, part, text
from continuations import Unsupported, check
from experiments import image_observer
from history import matches_observations
from indexed import Plan


def instrument(s, source, element="string"):
    """Log the first two layers without disabling cutoffs or replacing results."""
    r = Reader(s, source)
    check("n2_" not in source)
    for stmt in r.body:
        if stmt.type != "declaration":
            continue
        try:
            ty, _, lam = declaration(stmt)
        except Unsupported:
            continue
        if ty != "auto" or lam.type != "lambda_expression":
            continue
        args = nodes(part(part(lam, "declarator"), "parameters"))
        boards = []
        for arg in args:
            name = text(arg).replace("std::", "").replace(" ", "")
            if f"vector<{element}>" in name:
                key = text(part(arg, "declarator")).strip("& ")
                if key.isidentifier():
                    boards.append(key)
        if len(boards) != 1:
            continue
        b = boards[0]
        begin = "int n2_depth=-1;\n"
        enter = f"""
        struct N2Frame {{int& depth; ~N2Frame(){{--depth;}}}} n2_watch{{n2_depth}};
        if(++n2_depth<={2 if element == "string" else 1}){{
            std::cout<<n2_depth;
            for(const auto& row:{b})std::cout<<' '<<row;
            std::cout<<char(10);
        }}
        """
        pos = part(lam, "body").start_byte + 1
        buf = source.encode()
        return (
            buf[: stmt.start_byte] + begin.encode() + buf[stmt.start_byte : pos] + enter.encode() + buf[pos:]
        ).decode()
    raise Unsupported


def decode(lines):
    frames = []
    roots = []
    edges = set()
    for line in lines:
        d, *rows = line.split()
        depth = int(d)
        check(0 <= depth <= min(len(frames), 2) and rows and len({len(w) for w in rows}) == 1)
        after = tuple(rows)
        if depth:
            before = frames[depth - 1]
            check(len(before) == len(after) and len(before[0]) == len(after[0]))
            diff = [(i, j) for i, row in enumerate(before) for j, c in enumerate(row) if c != after[i][j]]
            check(1 <= len(diff) <= 2)
            (i, j), (r, c) = diff[0], diff[-1]
            check(i == r or j == c)
            axis = -1 if len(diff) == 1 else int(r != i)

            def span(v, i=i, j=j, r=r, c=c):
                if i == r:
                    return v[i][j : c + 1]
                return "".join(row[j] for row in v[i : r + 1])

            edges.add((depth - 1, axis, span(before), span(after)))
        else:
            roots.append(after)
        frames[depth:] = [after]
    check(roots)
    return roots, edges


@dataclass(frozen=True)
class Rewrite:
    turn: int
    before: str
    after: str
    repeat: str = ""

    def patterns(self, n):
        if not self.repeat:
            yield self.before, self.after
            return
        for gap in range(n - 1):
            pad = self.repeat * gap
            yield self.before[0] + pad + self.before[1], self.after[0] + pad + self.after[1]


def infer_rules(edges):
    axis = {d for _, d, _, _ in edges if d >= 0}
    check(len(axis) == 1)
    local = {(p, u, v): "" for p, _, u, v in edges if len(u) <= 2}
    for p, _, u, v in sorted(edges):
        if len(u) <= 2:
            continue
        check(u[1:-1] == v[1:-1] and len(set(u[1:-1])) == 1)
        key = (p, u[0] + u[-1], v[0] + v[-1])
        check(key in local and local[key] in ("", u[1]))
        local[key] = u[1]
    return axis.pop(), tuple(Rewrite(*k, v) for k, v in sorted(local.items()))


def simplest(left, right):
    """Simplest dyadic strictly between the two sets, including one-sided cuts."""
    a = max(left, default=None)
    b = min(right, default=None)
    check(a is None or b is None or a < b)
    for bits in range(53):
        den = 1 << bits
        lo = floor(a * den) + 1 if a is not None else None
        hi = ceil(b * den) - 1 if b is not None else None
        if lo is not None and hi is not None and lo > hi:
            continue
        return Fraction(lo if lo is not None and lo > 0 else hi if hi is not None and hi < 0 else 0, den)
    raise Unsupported


def value_table(rules, words, budget):
    """Only accept numbers and pure nimbers. A fuzzy switch is not a number."""
    pending = set()

    @cache
    def choices(n):
        return [(rule.turn, u, v) for rule in rules for u, v in rule.patterns(n)]

    @cache
    def visit(w):
        check(w not in pending and len(pending) < 256 and visit.cache_info().currsize < 50000)
        pending.add(w)
        if visit.cache_info().misses % 128 == 0:
            budget.remaining()
        moves = [set(), set()]
        for turn, a, b in choices(len(w)):
            i = w.find(a)
            while i >= 0:
                moves[turn].add(visit(w[:i] + b + w[i + len(a) :]))
                i = w.find(a, i + 1)
        pending.remove(w)
        if moves[0] == moves[1] and all(not x for x, _ in moves[0]):
            nim = {j for _, j in moves[0]}
            return Fraction(0), next(i for i in range(len(nim) + 1) if i not in nim)
        check(all(not j for options in moves for _, j in options))
        return simplest(*([x for x, _ in side] for side in moves)), 0

    values = {w: visit(w) for w in words}
    visit.cache_clear()
    return values


@dataclass(frozen=True)
class LineGame:
    key: str
    alphabet: str
    vertical: bool
    rules: tuple
    scale: int
    values: dict
    offsets: tuple

    def describe(self):
        return {
            "topology": "independent games",
            "operator": "sum and xor",
            "moves": [asdict(t) for t in self.rules],
            "axis": "column" if self.vertical else "row",
            "field": self.key,
            "scale": self.scale,
            "states": len(self.values),
        }

    def evaluate(self, x):
        rows = x[self.key]
        total = nim = 0
        for row in zip(*rows, strict=True) if self.vertical else rows:
            u, v = self.values["".join(row)]
            total += u
            nim ^= v
        return total > 0 or total == 0 and bool(nim)

    def plans(self, s):
        a = s.fields[self.key]
        h, w = (s.fields[k]["max"] for k in (a["length"], a["element"]["length"]))
        if max(abs(i) for i, _ in self.values.values()) * max(h, w) >= 2**60:
            return
        size = len(self.values)
        yield Plan(
            "game-values",
            "O(H W)",
            4 * h * w + size,
            size,
            s.input_bytes() + 16 * size + 65536,
            "dyadic + nimber",
            (
                "moves are independent between lines",
                "all local positions evaluated",
                "normal play",
            ),
        )

    def cpp(self, plan):
        import json

        def literal(seq):
            a = list(map(str, seq))
            return ",\n".join(", ".join(a[i : i + 24]) for i in range(0, len(a), 24))

        has_nim = any(v for _, v in self.values.values())
        return f"""
        Answer solve(const Input& x){{
            // 各行または列のゲーム値。数は全て {self.scale} 倍して整数で保持する。
            constexpr long long score[]={{
                {literal(u for u, v in self.values.values())}
            }};
            {("constexpr int nimber[]={" + literal(v for u, v in self.values.values()) + "};") if has_nim else ""}
            constexpr int offset[]={{{literal(self.offsets)}}};
            constexpr string_view alphabet={json.dumps(self.alphabet)};
            const auto& board=x.{self.key};
            int h=board.size(),w=board[0].size();
            long long total=0;
            {"int nim=0;" if has_nim else ""}
            for(int i=0;i<{"w" if self.vertical else "h"};i++){{
                int id=0;
                for(int j=0;j<{"h" if self.vertical else "w"};j++){{
                    char c={"board[j][i]" if self.vertical else "board[i][j]"};
                    id=id*alphabet.size()+alphabet.find(c);
                }}
                id+=offset[{"h" if self.vertical else "w"}];
                total+=score[id];
                {"nim^=nimber[id];" if has_nim else ""}
            }}
            return total>0{"||(total==0&&nim!=0)" if has_nim else ""};
        }}
        """


def board_game(s, oracle, probe, key):
    a = s.fields[key]
    h, w = a["length"], a["element"]["length"]
    alpha = a["element"]["alphabet"]
    hh, ww = min(3, s.small_bounds(h)[1]), min(3, s.small_bounds(w)[1])
    check(hh >= max(2, s.small_bounds(h)[0]) and ww >= max(2, s.small_bounds(w)[0]) and 2 <= len(alpha) <= 5)
    edges = set()
    rng = Random(997)
    for z in range(20):
        word = rng.choices(alpha, k=hh * ww)
        rows = ["".join(word[i * ww : (i + 1) * ww]) for i in range(hh)]
        roots, read = probe({h: hh, w: ww, key: rows})
        check(roots == [tuple(rows)])
        edges.update(read)
    vertical, rules = infer_rules(edges)
    axis = s.fields[h if vertical else w]
    check(1 <= axis["min"] <= axis["max"] <= 16)
    offsets = [0] * (axis["max"] + 1)
    words = []
    for n in range(axis["min"], axis["max"] + 1):
        offsets[n] = len(words)
        check(len(words) + len(alpha) ** n <= 20000)
        words.extend("".join(v) for v in product(alpha, repeat=n))
    table = value_table(rules, words, oracle.budget)
    scale = max(v.denominator for v, _ in table.values())
    values = {w: (int(v * scale), k) for w, (v, k) in table.items()}
    return LineGame(key, alpha, bool(vertical), rules, scale, values, tuple(offsets))


@image_observer("game_options", optional_output=True, declined=(StopIteration, RecursionError, KeyError))
def observe(s, oracle, source, measure, log):
    if (
        s.kind not in ("bool", "modular")
        or s.domain.cases
        or s.shifted
        or s.domain.constraints
        or "string" not in source
    ):
        return []
    grid = [k for k, f in s.fields.items() if f["type"] == "array" and f["element"]["type"] == "string"]
    if not (
        (s.kind == "bool" and len(grid) == 1 and s.fields.keys() == {grid[0], *s.lengths})
        or (s.kind == "modular" and len(s.fields) == 2 and not s.lengths)
    ):
        return []
    code = instrument(s, source)

    def read(x, lines, y, query):
        roots, edges = decode(lines)
        query.update({"positions": len(roots), "moves": len(edges)})
        return roots, edges

    probe = measure(code, read)
    model = board_game(s, oracle, probe, grid[0]) if grid else counted_game(s, oracle, probe)
    if matches_observations(s, model, oracle):
        log("game-options", **model.describe())
        return [model]
    return []


def initial_words(width, counts, fill):
    """Permutations of a fixed inventory, with one symbol filling the unused sites."""

    def place(row, free, i):
        if i == len(counts):
            yield "".join(row)
            return
        symbol, k = counts[i]
        for choice in combinations(free, k):
            for j in choice:
                row[j] = symbol
            yield from place(row, tuple(j for j in free if j not in choice), i + 1)
            for j in choice:
                row[j] = fill

    return place([fill] * width, tuple(range(width)), 0)


@dataclass(frozen=True)
class GameProduct:
    copies: str
    length: str
    rules: tuple
    inventory: tuple
    fill: str
    mod: int
    root: int
    hist: dict

    def describe(self):
        return {
            "topology": "independent games",
            "operator": "histogram of sums and xor",
            "moves": [asdict(t) for t in self.rules],
            "inventory": self.inventory,
            "fill": self.fill,
            "copies": self.copies,
            "length": self.length,
            "buckets": sum(map(len, self.hist.values())),
        }

    def evaluate(self, x):
        dist = {(0, 0): 1}
        for _ in range(x[self.copies]):
            out = Counter()
            for (score, nim), v in dist.items():
                for (delta, heap), c in self.hist[x[self.length]].items():
                    out[score + delta, nim ^ heap] += v * c
            dist = {k: v % self.mod for k, v in out.items()}
        return sum(v for (s, n), v in dist.items() if s > 0 or s == 0 and n) % self.mod

    def bounded_evaluate(self, x):
        if x[self.copies] <= 5 and x[self.length] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        h = s.fields[self.copies]["max"]
        d = max(abs(v) for cnt in self.hist.values() for v, _ in cnt)
        k = 1 << max(x for cnt in self.hist.values() for _, x in cnt).bit_length()
        length = 1 << (d * h).bit_length()
        if (self.mod - 1) % length or max(d, k) > 2048 or length >= 1 << 29:
            return
        cells = sum(map(len, self.hist.values()))
        yield Plan(
            "game-product",
            "O(L (D + K log H))",
            length * (2 * d + 6 + k * 2 * h.bit_length()) + k * k,
            4 * cells + 3 * k + 2 * d,
            s.input_bytes() + 32 * cells + 65536,
            "modint",
            (
                "independent identical lines",
                "symmetric signed scores",
                "pure numbers or nimbers",
                f"root order <= {length}",
                f"xor modes <= {k}",
            ),
        )

    def cpp(self, plan):
        buckets = ",\n".join(
            "{" + ", ".join(map(str, (w, v, g, c))) + "}"
            for w, cnt in self.hist.items()
            for (v, g), c in sorted(cnt.items())
            if v >= 0
        )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            struct Bucket{{int width,score,nim,count;}};
            // 各行の初期配置をゲーム値ごとにまとめる。負の点数は正の点数と同数。
            constexpr Bucket table[]={{
                {buckets}
            }};
            int h=x.{self.copies},w=x.{self.length},d=0,k=1;
            for(auto t:table)if(t.width==w){{
                d=max(d,t.score);
                while(k<=t.nim)k*=2;
            }}
            vector<Mint> p(2*d+1),sign(k);
            Mint all=0;
            for(auto [width,s,g,c]:table)if(width==w){{
                if(s){{
                    p[d+s]+=c;
                    p[d-s]+=c;
                    all+=2*c;
                }}else{{
                    // ニム値の排他的論理和を、各ビット集合について符号の積に変換する。
                    for(int j=0;j<k;j++)sign[j]+=popcount(unsigned(j&g))%2?-c:c;
                    all+=c;
                }}
            }}
            // 1 のべき根で評価した値の平均は、点数の合計が 0 になる配置の個数。
            int len=1;
            while(len<=d*h)len*=2;
            Mint step=Mint({self.root}).pow((Mint::mod()-1)/len);
            Mint back=step.inv().pow(d),z=1,factor=1;
            Mint tie=0,lose=0;
            for(int i=0;i<len;i++){{
                Mint sum=0;
                for(auto a:p)sum=sum*z+a;
                sum*=factor;
                for(int j=0;j<k;j++){{
                    Mint v=(sum+sign[j]).pow(h);
                    if(!j)tie+=v;
                    lose+=v;
                }}
                z*=step;
                factor*=back;
            }}
            tie/=len;
            lose/=Mint(len)*k;
            // 点数が 0 以外なら半数で先手が勝つ。0 ならニム値も 0 のときだけ負ける。
            return ((all.pow(h)+tie)/2-lose).val();
        }}
        """


def counted_game(s, oracle, probe):
    from series_product import prime

    check(all(f["type"] == "int" for f in s.fields.values()))
    h, w = sorted(s.fields, key=lambda k: s.fields[k]["min"])
    a, b = s.small_bounds(h)
    l, r = s.small_bounds(w)
    p = s.output["modulus"]
    limit = s.fields[w]["max"]
    check(
        a == s.fields[h]["min"] == 1
        and 2 <= b <= 6
        and 2 <= l == s.fields[w]["min"] <= 4
        and l + 2 <= r <= 10
        and limit <= 60
        and 2 < p < 1 << 31
        and prime(p)
    )
    root = next(v for v in range(2, min(p, 100)) if pow(v, (p - 1) // 2, p) == p - 1)
    edges = set()
    words = {}
    for size in range(l, l + 3):
        roots, read = probe({h: 1, w: size})
        edges.update(read)
        check(all(len(row) == 1 and len(row[0]) == size for row in roots))
        words[size] = {row[0] for row in roots}
        check(len(roots) == len(words[size]) <= 64)
        pairs, read = probe({h: 2, w: size})
        edges.update(read)
        check(len(pairs) == len(roots) ** 2 and set(pairs) == set(product(words[size], repeat=2)))
    axis, rules = infer_rules(edges)
    check(axis == 0)
    first = Counter(min(words[l]))
    delta = Counter(min(words[l + 1])) - first
    check(sum(delta.values()) == 1)
    fill = next(iter(delta))
    counts = tuple((k, v) for k, v in sorted(first.items()) if k != fill)
    check(counts)
    groups = {}
    total = 0
    for size in range(l, limit + 1):
        free = size
        num = 1
        for _, cnt in counts:
            num *= comb(free, cnt)
            free -= cnt
        total += num
        check(total <= 30000)
        group = list(initial_words(size, counts, fill))
        if size in words:
            check(set(group) == words[size])
        groups[size] = group
    values = value_table(rules, (t for row in groups.values() for t in row), oracle.budget)
    scale = max(x.denominator for x, _ in values.values())
    hist = {}
    for size, group in groups.items():
        dist = Counter((int(v * scale), g) for v, g in (values[t] for t in group))
        check(all(dist[-v, g] == c and not v * g for (v, g), c in dist.items()))
        hist[size] = dist
    return GameProduct(h, w, rules, counts, fill, p, root, hist)
