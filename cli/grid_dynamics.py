"""Infer local transport and finite column memory from whole-board responses."""

import json
from collections import deque
from dataclasses import asdict, dataclass
from itertools import pairwise, permutations, product
from random import Random

from identify import identify
from indexed import Plan
from lattice_paths import Board, GridModel
from route_fold import valid


def volume(s, b):
    area = s.fields[b.h]["max"] * s.fields[b.w]["max"]
    for pair in ((b.h, b.w), (b.w, b.h)):
        area = min(area, s.domain.bounds.products.get(pair, area))
    total = area * (s.domain.cases or {}).get("max", 1)
    for pair in ((b.h, b.w), (b.w, b.h)):
        total = min(total, s.domain.area.get(pair, total))
    return area, total


@dataclass(frozen=True)
class Routing(GridModel):
    board: Board
    enter: int
    leave: int
    links: tuple

    def describe(self):
        return {"topology": "grid", "operator": "port-pairing", **asdict(self)}

    def evaluate(self, x):
        b = self.board
        h, w = x[b.h], x[b.w]
        q = deque([(0, 0, 0, self.enter)])
        seen = set()
        while q:
            cost, i, j, d = q.popleft()
            if (i, j, d) in seen:
                continue
            seen.add((i, j, d))
            if i == h - 1 + (self.leave == 1) and j == w - 1 + (self.leave == 0) and d == self.leave:
                return cost
            if not 0 <= i < h or not 0 <= j < w:
                continue
            c = b.alphabet.index(x[b.field][i][j])
            for t, pair in enumerate(self.links):
                e = d ^ pair
                step = (cost + (t != c), i + (0, 1, 0, -1)[e], j + (1, 0, -1, 0)[e], e)
                (q.appendleft if t == c else q.append)(step)
        return -1

    def plans(self, s):
        area, total = volume(s, self.board)
        if area >= 1 << 27:
            return
        yield Plan("port-graph", "O(H W)", total * 40, 17 * area, s.input_bytes() + 128 * area + 65536)

    def cpp(self, plan):
        b = self.board
        return f"""
        Answer solve(const Input& x){{
            const int h=x.{b.h},w=x.{b.w};
            constexpr int di[]={{0,1,0,-1}},dj[]={{1,0,-1,0}};
            constexpr int link[]={{{", ".join(map(str, self.links))}}};
            constexpr string_view letters={json.dumps(b.alphabet)};
            // マスと入射方向を頂点にし、接続を変更した回数を 0-1 BFS で最小化する。
            const int goal=4*h*w;
            vector<int> dist(goal+1,goal+1);
            vector<bool> done(goal+1);
            deque<int> q{{{self.enter}}};
            dist[{self.enter}]=0;
            while(!q.empty()){{
                int v=q.front();
                q.pop_front();
                if(done[v])continue;
                if(v==goal)return dist[v];
                done[v]=true;
                int i=v/4/w,j=v/4%w;
                for(int t=0;t<3;++t){{
                    int d=(v%4)^link[t],a=i+di[d],b=j+dj[d];
                    int u;
                    if(i==h-1&&j==w-1&&d=={self.leave})u=goal;
                    else if(0<=a&&a<h&&0<=b&&b<w)u=4*(a*w+b)+d;
                    else continue;
                    int fee=x.{b.field}[i][j]!=letters[t];
                    if(dist[v]+fee>=dist[u])continue;
                    dist[u]=dist[v]+fee;
                    if(fee)q.push_back(u);
                    else q.push_front(u);
                }}
            }}
            return -1;
        }}"""


def routing(s, b, oracle, seed, log):
    # The three perfect matchings on four ports are exactly d xor 0,1,3
    # when expressed as outgoing headings. Disallow immediate reversal.
    models = [
        Routing(b, start, end, links)
        for links in permutations((0, 1, 3))
        for start, end in product(range(2), repeat=2)
    ]

    def probes():
        for h, w in ((1, 1), (1, 2), (2, 1), (2, 2)):
            for word in product(b.alphabet, repeat=h * w):
                yield b.pack(["".join(word[i : i + w]) for i in range(0, len(word), w)])
        yield from b.probes(s, seed)

    return identify(s, oracle, models, (x for x in probes() if valid(s, x)), log)


def infer_grid(s, oracle, seed, log):
    for k, a in s.fields.items():
        if a["type"] != "array" or a["element"]["type"] != "string":
            continue
        e = a["element"]
        b = Board(k, a["length"], e["length"], e["alphabet"])
        if (
            not b.alphabet.isascii()
            or any(t.get(f) for t in (a, e) for f in ("offset", "power_of_two", "power_base"))
            or any(s.fields[n]["min"] < 1 or not 2 <= s.small_bounds(n)[1] <= 16 for n in (b.h, b.w))
        ):
            continue
        extra = s.fields.keys() - {k, b.h, b.w}
        if len(extra) == 1 and s.kind == "modular":
            return infer_alternating(s, b, next(iter(extra)), oracle, seed, log)
        if not extra and s.kind == "modular":
            from axis_automata import infer_axes

            if models := infer_axes(s, b, oracle, seed, log):
                return models
        if not extra and s.kind == "modular" and (models := lexicographic(s, b, oracle, seed, log)):
            return models
        if (
            not extra
            and s.kind in ("int", "int64")
            and len(b.alphabet) == 3
            and b.h != b.w
            and all(s.small_bounds(n)[0] == 1 for n in (b.h, b.w))
        ):
            return routing(s, b, oracle, seed, log)
        if len(extra) == 1 and s.kind == "string" and not s.labels and len(b.alphabet) == 2:
            (start,) = extra
            if (
                s.fields[start]["type"] in ("int", "int64")
                and s.fields[start]["min"] == 1
                and {"kind": "bound", "left": start, "right": b.w} in s.domain.constraints
            ):
                return column(s, b, start, oracle, seed, log)
    return []


@dataclass(frozen=True)
class Columns(GridModel):
    board: Board
    start: str
    reverse: bool
    offsets: tuple
    gates: int
    update: int

    def describe(self):
        return {"topology": "grid", "operator": "column-memory", **asdict(self)}

    def evaluate(self, x):
        b = self.board
        w = x[b.w]
        state = [0] * w
        visible = None
        for row in x[b.field][:: -1 if self.reverse else 1]:
            nxt = []
            for j, c in enumerate(row):
                k = 2 * b.alphabet.index(c) + state[j]
                if visible is None:
                    reach = int(j == x[self.start] - 1)
                else:
                    reach = (self.gates >> k) & int(
                        any(0 <= j + d < w and visible[j + d] for d in self.offsets)
                    )
                nxt.append(reach)
                state[j] = (self.update >> (2 * k + reach)) & 1
            visible = nxt
        return "".join(map(str, visible))

    def plans(self, s):
        _, total = volume(s, self.board)
        w = s.fields[self.board.w]["max"]
        yield Plan(
            "column-memory",
            "O(H W)",
            total * (4 + len(self.offsets)),
            4 * w,
            s.input_bytes() + 8 * w + 65536,
            "bits",
        )

    def cpp(self, plan):
        b = self.board
        row = f"x.{b.h}-1-i" if self.reverse else "i"
        return f"""
        Answer solve(const Input& x){{
            const int w=x.{b.w};
            constexpr int steps[]={{{", ".join(map(str, self.offsets))}}};
            constexpr int allow={self.gates},update={self.update};
            string reach(w,'0'),next(w,'0');
            vector<int> state(w);
            // 列ごとに状態を 1 ビット保持し、前の行から進めるマスを求める。
            for(int i=0;i<x.{b.h};++i){{
                const auto& row=x.{b.field}[{row}];
                for(int j=0;j<w;++j){{
                    bool near=false;
                    for(int d:steps)if(0<=j+d&&j+d<w&&reach[j+d]=='1')near=true;
                    int k=2*(row[j]=={json.dumps(b.alphabet[1])}[0])+state[j];
                    bool ok=i==0?j==x.{self.start}-1:near&&(allow>>k&1);
                    next[j]=ok?'1':'0';
                    state[j]=update>>(2*k+ok)&1;
                }}
                reach.swap(next);
            }}
            return reach;
        }}"""


def tables():
    # Each bit position is one complete deterministic transducer. Parallel
    # simulation lets every observed output bit eliminate inconsistent tables.
    all_bits = (1 << 4096) - 1
    masks = tuple(all_bits // ((1 << (1 << i)) + 1) << (1 << i) for i in range(12))
    live = all_bits
    for k in (1, 3):
        # An arrival denied by its gate cannot update via a successful step.
        # A forced initial arrival has state 0, so only state 1 is redundant.
        live &= masks[k] | (all_bits ^ masks[4 + 2 * k + 1])
    return masks, live


def survivors(b, start, x, reverse, steps, table, live, target):
    w = x[b.w]
    state = [0] * w
    prev = None
    for row in x[b.field][:: -1 if reverse else 1]:
        nxt = []
        for j, c in enumerate(row):
            k = 2 * b.alphabet.index(c)
            old = state[j]
            if prev is None:
                reach = live if j == x[start] - 1 else 0
            else:
                near = 0
                for d in steps:
                    if 0 <= j + d < w:
                        near |= prev[j + d]
                reach = near & ((~old & table[k]) | (old & table[k + 1]))
            nxt.append(reach)
            a = 4 + 2 * k
            stay = (~old & table[a]) | (old & table[a + 2])
            hit = (~old & table[a + 1]) | (old & table[a + 3])
            state[j] = (~reach & stay) | (reach & hit)
        prev = nxt
    for test, c in zip(prev, target, strict=True):
        live &= test if c == "1" else ~test
    return live


def equivalent(left, right, steps):
    """Bisimulation on a column, treating incoming neighbors as arbitrary.

    The first row overwrites the output with the starting position. A
    hidden state that is nominally 0 may thus have a different encoding
    after initialization. Check all possible first rows before induction.
    """

    def update(code, c, prior, visible):
        return (code >> (4 + 4 * c + 2 * prior + visible)) & 1

    states = {(update(left, c, 0, r), update(right, c, 0, r), r) for c, r in product(range(2), repeat=2)}
    todo = list(states)
    for a, b, visible in todo:
        for c, other in product(range(2), repeat=2):
            near = (0 in steps and visible) or (other and steps != (0,))
            x = near & (left >> (c * 2 + a))
            y = near & (right >> (c * 2 + b))
            if x != y:
                return False
            state = update(left, c, a, x), update(right, c, b, y)
            if (*state, x) not in states:
                states.add((*state, x))
                todo.append((*state, x))
    return True


def column(s, b, start, oracle, seed, log):
    rng = Random(seed ^ 0x1C7)
    table, initial = tables()
    hypotheses = {
        (reverse, tuple(j - 1 for j in range(3) if mask >> j & 1)): initial
        for reverse, mask in product((False, True), range(1, 8))
    }

    def probes():
        shapes = b.shapes(s)
        for c, d in permutations(b.alphabet):
            for h, w in (shapes[0], shapes[-1]):
                for pos in (0, w - 1):
                    yield b.pack([c * w] * h) | {start: pos + 1}
                    # Signal a column before its first arrival, observe a second signal at the exit.
                    edge = c * (w - 1 - pos) + d + c * pos
                    yield b.pack([edge] + [c * w] * (h - 2) + [edge]) | {start: pos + 1}
        for _ in range(60):
            h, w = rng.choice(shapes)
            density = rng.choice((0.2, 0.5, 0.8))
            yield b.pack(
                ["".join(b.alphabet[int(rng.random() < density)] for _ in range(w)) for _ in range(h)]
            ) | {start: rng.randint(1, w)}

    asked = set()
    for x in probes():
        if rule := s.domain.pins.get(b.field):
            s.domain.pin(x, rule)
        key = s.encode(x)
        if key in asked or not valid(s, x):
            continue
        asked.add(key)
        y = oracle.ask(x)
        if len(y) != x[b.w] or set(y) - set("01"):
            return []
        for (reverse, steps), live in list(hypotheses.items()):
            bits = survivors(b, start, x, reverse, steps, table, live, y)
            if bits:
                hypotheses[reverse, steps] = bits
            else:
                del hypotheses[reverse, steps]
        if not hypotheses:
            return []
        count = sum(bits.bit_count() for bits in hypotheses.values())
        if count <= 32 and len(hypotheses) == 1 and len(asked) >= 12:
            (reverse, steps), bits = next(iter(hypotheses.items()))
            code = (bits & -bits).bit_length() - 1
            rest = bits & (bits - 1)
            while rest and equivalent(code, (rest & -rest).bit_length() - 1, steps):
                rest &= rest - 1
            if rest:
                continue
            model = Columns(b, start, reverse, steps, code & 15, code >> 4)
            log("identify", model=model.describe(), probes=len(asked), equivalent_tables=count)
            return [model]
    log("column-memory", survivors=sum(x.bit_count() for x in hypotheses.values()))
    return []


@dataclass(frozen=True)
class Lexicographic(GridModel):
    board: Board
    mod: int
    wildcard: str
    order: str
    strict: bool
    reverse: bool

    def describe(self):
        return {"topology": "grid", "operator": "lexicographic blocks", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        b = self.board
        words = x[b.field]

        @cache
        def ways(l, r, t):
            if t == x[b.w]:
                return int(not self.strict or r - l <= 1)
            pos = x[b.w] - 1 - t if self.reverse else t
            dp = {l: 1}
            for c in self.order:
                after = dp.copy()
                for i, v in dp.items():
                    for j in range(i, r):
                        if words[j][pos] not in (c, self.wildcard):
                            break
                        after[j + 1] = (after.get(j + 1, 0) + v * ways(i, j + 1, t + 1)) % self.mod
                dp = after
            return dp.get(r, 0)

        return ways(0, x[b.h], 0)

    def plans(self, s):
        n, m = (s.fields[k]["max"] for k in (self.board.h, self.board.w))
        cells = 2 * (n + 1) ** 2
        yield Plan(
            "lexicographic-blocks",
            "O(M |Σ| N³)",
            m * len(self.order) * (n + 1) ** 3,
            cells,
            s.input_bytes() + cells * 4 + 160 * n + 65536,
            "modint",
        )

    def cpp(self, plan):
        b = self.board
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{b.h},m=x.{b.w};
            string order={json.dumps(self.order)};
            vector<vector<Mint>> ways(n+1,vector<Mint>(n+1));
            for(int l=0;l<=n;++l)for(int r=l;r<=n;++r)ways[l][r]={"r-l<=1" if self.strict else "1"};
            // これまでの文字が等しい行の区間を、次の文字ごとの連続した組に分ける。
            for(int t=0;t<m;++t){{
                int pos={"t" if self.reverse else "m-1-t"};
                vector<vector<Mint>> next(n+1,vector<Mint>(n+1));
                for(int l=0;l<=n;++l)next[l][l]=1;
                for(char c:order|views::reverse)for(int l=0;l<n;++l){{
                    for(int i=l;i<n;++i){{
                        char v=x.{b.field}[i][pos];
                        if(v!=c&&v!={ord(self.wildcard)})break;
                        for(int r=i+1;r<=n;++r)next[l][r]+=ways[l][i+1]*next[i+1][r];
                    }}
                }}
                ways.swap(next);
            }}
            return ways[0][n].val();
        }}"""


def lexicographic(s, b, oracle, seed, log):
    from functools import cmp_to_key

    if (
        s.domain.cases
        or s.domain.constraints
        or s.shifted
        or b.h == b.w
        or not 3 <= len(b.alphabet) <= 24
        or not s.small_bounds(b.h)[0] <= 2 <= s.small_bounds(b.h)[1]
        or s.small_bounds(b.w)[0] != 1
        or not 1024 < s.output["modulus"] < 2**31
    ):
        return []

    def pair(u, v):
        return oracle.ask(b.pack([u, v]))

    equal = {c: pair(c, c) for c in b.alphabet}
    wild = [c for c, w in equal.items() if w > 1]
    if len(wild) != 1:
        return []
    w = wild[0]
    chars = b.alphabet.replace(w, "")
    strict = not equal[chars[0]]
    size = len(chars)
    if (
        any(equal[c] != int(not strict) for c in chars)
        or equal[w] != size * (size - 1 + 2 * (not strict)) // 2
    ):
        return []
    order = "".join(sorted(chars, key=cmp_to_key(lambda a, c: -1 if pair(a, c) == 1 else 1)))
    if any(pair(a, c) != 1 or pair(c, a) != 0 for a, c in pairwise(order)):
        return []
    models = [Lexicographic(b, s.output["modulus"], w, order, strict, t) for t in (False, True)]
    probes = [b.pack([order[0] + order[-1], order[-1] + order[0]])]
    rng = Random(seed)
    for _ in range(24):
        probes.append(
            b.pack(
                [
                    "".join(rng.choices(order + w * size, k=2))
                    for _ in range(rng.randint(2, min(3, s.small_bounds(b.h)[1])))
                ]
            )
        )
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class AlternatingImage(GridModel):
    board: Board
    steps: str
    first: int
    stride: int
    offset: int
    mod: int

    def describe(self):
        from dataclasses import asdict

        return {"topology": "grid", "operator": "alternating-image", **asdict(self)}

    def evaluate(self, x):
        b = self.board
        g = x[b.field]
        sides = [x[b.h], x[b.w]]
        dp = {(1 << sides[self.first]) - 1: 1}
        for t in range(self.stride * x[self.steps] + self.offset):
            d = (t + self.first) % 2
            nxt = {}
            for mask, z in dp.items():
                targets = {}
                for i in range(sides[d]):
                    if mask >> i & 1:
                        for j in range(sides[1 - d]):
                            c = g[j][i] if d else g[i][j]
                            targets[c] = targets.get(c, 0) | 1 << j
                for group in targets.values():
                    nxt[group] = (nxt.get(group, 0) + z) % self.mod
            dp = nxt
        return sum(dp.values()) % self.mod

    def plans(self, s):
        b = self.board
        h, w, k = (s.fields[t]["max"] for t in (b.h, b.w, self.steps))
        width = 1 << max(h, w)
        moves = width * len(b.alphabet)
        cells = 2 * (moves + width) + 128
        yield Plan(
            "alternating-image",
            "O((K + 1) A 2^max(H,W))",
            moves * (k * self.stride + self.offset + 2),
            cells,
            s.input_bytes() + 4 * cells + 65536,
            "modint",
            ("a word determines its endpoint set",),
        )

    def cpp(self, plan):
        b = self.board
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using mint=atcoder::static_modint<{self.mod}>;
            int h=x.{b.h},w=x.{b.w};
            int width[]={{1<<h,1<<w}};
            string alphabet={json.dumps(b.alphabet)};
            // 同じ列または行から、各記号で移れる先を集合にまとめる。
            using Row=array<int,{len(b.alphabet)}>;
            vector<Row> go[]={{vector<Row>(width[0]),vector<Row>(width[1])}};
            for(int i=0;i<h;++i)for(int j=0;j<w;++j){{
                int a=alphabet.find(x.{b.field}[i][j]);
                go[0][1<<i][a]|=1<<j;
                go[1][1<<j][a]|=1<<i;
            }}
            for(int d:{{0,1}})for(int m=1;m<width[d];++m)for(int c=0;c<int(alphabet.size());++c)
                go[d][m][c]=go[d][m&-m][c]|go[d][m&(m-1)][c];
            // 同じ記号列を作る経路が複数あっても、行き先の集合は一つに決まる。
            int d={self.first};
            vector<mint> dp(width[d]);
            dp.back()=1;
            for(int t=0;t<{self.stride}*x.{self.steps}+({self.offset});++t){{
                vector<mint> next(width[d^1]);
                for(int m=1;m<width[d];++m)if(dp[m].val())
                    for(int to:go[d][m])if(to)next[to]+=dp[m];
                dp.swap(next);
                d^=1;
            }}
            return accumulate(dp.begin(),dp.end(),mint(0)).val();
        }}"""


def infer_alternating(s, b, k, oracle, seed, log):
    if (
        s.domain.cases
        or s.domain.constraints
        or s.missing is not None
        or b.h == b.w
        or not 2 <= len(b.alphabet) <= 64
        or s.fields[k]["type"] != "int"
        or s.fields[k]["min"] < 1
        or s.fields[k]["max"] > 10**8
        or not 2 <= s.small_bounds(k)[1] <= 12
        or any(s.fields[t]["max"] > 18 for t in (b.h, b.w))
        or not 1 < s.output["modulus"] < 2**31
    ):
        return []
    lo, hi = s.small_bounds(k)
    probes = ({**x, k: lo + i % (hi - lo + 1)} for i, x in enumerate(b.probes(s, seed)))
    models = [
        AlternatingImage(b, k, d, c, a, s.output["modulus"])
        for d, c, a in product(range(2), (1, 2), (-1, 0, 1))
        if c * lo + a >= 1
    ]
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class HammingPotential:
    height: str
    width: str
    board: str
    targets: str
    one: str
    mod: int
    coeff: tuple

    def describe(self):
        return dict(topology="product of orbits", operator="distance potential", **asdict(self))

    def evaluate(self, x):
        from math import comb

        n, w = x[self.height], x[self.width]
        length = n * w
        mod = self.mod
        a, b, c = self.coeff
        delta = [0] * (length + 2)
        for j in range(length, 0, -1):
            delta[j] = (a * (length - j) * delta[j + 1] + b * length + c) * pow(j, -1, mod) % mod
        for j in range(1, length + 1):
            delta[j] = (delta[j] + delta[j - 1]) % mod

        def average(counts):
            dp = {0: 1}
            for t, y in zip(counts, x[self.targets], strict=True):
                new = {}
                inv = pow(comb(w, y), -1, mod)
                for i in range(max(0, y + t - w), min(y, t) + 1):
                    ways = comb(t, i) * comb(w - t, y - i) * inv % mod
                    for d, num in dp.items():
                        key = d + t + y - 2 * i
                        new[key] = (new.get(key, 0) + ways * num) % mod
                dp = new
            return sum(delta[d] * cnt for d, cnt in dp.items()) % mod

        return (average([row.count(self.one) for row in x[self.board]]) - average(x[self.targets])) % mod

    def bounded_evaluate(self, x):
        if x[self.width] * x[self.height] <= 480:
            return self.evaluate(x)

    def plans(self, s):
        h, w = s.fields[self.height]["max"], s.fields[self.width]["max"]
        size = h * w
        if size >= self.mod or size >= 1 << 25:
            return
        yield Plan(
            "hamming-potential",
            "O(H² W²)",
            4 * size * size + size * 120,
            6 * size,
            s.input_bytes() + 40 * size + 65536,
            "modint",
            (
                "the single-target potential is radial",
                "all target configurations have the same mean potential",
                "a uniform target factors independently across rows",
            ),
        )

    def cpp(self, plan):
        from contract import cpp_char

        a, b, c = self.coeff
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            int h=x.{self.height},w=x.{self.width},n=h*w;
            // 目標を一点にしたときの距離ごとの変化量を、遠い側から求める。
            vector<Mint> value(n+2);
            for(int i=n;i>=1;--i)
                value[i]=(Mint({a})*(n-i)*value[i+1]+Mint({b})*n+{c})/i;
            for(int i=1;i<=n;++i)value[i]+=value[i-1];
            vector<Mint> fact(w+1,1),inv(w+1,1);
            for(int i=1;i<=w;++i)fact[i]=fact[i-1]*i;
            inv[w]=fact[w].inv();
            for(int i=w;i>0;--i)inv[i-1]=inv[i]*i;
            auto choose=[&](int n,int k){{return fact[n]*inv[k]*inv[n-k];}};
            const auto& target=x.{self.targets};
            auto average=[&](const auto& counts){{
                vector<Mint> dp{{1}};
                for(int r=0;r<h;++r){{
                    int u=counts[r],v=target[r];
                    vector<Mint> next(dp.size()+w);
                    Mint scale=choose(w,v).inv();
                    // 同じ位置で指定文字が重なる個数 j を選び、距離の分布を更新する。
                    for(int j=max(0,u+v-w);j<=min(u,v);++j){{
                        Mint p=choose(u,j)*choose(w-u,v-j)*scale;
                        for(int d=0;d<int(dp.size());++d)next[d+u+v-2*j]+=dp[d]*p;
                    }}
                    dp.swap(next);
                }}
                Mint ans=0;
                for(int i=0;i<=n;++i)ans+=dp[i]*value[i];
                return ans;
            }};
            vector<int> start;
            for(const auto& s:x.{self.board})start.push_back(count(s.begin(),s.end(),{cpp_char(self.one)}));
            // 目標集合のどこから始めても同じになる基準値を引く。
            return (average(start)-average(target)).val();
        }}
        """


def infer_hamming(s, oracle, seed, log):
    from linear_fit import solve_mod
    from series_product import prime

    if s.kind != "modular" or len(s.fields) != 4 or s.domain.cases or s.shifted:
        return []
    arrays = [k for k, f in s.fields.items() if f["type"] == "array"]
    grids = [k for k in arrays if s.fields[k]["element"]["type"] == "string"]
    if len(arrays) != 2 or len(grids) != 1:
        return []
    grid = grids[0]
    key = next(k for k in arrays if k != grid)
    h = s.fields[grid]["length"]
    row = s.fields[grid]["element"]
    w = row["length"]
    mod = s.output["modulus"]
    if (
        len(row["alphabet"]) != 2
        or h == w
        or s.fields[key]["length"] != h
        or s.fields[key]["element"].get("min") != 0
        or s.fields[key]["element"]["type"] != "int"
        or s.domain.constraints != [{"kind": "bound", "left": key + "[*]", "right": w}]
        or any(s.fields[i]["min"] != 1 for i in (h, w))
        or not 20 < mod < 1 << 31
        or not prime(mod)
    ):
        return []
    candidates = []
    for one, zero in permutations(row["alphabet"]):
        eq = []
        for u, v in ((1, 1), (1, 2), (2, 1), (1, 3), (2, 2)):
            length = u * v
            ys = []
            # When every target row is empty, the target is a singleton.
            for i in range(length + 1):
                word = one * i + zero * (length - i)
                x = {h: u, w: v, grid: [word[j : j + v] for j in range(0, length, v)], key: [0] * u}
                if not valid(s, x):
                    break
                ys.append(oracle.ask(x))
            if not ys or len(ys) < length + 1:
                continue
            if ys[0] != 0:
                eq = []
                break
            for i in range(1, length + 1):
                diff = ys[i + 1] - ys[i] if i < length else 0
                eq.append(((length - i) * diff, length, 1, i * (ys[i] - ys[i - 1])))
        coeff = solve_mod(eq, mod) if len(eq) >= 6 else None
        if coeff:
            candidates.append(HammingPotential(h, w, grid, key, one, mod, tuple(coeff)))

    def probes():
        rng = Random(seed)
        for j in range(42):
            yield s.draw(rng, j)

    return identify(s, oracle, candidates, probes(), log) if candidates else []
