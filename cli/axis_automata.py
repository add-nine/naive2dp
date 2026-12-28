"""Identify a pair of two-state word automata from partial rectangles.

Each cell consumes the current row and column states. On completed
boards every successful observation certifies all its local events.
A rejection with one remaining unknown event certifies a forbidden one.
"""

from dataclasses import asdict, dataclass
from itertools import product

from contract import cpp_char
from identify import identify
from indexed import Plan
from lattice_paths import Board


def histories(lines, transitions):
    rows = []
    for line in lines:
        state = 0
        row = []
        for c in line:
            row.append(state)
            state = transitions[c] >> state & 1
        rows.append(row)
    return rows


def events(grid, horizontal, vertical):
    rows = histories(grid, horizontal)
    cols = histories(zip(*grid), vertical)
    seen = 0
    for i, row in enumerate(grid):
        for j, c in enumerate(row):
            seen |= 1 << (4 * c + 2 * cols[j][i] + rows[i][j])
    return seen


@dataclass(frozen=True)
class AxisAutomata:
    board: Board
    letters: str
    down: int
    right: int
    horizontal: tuple
    vertical: tuple
    accepted: int
    mod: int

    def describe(self):
        return dict(topology="rectangle", operator="paired word automata", **asdict(self))

    def moves(self, c, u, l):
        for j, letter in enumerate(self.letters):
            if c is not None and c in self.letters and c != letter:
                continue
            if self.accepted >> (4 * j + 2 * u + l) & 1:
                yield self.vertical[j] >> u & 1, self.horizontal[j] >> l & 1

    def evaluate(self, x):
        grid = x[self.board.field][:: self.down]
        dp = {((0,) * len(grid[0]), 0): 1}
        for row in grid:
            for j, c in enumerate(row[:: self.right]):
                nxt = {}
                for (states, left), y in dp.items():
                    for d, r in self.moves(c, states[j], left if j else 0):
                        key = states[:j] + (d,) + states[j + 1 :], r
                        nxt[key] = (nxt.get(key, 0) + y) % self.mod
                dp = nxt
        return sum(dp.values()) % self.mod

    def bounded_evaluate(self, x):
        if x[self.board.w] <= 10 and x[self.board.h] <= 32:
            return self.evaluate(x)

    def plans(self, s):
        h, w = (s.fields[k]["max"] for k in (self.board.h, self.board.w))
        if min(h, w) > 24 or max(h, w) >= 1 << 30:
            return
        cells = 2 << min(h, w)
        yield Plan(
            "axis-automata",
            "O(H W 2^min(H,W))",
            (self.accepted.bit_count() + 3) * h * w * (cells // 4) + h * cells // 2,
            cells,
            s.input_bytes() + 4 * cells + 65536,
            "modint",
            (
                "each symbol updates two independent binary states",
                "a completed board is valid exactly when all visited local transitions are allowed",
                "the wildcard counts the two choices independently",
            ),
        )

    def cpp(self, plan):
        # Specialize the four local input states. When the board is
        # transposed swap state bits on both sides of the transition.
        def action(c, transpose):
            contributions = [[] for _ in range(4)]

            def index(u, l):
                return 2 * l + u if transpose else 2 * u + l

            for u, l in product(range(2), repeat=2):
                for d, r in self.moves(c, u, l):
                    contributions[index(d, r)].append(f"s[{index(u, l)}]")
            values = [("+".join(sorted(t)) or "0") for t in contributions]
            return "dp[a]={" + ", ".join(values[:2]) + "};dp[b]={" + ", ".join(values[2:]) + "};"

        def update(transpose):
            a, b = self.letters
            return f"""
            if(cell=={cpp_char(a)}){{{action(a, transpose)}}}
            else if(cell=={cpp_char(b)}){{{action(b, transpose)}}}
            else{{{action(None, transpose)}}}"""

        rule = update(False)
        if rule != update(True):
            rule = f"if(transpose){{{update(True)}}}else{{{rule}}}"
        b = self.board
        y = "r" if self.down == 1 else "height-1-r"
        z = "c" if self.right == 1 else "width-1-c"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int height=x.{b.h},width=x.{b.w};
            bool transpose=height<width;
            int h=max(height,width),w=min(height,width);
            // 各列の状態をビットで持ち、現在の行の状態を別に持つ。
            vector<array<Mint,2>> dp(1<<w);
            dp[0][0]=1;
            for(int i=0;i<h;++i){{
                for(int j=0;j<w;++j){{
                    int r=transpose?j:i,c=transpose?i:j;
                    char cell=x.{b.field}[{y}][{z}];
                    // 現在の列のビットだけが異なる二つの項を同時に更新する。
                    int bit=1<<j;
                    for(int start=0;start<(1<<w);start+=2*bit){{
                        for(int a=start;a<start+bit;++a){{
                            int b=a+bit;
                            const Mint s[]={{dp[a][0],dp[a][1],dp[b][0],dp[b][1]}};
                            {rule}
                        }}
                    }}
                }}
                // 行末で行の状態を初期値に戻す。
                for(auto& row:dp){{row[0]+=row[1];row[1]=0;}}
            }}
            Mint ans=0;
            for(auto row:dp)ans+=row[0];
            return ans.val();
        }}"""


def infer_axes(s, b, oracle, seed, log):
    if (
        s.kind != "modular"
        or s.domain.cases
        or s.domain.constraints
        or b.h == b.w
        or s.shifted
        or len(b.alphabet) != 3
        or s.output["modulus"] <= 2
        or any(s.small_bounds(k)[0] != 1 or not 3 <= s.small_bounds(k)[1] <= 8 for k in (b.h, b.w))
    ):
        return []
    unit = {c: oracle.ask(b.pack([c])) for c in b.alphabet}
    if sorted(unit.values()) != [1, 1, 2]:
        return []
    letters = "".join(c for c, v in unit.items() if v == 1)
    data = []
    for h, w in ((1, 2), (2, 1), (2, 2)):
        for seq in product(range(2), repeat=h * w):
            board = [seq[j : j + w] for j in range(0, h * w, w)]
            y = oracle.ask(b.pack(["".join(letters[c] for c in row) for row in board]))
            if y not in (0, 1):
                return []
            data.append((board, y))
    if all(y for _, y in data):
        return []
    options = []
    maps = [t for t in product(range(4), repeat=2) if (t[0] | t[1]) & 1]
    for down, right in product((1, -1), repeat=2):
        obs = [([r[::right] for r in g[::down]], y) for g, y in data]
        for horizontal, vertical in product(maps, repeat=2):
            yes = 0
            no = []
            for g, y in obs:
                bits = events(g, horizontal, vertical)
                if y:
                    yes |= bits
                else:
                    no.append(bits)
            missing = {x & ~yes for x in no}
            if 0 in missing or any((1 << j) not in missing for j in range(8) if not yes >> j & 1):
                continue
            options.append(
                AxisAutomata(b, letters, down, right, horizontal, vertical, yes, s.output["modulus"])
            )
    if not options:
        return []

    def probes():
        for h, w in ((2, 3), (3, 2)):
            for seq in product(letters, repeat=h * w):
                yield b.pack(["".join(seq[j : j + w]) for j in range(0, h * w, w)])
        yield from b.probes(s, seed)

    return identify(s, oracle, options, probes(), log)
