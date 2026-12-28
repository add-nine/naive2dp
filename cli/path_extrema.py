"""Identify terminal payoffs on paths, then expose internal reductions by branching."""

from dataclasses import asdict, dataclass
from itertools import product

from identify import identify
from indexed import Plan
from state_summary import samples


def reducers():
    for d in range(1, 4):
        for word in product((False, True), repeat=d):
            if d == 1 or len(set(word)) > 1:
                yield word


def bools(word):
    return "{" + ", ".join(str(int(x)) for x in word) + "}"


@dataclass(frozen=True)
class Horizon:
    size: str
    steps: str
    labels: str
    accept: str
    records: str
    u: str
    v: str
    repeat: int
    phase: tuple
    root: int

    def describe(self):
        return {"topology": "periodic path reductions", **asdict(self)}

    def evaluate(self, x):
        n = x[self.size]
        adj = [[] for _ in range(n)]
        for e in x[self.records]:
            adj[e[self.u] - 1].append(e[self.v] - 1)
        row = [a == self.accept for a in x[self.labels]]
        for i in reversed(range(self.repeat * x[self.steps])):
            op = any if self.phase[i % len(self.phase)] else all
            row = [op(row[v] for v in edges) for edges in adj]
        return int(row[self.root])

    def plans(self, s):
        n = s.fields[self.size]["max"]
        m = s.fields[s.fields[self.records]["length"]]["max"]
        t = self.repeat * s.fields[self.steps]["max"]
        yield Plan(
            "phase-walk",
            "O(L K (N+M))",
            n + 4 * t * (n + m),
            2 * n,
            s.input_bytes() + 2 * n + 65536,
            "boolean",
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.size};
            constexpr bool take_max[]={bools(self.phase)};
            vector<char> dp(n),next(n);
            for(int i=0;i<n;++i)dp[i]=x.{self.labels}[i]==char({ord(self.accept)});
            // 終点の値を初期値として、各手番の選択を逆順にまとめる。
            for(int i=x.{self.steps}*{self.repeat}-1;i>=0;--i){{
                bool high=take_max[i%{len(self.phase)}];
                fill(next.begin(),next.end(),!high);
                for(const auto& e:x.{self.records})
                    if(dp[e.{self.v}-1]==high)next[e.{self.u}-1]=high;
                dp.swap(next);
            }}
            return dp[{"0" if self.root == 0 else "n-1"}];
        }}"""


def infer_horizon(s, oracle, log):
    if s.kind != "bool" or len(s.fields) != 5 or s.shifted:
        return []
    arrays = [k for k, t in s.fields.items() if t["type"] == "array" and not t.get("offset")]
    words = [k for k, t in s.fields.items() if t["type"] == "string" and not t.get("offset")]
    if len(arrays) != 1 or len(words) != 1:
        return []
    r, l = arrays[0], words[0]
    n, m = s.fields[l]["length"], s.fields[r]["length"]
    chars = s.fields[l]["alphabet"]
    cols = s.fields[r]["element"].get("fields", {})
    if len(cols) != 2 or len(chars) != 2 or not chars.isascii() or n == m:
        return []
    u, v = cols
    other = set(s.fields) - {r, l, n, m}
    if len(other) != 1:
        return []
    k = other.pop()
    if (
        s.fields[k]["type"] != "int"
        or s.fields[k]["min"] < 1
        or s.fields[k]["max"] > 10**6
        or not 1 <= s.small_bounds(k)[0] <= 2 <= s.small_bounds(k)[1] <= 32
        or not 1 <= s.small_bounds(n)[0] <= 3
        or not 6 <= s.small_bounds(n)[1] <= 80
        or not s.small_bounds(m)[0] <= 3
        or not 6 <= s.small_bounds(m)[1] <= 256
        or len(s.domain.constraints) != 2
        or any(
            cols[t].get("min") != 1
            or {"kind": "bound", "left": r + "[*]." + t, "right": n} not in s.domain.constraints
            for t in cols
        )
    ):
        return []
    pool = [
        Horizon(n, k, l, c, r, a, b, rate, word, start)
        for c, (a, b), rate, word, start in product(chars, ((u, v), (v, u)), (1, 2, 3), reducers(), (0, -1))
    ]

    def probes():
        # A directed cycle exposes elapsed steps modulo its length,
        # independently of all idempotent min/max choices.
        for size in (3, 4, 5):
            for j in range(size):
                x = {
                    n: size,
                    m: size,
                    k: 2,
                    l: chars[0] * j + chars[1] + chars[0] * (size - j - 1),
                    r: [{u: i + 1, v: (i + 1) % size + 1} for i in range(size)],
                }
                if s.within_small(x) and s.domain.legal(x):
                    yield x
        for depth in range(3):
            size = depth + 3
            # Two absorbing vertices isolate a single branching step.
            es = (
                [(i, i + 1) for i in range(depth)]
                + [(depth, j) for j in (depth + 1, depth + 2)]
                + [(j, j) for j in (depth + 1, depth + 2)]
            )
            for a, b in ((u, v), (v, u)):
                for rev in (False, True):
                    index = lambda i, size=size, rev=rev: size - i if rev else i + 1
                    word = chars[0] * (size - 1) + chars[1]
                    x = {
                        n: size,
                        m: len(es),
                        k: min(3, s.small_bounds(k)[1]),
                        l: word[::-1] if rev else word,
                        r: [{a: index(i), b: index(j)} for i, j in es],
                    }
                    if s.within_small(x) and s.domain.legal(x):
                        yield x
        yield from samples(s, 0x57A, 40)

    return identify(s, oracle, pool, probes(), log)


@dataclass(frozen=True)
class TreePayoff:
    tree: object
    column: str
    rank: str
    phase: tuple

    def describe(self):
        return {"topology": "path order statistic", **asdict(self)}

    def evaluate(self, x):
        sons = self.tree.children(x)

        def visit(v, path):
            path = path + [x[self.column][v]]
            if sons[v]:
                opt = max if self.phase[(len(path) - 1) % len(self.phase)] else min
                return opt(visit(u, path) for u in sons[v])
            a = sorted(path)
            l, r = a[(len(a) - 1) // 2], a[len(a) // 2]
            return {
                "low": a[0],
                "high": a[-1],
                "left": l,
                "right": r,
                "middle": (l + r) // 2,
                "terminal": path[-1],
            }[self.rank]

        return visit(0, [])

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 256:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        yield Plan(
            "path-quantile", "O(N log N)", 18 * n * n.bit_length(), 16 * n, s.input_bytes() + 256 * n + 65536
        )

    def cpp(self, plan):
        payoff = {
            "low": "at(0)",
            "high": "at(depth)",
            "left": "at(depth/2)",
            "right": "at((depth+1)/2)",
            "middle": "(at(depth/2)+at((depth+1)/2))/2",
            "terminal": f"x.{self.column}[v]",
        }[self.rank]
        return f"""#include <atcoder/segtree>
        int add_counts(int a,int b){{return a+b;}}
        int no_count(){{return 0;}}
        Answer solve(const Input& x){{
            {self.tree.traversal()}
            constexpr bool take_max[]={bools(self.phase)};
            vector<long long> keys(x.{self.column}.begin(),x.{self.column}.end()),value(n);
            sort(keys.begin(),keys.end());
            keys.erase(unique(keys.begin(),keys.end()),keys.end());
            atcoder::segtree<int,add_counts,no_count> freq(keys.size());
            auto at=[&](int k){{
                return keys[freq.max_right(0,[&](int count){{return count<=k;}})];
            }};
            // 入るときに経路へ加え、戻るときに同じ値を取り除く。
            vector<int> stack{{0}};
            int depth=0;
            while(!stack.empty()){{
                int id=stack.back();
                stack.pop_back();
                int v=id<0?~id:id;
                int pos=lower_bound(keys.begin(),keys.end(),x.{self.column}[v])-keys.begin();
                if(id>=0){{
                    freq.set(pos,freq.get(pos)+1);
                    stack.push_back(~v);
                    for(int u:g[v])if(parent[u]==v)stack.push_back(u);
                    ++depth;
                }}else{{
                    --depth;
                    bool high=take_max[depth%{len(self.phase)}],leaf=true;
                    value[v]=high?LLONG_MIN:LLONG_MAX;
                    for(int u:g[v])if(parent[u]==v){{
                        leaf=false;
                        value[v]=high?max(value[v],value[u]):min(value[v],value[u]);
                    }}
                    if(leaf)value[v]={payoff};
                    freq.set(pos,freq.get(pos)-1);
                }}
            }}
            return value[0];
        }}"""


def infer_payoff(s, tree, col, oracle, seed, log):
    n = tree.size
    spec = s.fields[col]
    if (
        spec["type"] != "array"
        or spec["length"] != n
        or spec.get("offset")
        or spec["element"]["type"] not in ("int", "int64")
        or spec["element"]["min"] < 0
        or spec["element"]["max"] >= 2**61
        or not 1 <= s.small_bounds(n)[0] <= 3
        or not 7 <= s.small_bounds(n)[1]
    ):
        return []
    lo, hi = s.small_bounds(col + "[$i]")
    if hi - lo < 6:
        return []

    def probes():
        for i in (4, 5, 6):
            for step in (1, -1):
                yield {**tree.plant(range(i - 1)), col: list(range(lo, lo + i))[::step]}
        # The two tails dominate the common prefix in an order statistic.
        for d in range(3):
            t = d + 2
            if d + 1 + 2 * t > s.small_bounds(n)[1]:
                continue
            parents = list(range(d)) + list(range(d, d + t)) + [d] + list(range(d + t + 1, d + 2 * t))
            yield {**tree.plant(parents), col: [lo + 3] * (d + 1) + [lo] * t + [hi] * t}
        yield from samples(s, seed, 48)

    pool = [
        TreePayoff(tree, col, stat, phase)
        for phase in reducers()
        for stat in ("low", "high", "left", "right", "middle", "terminal")
    ]
    return identify(s, oracle, pool, probes(), log)
