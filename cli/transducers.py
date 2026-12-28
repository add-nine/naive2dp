"""Learn finite transitions from one-layer interventions on recursive code."""

import itertools
import json
import math
from dataclasses import asdict, dataclass

from continuations import check
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


def partition(outputs, refine):
    """Coarsest stable refinement. Number blocks in order of the first witness."""

    def group(keys):
        ids = {}
        return tuple(ids.setdefault(k, len(ids)) for k in keys)

    classes = group(outputs)
    while True:
        rows = tuple(refine(i, classes) for i in range(len(classes)))
        nxt = group(zip(classes, rows, strict=True))
        if classes == nxt:
            first = [classes.index(i) for i in range(max(classes) + 1)]
            return tuple(outputs[i] for i in first), tuple(rows[i] for i in first)
        classes = nxt


def packed(nums):
    return ",\n        ".join(", ".join(map(str, nums[i : i + 20])) for i in range(0, len(nums), 20))


def table_cpp(rows):
    return ",\n        ".join("{" + ", ".join(map(str, row)) + "}" for row in rows)


@dataclass(frozen=True)
class ReverseDFA:
    length: str
    tracks: tuple
    terminal: tuple
    edges: tuple
    registers: int
    subsets: int

    def describe(self):
        return {"topology": "continuation-dfa", **asdict(self)}

    def evaluate(self, x):
        q = 0
        for i in reversed(range(x[self.length])):
            a = 0
            for key, chars in self.tracks:
                a = a * len(chars) + chars.index(x[key][i])
            q = self.edges[q][a]
        return self.terminal[q]

    def cpp(self, plan):
        index = "\n".join(
            f"a=a*{len(chars)}+string_view({json.dumps(chars)}).find(x.{key}[i]);"
            for key, chars in self.tracks
        )
        return f"""
        Answer solve(const Input& x){{
            // 終端から逆に読み、残りの入力に対する判定を更新する。
            static constexpr int go[][{len(self.edges[0])}]={{
            // clang-format off
        {table_cpp(self.edges)}
            // clang-format on
            }};
            static constexpr bool accept[]={{{", ".join(map(str, self.terminal))}}};
            int q=0;
            for(int i=x.{self.length};i-->0;){{
                int a=0;
                {index}
                q=go[q][a];
            }}
            return accept[q];
        }}
        """


def boolean_machine(schema, probe):
    f = probe.f
    tracks = []
    for key, field in schema.fields.items():
        if key != f.depth:
            check(field["type"] == "string" and field["length"] == f.depth)
            chars = field["alphabet"]
            check(chars.isascii() and chars.isalnum())
            tracks.append((key, chars))
    count = math.prod(len(chars) for _, chars in tracks)
    check(tracks and count <= 128)
    n = max(1, schema.small_bounds(f.depth)[0])
    check(n <= min(64, schema.small_bounds(f.depth)[1]))
    inputs = [
        {f.depth: n, **{key: c * n for (key, _), c in zip(tracks, word, strict=True)}}
        for word in itertools.product(*(chars for _, chars in tracks))
    ]
    # Query a decision tree, replaying a prefix of the children's answers.
    # A repeated query MUST get the same answer, even after short-circuiting.
    ids = {f.seed: 0}
    frontier = [f.seed]
    base, rules = [], {}
    while frontier:
        check(len(ids) <= 16)
        responses = probe.batch([(inputs[0], n, state, "") for state in frontier])
        for row in responses:
            check(row in (["R", "0"], ["R", "1"]))
            base.append(int(row[1]))
        pending = [(state, a, "", {}) for state in frontier for a in range(count)]
        frontier = []
        while pending:
            rows = probe.batch([(inputs[a], 0, q, path) for q, a, path, _ in pending])
            nxt = []
            for (q, a, path, assigned), row in zip(pending, rows, strict=True):
                index = (ids[q], a, path)
                if row in (["R", "0"], ["R", "1"]):
                    rules[index] = -1 - int(row[1])
                    continue
                check(len(row) == 1 + len(f.seed) and row[0] == "Q" and len(path) < 32)
                child = tuple(map(int, row[1:]))
                if child not in ids:
                    ids[child] = len(ids)
                    frontier.append(child)
                j = rules[index] = ids[child]
                for bit in (assigned[j],) if j in assigned else (0, 1):
                    nxt.append((q, a, path + str(bit), {**assigned, j: bit}))
            pending = nxt

    def apply(q, a, suffix):
        path = ""
        while (j := rules[q, a, path]) >= 0:
            path += str(suffix[j])
        return -1 - j

    # A suffix denotes a Boolean function on all reachable argument tuples.
    # Close under prepending a symbol, then identify indistinguishable suffixes.
    suffixes = [tuple(base)]
    index = {tuple(base): 0}
    edges = []
    for values in suffixes:
        probe.oracle.budget.remaining()
        row = []
        for a in range(count):
            col = tuple(apply(q, a, values) for q in range(len(ids)))
            if col not in index:
                check(len(index) < 1024 and (len(index) + 1) * count <= 32768)
                index[col] = len(index)
                suffixes.append(col)
            row.append(index[col])
        edges.append(row)
    out, go = partition([v[0] for v in suffixes], lambda i, c: tuple(c[k] for k in edges[i]))
    machine = ReverseDFA(f.depth, tuple(tracks), out, go, len(ids), len(index))
    cells = len(go) * (count + 1)
    ops = schema.fields[f.depth]["max"] * (1 + sum(len(s) for _, s in tracks))
    return machine, Plan(
        "reverse-dfa",
        "O(length × sum of alphabet sizes)",
        ops,
        cells,
        4 * cells + schema.input_bytes(),
        "int",
        ("position-independent one-symbol recursion",),
    )


@dataclass(frozen=True)
class BranchCounts:
    length: str
    parameter: str
    modulus: int
    seed: tuple
    rows: tuple
    terminal: tuple
    probes: tuple

    def describe(self):
        return {"topology": "continuation-counts", **asdict(self)}

    def evaluate(self, x):
        m = x[self.parameter]
        v = [a + b * m for a, b in self.seed]
        for _ in range(x[self.length] - 1):
            w = [0] * len(v)
            for i, row in enumerate(self.rows):
                for j, (a, b) in enumerate(row):
                    w[j] += v[i] * (a + b * m)
            v = [a % self.modulus for a in w]
        return sum(a * b for a, b in zip(v, self.terminal, strict=True)) % self.modulus

    def cpp(self, plan):
        def coeff(w):
            return linear_cpp(w, ("1", "m"))

        size = len(self.rows)
        initial = ", ".join(map(coeff, self.seed))
        matrix = table_cpp([[coeff(w) for w in row] for row in self.rows])
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.modulus}>;
            const long long m=x.{self.parameter};
            constexpr int k={size};
            // 同じ続き方をする状態をまとめ、遷移先ごとの選択肢の数を掛ける。
            array<Mint,k> dp={{{initial}}};
            const Mint ways[k][k]={{{matrix}}};
            for(int t=1;t<x.{self.length};++t){{
                array<Mint,k> next{{}};
                for(int i=0;i<k;++i)for(int j=0;j<k;++j)next[j]+=dp[i]*ways[i][j];
                dp=next;
            }}
            const Mint weight[k]={{{", ".join(map(str, self.terminal))}}};
            Mint ans=0;
            for(int i=0;i<k;++i)ans+=dp[i]*weight[i];
            return ans.val();
        }}
        """


def count_graph(probe, x):
    f = probe.f
    n = x[f.depth]
    ((first, _),) = probe.edges([(x, 0, f.seed)])
    states = list(dict.fromkeys(first))
    check(states)
    ids = {q: i for i, q in enumerate(states)}
    edges, terminal = [], []
    while len(edges) < len(ids):
        check(len(ids) <= 512)
        batch = states[len(edges) :]
        rows = probe.edges([(x, i, q) for q in batch for i in (1, n)])
        for q in batch:
            children, _ = next(rows)
            _, (value,) = next(rows)
            terminal.append(value)
            for child in children:
                if child not in ids:
                    ids[child] = len(ids)
                    states.append(child)
            edges.append([ids[child] for child in children])

    def counts(indices, c):
        row = [0] * (1 + max(c))
        for k in indices:
            row[c[k]] += 1
        return tuple(row)

    # Include a separate root. This keeps the first layer distinct even if
    # its seed is reached again at a strictly positive depth.
    edges.append([ids[q] for q in first])
    out, rows = partition([*terminal, None], lambda i, c: counts(edges[i], c))
    check(out[-1] is None and len(out) <= 33)
    return len(ids), out[:-1], tuple(r[:-1] for r in rows)


def counting_machine(schema, probe):
    n = probe.f.depth
    check(len(schema.fields) == 2 and schema.fields[n]["min"] >= 1)
    m = next(k for k in schema.fields if k != n)
    check(schema.fields[m]["type"] == "int" and schema.small_bounds(n)[1] <= 256)
    mod = schema.output["modulus"]
    check(1 < mod <= 2_000_000_000)
    length = max(2, schema.small_bounds(n)[0])
    check(length <= schema.small_bounds(n)[1])
    lo, hi = schema.small_bounds(m)
    parameters = range(lo, min(hi + 1, lo + 6))
    check(3 <= len(parameters) and schema.fields[m]["min"] == lo and 1 <= lo <= 256)
    graphs = [count_graph(probe, {n: length, m: v}) for v in parameters]
    terminal = graphs[0][1]
    check(all(out == terminal for _, out, _ in graphs))
    check(all(abs(v) < 2**31 for v in terminal))
    size = len(terminal)

    def fit(i, j):
        data = [((1, v), g[2][i][j]) for v, g in zip(parameters, graphs, strict=True)]
        w = fit_integer(data[:-1])
        check(w and w[0] + w[1] * data[-1][0][1] == data[-1][1])
        check(w[0] + w[1] * schema.fields[m]["max"] >= 0)
        return w

    rows = tuple(tuple(fit(i, j) for j in range(size)) for i in range(size + 1))
    raw = tuple((v, g[0]) for v, g in zip(parameters, graphs, strict=True))
    model = BranchCounts(n, m, mod, rows[-1], rows[:-1], terminal, raw)
    cells = size * (size + 3)
    ops = schema.fields[n]["max"] * size * (2 * size + 1)
    return model, Plan(
        "layer-counts",
        "O(length × classes²)",
        ops,
        cells,
        4 * cells,
        "modint",
        (
            "stable continuation classes in first-witness order",
            "affine multiplicities beyond sampled parameters",
        ),
    )


def mealy(samples, width, budget):
    """Identify row prefixes by responses on all suffixes up to a common horizon."""
    tree = {(): ()}
    for word, answer in samples:
        for k in range(1, len(word) + 1):
            check(tree.setdefault(word[:k], answer[:k]) == answer[:k])
    check(all(word in tree for word in itertools.product(range(4), repeat=width)))
    # The training set contains all four-letter words of length width. Deeper
    # levels supply distinguishing continuations for the shorter prefixes.
    for horizon in range(1, width):
        budget.remaining()
        suffixes = list(itertools.product(range(4), repeat=horizon))
        ids, witnesses = {}, []

        def identify(prefix, ids=ids, witnesses=witnesses, suffixes=suffixes):
            key = tuple(tree[prefix + s][len(prefix) :] for s in suffixes)
            if key not in ids:
                ids[key] = len(ids)
                witnesses.append(prefix)
            return ids[key]

        identify(())
        rows = []
        for prefix in witnesses:
            if len(prefix) + horizon >= width:
                break
            row = []
            for c in range(4):
                child = prefix + (c,)
                row.append(2 * identify(child) + tree[child][-1])
            rows.append(tuple(row))
        if len(rows) != len(ids):
            continue
        for word, answer in samples:
            state = 0
            for letter, bit in zip(word, answer, strict=True):
                state, output = divmod(rows[state][letter], 2)
                if output != bit:
                    break
            else:
                continue
            break
        else:
            return tuple(rows), horizon
    check(False)


@dataclass(frozen=True)
class BinaryRow:
    width: str
    layers: str
    word: str
    alphabet: str
    mod: int
    transition: tuple
    index: tuple
    horizon: int
    training_width: int

    def describe(self):
        return {"topology": "continuation-mealy", **asdict(self)}

    def transition_mask(self, s, mask, c):
        state = result = 0
        for j, a in enumerate(s):
            key = 2 * ((mask >> j) & 1) + (a == c)
            state, bit = divmod(self.transition[state][key], 2)
            result |= bit << j
        return result

    def evaluate(self, x):
        n = x[self.width]
        values = {0: 1}
        for _ in range(x[self.layers]):
            nxt = {}
            for mask, count in values.items():
                for c in self.alphabet:
                    dest = self.transition_mask(x[self.word], mask, c)
                    nxt[dest] = (nxt.get(dest, 0) + count) % self.mod
            values = nxt
        answer = [0] * (n + 1)
        a, b, c = self.index
        for mask, v in values.items():
            i = a + b * n + c * mask.bit_count()
            answer[i] = (answer[i] + v) % self.mod
        return answer

    def cpp(self, plan):
        index = linear_cpp(self.index, ("1", "n", "popcount(unsigned(mask))"))
        return f"""
        Answer solve(const Input& x){{
            const int n=x.{self.width}, states=1<<n;
            constexpr int mod={self.mod};
            constexpr string_view alphabet="{self.alphabet}";
            // 行内の状態と次の差分を 2 * 状態 + 差分 にまとめる。
            static constexpr int step[][4]={{{table_cpp(self.transition)}}};
            vector<array<int,alphabet.size()>> go(states);
            for(int mask=0;mask<states;++mask){{
                for(int c=0;c<(int)alphabet.size();++c){{
                    int q=0,to=0;
                    for(int j=0;j<n;++j){{
                        int key=2*((mask>>j)&1)+(x.{self.word}[j]==alphabet[c]);
                        int v=step[q][key];
                        to|=(v&1)<<j;
                        q=v>>1;
                    }}
                    go[mask][c]=to;
                }}
            }}
            // 隣り合う値の差分が同じ行をまとめ、各行に到達する個数を数える。
            vector<int> dp(states), next(states);
            dp[0]=1;
            for(int i=0;i<x.{self.layers};++i){{
                fill(next.begin(),next.end(),0);
                for(int mask=0;mask<states;++mask)if(dp[mask]){{
                    for(int to:go[mask]){{
                        next[to]+=dp[mask];
                        if(next[to]>=mod)next[to]-=mod;
                    }}
                }}
                dp.swap(next);
            }}
            Answer ans(n+1);
            for(int mask=0;mask<states;++mask){{
                auto& v=ans[{index}];
                v=(v+dp[mask])%mod;
            }}
            return ans;
        }}
        """


def row_machine(schema, probe):
    import re

    f = probe.f
    n = schema.output["length"]
    depth = f.depth
    check(n != depth and len(schema.fields) == 3 and schema.fields[n]["type"] == "int")
    key = next(k for k in schema.fields if k not in (n, depth))
    field = schema.fields[key]
    check(field["type"] == "string" and field["length"] == n)
    mod = schema.output.get("modulus")
    check(mod and 1 < mod <= 2**30)
    limit = schema.fields[n]["max"]
    check(schema.fields[n]["min"] >= 1 and limit <= 20 and schema.fields[depth]["min"] >= 0)
    loop = re.match(
        r"for \( char (\w+) = '([a-zA-Z0-9])' ; \1 < = '([a-zA-Z0-9])' ; (?:\+\+ \1|\1 \+\+) \)",
        f.step,
    )
    check(loop)
    alphabet = "".join(map(chr, range(ord(loop[2]), ord(loop[3]) + 1)))
    check(alphabet.isalnum() and len(alphabet) >= 2 and set(alphabet) == set(field["alphabet"]))
    lo, hi = schema.small_bounds(n)
    width = min(4, hi)
    length = max(1, schema.small_bounds(depth)[0])
    check(lo < width and width >= 2 and length <= schema.small_bounds(depth)[1])
    check(hi <= 20 and schema.small_bounds(depth)[1] <= 64)
    samples, readouts = [], []
    # Use synthetic monotone rows, including rows a short DFS cannot reach.
    # Two letters realize every equality pattern for a fixed loop symbol.
    for size in (width - 1, width):
        queries = []
        for bits in itertools.product((0, 1), repeat=size):
            q = tuple(itertools.accumulate(bits, initial=0))
            for letters in itertools.product(alphabet[:2], repeat=size):
                x = {n: size, depth: length, key: "".join(letters)}
                queries.append((x, 0, q))
            queries.append((x, length, q))
        for (x, i, q), (children, reward) in zip(queries, probe.edges(queries), strict=True):
            if i == length:
                check(reward.count(1) == 1 and reward.count(0) == size)
                readouts.append(((1, size, q[-1]), reward.index(1)))
                continue
            check(len(children) == len(alphabet))
            for c, next_row in zip(alphabet, children, strict=True):
                check(next_row[0] == 0)
                word = tuple(2 * (q[j + 1] - q[j]) + (a == c) for j, a in enumerate(x[key]))
                out = tuple(b - a for a, b in itertools.pairwise(next_row))
                check(all(v in (0, 1) for v in out))
                samples.append((word, out))
    index = fit_integer(readouts)
    check(index)
    a, b, c = index
    for size in (schema.fields[n]["min"], limit):
        check(all(0 <= a + b * size + c * k <= size for k in (0, size)))
    table, horizon = mealy(samples, width, probe.oracle.budget)
    model = BinaryRow(n, depth, key, alphabet, mod, table, index, horizon, width)
    states = 1 << limit
    cells = states * (len(alphabet) + 2) + 4 * len(table)
    ops = states * len(alphabet) * (limit + schema.fields[depth]["max"])
    plan = Plan(
        "binary-row",
        "O(2^width × alphabet × (width + layers))",
        ops,
        cells,
        4 * cells + 8 * (limit + 1) + schema.input_bytes(),
        "int",
        ("stationary binary differences", "equality tests on the current letter", "affine histogram index"),
    )
    return model, plan
