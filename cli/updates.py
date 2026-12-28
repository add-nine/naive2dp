"""Use each prefix of an update stream to observe a static function."""

import json
from dataclasses import asdict, dataclass
from random import Random

from identify import consistent, observations
from indexed import Plan
from residual import Unsupported
from route_fold import valid
from vector_series import Letters, VectorSeries, reconstruct


@dataclass(frozen=True)
class Stream:
    length: str
    field: str
    number: str
    letter: str
    alphabet: str
    mod: int

    def rows(self, ops):
        return {self.length: len(ops), self.field: [{self.number: i, self.letter: c} for i, c in ops]}

    def operations(self, x):
        for row in x[self.field]:
            yield row[self.number], row[self.letter]

    def after(self, x, word):
        current = list(x[word])
        for i, c in self.operations(x):
            current[i - 1] = c
            yield "".join(current)


def infer_updates(s, oracle, seed, log):
    if s.kind in ("int", "int64"):
        return infer_ring(s, oracle, seed, log)
    if (
        s.kind != "vector"
        or not s.output.get("modulus")
        or s.shifted
        or s.domain.cases
        or s.exponential
        or s.output["modulus"] >= 1 << 31
    ):
        return []
    arrays = [k for k, t in s.fields.items() if t["type"] == "array"]
    if len(arrays) != 1:
        return []
    key = arrays[0]
    n = s.fields[key]["length"]
    attrs = s.fields[key]["element"].get("fields", {})
    if (
        len(attrs) != 2
        or s.output.get("length") != n
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(n)[1] < 3
    ):
        return []
    i = next((k for k, v in attrs.items() if v["type"] in ("int", "int64")), None)
    c = next((k for k, v in attrs.items() if v["type"] == "char"), None)
    if not i or not c:
        return []
    stream = Stream(n, key, i, c, attrs[c]["alphabet"], s.output["modulus"])
    words = [k for k, t in s.fields.items() if t["type"] == "string"]
    if len(s.fields) == 4 and len(words) == 1:
        return infer_point(s, oracle, seed, log, stream, words[0])
    if len(s.fields) == 3 and not words:
        return infer_factors(s, oracle, seed, log, stream)
    return []


@dataclass(frozen=True)
class PointProduct:
    stream: Stream
    series: VectorSeries

    def describe(self):
        return {
            "topology": "updates",
            "operator": "point product",
            "series": self.series.describe(),
            "stream": asdict(self.stream),
        }

    def evaluate(self, x):
        letters = self.series.letters
        return [
            self.series.predict(tuple(letters.alphabet.index(c) for c in w))[0]
            for w in self.stream.after(x, letters.tag)
        ]

    def plans(self, s):
        n = s.fields[self.series.letters.length]["max"]
        q = s.fields[self.stream.length]["max"]
        rank = len(self.series.output)
        if max(n, q) >= 1 << 28:
            return
        h = (n - 1).bit_length()
        cells = (2 * (1 << h) + n) * rank * rank
        yield Plan(
            "word-updates",
            "O((N+Q log N) D³)",
            3 * ((1 << h) + q * h) * rank**3 + q * (4 * rank * rank + 12),
            cells,
            s.input_bytes() + 4 * cells + 16 * q + 65536,
            "modint",
            ("point replacement", "each output depends only on the updated word"),
        )

    def cpp(self, plan):
        stream = self.stream
        m = self.series
        d = len(m.output)

        def constant(v):
            return str(v if v <= m.mod // 2 else v - m.mod)

        def table_cpp(mat):
            return ", ".join("{" + ", ".join(map(constant, row)) + "}" for row in mat)

        mats = ",\n".join("{" + table_cpp(mat) + "}" for mat in m.matrices)
        terminal = ", ".join(constant(r[0]) for r in m.output)
        if m.depth:
            update = f"""if(i<{m.depth})head[i]=c;
                        else tree.set(i-{m.depth},letter(c));
                        int first=0;
                        for(char a:head)first=first*{len(m.matrices)}+id(a);"""
            init = f"string head=x.{m.letters.tag}.substr(0,{m.depth});"
        else:
            init = ""
            update = "tree.set(i,letter(c));constexpr int first=0;"
        return f"""#include <atcoder/modint>
        #include <atcoder/segtree>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{stream.mod}>;
            constexpr int d={d};
            using Matrix=array<array<Mint,d>,d>;
            static constexpr int M[][d][d]={{
                {mats}
            }};
            static constexpr int start[][d]={{ {table_cpp(m.initial)} }};
            static constexpr int finish[d]={{ {terminal} }};
            auto id=[](char c){{return int(string_view({json.dumps(m.letters.alphabet)}).find(c));}};
            auto letter=[&](char c){{
                Matrix a;
                int index=id(c);
                for(int i=0;i<d;++i)for(int j=0;j<d;++j)a[i][j]=M[index][i][j];
                return a;
            }};
            // 左の区間を先に読む順で遷移を合成する。
            auto op=[](Matrix a,Matrix b){{
                Matrix r{{}};
                for(int i=0;i<d;++i)for(int k=0;k<d;++k)for(int j=0;j<d;++j)r[i][j]+=a[i][k]*b[k][j];
                return r;
            }};
            auto identity=[](){{
                Matrix a{{}};
                for(int i=0;i<d;++i)a[i][i]=1;
                return a;
            }};
            {init}
            vector<Matrix> a;
            a.reserve(x.{m.letters.length});
            for(int i={m.depth};i<x.{m.letters.length};++i)a.push_back(letter(x.{m.letters.tag}[i]));
            atcoder::segtree<Matrix,op,identity> tree(a);
            Answer ans;
            for(auto event:x.{stream.field}){{
                // 変更した位置だけを更新し、全体の積に初期値と終端の重みを掛ける。
                int i=event.{stream.number}-1;
                char c=event.{stream.letter};
                {update}
                auto all=tree.all_prod();
                Mint value=0;
                for(int p=0;p<d;++p)for(int j=0;j<d;++j)value+=Mint(start[first][p])*all[p][j]*finish[j];
                ans.push_back(value.val());
            }}
            return ans;
        }}"""


def infer_point(s, oracle, seed, log, stream, word):
    spec = s.fields[word]
    n = spec["length"]
    path = stream.field + "[*]." + stream.number
    if (
        n == stream.length
        or spec.get("offset")
        or not 2 <= len(stream.alphabet) <= 8
        or set(spec["alphabet"]) != set(stream.alphabet)
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 24
        or s.columns[path.replace("*", "$i")]["min"] != 1
        or s.domain.constraints != [{"kind": "bound", "left": path, "right": n}]
    ):
        return []
    letters = Letters(n, (), word, stream.alphabet)
    data = {}
    rng = Random(seed ^ 0x431D)

    def record(x, ys):
        for text, y in zip(stream.after(x, word), ys, strict=True):
            w = tuple(letters.alphabet.index(c) for c in text)
            if data.setdefault(w, (y,)) != (y,):
                raise Unsupported("same string, different answer")

    def query(w):
        if w not in data:
            # A no-op makes the original word observable. Walk through
            # unobserved one-letter neighbours in the same oracle call.
            text = "".join(letters.alphabet[i] for i in w)
            edits = [(1, text[0])]
            path = {w}
            p = w
            for _ in range(min(7, s.small_bounds(stream.length)[1] - 1)):
                neighbours = []
                for i in range(len(w)):
                    for a, c in enumerate(letters.alphabet):
                        v = p[:i] + (a,) + p[i + 1 :]
                        if v not in path and v not in data:
                            neighbours.append((v, (i + 1, c)))
                if not neighbours:
                    break
                p, change = rng.choice(neighbours)
                edits.append(change)
                path.add(p)
            obj = {n: len(w), word: text, **stream.rows(edits)}
            if not valid(s, obj):
                raise Unsupported("no legal replacement")
            record(obj, oracle.ask(obj))
        return data[w]

    try:
        for x, y in observations(s, oracle):
            record(x, y)
        pool = reconstruct(letters, seed, 1, s.small_bounds(n)[1], stream.mod, 1, query, lambda: tuple(data))
    except Unsupported:
        return []
    models = consistent(s, oracle, [PointProduct(stream, m) for m in pool])
    if models:
        log("update-series", words=len(data), rank=len(models[0].series.output))
    return models


@dataclass(frozen=True)
class FactorProduct:
    """A multiset contributes one copy of P(z^v) or its reciprocal per member."""

    stream: Stream
    target: str
    increment: str
    terms: tuple
    reciprocal: bool

    def describe(self):
        return {"topology": "updates", "operator": "product coefficient", **asdict(self)}

    def evaluate(self, x):
        # Rebuild from the active multiset independently at every prefix.
        # Deletions do not use the triangular division emitted below.
        from scalar_sequence import reciprocal

        bound = x[self.target]
        mod = self.stream.mod
        active = []
        out = []
        for v, c in self.stream.operations(x):
            if c == self.increment:
                active.append(v)
            else:
                active.remove(v)
            row = {0: 1}
            for width in active:
                if width > bound:
                    continue
                factor = self.terms
                if self.reciprocal:
                    factor = reciprocal(list(factor) + [0] * max(0, bound // width - len(factor)), False, mod)
                after = dict(row)
                for j, y in row.items():
                    for d, weight in enumerate(factor, 1):
                        k = j + width * d
                        if k > bound:
                            break
                        after[k] = (after.get(k, 0) + weight * y) % mod
                row = after
            out.append(row.get(bound, 0))
        return out

    def plans(self, s):
        q = s.fields[self.stream.length]["max"]
        bound = s.fields[self.target]["max"]
        high = s.fields[self.stream.field]["element"]["fields"][self.stream.number]["max"]
        if max(q, bound) >= 1 << 29 or high * len(self.terms) >= 1 << 60:
            return
        yield Plan(
            "coefficient-updates",
            "O(Q K deg P)",
            q * (bound + 1) * (2 + 3 * len(self.terms)),
            bound + q + 1,
            65536 + s.input_bytes() + 4 * (bound + 1) + 16 * q,
            "modint",
            ("unit constant term", "independent factors"),
        )

    def cpp(self, plan):
        from contract import cpp_char

        stream = self.stream
        coef = ", ".join(map(str, self.terms))
        op = "!=" if self.reciprocal else "=="
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{stream.mod}>;
            constexpr int weight[]={{{coef}}};
            int k=x.{self.target};
            vector<Mint> dp(k+1);
            dp[0]=1;
            Answer ans;
            for(auto event:x.{stream.field}){{
                long long v=event.{stream.number};
                if(event.{stream.letter}{op}{cpp_char(self.increment)}){{
                    // 因子を掛けるときは、更新前の係数を参照するため高次から計算する。
                    for(int i=k;i>=v;--i)
                        for(int d=1;d<=ssize(weight)&&d*v<=i;++d)dp[i]+=dp[i-d*v]*weight[d-1];
                }}else{{
                    // 定数項が 1 なので、商の係数は低次から順に決まる。
                    if(v<=k)for(int i=v;i<=k;++i)
                        for(int d=1;d<=ssize(weight)&&d*v<=i;++d)dp[i]-=dp[i-d*v]*weight[d-1];
                }}
                ans.push_back(dp[k].val());
            }}
            return ans;
        }}"""

    def holdouts(self, s, seed):
        rng = Random(seed)
        st = self.stream
        maximum = s.small_bounds(st.field + "[$i]." + st.number)[1]
        remove = next(c for c in st.alphabet if c != self.increment)
        for i in range(18):
            k = rng.randint(1, s.small_bounds(self.target)[1])
            ops = []
            live = []
            for j in range(rng.randint(3, min(12, s.small_bounds(st.length)[1]))):
                if live and j % 3 == 2:
                    ops.append((live.pop(rng.randrange(len(live))), remove))
                else:
                    v = min(maximum, rng.choice((1, k, max(1, k - sum(live)), rng.randint(1, k))))
                    ops.append((v, self.increment))
                    live.append(v)
            yield {self.target: k, **st.rows(ops)}


def infer_factors(s, oracle, seed, log, stream):
    from identify import identify
    from scalar_sequence import reciprocal

    if len(s.domain.constraints) != 1 or len(stream.alphabet) != 2:
        return []
    rule = s.domain.constraints[0]
    if rule["kind"] != "balance" or rule["array"] != stream.field:
        return []
    target = next(iter(s.fields.keys() - {stream.length, stream.field}))
    if s.fields[target]["type"] not in ("int", "int64") or s.fields[target]["min"] < 1:
        return []
    item = stream.field + "[$i]." + stream.number
    lo, hi = s.small_bounds(target)
    if (
        lo != 1
        or not 4 <= hi <= 128
        or s.fields[stream.field]["element"]["fields"][stream.number]["min"] != 1
        or s.small_bounds(item)[0] != 1
        or s.small_bounds(item)[1] < 2
        or s.small_bounds(stream.length)[1] > 24
    ):
        return []
    # At weight one, scanning the target reveals the factor directly.
    # Two copies and a removal check the normalization and cancellation.
    add, remove = rule["add"], rule["remove"]
    row = [1]
    edits = stream.rows([(1, add), (1, add), (1, remove)])
    for i in range(1, min(hi, 10) + 1):
        a, b, c = oracle.ask({target: i, **edits})
        row.append(a)
        if a != c or b != sum(row[j] * row[i - j] for j in range(i + 1)) % stream.mod:
            return []
    if not any(row[1:]):
        return []
    models = []
    for inv, terms in enumerate((row[1:], reciprocal(row[1:], False, stream.mod))):
        while terms and terms[-1] == 0:
            terms.pop()
        if 1 <= len(terms) <= (len(row) - 1) // 2:
            models.append(FactorProduct(stream, target, add, tuple(terms), bool(inv)))
    if not models:
        return []
    return identify(s, oracle, models, models[0].holdouts(s, seed ^ 0x7229), log)


@dataclass(frozen=True)
class Ring:
    size: str
    stream: Stream
    start: tuple
    fare: tuple
    blocking: bool

    def describe(self):
        return {"topology": "stream", "operator": "pair-rotation", **asdict(self)}

    def evaluate(self, x):
        # Small interpreter permits arbitrary motion of either coordinate.
        from heapq import heappop, heappush

        n = x[self.size]
        states = {tuple(i % n for i in self.start): 0}
        for p, c in self.stream.operations(x):
            todo = []
            for state, z in states.items():
                heappush(todo, (z, state))
            while todo:
                z, pair = heappop(todo)
                if states[pair] != z:
                    continue
                for i in range(2):
                    for d in (-1, 1):
                        t = list(pair)
                        t[i] = (t[i] + d) % n
                        if self.blocking and t[0] == t[1]:
                            continue
                        t = tuple(t)
                        cost = z + self.fare[i]
                        if states.get(t, cost + 1) > cost:
                            states[t] = cost
                            heappush(todo, (cost, t))
            states = {q: z for q, z in states.items() if q[self.stream.alphabet.index(c)] == p - 1}
        return min(states.values())

    def bounded_evaluate(self, x):
        if x[self.size] <= 14 and x[self.stream.length] <= 30:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        q = s.fields[self.stream.length]["max"]
        if n * q * sum(self.fare) >= 1 << (30 if s.kind == "int" else 59):
            return
        yield Plan(
            "pair-rotation",
            "O(N Q)",
            30 * n * q,
            2 * n,
            s.input_bytes() + 32 * n + 65536,
            "int64",
            ("two moving positions", "positive movement cost per step", "unnecessary moves can be deferred"),
        )

    def cpp(self, plan):
        u, v = self.start
        a, b = self.fare
        t = self.stream
        return f"""
        Answer solve(const Input& x){{
            constexpr long long inf=1LL<<60,unit[]={{{a},{b}}};
            int n=x.{self.size},fixed=0,pos=(n+({u}))%n;
            vector<long long> dp(n,inf),next(n);
            dp[(n+({v}))%n]=0;
            for(auto e:x.{t.field}){{
                int who=e.{t.letter}=={ord(t.alphabet[1])},to=e.{t.number}-1;
                fill(next.begin(),next.end(),inf);
                // 直前に指定された位置は確定している。もう一方の位置だけを状態にする。
                for(int j=0;j<n;++j)if(dp[j]!=inf){{
                    int a=who==fixed?pos:j,b=who==fixed?j:pos;
                    for(int dir:{{-1,1}}){{
                        int d=(dir*(to-a)+n)%n,gap=(dir*(b-a)+n)%n;
                        // 経路上で重なるときだけ、もう一方を目的地の一つ先まで動かす。
                        int extra={"max(0,d-gap+1)" if self.blocking else "0"};
                        int k=(b+dir*extra+n)%n;
                        next[k]=min(next[k],dp[j]+d*unit[who]+extra*unit[1-who]);
                    }}
                }}
                dp.swap(next); fixed=who; pos=to;
            }}
            return *min_element(dp.begin(),dp.end());
        }}"""


def infer_ring(s, oracle, seed, log):
    from identify import identify

    if (
        s.kind not in ("int", "int64")
        or s.shifted
        or s.domain.cases
        or s.missing is not None
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or len(s.domain.constraints) != 1
    ):
        return []
    (q,) = s.lengths
    arr = [k for k, v in s.fields.items() if v["type"] == "array"]
    if len(arr) != 1:
        return []
    (key,) = arr
    (n,) = s.fields.keys() - {q, key}
    attrs = s.fields[key]["element"].get("fields", {})
    c = next((k for k, f in attrs.items() if f["type"] == "char"), None)
    i = next((k for k, f in attrs.items() if f["type"] == "int"), None)
    if (
        len(attrs) != 2
        or not c
        or not i
        or len(attrs[c]["alphabet"]) != 2
        or attrs[i]["min"] != 1
        or s.fields[n]["type"] != "int"
        or s.fields[n]["min"] < 3
        or s.small_bounds(n)[0] > 5
        or not 6 <= s.small_bounds(n)[1] <= 14
        or s.small_bounds(q)[0] != 1
        or not 3 <= s.small_bounds(q)[1] <= 20
        or s.domain.constraints != [{"kind": "bound", "left": f"{key}[*].{i}", "right": n}]
        or s.small_bounds(f"{key}[$i].{i}")[0] != 1
        or s.small_bounds(f"{key}[$i].{i}")[1] < 6
    ):
        return []
    stream = Stream(q, key, i, c, attrs[c]["alphabet"], 0)

    def point(size, ops):
        return {n: size, **stream.rows(ops)}

    start = []
    fare = []
    for letter in stream.alphabet:
        row = [oracle.ask(point(5, [(i, letter)])) for i in range(1, 6)]
        if row.count(0) != 1 or min(row) < 0:
            return []
        u = row.index(0)
        if u > 2:
            u -= 5
        start.append(u)
        fare.append(min(v for v in row if v))
    if max(fare) > 10**6 or any((start[0] - start[1]) % i == 0 for i in range(s.fields[n]["min"], 7)):
        return []
    rng = Random(seed)
    tests = [
        point(6, [(rng.randint(1, 6), rng.choice(stream.alphabet)) for j in range(1 + i % 3)])
        for i in range(30)
    ]
    return identify(
        s, oracle, [Ring(n, stream, tuple(start), tuple(fare), mode) for mode in (False, True)], tests, log
    )
