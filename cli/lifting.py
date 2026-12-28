"""Small-domain state lifts. Every proposal is checked against the aggregate oracle."""

import random
from dataclasses import asdict, dataclass, replace
from itertools import pairwise, product

from choices import challenges, columns, ref
from history import matches_observations
from identify import identify
from indexed import Column, Plan
from residual import Control, Unobservable, Unsupported, discover


@dataclass(frozen=True)
class Boundary:
    field: str
    height: str
    rows: tuple[str, ...]
    machine: Control
    discovery: dict

    def describe(self):
        return {
            "topology": "grid",
            "learner": "boundary",
            "finite_states": len(self.machine.edges),
            **asdict(self),
        }

    def plans(self, schema):
        n = schema.fields[self.height]["max"]
        size = len(self.rows)
        cells = size * len(self.machine.edges)
        yield Plan(
            "row-automaton",
            "O(H W alphabet^W)",
            n * size * len(self.rows[0]),
            cells,
            8 * cells + size * (32 + len(self.rows[0])),
        )

    def evaluate(self, x):
        return int(self.machine.predict(tuple(self.rows.index(r) for r in x[self.field])) is not None)

    def cpp(self, plan):
        import json

        rows = ", ".join(json.dumps(row) for row in self.rows)
        table = ", ".join(
            "{" + ", ".join(str(e[0]) if e else "-1" for e in line) + "}" for line in self.machine.edges
        )
        accept = ", ".join(str(int(v is not None)) for v in self.machine.final)
        return f"""Answer solve(const Input& x){{
            // 一行を処理した後に必要な境界の情報だけを残す。
            constexpr string_view rows[]={{{rows}}};
            constexpr int to[][{len(self.rows)}]={{{table}}};
            constexpr bool accept[]={{{accept}}};
            int state=0;
            for(const auto& row:x.{self.field}){{
                auto id=find(begin(rows),end(rows),row)-begin(rows);
                state=to[state][id];
                if(state<0)return false;
            }}
            return accept[state];
        }}"""


@dataclass(frozen=True)
class LocalEdits:
    field: str
    height: str
    width: str
    symbol: str
    allowed: int
    cost: int

    def describe(self):
        return {"topology": "grid", "operator": "local-edits", **asdict(self)}

    def evaluate(self, x):
        # Keep whole rows in the reference semantics. The compiled sweep uses
        # the last W+1 cells instead and updates one cell at a time.
        w = x[self.width]
        dp = {}
        for row in x[self.field]:
            bits = int("".join(str(int(c == self.symbol)) for c in row), 2)
            nxt = {}
            for v in range(1 << w):
                price = (bits ^ v).bit_count() * self.cost
                if not dp:
                    nxt[v] = price
                    continue
                for u, value in dp.items():
                    if all(self.allowed >> ((u >> i & 3) * 4 + (v >> i & 3)) & 1 for i in range(w - 1)):
                        nxt[v] = min(nxt.get(v, value + price), value + price)
            if not nxt:
                return -1
            dp = nxt
        return min(dp.values())

    def plans(self, schema):
        h, w = (schema.fields[k]["max"] for k in (self.height, self.width))
        if w > 22 or h * w * self.cost >= 2**30 or not min(h, w):
            return
        size = 2 << w
        yield Plan("cell-frontier", "O(H W 2^W)", 2 * size * h * w, 2 * size, 8 * size, "int32")

    def cpp(self, plan):
        symbol = repr(self.symbol) if self.symbol != "'" else r"'\''"
        return f"""Answer solve(const Input& x){{
            const int w=x.{self.width}, states=2<<w,inf=1<<30;
            constexpr unsigned allowed={self.allowed};
            vector<int> dp(states,inf),next(states);
            dp[0]=0;
            // 直前の w+1 マスを保持し、右下のマスを決めた時点で局所条件を調べる。
            for(int i=0;i<x.{self.height};++i)for(int j=0;j<w;++j){{
                fill(next.begin(),next.end(),inf);
                for(int s=0;s<states;++s)if(dp[s]!=inf)for(int b=0;b<2;++b){{
                    int pattern=(s>>(w-1))*4+(s&1)*2+b;
                    if(i && j && !(allowed>>pattern&1))continue;
                    int t=(s*2+b)&(states-1);
                    int cost=(b!=(x.{self.field}[i][j]=={symbol}))*{self.cost};
                    next[t]=min(next[t],dp[s]+cost);
                }}
                dp.swap(next);
            }}
            int best=*min_element(dp.begin(),dp.end());
            return best==inf?-1:best;
        }}"""


def infer_local_edits(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or len(schema.fields) != 3 or schema.domain.constraints:
        return []
    for field, s in schema.fields.items():
        if s["type"] != "array" or s["element"]["type"] != "string":
            continue
        h, w = s["length"], s["element"]["length"]
        chars = s["element"]["alphabet"]
        if h == w or len(set(chars)) != 2 or len(chars) != 2 or s["element"].get("offset"):
            continue
        if any(
            not (1 <= schema.small_bounds(k)[0] <= 2 < schema.small_bounds(k)[1] <= 6)
            or schema.fields[k]["min"] < 1
            for k in (h, w)
        ):
            continue
        scores = [oracle.ask({field: [a + b, c + d], h: 2, w: 2}) for a, b, c, d in product(chars, repeat=4)]
        if 0 not in scores or min(scores) < 0 or not max(scores):
            continue
        allowed = sum(1 << i for i, v in enumerate(scores) if not v)
        model = LocalEdits(field, h, w, chars[1], allowed, min(v for v in scores if v))
        rng = random.Random(seed ^ 0x573)
        return identify(
            schema, oracle, [model], (schema.draw(rng, i, size=3 + i % 4) for i in range(12)), log
        )
    return []


def grids(schema):
    if schema.kind != "bool" or len(schema.fields) != 3:
        return
    for field, s in schema.fields.items():
        if s["type"] != "array" or s["element"]["type"] != "string":
            continue
        h, w = s["length"], s["element"]["length"]
        width = schema.fields[w]["max"]
        chars = s["element"]["alphabet"]
        if schema.fields[w]["min"] == width and 0 < width <= 8 and 1 < len(chars) ** width <= 8 and h != w:
            yield field, h, w, tuple("".join(r) for r in product(dict.fromkeys(chars), repeat=width))


def infer_boundary(schema, oracle, samples, seed, log):
    for field, h, w, rows in grids(schema):
        lo, hi = schema.small_bounds(h)
        if lo > 1 or hi < 3:
            continue

        def query(word, field=field, h=h, w=w, rows=rows, lo=lo, hi=hi):
            if not word and lo:
                return None
            if len(word) > hi:
                raise Unobservable("grid height")
            obj = {field: [rows[i] for i in word], h: len(word), w: len(rows[0])}
            return 0 if oracle.ask(obj) else None

        def check(machine, ask, rows=rows, field=field):
            for obj, y in samples:
                word = tuple(rows.index(r) for r in obj[field])
                if (machine.predict(word) is not None) != bool(y):
                    return word
            return None

        try:
            m, info = discover(query, tuple(challenges(len(rows), hi, seed)), check, arity=len(rows))
            model = Boundary(field, h, rows, m, info)
            if matches_observations(schema, model, oracle):
                return [model]
        except Unsupported as e:
            log("boundary", reason=str(e))
    return []


def compare(a, b):
    return 1 + (a > b) - (a < b)


@dataclass(frozen=True)
class PairSummary:
    key: Column
    length: str
    update: str
    mask: int

    def describe(self):
        return {
            "topology": "scan",
            "learner": "pair-summary",
            "relations": "3*cmp(new,left)+cmp(new,right)",
            **asdict(self),
        }

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        d = self.key.maximum - self.key.minimum + 1
        if d < 2**15 and n < 2**31:
            yield Plan("paired-register", "O(N D²)", n * d * d * 3, 2 * d * d, 8 * d * d)

    def evaluate(self, x):
        dp = {}
        for v in x[self.key.array]:
            nxt = dp.copy()
            nxt[v, v] = max(nxt.get((v, v), 0), 1)
            for (a, b), length in dp.items():
                if (self.mask >> (compare(v, a) * 3 + compare(v, b))) & 1:
                    t = (min(a, v), max(b, v)) if self.update == "extrema" else (b, v)
                    nxt[t] = max(nxt.get(t, 0), length + 1)
            dp = nxt
        return max(dp.values(), default=0)

    def cpp(self, plan):
        target = "min(a,v)*d+max(b,v)" if self.update == "extrema" else "b*d+v"
        return f"""Answer solve(const Input& x){{
            // 値を二つ保持し、新しい値との比較結果から選べるかを判定する。
            constexpr int d={self.key.maximum - self.key.minimum + 1},guard={self.mask};
            vector<int> dp(d*d);
            auto cmp=[](int v,int a){{return 1+(v>a)-(v<a);}};
            for(auto raw:x.{self.key.array}){{
                int v=raw-({self.key.minimum}LL);
                auto next=dp;
                next[v*d+v]=max(next[v*d+v],1);
                for(int a=0;a<d;++a)for(int b=0;b<d;++b){{
                    int value=dp[a*d+b];
                    if(!value||!(guard>>(cmp(v,a)*3+cmp(v,b))&1))continue;
                    auto& t=next[{target}];t=max(t,value+1);
                }}
                dp.swap(next);
            }}
            return *max_element(dp.begin(),dp.end());
        }}"""


def infer_pairs(schema, oracle):
    cols = columns(schema)
    if len(cols) != 1 or cols[0].attr or len(schema.fields) != 2 or schema.kind not in ("int", "int64"):
        return []
    key = cols[0]
    n = next(iter(schema.lengths))
    lo, hi = schema.small_bounds(ref(key))
    if schema.small_bounds(n)[0] > 1 or schema.small_bounds(n)[1] < 3 or hi - lo < 2 or hi - lo > 128:
        return []
    vals = range(lo, lo + 3)
    if any(oracle.ask({n: 1, key.array: [v]}) != 1 for v in vals):
        return []
    # Three ranks realize every order type of a pair and an incoming value.
    # Only learn guards for prefixes that are themselves fully selectable.
    traces = []
    for k in (2, 3):
        for xs in product(vals, repeat=k):
            y = oracle.ask({n: k, key.array: list(xs)})
            if not 1 <= y <= k:
                return []
            if k == 2 or oracle.ask({n: 2, key.array: list(xs[:2])}) == 2:
                traces.append((xs[0], xs[-2], xs[-1], y == k))
    for update in ("extrema", "shift"):
        table = {}
        for a, b, v, allowed in traces:
            if update == "extrema":
                a, b = sorted((a, b))
            kind = 3 * compare(v, a) + compare(v, b)
            if table.setdefault(kind, allowed) != allowed:
                break
        else:
            model = PairSummary(key, n, update, sum(1 << k for k, v in table.items() if v))
            if matches_observations(schema, model, oracle):
                return [model]
    return []


@dataclass(frozen=True)
class Preprocess:
    base: object
    ops: tuple[str, ...]

    def describe(self):
        return {"topology": "compose", "preprocessing": self.ops, "body": self.base.describe()}

    def evaluate(self, obj):
        xs = obj[self.base.field]
        for op in self.ops:
            if op == "sort":
                xs = sorted(xs)
            elif op == "reverse":
                xs = xs[::-1]
            else:
                xs = [0] + [abs(b - a) for a, b in pairwise(xs)]
        return self.base.evaluate({**obj, self.base.field: xs})

    def plans(self, schema):
        n = schema.fields[self.base.length]["max"]
        k = schema.fields[self.base.field]["element"]
        if "delta" in self.ops and (
            k["min"] < 0 or k["max"] > 2**31 - 1 or self.base.topology == "path" and k["min"] > 0
        ):
            return
        steps = sum(n * n.bit_length() if op == "sort" else n for op in self.ops)
        for plan in self.base.plans(schema):
            yield replace(
                plan,
                operations=plan.operations + steps,
                peak_bytes=plan.peak_bytes + 8 * n,
                live_cells=plan.live_cells + n,
                symbolic_operations=plan.symbolic_operations + " + O(N log(N+1))",
            )

    def cpp(self, plan):
        prologue = (
            "auto a=x." + self.base.field + ";\n// 入力を変換してから同じ区間・経路の更新を適用する。\n"
        )
        for op in self.ops:
            prologue += {
                "sort": "sort(a.begin(),a.end());",
                "reverse": "reverse(a.begin(),a.end());",
                "delta": "for(int j=int(a.size())-1;j>0;--j)a[j]=abs(a[j]-a[j-1]);a[0]=0;",
            }[op]
        return self.base.cpp(plan).replace("const auto& a=x." + self.base.field + ";", prologue)


def transforms(schema, models):
    from folds import SequenceFold

    for m in models:
        if not isinstance(m, SequenceFold) or m.window not in (0, 1, 2) or m.fee:
            continue
        if schema.small_bounds(m.length)[1] > 16:
            continue
        for ops in (("sort",), ("reverse",), ("delta",), ("sort", "delta")):
            candidate = Preprocess(m, ops)
            if any(candidate.plans(schema)):
                yield candidate


@dataclass(frozen=True)
class Crossing:
    width: str
    height: str
    mod: int
    start_side: bool
    end: str
    diagonal: bool
    max_width: int

    def describe(self):
        return dict(topology="connectivity", **asdict(self))

    def evaluate(self, x):
        # Flood-fill whole boards, independently of the frontier partition.
        w, h = x[self.width], x[self.height]
        side = (1 << w) - 1
        top = side if self.start_side else 1
        bottom = {"side": side, "near": 1, "far": 1 << (w - 1)}[self.end] << ((h - 1) * w)
        left = ((1 << (w * h)) - 1) // side
        right = left << (w - 1)
        ans = 0
        for mask in range(1 << (w * h)):
            reach = mask & top
            while reach and not reach & bottom:
                row = reach | ((reach & ~left) >> 1) | ((reach & ~right) << 1)
                prev = row if self.diagonal else reach
                more = mask & (row | (prev << w) | (prev >> w))
                if more == reach:
                    break
                reach = more
            ans += bool(reach & bottom)
        return ans % self.mod

    def plans(self, schema):
        from math import comb

        w, h = (schema.fields[k]["max"] for k in (self.width, self.height))
        # A run is one component. Partition the runs and mark one block.
        partitions = [1]
        for i in range((w + 1) // 2):
            partitions.append(sum(comb(i, j) * partitions[j] for j in range(i + 1)))
        states = sum(
            comb(w + 1, 2 * r) * sum(comb(r, i) * partitions[r - i] for i in range(1, r + 1))
            for r in range(1, len(partitions))
        )
        yield Plan(
            "connectivity-frontier",
            "O(H × states × 2^W × W log states)",
            h * (states + 1) * (1 << w) * (w + states.bit_length()),
            states,
            512 * states + 4096,
        )

    def cpp(self, plan):
        init = "true" if self.start_side else "j==0"
        terminal = {"near": "s[0]==0", "far": "s[w-1]==0", "side": "true"}[self.end]
        radius = int(self.diagonal)
        return f"""#include <atcoder/dsu>
        Answer solve(const Input& x){{
            int w=x.{self.width}, h=x.{self.height};
            // -1 は空き、0 は出発点に到達可能、それ以外は各成分の左端で区別する。
            using Row=array<int,{self.max_width}>;
            map<Row,long long> dp;
            Row empty;
            empty.fill(-1);
            dp[empty]=1;
            for(int i=0;i<h;++i){{
                map<Row,long long> next;
                for(const auto& [s,count]:dp)for(int mask=1;mask<(1<<w);++mask){{
                    atcoder::dsu g(2*w+1);
                    for(int j=0;j<w;++j)if(mask>>j&1){{
                        int v=w+j+1;
                        if(i==0 && ({init}))g.merge(0,v);
                        if(j && (mask>>(j-1)&1))g.merge(v,v-1);
                        for(int t=max(0,j-{radius});t<=min(w-1,j+{radius});++t)
                            if(s[t]>=0)g.merge(v,s[t]);
                    }}
                    // 前の行を忘れ、次の行から区別できる連結関係だけを残す。
                    Row row=empty;
                    int id[2*tuple_size_v<Row>+1]{{}};
                    bool alive=false;
                    for(int j=0;j<w;++j)if(mask>>j&1){{
                        int u=g.leader(w+j+1);
                        if(u==g.leader(0)){{row[j]=0;alive=true;}}
                        else{{if(!id[u])id[u]=j+1; row[j]=id[u];}}
                    }}
                    if(alive){{auto& v=next[row];v=(v+count)%{self.mod};}}
                }}
                dp.swap(next);
            }}
            long long ans=0;
            for(const auto& [s,count]:dp)if({terminal})ans=(ans+count)%{self.mod};
            return ans;
        }}"""


def infer_crossing(s, oracle, log):
    if (
        s.kind != "modular"
        or len(s.fields) != 2
        or s.domain.constraints
        or any(v["type"] != "int" or v["min"] < 1 for v in s.fields.values())
    ):
        return []
    w, h = sorted(s.fields, key=lambda k: s.fields[k]["max"])
    a, b = s.small_bounds(w)
    c, d = s.small_bounds(h)
    if s.fields[w]["max"] > 8 or b * d > 18 or b - a < 2 or d - c < 2 or s.fields[h]["max"] >= 2**31:
        return []
    models = [
        Crossing(w, h, s.output["modulus"], side, end, diag, s.fields[w]["max"])
        for side, end in ((False, "far"), (False, "near"), (False, "side"), (True, "side"))
        for diag in (False, True)
    ]
    for i, j in ((a, c), (a + 1, c), (a, c + 1), (a + 1, c + 1)):
        obj = {w: i, h: j}
        y = oracle.ask(obj)
        models = [m for m in models if m.evaluate(obj) == y]
        if not models:
            return []
    if len(models) == 1 and matches_observations(s, models[0], oracle):
        log("frontier", width=w)
        return models
    return []


@dataclass(frozen=True)
class CostDistribution:
    """Superpose independently resolved letters after recovering the cost of one word."""

    word: str
    bound: str
    alphabet: str
    wildcard: str
    machine: Control
    discovery: dict
    mod: int

    def describe(self):
        return {"topology": "scan", "operator": "cost-distribution", **asdict(self)}

    def evaluate(self, x):
        m = self.machine
        limit = x[self.bound]
        dp = {(0, m.initial): 1}
        for c in x[self.word]:
            choices = range(len(self.alphabet)) if c == self.wildcard else (self.alphabet.index(c),)
            nxt = {}
            for (i, k), ways in dp.items():
                for a in choices:
                    j, d = m.edges[i][a]
                    if k + d <= limit:
                        nxt[j, k + d] = (nxt.get((j, k + d), 0) + ways) % self.mod
            dp = nxt
        return sum(v for (i, k), v in dp.items() if k + m.final[i] <= limit) % self.mod

    def plans(self, s):
        n = s.fields[s.fields[self.word]["length"]]["max"]
        k = s.fields[self.bound]["max"]
        if k >= 1 << 29 or n >= 1 << 31:
            return
        cells = (k + 1) * len(self.machine.edges)
        yield Plan(
            "cost-distribution",
            "O(N K states alphabet)",
            n * cells * (2 * len(self.alphabet) + 2),
            2 * cells,
            s.input_bytes() + 8 * cells + 65536,
            "modint",
        )

    def cpp(self, plan):
        import json

        m = self.machine
        table = ",\n".join(
            "{" + ", ".join("{" + str(j) + ", " + str(d) + "}" for j, d in row) + "}" for row in m.edges
        )
        last = ", ".join(map(str, m.final))
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int states={len(m.edges)};
            constexpr string_view letters={json.dumps(self.alphabet + self.wildcard)};
            constexpr pair<int,int> edge[states][{len(self.alphabet)}]={{
                {table}
            }};
            constexpr int finish[]={{{last}}};
            int k=x.{self.bound};
            if(k<{m.initial})return 0;
            vector<vector<Mint>> dp(states,vector<Mint>(k+1)),next=dp;
            dp[0][{m.initial}]=1;
            // 文字が未確定なら、選べる文字ごとにコストの分布を足す。
            for(char c:x.{self.word}){{
                int a=letters.find(c);
                for(auto& row:next)fill(row.begin(),row.end(),0);
                for(int i=0;i<states;++i){{
                    for(int b=0;b<{len(self.alphabet)};++b){{
                        if(a!={len(self.alphabet)} && a!=b)continue;
                        auto [j,d]=edge[i][b];
                        for(int t=d;t<=k;++t)next[j][t]+=dp[i][t-d];
                    }}
                }}
                dp.swap(next);
            }}
            // 終端のコストを加えても上限を超えない場合を数える。
            Mint ans=0;
            for(int i=0;i<states;++i)
                for(int t=0;t<=k-finish[i];++t)ans+=dp[i][t];
            return ans.val();
        }}"""


def infer_distribution(s, oracle, seed, log):
    if (
        s.kind != "modular"
        or len(s.fields) != 3
        or s.domain.cases
        or s.exponential
        or not 3 <= s.output.get("modulus", 0) < 1 << 31
    ):
        return []
    strings = [k for k, f in s.fields.items() if f["type"] == "string"]
    if len(strings) != 1:
        return []
    word = strings[0]
    desc = s.fields[word]
    n = desc["length"]
    bound = next(k for k in s.fields if k not in (word, n))
    off = desc.get("offset", 0)
    if (
        s.fields[bound]["type"] not in ("int", "int64")
        or desc.get("spaced")
        or any(t["kind"] != "bound" or t["left"] != bound or t["right"] != n for t in s.domain.constraints)
    ):
        return []
    low, high = s.small_bounds(n)
    lo, hi = s.small_bounds(bound)
    chars = desc["alphabet"]
    if (
        low + off != 1
        or low != s.fields[n]["min"]
        or high + off < 4
        or not 3 <= len(chars) <= 7
        or not 0 <= lo == s.fields[bound]["min"] < hi < 1 << 28
    ):
        return []

    def upper(w):
        return s.domain.bounds.upper(bound, {n: len(w) - off}, hi)

    def obj(w, k):
        return {n: len(w) - off, word: w, bound: k}

    # A single substitution must be the sum of the disjoint alternatives.
    single = {c: oracle.ask(obj(c, upper(c))) for c in chars}
    wildcard = [c for c, v in single.items() if v == len(chars) - 1]
    if len(wildcard) != 1 or any(v != 1 for c, v in single.items() if c != wildcard[0]):
        return []
    star = wildcard[0]
    alphabet = chars.replace(star, "")
    tests = list(challenges(len(alphabet), high + off, seed))

    def cost(indices):
        if not indices:
            # Only the extension of the model to the empty word is guessed.
            return lo
        if len(indices) > high + off:
            raise Unobservable("cost observation too long")
        w = "".join(alphabet[a] for a in indices)
        l, r = lo, upper(w)
        if oracle.ask(obj(w, r)) != 1:
            raise Unsupported("resolved word does not expose a threshold")
        while l < r:
            mid = (l + r) // 2
            if oracle.ask(obj(w, mid)) == 1:
                r = mid
            else:
                l = mid + 1
        return l

    try:
        m, e = discover(cost, tests, lambda *_: None, arity=len(alphabet))
    except Unsupported:
        return []
    if not e["splits"] or any(d >= 1 << 29 for row in m.edges for _, d in row):
        return []
    model = CostDistribution(word, bound, alphabet, star, m, e, s.output["modulus"])
    rng = random.Random(seed)
    probes = []
    for length in range(2, min(10, high + off) + 1):
        for w in (star * length, "".join(rng.choices(chars, k=length))):
            probes.extend(obj(w, k) for k in sorted({lo, upper(w), max(lo, upper(w) - 1)}))
    probes.sort(key=lambda x: -x[n])
    return identify(s, oracle, [model], probes, log)
