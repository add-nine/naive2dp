"""Infer synchronized operations on columns after factoring out their individual trajectories."""

from dataclasses import asdict, dataclass
from random import Random

from digit_product import digits
from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class ParallelWords:
    name: str
    base: int
    symbols: tuple

    def words(self, x):
        for value in x[self.name]:
            w = []
            while value:
                value, digit = divmod(value, self.base)
                w.append(self.symbols[digit])
            yield w

    def bounds(self, s):
        field = s.fields[self.name]
        d = len(digits(field["element"]["max"], self.base))
        n = s.fields[field["length"]]["max"]
        total = s.domain.total.get(field["length"], n * (s.domain.cases or {}).get("max", 1))
        return d, n, total

    def constants(self):
        return f"""
        constexpr int base={self.base};
        constexpr int value[]={{{", ".join(map(str, self.symbols))}}};
        """


@dataclass(frozen=True)
class SegmentAlignment:
    word: ParallelWords
    unit: int
    idle: bool

    def describe(self):
        return {"topology": "path", "operator": "shared-subsequences", **asdict(self)}

    def evaluate(self, x):
        # Each interval of length k saves exactly k-1 neighboring operations.
        # Pairwise subsequence matches glue along the path: when a new word
        # is appended, insert its unmatched symbols between the matched ones.
        words = list(self.word.words(x))
        limit = sum(map(len, words))
        prev = []
        costs = [0]
        for w in words:
            row = [0] * (len(prev) + 1)
            nxt = []
            for j in range((limit if self.idle else len(w)) + 1):
                if j:
                    c = w[j - 1] if j <= len(w) else self.word.symbols[0]
                    old, row = row, [0]
                    for i, a in enumerate(prev):
                        row.append(old[i] + 1 if c == a else max(row[-1], old[i + 1]))
                nxt.append(
                    limit + 1 if j < len(w) else j + min(v - u for v, u in zip(costs, row, strict=True))
                )
            prev = w + [self.word.symbols[0]] * (len(nxt) - 1 - len(w))
            costs = nxt
        return min(costs) * self.unit

    def bounded_evaluate(self, x):
        if sum(map(len, self.word.words(x))) <= 50:
            return self.evaluate(x)

    def plans(self, s):
        d, n, total = self.word.bounds(s)
        m = n * d if self.idle else d
        if n * d * self.unit >= 1 << (30 if s.kind == "int" else 60) or m > 10**6:
            return
        yield Plan(
            "shared-subsequences",
            "O(N L²)",
            4 * total * (m + 1) ** 2,
            5 * m + 8,
            s.input_bytes() + 24 * m + 4096,
            "int64",
            ("order-preserving matches along a path", "one symbol per participating column"),
        )

    def cpp(self, plan):
        a = self.word.name
        return f"""
        Answer solve(const Input& x){{
            {self.word.constants()}
            // 一つずつ操作した回数が上界。各列が参加する回数もこの範囲に収まる。
            int limit=0;
            for(auto u:x.{a})for(;u;u/=base)++limit;
            vector<int> last,dp={{0}};
            for(auto u:x.{a}){{
                vector<int> w;
                for(;u;u/=base)w.push_back(value[u%base]);
                int required=w.size();
                {"w.resize(limit,value[0]);" if self.idle else ""}
                // 隣り合う列の共通部分列を一つの操作にまとめる。
                vector<int> row(last.size()+1),ndp(w.size()+1,limit+1);
                for(int j=0;j<=(int)w.size();++j){{
                    if(j){{
                        int diagonal=0;
                        for(int i=0;i<(int)last.size();++i){{
                            int v=w[j-1]==last[i]?diagonal+1:max(row[i],row[i+1]);
                            diagonal=exchange(row[i+1],v);
                        }}
                    }}
                    if(j>=required)for(int i=0;i<(int)dp.size();++i)
                        ndp[j]=min(ndp[j],dp[i]+j-row[i]);
                }}
                dp.swap(ndp);
                last.swap(w);
            }}
            return {self.unit}LL * *min_element(dp.begin(),dp.end());
        }}"""


@dataclass(frozen=True)
class SharedOffset:
    word: ParallelWords
    unit: int

    def describe(self):
        return {"topology": "digits", "operator": "shared-offset", **asdict(self)}

    def evaluate(self, x):
        # A common high part cannot improve a nonzero carry: its minimum
        # positive price is attained by 1. Enumerate only low digits here.
        a = x[self.word.name]
        p, b = self.word.symbols, self.word.base
        limit = 1
        while limit <= max(a):
            limit *= b
        cost = [0]
        for v in range(1, limit + max(a)):
            cost.append(cost[v // b] + p[v % b])
        return self.unit * min(sum(cost[v + i] for v in a) for i in range(limit))

    def bounded_evaluate(self, x):
        a = x[self.word.name]
        if max(a) * len(a) <= 12000:
            return self.evaluate(x)

    def plans(self, s):
        d, n, total = self.word.bounds(s)
        if (d + 1) * n * max(self.word.symbols) * self.unit >= 1 << (30 if s.kind == "int" else 60):
            return
        yield Plan(
            "carry-threshold",
            "O(N B log_B U)",
            total * d * (9 * self.word.base + 12),
            5 * n + 100,
            s.input_bytes() + 48 * n + 4096,
            "int64",
            ("common nonnegative translation", "additive digit price"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            {self.word.constants()}
            const long long inf=1LL<<61;
            auto a=x.{self.word.name};
            int n=a.size();
            vector<long long> dp(n+1,inf),ndp(n+1);
            dp[0]=0;
            while(*max_element(a.begin(),a.end())){{
                fill(ndp.begin(),ndp.end(),inf);
                // 下位の桁が大きい順に並べておくと、繰り上がるのは先頭の j 個に限られる。
                for(int shift=0;shift<base;++shift){{
                    long long cost=0;
                    int count=0;
                    for(auto v:a){{
                        int t=v%base+shift;
                        cost+=value[t%base];
                        count+=t>=base;
                    }}
                    for(int j=0;j<=n;++j){{
                        if(dp[j]!=inf)ndp[count]=min(ndp[count],dp[j]+cost);
                        if(j==n)break;
                        int t=a[j]%base+shift;
                        cost+=value[(t+1)%base]-value[t%base];
                        count+=t==base-1;
                    }}
                }}
                // 今回の桁で安定に分配し、次の桁へ進む。
                int pos[base+1]={{}};
                for(auto v:a)++pos[v%base];
                for(int d=base-1;d>=0;--d)pos[d]+=pos[d+1];
                auto next=a;
                for(auto v:a)next[pos[v%base+1]++]=v/base;
                a.swap(next);
                dp.swap(ndp);
            }}
            long long ans=inf;
            for(int j=0;j<=n;++j)ans=min(ans,dp[j]+j*value[1]);
            return {self.unit}LL*ans;
        }}"""


def infer_parallel_words(s, oracle, seed, log):
    if (
        s.kind not in ("int", "int64")
        or s.missing is not None
        or s.shifted
        or s.output.get("modulus_field")
        or len(s.lengths) != 1
        or len(s.fields) != 2
        or any(r["kind"] != "sum" for r in s.domain.constraints)
    ):
        return []
    (n,) = s.lengths
    (a,) = s.fields.keys() - {n}
    f = s.fields[a]
    if (
        f["type"] != "array"
        or f["element"]["type"] not in ("int", "int64")
        or f["element"]["min"] not in (0, 1)
        or s.small_bounds(n)[0] != 1
        or not 3 <= s.small_bounds(n)[1] <= 24
    ):
        return []
    lo, hi = s.small_bounds(a + "[$i]")
    if lo != f["element"]["min"] or not 7 <= hi <= 2048:
        return []

    def point(*v):
        return {n: len(v), a: list(v)}

    def ask(*v):
        return oracle.ask(point(*v))

    unit = ask(1)
    if not 0 < unit <= 10**6 or (lo == 0 and ask(0) != 0):
        return []
    pair = ask(1, 1)
    models = []
    if pair == unit:
        # A single trajectory costs one unit per digit. Two equal-length
        # trajectories fit in the same slots iff their symbol strings agree.
        b = next((i for i in range(2, min(hi, 16) + 1) if ask(i) != unit), 0)
        if not b or hi < 2 * b - 1 or ask(b) != 2 * unit:
            return []
        reps = []
        color = []
        for i in range(b):
            j = next((v for v, u in enumerate(reps) if ask(b + i, b + u) == 2 * unit), len(reps))
            if j == len(reps):
                reps.append(i)
            color.append(j)
        w = ParallelWords(a, b, tuple(color))
        models = [SegmentAlignment(w, unit, idle) for idle in (True, False)]
    elif pair == 2 * unit and ask(2) == unit and ask(3) == unit and hi >= 16:
        # Two distinct translated powers have the smallest possible pair
        # price precisely when their distance is a difference of powers.
        for b in range(2, min(16, hi) + 1):
            for price in (tuple(range(b)), tuple(d * d for d in range(b)), (0,) + (1,) * (b - 1)):
                m = SharedOffset(ParallelWords(a, b, price), unit)
                if m not in models:
                    models.append(m)
    if not models:
        return []
    rng = Random(seed)
    tests = [point(b, 0, b)] if lo == 0 and pair == unit else []
    tests.extend(point(1, i) for i in range(2, min(hi, 18) + 1))
    for i in range(24):
        k = rng.randint(2, min(5, s.small_bounds(n)[1]))
        tests.append(point(*(rng.randint(lo, min(hi, 99)) for _ in range(k))))
    return identify(s, oracle, models, tests, log)


@dataclass(frozen=True)
class OrbitAlignment:
    length: str
    target: str
    flags: tuple
    order: tuple
    reverse: tuple
    price: tuple
    discount: int
    missing: int

    def describe(self):
        return {"topology": "orbit words", "operator": "alignment", **asdict(self)}

    def evaluate(self, x):
        n = x[self.length]
        goal = x[self.target] - 1
        if not 0 <= goal < n:
            return self.missing
        words = []
        for key, mask, rev in zip(self.order, self.flags, self.reverse, strict=True):
            nxt = [t - 1 for t in x[key]]
            if rev:
                p = [0] * n
                for i, j in enumerate(nxt):
                    p[j] = i
                nxt = p
            word = []
            for i, t in enumerate(x[mask]):
                if not t:
                    continue
                path = []
                while i != goal:
                    if len(path) == n:
                        return self.missing
                    path.append(i)
                    i = nxt[i]
                if len(path) > len(word):
                    word = path
            words.append(word)
        a, b = words
        d = [j * self.price[1] for j in range(len(b) + 1)]
        for i, u in enumerate(a):
            t = [(i + 1) * self.price[0]]
            for j, v in enumerate(b):
                y = min(d[j + 1] + self.price[0], t[j] + self.price[1])
                if u == v:
                    y = min(y, d[j] + sum(self.price) - self.discount)
                t.append(y)
            d = t
        return d[-1]

    def bounded_evaluate(self, x):
        if x[self.length] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        if n >= 1 << 28 or n * sum(self.price) >= 2**61:
            return
        yield Plan(
            "orbit-alignment",
            "O(N log N)",
            n * (n.bit_length() + 16),
            6 * n,
            s.input_bytes() + 40 * n + 65536,
            "int64",
            ("nested paths in each cycle", "uniform discount for simultaneous actions"),
        )

    def cpp(self, plan):
        def path(i):
            return f"path(x.{self.order[i]},x.{self.flags[i]},{'true' if self.reverse[i] else 'false'})"

        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.length};
            if(x.{self.target}<1||x.{self.target}>n)return {self.missing}LL;
            int goal=x.{self.target}-1;
            // 各列で目的地に向かう経路は、最も遠い始点からの経路の接尾辞になる。
            auto path=[&](const auto& p,const auto& flags,bool back){{
                vector<int> prev(n),v;
                int count=0;
                for(int i=0;i<n;i++){{
                    if(back)prev[i]=p[i]-1;
                    else prev[p[i]-1]=i;
                    count+=flags[i];
                }}
                count-=flags[goal];
                for(int i=prev[goal];i!=goal&&count;i=prev[i]){{
                    v.push_back(i);
                    count-=flags[i];
                }}
                if(count)v.push_back(-1);
                return v;
            }};
            auto a={path(0)},b={path(1)};
            if((!a.empty()&&a.back()<0)||(!b.empty()&&b.back()<0))return {self.missing}LL;
            // 二列とも逆順で保持する。共通部分列の最長長は、片方の位置を並べた列の LIS に等しい。
            vector<int> pos(n,-1),tails;
            for(int i=0;i<(int)a.size();i++)pos[a[i]]=i;
            for(int v:b)if(pos[v]>=0){{
                auto it=lower_bound(tails.begin(),tails.end(),pos[v]);
                if(it==tails.end())tails.push_back(pos[v]);
                else *it=pos[v];
            }}
            return {self.price[0]}LL*ssize(a)+{self.price[1]}LL*ssize(b)-{self.discount}LL*ssize(tails);
        }}
        """


def infer_orbit_alignment(s, oracle, seed, log):
    from itertools import permutations, product

    if (
        s.kind != "int64"
        or len(s.lengths) != 1
        or len(s.fields) != 6
        or s.shifted
        or s.domain.cases
        or any(r["kind"] not in ("permutation", "bound") for r in s.domain.constraints)
    ):
        return []
    (n,) = s.lengths
    lo, hi = s.small_bounds(n)
    order = [r["array"] for r in s.domain.constraints if r["kind"] == "permutation" and r["base"] == 1]
    flags = tuple(k for k, f in s.fields.items() if f["type"] == "array" and k not in order)
    if len(order) != 2 or len(flags) != 2 or lo > 3 or not 4 <= hi <= 10:
        return []
    (t,) = s.fields.keys() - {n, *order, *flags}
    if (
        s.fields[t]["type"] not in ("int", "int64")
        or s.small_bounds(t)[0] != 1
        or s.small_bounds(t)[1] < 3
        or any(
            s.fields[k]["element"]["type"] not in ("int", "int64")
            or s.fields[k]["element"]["min"] != 0
            or s.fields[k]["element"]["max"] != 1
            or s.small_bounds(k + "[$i]") != (0, 1)
            for k in flags
        )
        or any(
            r["kind"] == "bound" and (r["left"] != t or r["right"] != n or "coeff" in r)
            for r in s.domain.constraints
        )
    ):
        return []

    def point(p, q, a, b, g=1):
        return {n: len(p), t: g, order[0]: p, order[1]: q, flags[0]: a, flags[1]: b}

    e, p = [1, 2, 3], [2, 1, 3]
    z, a = [0, 0, 0], [0, 1, 0]
    missing = oracle.ask(point(e, e, a, z))
    if not -(2**60) < missing < 0:
        return []
    price = oracle.ask(point(p, p, a, z)), oracle.ask(point(p, p, z, a))
    discount = sum(price) - oracle.ask(point(p, p, a, a))
    if not 0 < discount <= sum(price) or min(price) <= 0:
        return []
    # Isolate each track with one mark on a nonsymmetric cycle. Then vary
    # the two orders independently to test which steps can be shared.
    models = [
        OrbitAlignment(n, t, flags, m, r, price, discount, missing)
        for m in permutations(order)
        for r in product((False, True), repeat=2)
    ]
    cycle = [2, 3, 1]
    probes = [
        point(u, v, x, y) for u, v in ((e, cycle), (cycle, e), (cycle, cycle)) for x, y in ((a, z), (z, a))
    ]
    rng = Random(seed)
    for _ in range(80):
        k = rng.randint(3, hi)
        word = list(range(1, k + 1))
        probes.append(
            point(
                rng.sample(word, k),
                rng.sample(word, k),
                rng.choices((0, 1), k=k),
                rng.choices((0, 1), k=k),
                rng.randint(1, min(k, s.small_bounds(t)[1])),
            )
        )
    return identify(s, oracle, models, probes, log)


def align_pair(a, b, greatest):
    """Reference alignment by prefix pairs, including empty answers."""
    prev = [""] * (len(b) + 1)
    for c in a:
        row = [""]
        for j, d in enumerate(b):
            choices = [row[-1], prev[j + 1]]
            if c == d:
                choices.append(prev[j] + c)
            depth = max(map(len, choices))
            row.append((max if greatest else min)(v for v in choices if len(v) == depth))
        prev = row
    return prev[-1]


def oriented_word(types, alphabet, greatest):
    from itertools import product

    best = ""
    for turns in product(alphabet, repeat=types.count(2)):
        first = iter(turns)
        a = "".join(next(first) if t == 2 else alphabet[t] for t in types)
        b = "".join(alphabet[c == alphabet[0]] if t == 2 else c for t, c in zip(types, a, strict=True))
        z = align_pair(a, b, greatest)
        if len(z) > len(best) or len(z) == len(best) and (z > best if greatest else z < best):
            best = z
    return best


def pending_limit(types, n):
    """A valid word for every block gives a universal upper bound on skips.

    Concatenating the chosen words is always allowed. No optimal word can
    have a larger lead than its total deletions from either input.
    """
    from itertools import product

    blocks = []
    for k in range(1, min(n, 4) + 1):
        loss = max(k - len(oriented_word(w, "01", False)) for w in product(types, repeat=k))
        blocks.append((k, loss))
    dp = [0]
    for m in range(1, n + 1):
        dp.append(min(dp[m - k] + cost for k, cost in blocks if k <= m))
    return max(dp)


@dataclass(frozen=True)
class BufferedWord:
    first: str
    second: str
    alphabet: str
    mapping: tuple
    greatest: bool
    limit: int

    def describe(self):
        return dict(operator="paired word alignment", **asdict(self))

    def evaluate(self, x):
        table = {(a, b): v for a, b, v in self.mapping}
        return oriented_word(
            tuple(table[p] for p in zip(x[self.first], x[self.second], strict=True)),
            self.alphabet,
            self.greatest,
        )

    def bounded_evaluate(self, x):
        if len(x[self.first]) <= 9:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.first]["length"]]["max"]
        if n > 63 or self.limit > 22:
            return
        cells = 2 << self.limit
        yield Plan(
            "buffered-word",
            "O(N 2^D)",
            n * cells * 26,
            cells * 2,
            s.input_bytes() + 16 * cells + 65536,
            "uint64",
            ("unordered pairs", "binary alignment", "D bounds the unmatched prefix length"),
        )

    def cpp(self, plan):
        from contract import cpp_char

        # In this encoding a larger number always wins the tie break.
        table = "".join(f"type[{cpp_char(a)}][{cpp_char(b)}]={t};" for a, b, t in self.mapping)
        alphabet = self.alphabet if self.greatest else self.alphabet[::-1]
        return f"""
        Answer solve(const Input& x){{
            static unsigned char type[128][128]={{}};
            {table}
            constexpr char letter[]={{{cpp_char(alphabet[0])},{cpp_char(alphabet[1])}}};
            constexpr int cap={1 << self.limit};
            // 最上位の 1 は長さの目印。残りのビットで未照合の文字列を持ち、下位から読む。
            using Word=unsigned long long;
            vector<Word> dp(2*cap),next;
            dp[1]=1;
            for(int i=0;i<(int)x.{self.first}.size();++i){{
                int t=type[(int)x.{self.first}[i]][(int)x.{self.second}[i]];
                // どちらの文字も使わない遷移で初期化する。
                next=dp;
                for(int head=1;head<=cap;head*=2){{
                    if(head>(1LL<<i))break;
                    for(int q=head;q<2*head;++q){{
                        if(!dp[q])continue;
                        auto take=[&](int a,int b){{
                            if(head<cap){{
                                int add=q+head*(a+1);
                                next[add]=max(next[add],dp[q]);
                            }}
                            Word word=2*dp[q]+(b^{int(not self.greatest)});
                            if(q==1){{
                                if(a==b)next[1]=max(next[1],word);
                                return;
                            }}
                            if((q&1)!=b)return;
                            // 片方の先頭を照合し、もう一方の文字を残す場合も比較する。
                            int pop=q/2,shift=pop+head/2*(a+1);
                            next[pop]=max(next[pop],word);
                            next[shift]=max(next[shift],word);
                        }};
                        if(t<2)take(t,t);
                        else take(0,1),take(1,0);
                    }}
                }}
                dp.swap(next);
            }}
            string ans;
            for(Word v=dp[1];v>1;v/=2)ans+=letter[v&1];
            reverse(ans.begin(),ans.end());
            return ans;
        }}"""


def infer_buffered_word(s, oracle, seed, log):
    from itertools import product

    if not s.output.get("empty") or s.domain.constraints or s.domain.cases or len(s.fields) != 3:
        return []
    pair = [
        k for k, f in s.fields.items() if f["type"] == "string" and set(f) == {"type", "length", "alphabet"}
    ]
    if len(pair) != 2:
        return []
    p, q = pair
    n = s.fields[p]["length"]
    a, b = (s.fields[k]["alphabet"] for k in pair)
    if n != s.fields[q]["length"] or len(a) * len(b) > 24 or not (a + b).isascii() or s.fields[n]["max"] > 63:
        return []
    lo, hi = s.small_bounds(n)
    if lo != 1 or not 3 <= hi <= 9:
        return []
    table = []
    symbols = set()
    for u, v in product(a, b):
        answer = oracle.ask({n: 1, p: u, q: v})
        if len(answer) > 1 or not answer.isascii():
            return []
        symbols.update(answer)
        table.append((u, v, answer))
    if len(symbols) != 2 or all(t for _, _, t in table):
        return []
    alpha = "".join(sorted(symbols))
    mapping = tuple((u, v, alpha.index(t) if t else 2) for u, v, t in table)
    limit = pending_limit(sorted({t for _, _, t in mapping}), s.fields[n]["max"])
    models = [BufferedWord(p, q, alpha, mapping, flag, limit) for flag in (False, True)]

    def probes():
        for u, v, t in mapping:
            if t == 2:
                yield {n: 2, p: 2 * u, q: 2 * v}
        rng = Random(seed)
        for i in range(32):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log, audit=18)
