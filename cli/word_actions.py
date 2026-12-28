"""Identify letter equivalence, end padding, and reversible interval actions."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import pairwise, product
from random import Random

from contract import cpp_char
from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class Quotient:
    length: str
    field: str
    alphabet: str
    image: str
    statistic: str
    action: str

    def describe(self):
        return {"topology": "words", "operator": "letter-quotient", **asdict(self)}

    def evaluate(self, x):
        table = str.maketrans(self.alphabet, self.image)

        def key(w):
            v = w.translate(table)
            if self.action == "sort":
                return "".join(sorted(v))
            if self.action == "reverse":
                return min(v, v[::-1])
            return v

        groups = Counter(key(w) for w in x[self.field])
        if self.statistic == "max":
            return max(groups.values())
        if self.statistic == "distinct":
            return len(groups)
        return sum(v * (v - 1) // 2 for v in groups.values())

    def plans(self, s):
        n = s.fields[self.length]["max"]
        e = s.fields[self.field]["element"]
        d = e["max_size"]
        chars = min(n * d, e.get("total", n * d))
        yield Plan(
            "letter-quotient",
            "O(total length log(total length))",
            chars * (10 + n.bit_length() + d.bit_length()),
            n + chars,
            s.input_bytes() + n * 128 + 4 * chars + 65536,
        )

    def cpp(self, plan):
        action = {
            "sort": "sort(w.begin(),w.end());",
            "reverse": "w=min(w,string(w.rbegin(),w.rend()));",
            "keep": "",
        }[self.action]
        add = {
            "max": "ans=max(ans,++freq[w]);",
            "distinct": "ans+=freq[w]++==0;",
            "pairs": "ans+=freq[w]++;",
        }[self.statistic]
        return f"""
        Answer solve(const Input& x){{
            constexpr string_view letters={json.dumps(self.alphabet)},image={json.dumps(self.image)};
            array<char,256> table{{}};
            for(size_t i=0;i<letters.size();++i)table[(unsigned char)letters[i]]=image[i];
            // 同じ扱いの文字を代表元に置き換え、同じ語の出現回数を集計する。
            map<string,long long> freq;
            long long ans=0;
            for(auto w:x.{self.field}){{
                for(char& c:w)c=table[(unsigned char)c];
                {action}
                {add}
            }}
            return ans;
        }}"""


def quotient(s, oracle, seed, log, n, k, e):
    l, h = s.small_bounds(n)
    letters = e["alphabet"]
    lo, hi = s.word_bounds(e, False)
    if (
        s.kind not in ("int", "int64")
        or e.get("total")
        or s.fields[n]["min"] < 1
        or l != 1
        or not 3 <= h <= 64
        or lo != 1
        or hi < 3
        or not 2 <= len(letters) <= 96
        or not letters.isascii()
    ):
        return []

    def pack(words):
        return {n: len(words), k: list(words)}

    def ask(words):
        return oracle.ask(pack(words))

    t = letters[0]
    signature = tuple(ask([t] * j) for j in (1, 2, 3))
    stat = {(1, 2, 3): "max", (1, 1, 1): "distinct", (0, 1, 3): "pairs"}.get(signature)
    if not stat:
        return []

    def collision(words):
        # Precondition: all elements except the query are representatives
        # of pairwise different classes. One duplicate changes the score.
        baseline = {"max": 1, "distinct": len(words), "pairs": 0}[stat]
        return ask(words) != baseline

    reps = ""
    images = {}
    for c in letters:
        for i in range(0, len(reps), h - 1):
            group = reps[i : i + h - 1]
            if not collision(group + c):
                continue
            while len(group) > 1:
                j = len(group) // 2
                group = group[:j] if collision(group[:j] + c) else group[j:]
            images[c] = group
            break
        else:
            reps += c
            images[c] = c
    if len(reps) < 2:
        return []
    mapping = "".join(images.values())
    models = [Quotient(n, k, letters, mapping, stat, a) for a in ("keep", "sort", "reverse")]
    rng = Random(seed ^ 0xE813)

    def probes():
        a, b = reps[:2]
        yield pack([a + b, b + a])
        yield pack([a + a + b, a + b + a])
        for c in letters:
            if c != images[c]:
                yield pack([a + c + b, a + images[c] + b])
        for i in range(20):
            x = s.draw(rng, i + 2)
            words = x[k]
            if len(words) > 1:
                words[-1] = words[0].translate(str.maketrans(letters, mapping))
            yield x

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class Mirror:
    field: str
    pad: str
    side: int
    success: bool

    def describe(self):
        return {"topology": "word", "operator": "mirror", **asdict(self)}

    def evaluate(self, x):
        w = x[self.field]
        if self.side < 0:
            w = w[::-1]
        if self.pad and not self.side:
            v = w.strip(self.pad)
            return (v == v[::-1]) == self.success
        for i in range(len(w) + 1):
            if i and w[-i] != self.pad:
                break
            v = w[: len(w) - i]
            if v == v[::-1]:
                return self.success
        return not self.success

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 64:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        yield Plan("mirror-ends", "O(N)", n * 6, 2, s.input_bytes() + 65536)

    def cpp(self, plan):
        prepare = ""
        if self.pad:
            bad = {-1: "l<a.size()-r", 0: "false", 1: "l>a.size()-r"}[self.side]
            prepare = f"""
            // 補えるのは元の文字列の端だけなので、先に両端の連続個数を比べる。
            while(l<r&&a[l]=={cpp_char(self.pad)})++l;
            while(l<r&&a[r-1]=={cpp_char(self.pad)})--r;
            if(l<r&&({bad}))return {int(not self.success)};
            """
        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            size_t l=0,r=a.size();
            {prepare}
            // 残った区間が回文か調べる。
            while(l<r)if(a[l++]!=a[--r])return {int(not self.success)};
            return {int(self.success)};
        }}"""


@dataclass(frozen=True)
class Involution:
    field: str
    letters: str
    flip: bool
    reverse: bool
    best: str

    def describe(self):
        return {"topology": "word", "operator": "interval-involution", **asdict(self)}

    def evaluate(self, x):
        a = x[self.field]
        best = a
        for i in range(len(a)):
            for j in range(i + 1, len(a) + 1):
                w = a[i:j]
                if self.reverse:
                    w = w[::-1]
                if self.flip:
                    w = w.translate(str.maketrans(self.letters, self.letters[::-1]))
                choice = a[:i] + w + a[j:]
                if (choice < best) == (self.best == "min"):
                    best = choice
        return best

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 24:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        yield Plan("interval-action", "O(N^2)", n * n * 5, 3 * n, s.input_bytes() + 4 * n + 65536)

    def cpp(self, plan):
        a, b = map(cpp_char, self.letters)
        change = f"for(size_t j=l;j<r;++j)t[j]=t[j]=={a}?{b}:{a};" if self.flip else ""
        return f"""
        Answer solve(const Input& x){{
            const auto& w=x.{self.field};
            string ans=w;
            // 改善できる最初の文字を左端に固定し、右端だけを動かす。
            size_t l=w.find({b if self.best == "min" else a});
            if(l==string::npos)return ans;
            for(size_t r=l+1;r<=w.size();++r){{
                string t=w;
                {"reverse(t.begin()+l,t.begin()+r);" if self.reverse else ""}
                {change}
                ans={self.best}(ans,t);
            }}
            return ans;
        }}"""


def infer_word_action(s, oracle, seed, log):
    if (
        s.domain.constraints
        or s.domain.cases
        or s.exponential
        or s.shifted
        or s.witness
        or len(s.lengths) != 1
        or len(s.fields) != 2
    ):
        return []
    (n,) = s.lengths
    (k,) = s.fields.keys() - {n}
    a = s.fields[k]
    if a.get("element", {}).get("type") == "word":
        if s.kind == "vector":
            return infer_powers(s, oracle, seed, log, n, k, a["element"])
        return quotient(s, oracle, seed, log, n, k, a["element"])
    if s.kind == "vector":
        return []
    if a["type"] != "string" or a.get("offset") or a.get("spaced"):
        return []
    lo, hi = s.small_bounds(n)
    letters = "".join(sorted(set(a["alphabet"])))
    if lo != 1 or not 4 <= hi <= 32 or not 2 <= len(letters) <= 96 or not letters.isascii():
        return []

    def pack(w):
        return {n: len(w), k: w}

    if s.kind == "modular":
        return infer_spacing(s, oracle, seed, log, k, letters, hi, pack)
    if s.kind == "bool":
        yes = oracle.ask(pack(letters[0]))
        if not all(
            oracle.ask(pack(w)) == yes for w in (letters[1], letters[:2] + letters[0], letters[1] * 2)
        ):
            return []
        models = [Mirror(k, "", 0, yes)] + [Mirror(k, c, i, yes) for c in letters for i in (-1, 0, 1)]

        def probes():
            for c in letters:
                d = letters[c == letters[0]]
                for t in (c + d, d + c, c + d + d, d + d + c):
                    yield pack(t)
            rng = Random(seed)
            for _ in range(20):
                w = "".join(rng.choices(letters, k=hi // 2))
                yield pack(w + w[::-1])
                yield pack(w + w[:-1][::-1])
    elif s.kind == "string" and not s.labels and len(letters) == 2:
        models = [
            Involution(k, letters, a, b, op)
            for a, b, op in product((False, True), (False, True), ("min", "max"))
            if a or b
        ]

        def probes():
            for length in range(1, min(hi, 6) + 1):
                for word in product(letters, repeat=length):
                    yield pack("".join(word))
    else:
        return []
    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class Visits:
    size: str
    word: str
    threshold: str
    letters: str
    wild: str
    mod: int
    transitions: tuple

    def describe(self):
        return {"topology": "word", "operator": "return counts", "summary": "relative visits", **asdict(self)}

    def evaluate(self, x):
        # Reference interpreter keeps a state for each left endpoint.
        choices = [
            range(len(self.letters)) if c == self.wild else (self.letters.index(c),) for c in x[self.word]
        ]
        answer = 0
        for sequence in product(*choices):
            states = []
            score = 0
            for a in sequence:
                states.append(0)
                states = [self.transitions[q][a] for q in states]
                score += states.count(0)
            answer += score >= x[self.threshold]
        return answer % self.mod

    def bounded_evaluate(self, x):
        if x[self.size] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        from math import comb

        n = s.fields[self.size]["max"]
        r = len(self.transitions)
        if n >= 40000:
            return
        # After i letters there are i+1 suffix states including the
        # empty suffix in state zero. The other i votes are unrestricted.
        live = comb(n + r - 1, r - 1)
        rows = comb(n + r, r)
        yield Plan(
            "visit-histogram",
            "O(|A| R binom(N+R,R) log(N+1))",
            len(self.letters) * rows * (live.bit_length() + r * 3 + 8),
            live * 2 * (r + 1),
            live * 2 * (112 + 4 * r) + 65536,
            "modint",
        )

    def cpp(self, plan):
        r = len(self.transitions)
        edges = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in self.transitions)
        table = ", ".join(cpp_char(a) for a in self.letters)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int states={r};
            constexpr char letters[]={{{table}}};
            constexpr int go[states][{len(self.letters)}]={{{edges}}};
            using Counts=array<int,states>;
            map<Counts,Mint> dp;
            dp[Counts{{1}}]=1;
            for(char c:x.{self.word}){{
                // 各開始位置の状態を度数で持ち、追加した文字による置換を適用する。
                map<Counts,Mint> next;
                for(int a=0;a<int(size(letters));++a){{
                    if(c!={cpp_char(self.wild)}&&c!=letters[a])continue;
                    for(auto& [row,ways]:dp){{
                        Counts dest{{1}};
                        for(int q=0;q<states;++q)dest[go[q][a]]+=row[q];
                        next[dest]+=ways;
                    }}
                }}
                dp.swap(next);
            }}
            // 同じ状態の開始位置の組が、条件を満たす部分文字列に対応する。
            Mint ans=0;
            for(auto& [row,ways]:dp){{
                int pairs=0;
                for(int count:row)pairs+=count*(count-1)/2;
                if(pairs>=x.{self.threshold})ans+=ways;
            }}
            return ans.val();
        }}"""


def infer_visits(s, oracle, seed, log):
    from functools import cache

    from residual import Unobservable, Unsupported, discover

    if (
        s.kind != "modular"
        or s.domain.cases
        or s.shifted
        or len(s.fields) != 3
        or len(s.domain.constraints) != 1
    ):
        return []
    (bound,) = s.domain.constraints
    if bound["kind"] != "bound" or bound.get("coeff") != [1, 1, 0, 2]:
        return []
    n, k = bound["right"], bound["left"]
    if n == k or n not in s.fields or k not in s.fields:
        return []
    (p,) = s.fields.keys() - {n, k}
    f = s.fields[p]
    if f["type"] != "string" or f["length"] != n or not 3 <= len(f["alphabet"]) <= 5:
        return []
    lo, hi = s.small_bounds(n)
    first, limit = s.small_bounds(k)
    mod = s.output["modulus"]
    if not (
        s.fields[n]["min"] == lo == 1 and 5 <= hi <= 8 and first == 0 and limit >= 6 and 1024 < mod < 2**31
    ):
        return []

    def ask(word, t):
        return oracle.ask({n: len(word), p: word, k: t})

    alphabet = f["alphabet"]
    letters = "".join(c for c in alphabet if ask(c, 0) == 1)
    wild = "".join(c for c in alphabet if c not in letters)
    if len(wild) != 1 or ask(wild, 0) != len(letters):
        return []

    @cache
    def total(w):
        if not w:
            return 0
        if len(w) > hi:
            raise Unobservable("word outside training range")
        end = len(w) * (len(w) + 1) // 2
        l, r = 0, min(limit, end) + 1
        while l + 1 < r:
            mid = (l + r) // 2
            y = ask(w, mid)
            if y not in (0, 1):
                raise Unsupported("threshold is not Boolean")
            if y:
                l = mid
            else:
                r = mid
        if l == limit < end:
            raise Unobservable("statistic outside training range")
        return l

    def accept(word):
        if not word:
            return 0
        w = "".join(letters[i] for i in word)
        # Inclusion-exclusion at the two endpoints exposes just the
        # contribution of the entire word, hidden in the total score.
        y = total(w) - total(w[1:]) - total(w[:-1]) + total(w[1:-1])
        if y not in (0, 1):
            raise Unsupported("nonadditive statistic")
        return 0 if y else None

    rng = Random(seed)
    arity = len(letters)
    tests = [w for i in range(1, 4) for w in product(range(arity), repeat=i)]
    tests.extend(tuple(rng.randrange(arity) for i in range(4)) for _ in range(15))
    try:
        c, info = discover(accept, tests, lambda *_: None, max_states=8, max_words=160, arity=arity)
    except Unsupported:
        return []
    if not (2 <= len(c.edges) <= 6 and c.final[0] == 0 and all(v is None for v in c.final[1:])):
        return []
    if any(not e or e[1] for row in c.edges for e in row):
        return []
    trans = tuple(tuple(e[0] for e in row) for row in c.edges)
    if any(len(set(col)) != len(c.edges) for col in zip(*trans)):
        return []
    model = Visits(n, p, k, letters, wild, mod, trans)
    if not any(model.plans(s)):
        return []
    log("substring-kernel", probes=info["tested_histories"], states=len(trans))
    probes = []
    for i in range(36):
        size = rng.randint(3, hi)
        text = "".join(rng.choices(alphabet, k=size - 2)) + 2 * wild
        probes.append({n: size, p: text, k: rng.randint(1, min(size, limit))})
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class Expansion:
    before: str
    after: str
    filler: int
    left: tuple
    step: int

    def describe(self):
        return dict(topology="word", operator="difference substitution", **asdict(self))

    def evaluate(self, x):
        from functools import cache

        a, b = x[self.before], x[self.after]
        if a[0] != b[0] or len(a) > len(b):
            return False

        def edges(word):
            return tuple((y - x) % len(self.left) for x, y in pairwise(word))

        target = edges(b)

        @cache
        def expand(row):
            if len(row) >= len(target):
                return row == target
            for i, t in enumerate(row):
                l = self.left[t]
                child = row[:i] + (self.filler,) * l + (t,) + (self.filler,) * (self.step - l) + row[i + 1 :]
                if expand(child):
                    return True
            return False

        return expand(edges(a))

    def bounded_evaluate(self, x):
        if len(x[self.after]) <= 12:
            return self.evaluate(x)

    def plans(self, s):
        lengths = [s.fields[name]["length"] for name in (self.before, self.after)]
        t = (s.domain.cases or {}).get("max", 1)
        high = [s.fields[k]["max"] for k in lengths]
        work = sum(s.domain.total.get(k, t * v) for k, v in zip(lengths, high, strict=True))
        if max(high) < 2**29:
            yield Plan(
                "difference-expansion",
                "O((N+M) D²)",
                work * ((self.step + 1) ** 2 + 6),
                sum(high),
                s.input_bytes() + 8 * sum(high) + 65536,
                "boolean",
                ("one common repeated difference", "each edge expands independently"),
            )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            constexpr int fill={self.filler},d={self.step};
            constexpr int left[]={{{", ".join(map(str, self.left))}}};
            if(x.{self.before}.front()!=x.{self.after}.front())return false;
            // 隣接差に直すと、一つの差の両側に同じ値が挿入される。
            auto encode=[](const auto& w){{
                vector<int> a;
                for(int i=1;i<int(w.size());++i)
                    a.push_back((w[i]-w[i-1]+{len(self.left)})%{len(self.left)});
                return a;
            }};
            auto a=encode(x.{self.before}),b=encode(x.{self.after});
            int i=0,j=0;
            array<bool,d+1> possible{{true}};
            int prev=0;
            for(;;){{
                int start=i,end=j;
                while(i<int(a.size())&&a[i]==fill)++i;
                while(j<int(b.size())&&b[j]==fill)++j;
                int need=(j-end)-(i-start);
                if(need<0)return false;
                bool last=i==int(a.size());
                if(last!=(j==int(b.size()))||(!last&&a[i]!=b[j]))return false;
                int l=last?0:left[a[i]];
                // 連続部分が空でなければ d 個ずつ増やせる。正の反復回数は 1 から d で代表できる。
                array<bool,d+1> next{{}};
                for(int t=0;t<=(last?0:d);++t)for(int u=0;u<=d;++u)if(possible[u]){{
                    int used=prev*u+l*t;
                    if(used<=need&&(need-used)%d==0&&(i>start||used||!need))
                        next[t]=true;
                }}
                if(last)return next[0];
                possible=next;
                prev=d-l;
                ++i;++j;
            }}
        }}"""


def infer_expansion(s, oracle, seed, log):
    if (
        s.kind != "bool"
        or len(s.fields) != 4
        or len(s.lengths) != 2
        or any(t["kind"] not in ("sum", "bound") for t in s.domain.constraints)
    ):
        return []
    arrays = [key for key, spec in s.fields.items() if spec["type"] == "array"]
    if len(arrays) != 2:
        return []
    specs = [s.fields[k]["element"] for k in arrays]
    if specs[0] != specs[1] or specs[0]["type"] not in ("int", "int64"):
        return []
    a, b = arrays
    n, m = (s.fields[k]["length"] for k in (a, b))
    low, high = specs[0]["min"], specs[0]["max"]
    q = high - low + 1
    if not (
        2 <= q <= 3
        and all(s.fields[t]["min"] >= 1 for t in (n, m))
        and all(s.small_bounds(k + "[$i]") == (low, high) for k in arrays)
        and all(1 <= s.small_bounds(k)[0] <= 2 and 5 <= s.small_bounds(k)[1] <= 12 for k in (n, m))
        and all(
            t["kind"] == "sum" or t == {"kind": "bound", "left": n, "right": m} for t in s.domain.constraints
        )
    ):
        return []

    def point(u, v):
        return {n: len(u), m: len(v), a: list(u), b: list(v)}

    letters = range(low, high + 1)
    if not oracle.ask(point([low, low], [low, low])) or oracle.ask(point([low, low], [low, high])):
        return []
    table = {}
    for d in range(1, min(4, (s.small_bounds(m)[1] - 2) // 2) + 1):
        for p in product(letters, repeat=2):
            found = []
            for ins in product(letters, repeat=d):
                v = (p[0], *ins, p[1])
                if oracle.ask(point(p, v)):
                    found.append(v)
            if len(found) > 1:
                return []
            if found:
                table[p] = found[0]
        if table:
            break
    if len(table) != q * q:
        return []
    # Seek a lossless recoding: the first letter and consecutive differences.
    # A single unchanged edge must survive each elementary substitution.
    models = []
    for fill in range(q):
        left = [None] * q
        for (u, v), row in table.items():
            t = (v - u) % q
            edges = [(j - i) % q for i, j in pairwise(row)]
            if t not in edges:
                break
            j = edges.index(t)
            if edges[:j] + edges[j + 1 :] != [fill] * d or left[t] not in (None, j):
                break
            left[t] = j
        else:
            models.append(Expansion(a, b, fill, tuple(left), d))
    rng = Random(seed)

    def probes():
        for i in range(32):
            w = rng.choices(letters, k=rng.randint(2, min(s.small_bounds(n)[1], s.small_bounds(m)[1] - d)))
            v = w.copy()
            for _ in range(min(1 + i % 3, (s.small_bounds(m)[1] - len(w)) // d)):
                pos = rng.randrange(len(v) - 1)
                v[pos : pos + 2] = table[tuple(v[pos : pos + 2])]
            if i % 2:
                pos = rng.randrange(len(v))
                v[pos] = low + (v[pos] - low + 1) % q
            yield point(w, v)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class RankedSpacing:
    field: str
    marker: str
    blank: str
    wild: str
    reverse: bool
    first: int
    slope: int
    bias: int
    complement: bool
    mod: int

    def describe(self):
        return dict(topology="word", operator="ranked spacing", **asdict(self))

    def evaluate(self, x):
        s = x[self.field][::-1] if self.reverse else x[self.field]

        def count(i, last, gap):
            if i == len(s):
                return 1
            y = 0
            if s[i] != self.marker:
                y = count(i + 1, last, gap)
            if s[i] != self.blank and (last < 0 or i - last > gap):
                y += count(i + 1, i, self.first if last < 0 else self.slope * gap + self.bias)
            return y

        good = count(0, -1, 0)
        return ((1 << s.count(self.wild)) - good if self.complement else good) % self.mod

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 28:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        if n >= 1 << 30:
            return
        extent = 1
        gap = self.first
        ranks = 1
        while extent + gap + 1 <= n:
            extent += gap + 1
            gap = self.slope * gap + self.bias
            ranks += 1
            if ranks > 50000:
                return
        yield Plan(
            "ranked-spacing",
            "O(N R)",
            n * (6 * ranks + 5),
            3 * n,
            16 * n + 65536,
            "modint",
            (
                "one marker and one blank",
                "minimum gap is affine in the previous gap",
            ),
        )

    def cpp(self, plan):
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto s=x.{self.field};
            {"reverse(s.begin(),s.end());" if self.reverse else ""}
            int n=s.size();
            vector<Mint> dp(n+1),next(n+1);
            vector<int> last(n+1);
            dp[0]=1;
            Mint total=1;
            for(int i=1;i<=n;++i){{
                last[i]=s[i-1]=={cpp_char(self.marker)}?i:last[i-1];
                dp[i]=last[i]==0;
                if(s[i-1]=={cpp_char(self.wild)})total+=total;
            }}
            Mint ans=dp[n];
            // 左から何個目かで最小間隔が決まる。間隔内に必須の位置がある場合は置けない。
            long long gap=0;
            for(long long start=1;start<=n;start+=gap+1){{
                for(int i=1;i<=n;++i){{
                    next[i]=last[i]==i?Mint(0):next[i-1];
                    int j=i-1-gap;
                    if(s[i-1]!={cpp_char(self.blank)}&&last[i-1]<=j)next[i]+=dp[j];
                }}
                ans+=next[n];
                swap(dp,next);
                next[0]=0;
                gap=gap?gap*{self.slope}+{self.bias}:{self.first};
            }}
            return ({"total-ans" if self.complement else "ans"}).val();
        }}"""


def infer_spacing(s, oracle, seed, log, k, letters, hi, pack):
    if len(letters) != 3 or hi < 8 or s.missing is not None or s.output["modulus"] < 5:
        return []
    values = {c: oracle.ask(pack(c)) for c in letters}
    if len(set(values.values())) == 1:
        mark = [c for c in letters if oracle.ask(pack(c * 2)) == 1]
        if len(mark) != 2 or any(values.values()):
            return []
        blank = next(c for c in letters if c not in mark)
        roles = [(c, blank, next(t for t in mark if t != c), True) for c in mark]
    else:
        if sorted(values.values()) != [1, 1, 2]:
            return []
        wild = next(c for c in letters if values[c] == 2)
        roles = [
            (c, next(t for t in letters if t not in (wild, c)), wild, False) for c in letters if c != wild
        ]
    pool = []
    for marker, blank, wild, complement in roles:
        if oracle.ask(pack(marker * 2)) != int(complement) or oracle.ask(pack(wild * 2)) != (
            1 if complement else 3
        ):
            continue
        for rev in (False, True):
            word = marker
            gaps = []
            while len(word) < hi:
                for r in range(hi - len(word)):
                    trial = word + blank * r + marker
                    if oracle.ask(pack(trial[::-1] if rev else trial)) == int(not complement):
                        gaps.append(r)
                        word = trial
                        break
                else:
                    break
            if len(gaps) < 3 or not 0 < gaps[0] < gaps[1]:
                continue
            slope, rem = divmod(gaps[2] - gaps[1], gaps[1] - gaps[0])
            bias = gaps[1] - slope * gaps[0]
            if rem or slope < 1 or any(u * slope + bias != v for u, v in pairwise(gaps)):
                continue
            pool.append(
                RankedSpacing(
                    k, marker, blank, wild, rev, gaps[0], slope, bias, complement, s.output["modulus"]
                )
            )
    rng = Random(seed)
    probes = (pack("".join(rng.choices(letters, k=rng.randint(4, min(hi, 12))))) for _ in range(36))
    return identify(s, oracle, pool, probes, log)


@dataclass(frozen=True)
class PowerAllocation:
    n: str
    key: str
    mirror: bool
    lengths: bool
    gain: int
    bias: int

    def describe(self):
        return dict(topology="words", operator="first unused power", **asdict(self))

    def evaluate(self, x):
        def key(w):
            return min(w, w[::-1]) if self.mirror else w

        used = set()
        out = []
        for w in x[self.key]:
            k = 1
            while key(w * k) in used:
                k += 1
            used.add(key(w * k))
            out.append(self.bias + self.gain * (k * len(w) if self.lengths else k))
        return out

    def bounded_evaluate(self, x):
        words = x[self.key]
        if len(words) <= 100 and sum(map(len, words)) <= 3000:
            return self.evaluate(x)

    def plans(self, s):
        e = s.fields[self.key]["element"]
        n = s.fields[self.n]["max"]
        m = min(e["max_size"] * n, e.get("total", e["max_size"] * n))
        if m >= 1 << 28 or abs(self.bias) + m * abs(self.gain) >= 1 << 62:
            return
        yield Plan(
            "power-slots",
            "O(L log L)",
            m * (28 + 4 * m.bit_length()),
            3 * m + 5 * n,
            192 * n + 24 * m + s.input_bytes() + 65536,
            assumptions=("first unused positive power", "reservations persist"),
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        reverse = "root=min(root,string(root.rbegin(),root.rend()));" if self.mirror else ""
        value = linear_cpp(
            (self.gain, self.bias), ("1LL*k*ssize(x." + self.key + "[i])" if self.lengths else "1LL*k", "1")
        )
        return f"""#include <atcoder/string>
        Answer solve(const Input& x){{
            map<string,vector<pair<int,int>>> groups;
            for(int i=0;i<x.{self.n};i++){{
                const auto& s=x.{self.key}[i];
                int n=ssize(s),d=n;
                // 文字列を最短の繰り返し単位と、その繰り返し回数に分ける。
                auto z=atcoder::z_algorithm(s);
                for(int j=1;j<n;j++)if(n%j==0&&z[j]==n-j){{
                    d=j;
                    break;
                }}
                string root=s.substr(0,d);
                {reverse}
                groups[root].emplace_back(i,n/d);
            }}
            Answer ans(x.{self.n});
            for(const auto& [root,rows]:groups){{
                int total=0;
                for(auto [i,d]:rows)total+=d;
                // 同じ単位の語が衝突するのは、繰り返し回数の倍数が一致するときだけ。
                vector<int> next(total+1,1);
                vector<char> used(total+1);
                for(auto [i,d]:rows){{
                    int& k=next[d];
                    while(used[k*d])k++;
                    used[k*d]=true;
                    ans[i]={value};
                }}
            }}
            return ans;
        }}"""


def infer_powers(s, oracle, seed, log, n, k, e):
    l, h = s.small_bounds(n)
    a, b = s.word_bounds(e, False)
    if (
        set(s.output) - {"type", "length", "line"}
        or s.output.get("length") != n
        or s.fields[n]["min"] != 1
        or l != 1
        or h < 4
        or a != 1
        or b < 4
        or e.get("total", 20) < 16
        or len(e["alphabet"]) < 2
        or not e["alphabet"].isascii()
    ):
        return []

    def pack(*words):
        return {n: len(words), k: list(words)}

    x, y = e["alphabet"][:2]
    u, v, w = oracle.ask(pack(x, x, x))
    gain, bias = v - u, 2 * u - v
    if not gain or w - v != gain or max(abs(gain), abs(bias)) > 10**9:
        return []
    models = [PowerAllocation(n, k, r, q, gain, bias) for r, q in product((False, True), repeat=2)]

    def probes():
        for first in (x, x + y, y + x):
            yield pack(first, first[::-1], first)
            yield pack(first * 2, first, first)
            yield pack(first, first, first * 2, first)
            yield pack(first * 2, first * 2, first, first)
        rng = Random(seed)
        for _ in range(20):
            yield pack(*rng.choices((x, y, x * 2, x + y, x * 3, y + x), k=4))

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class Overwrite:
    word: str
    budget: str
    pattern: str
    symbols: int
    mod: int

    def describe(self):
        return {"topology": "interval actions", "operator": "overwrite preimages", **asdict(self)}

    def evaluate(self, x):
        # Undo the operations without assuming that the overwritten cells
        # have unique owners. Erasing a cell makes it a wildcard.
        w = x[self.word]
        span = len(self.pattern)
        windows = []
        for i in range(len(w) - span + 1):
            bad = sum(1 << (i + j) for j, c in enumerate(self.pattern) if w[i + j] != c)
            windows.append((bad, ((1 << span) - 1) << i))
        seen = {0}
        layer = seen
        for _ in range(min(x[self.budget], len(w))):
            layer = {t | mask for t in layer for bad, mask in windows if not bad & ~t} - seen
            if not layer:
                break
            seen.update(layer)
        # Distinct original words are classified by positions differing
        # from the target, not by the particular sequence of erasures.
        for i in range(len(w)):
            seen.update({m ^ (1 << i) for m in seen if (m >> i) & 1})
        return sum((self.symbols - 1) ** m.bit_count() for m in seen) % self.mod

    def bounded_evaluate(self, x):
        if len(x[self.word]) <= 13:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.word]["length"]]["max"]
        k = min(n, s.fields[self.budget]["max"])
        width = len(self.pattern) - 1
        states = 1 << (2 * width)
        if n >= 1 << 28:
            return
        cells = 2 * states * (k + 1)
        work = states * (k + 1) * (2 * n - k + 2 * width + 2)
        yield Plan(
            "overwrite-closure",
            "O(4^L N min(N,K))",
            work + 30 * n,
            cells + 12 * n,
            s.input_bytes() + cells * 4 + 128 * n + 65536,
            "modint",
            (
                "one operation replaces a contiguous interval by a fixed word of distinct letters",
                "the budget is an upper bound and each original word contributes once",
            ),
        )

    def cpp(self, plan):
        from pathlib import Path

        return (
            Path(__file__)
            .with_name("overwrite.cpp.in")
            .read_text()
            .replace("@MOD", str(self.mod))
            .replace("@Q", str(self.symbols))
            .replace("@PATTERN", json.dumps(self.pattern))
            .replace("@D", str(len(self.pattern) - 1))
            .replace("@WORD", self.word)
            .replace("@LIMIT", self.budget)
        )


def infer_overwrite(s, oracle, seed, log):
    from itertools import permutations

    p = s.output.get("modulus", 0)
    if (
        s.kind != "modular"
        or not 2 <= p < 1 << 31
        or s.missing is not None
        or s.domain.constraints
        or s.domain.cases
        or s.shifted
        or len(s.fields) != 3
        or len(s.lengths) != 1
    ):
        return []
    (n,) = s.lengths
    words = [k for k, f in s.fields.items() if f["type"] == "string" and f.get("length") == n]
    if len(words) != 1:
        return []
    (word,) = words
    (budget,) = s.fields.keys() - {word, n}
    alphabet = s.fields[word]["alphabet"]
    q = len(alphabet)
    lo, hi = s.small_bounds(n)
    if (
        not 2 <= q <= 6
        or not alphabet.isascii()
        or not 1 <= lo <= hi <= 13
        or hi < 4
        or s.fields[word].get("offset")
        or s.fields[budget]["type"] not in ("int", "int64")
        or s.fields[budget]["min"] != 0
        or s.small_bounds(budget)[0] != 0
        or s.small_bounds(budget)[1] < 2
    ):
        return []

    def point(w, k):
        return {word: w, n: len(w), budget: k}

    # The cost-zero ball is a singleton. At radius one the preimages
    # of distinct matches can intersect only at the target itself.
    if oracle.ask(point(alphabet[0] * lo, 0)) != 1:
        return []
    live = [
        "".join(row)
        for width in range(2, min(q, hi - 1, 4) + 1)
        for row in permutations(alphabet, width)
        if pow(q, width, p) != 1
    ]
    while len(live) > 1:
        # Pack several candidates into a legal probe, saving calls on
        # negative responses without relying on arbitrary long inputs.
        w = live[0]
        for t in live[1:]:
            if len(w) + len(t) > hi:
                break
            if t not in w:
                w += t
        w = w.ljust(max(lo, len(w)), w[-1])
        y = oracle.ask(point(w, 1))
        survivors = [t for t in live if (1 + w.count(t) * (q ** len(t) - 1)) % p == y]
        if len(survivors) == len(live):
            w = live[0].ljust(max(lo, len(live[0])), live[0][-1])
            y = oracle.ask(point(w, 1))
            survivors = [t for t in live if (1 + w.count(t) * (q ** len(t) - 1)) % p == y]
            if len(survivors) == len(live):
                return []
        live = survivors
    if not live:
        return []
    target = live[0]
    model = Overwrite(word, budget, target, q, p)

    def probes():
        rng = Random(seed)
        limit = s.small_bounds(budget)[1]
        for i in range(16):
            extra = hi - len(target)
            left = i % (extra + 1)
            w = target[0] * left + target + target[-1] * (extra - left)
            if i % 3 == 2:
                w = (target * (1 + hi // len(target)))[:hi]
            yield point(w, min(limit, 1 + i % 5))
        for i in range(24):
            yield s.draw(rng, i)

    return identify(s, oracle, [model], probes(), log)
