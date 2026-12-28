"""Learn symmetric pair contributions from aggregate answers on short collections."""

import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from identify import observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


def basis(x):
    return (1, x, x * (x - 1) // 2)


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@dataclass(frozen=True)
class Overlap:
    field: str
    collection: bool
    vector: bool
    reverse: bool
    weights: tuple = ()

    def features(self, x):
        text = x[self.field]
        if self.collection:
            words = [s[::-1] for s in text] if self.reverse else text
        else:
            words = [text[: i + 1][::-1] if self.reverse else text[i:] for i in range(len(text))]
        rows = [list(basis(len(w))) + [0] * 3 for w in words]
        for i, a in enumerate(words):
            for j in range(i):
                for k, v in enumerate(basis(common(a, words[j])), 3):
                    rows[i][k] += v
                    if self.vector:
                        rows[j][k] += v
        return rows if self.vector else [[sum(row[k] for row in rows) for k in range(6)]]

    def evaluate(self, x):
        values = [sum(w * v for w, v in zip(self.weights, row, strict=True)) for row in self.features(x)]
        return values if self.vector else values[0]

    def describe(self):
        return {
            "topology": "pairwise",
            "basis": ["1", "length", "binomial(length,2)"],
            "diagonal": self.weights[:3],
            "overlap": self.weights[3:],
            **asdict(self),
        }

    def plans(self, schema):
        s = schema.fields[self.field]
        n = schema.fields[s["length"]]["max"]
        if self.collection:
            spec = s["element"]
            total = min(n * spec["max_size"], spec.get("total", n * spec["max_size"]))
            width = min(total, spec["max_size"])
            size = total + n
        else:
            size = width = n
            total = n * (n + 1) // 2
        if size >= 2**30:
            return

        def bound(coeff):
            return sum(abs(w) * v for w, v in zip(coeff, basis(width), strict=True))

        # A pair's common length cannot exceed either member's length.
        # For the scalar readout charge each pair to both endpoints.
        if self.vector:
            limit = bound(self.weights[:3]) + max(0, n - 1) * bound(self.weights[3:])
        else:
            diag = n * bound(self.weights[:3])
            a, b, c = map(abs, self.weights[3:])
            pairs = max(0, n - 1) * (n * a + total * (b + c * width)) // 2
            limit = diag + pairs
        if (
            limit >= 2 ** (31 if schema.kind == "int" else 63)
            or max(bound(self.weights[:3]), bound(self.weights[3:]) * max(1, n - 1)) >= 2**63
        ):
            return
        yield Plan("lcp-stack", "O(total length + N)", 120 * size, size, 96 * size + 64 * n)

    def cpp(self, plan):
        terms = ("1", "h", "(h * (h - 1) / 2)")
        src = Path(__file__).with_name("overlap.cpp.in").read_text()
        if self.collection:
            prepare = """
            // 各単語の開始位置と長さを保存し、区切り文字を入れて連結する。
            for(int i=0;i<n;++i){
                auto word = x.@FIELD[i];
                @REVERSE
                start.push_back(text.size());
                width.push_back(word.size());
                text += word;
                text += char(0);
            }"""
        else:
            prepare = """
            // 各位置からの接尾辞を一つの要素として扱う。
            auto word = x.@FIELD;
            @REVERSE
            text = move(word);
            for(int i=0;i<n;++i){
                int j = @POSITION;
                start.push_back(j);
                width.push_back(n-j);
            }"""
        for key, value in {
            "PREPARE": prepare,
            "REVERSE": "ranges::reverse(word);" if self.reverse else "",
            "FIELD": self.field,
            "POSITION": "n-1-i" if self.reverse else "i",
            "DIAGONAL": linear_cpp(self.weights[:3], terms),
            "PAIR": linear_cpp(self.weights[3:], terms),
            "RESULT": "Answer result(n);" if self.vector else "Answer result = 0;",
            "ADD": "result[i] +=" if self.vector else "result +=",
            "RIGHT": "scan(-1);" if self.vector else "",
        }.items():
            src = src.replace("@" + key, value)
        return src


def layout(schema):
    if (
        schema.kind not in ("vector", "int64", "int")
        or schema.output.get("modulus")
        or schema.shifted
        or len(schema.fields) != 2
    ):
        return None
    for key, spec in schema.fields.items():
        collection = spec["type"] == "array" and spec["element"]["type"] == "word"
        if not collection and (spec["type"] != "string" or spec.get("offset") or spec.get("spaced")):
            continue
        name = spec["length"]
        if schema.kind == "vector" and schema.output["length"] != name:
            continue
        if schema.small_bounds(name)[1] > 48 or (
            collection and schema.word_bounds(spec["element"], False)[1] > 64
        ):
            continue
        return Overlap(key, collection, schema.kind == "vector", False)
    return None


def examples(schema, model, seed):
    rng = random.Random(seed)
    key = model.field
    spec = schema.fields[key]
    length = spec["length"]
    low, high = schema.small_bounds(length)
    if model.collection:
        elem = spec["element"]
        a, b = schema.word_bounds(elem, False)
    else:
        elem = spec
    alphabet = elem["alphabet"]
    for i in range(32):
        n = max(low, min(high, 1 + i % 9))
        if model.collection:
            h = rng.randint(a, b)
            words = [alphabet[0] * h] * n
            if i >= 9:
                # Intervene on just one side of a pair to distinguish direction
                # and separate self-contributions from interactions.
                words = [alphabet[0] * rng.randint(a, b) for _ in words]
                j = rng.randrange(n)
                w = words[j]
                k = rng.randrange(len(w))
                words[j] = w[:k] + alphabet[-1] + w[k + 1 :]
            if "total" in elem and sum(map(len, words)) > elem["total"]:
                continue
        else:
            words = "".join(rng.choices(alphabet[: 1 + i // 9], k=n))
        x = {length: n, key: words}
        if schema.domain.legal(x):
            yield x


def infer_overlap(schema, oracle, seed, log):
    if result := infer_incidence(schema, oracle, log):
        return result
    model = layout(schema)
    if not model:
        return []
    if model.collection and (pool := infer_word_cost(schema, oracle, model, seed, log)):
        return pool
    for x in examples(schema, model, seed):
        oracle.ask(x)
    samples = list(observations(schema, oracle))
    found = []
    for reverse in (False, True):
        hypothesis = replace(model, reverse=reverse)

        def rows(hypothesis=hypothesis):
            for x, y in samples:
                oracle.budget.remaining()
                yield from zip(hypothesis.features(x), y if model.vector else [y], strict=True)

        weights = fit_integer(rows())
        if weights and any(weights[4:]):
            found.append(replace(hypothesis, weights=weights))
    log("pairwise", consistent=len(found), observations=len(samples))
    return found


@dataclass(frozen=True)
class Neighbor:
    field: str
    reverse: bool
    weights: tuple
    maximize: bool

    def describe(self):
        return {"topology": "best prior overlap", **asdict(self)}

    def evaluate(self, x):
        words = x[self.field]
        if self.reverse:
            words = [w[::-1] for w in words]
        c, a, b, d = self.weights
        op = max if self.maximize else min
        return [
            c + a * len(v) + op([0] + [b * len(u) + d * common(u, v) for u in words[:i]])
            for i, v in enumerate(words)
        ]

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 128:
            return self.evaluate(x)

    def plans(self, s):
        t = s.fields[self.field]
        item = t["element"]
        n = s.fields[t["length"]]["max"]
        length = n * item["max_size"]
        size = min(length, item.get("total", length)) + 1
        alpha = len(item["alphabet"])
        if size * alpha >= 2**29 or sum(map(abs, self.weights)) * item["max_size"] >= 2**61:
            return
        yield Plan(
            "prefix-nearest",
            "O(Σ length)",
            size * (alpha + 12),
            size * (alpha + 1),
            s.input_bytes() + size * (4 * alpha + 24) + n * 8 + 65536,
        )

    def cpp(self, plan):
        c, a, b, d = self.weights
        opt = "max" if self.maximize else "min"
        # Compress only symbols that actually occur. All words can
        # then be stored as a single array of fixed width rows.
        return f"""
        Answer solve(const Input& x){{
            int code[256]={{}},width=0;
            int total=1;
            for(const auto& w:x.{self.field}){{
                total+=w.size();
                for(unsigned char v:w)if(!code[v])code[v]=++width;
            }}
            vector<int> edges(total*width);
            vector<long long> best(total,{"LLONG_MIN" if self.maximize else "LLONG_MAX"});
            int used=1;
            Answer ans;
            for(auto w:x.{self.field}){{
                {"ranges::reverse(w);" if self.reverse else ""}
                long long cost=0,len=w.size(),depth=0;
                int v=0;
                // 共通部分の各長さで、先に現れた文字列の最良値を参照してから更新する。
                for(unsigned char ch:w){{
                    int& next=edges[v*width+code[ch]-1];
                    ++depth;
                    if(next)cost={opt}(cost,best[next]+({d}LL)*depth);
                    else next=used++;
                    v=next;
                    best[v]={opt}(best[v],({b}LL)*len);
                }}
                ans.push_back({c}LL+({a}LL)*len+cost);
            }}
            return ans;
        }}"""


def overlap_length(a, b):
    return next(i for i in range(min(len(a), len(b)), -1, -1) if a.endswith(b[:i]))


@dataclass(frozen=True)
class WordRoute:
    field: str
    unit: int
    start: int
    gain: int
    prune: bool

    def describe(self):
        return {"topology": "overlap graph", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        words = x[self.field]
        if self.prune:
            words = [a for a in set(words) if not any(a != b and a in b for b in words)]
        n = len(words)
        w = [[overlap_length(a, b) for b in words] for a in words]

        @cache
        def best(i, rest):
            return max((w[i][j] + best(j, rest - {j}) for j in rest), default=0)

        ids = frozenset(range(n))
        return (
            self.start + self.unit * sum(map(len, words)) - self.gain * max(best(i, ids - {i}) for i in ids)
        )

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 8 and sum(map(len, x[self.field])) <= 256:
            return self.evaluate(x)

    def plans(self, s):
        t = s.fields[self.field]
        item = t["element"]
        n = s.fields[t["length"]]["max"]
        length = n * item["max_size"]
        size = min(length, item.get("total", length))
        if n > 23 or size >= 2**29 or abs(self.start) + (abs(self.unit) + self.gain) * size >= 2**52:
            return
        count = n * (1 << n)
        work = 3 * n * (n - 1) * (1 << n) // 4 + 2 * count + 18 * n * size
        yield Plan(
            "overlap-route",
            "O(N Σ length + N² 2^N)",
            work,
            count + n * n,
            s.input_bytes() + 8 * count + 40 * size + 65536,
        )

    def cpp(self, plan):
        from route_fold import subset_routes

        seeds = "for(int i=0;i<k;++i)dp[(1<<i)*k+i]=0;"

        def add(lhs, w):
            return f"{lhs}=max({lhs},v+{w});"

        prune = "if(match==len && (s[i].size()>s[j].size() || i<j))omit[j]=true;" if self.prune else ""
        return f"""#include <atcoder/string>
        Answer solve(const Input& x){{
            using V=long long;
            const auto& s=x.{self.field};
            const int n=s.size();
            vector link(n,vector<int>(n));
            vector<bool> omit(n);
            // Z アルゴリズムで包含関係と、末尾から次の先頭へ重なる長さを調べる。
            for(int i=0;i<n;++i)for(int j=0;j<n;++j)if(i!=j){{
                string t=s[j]+char(0)+s[i];
                auto z=atcoder::z_algorithm(t);
                int len=s[j].size();
                for(int p=len+1;p<ssize(t);++p){{
                    int match=z[p];
                    {prune}
                    if(p+match==ssize(t))link[i][j]=max(link[i][j],match);
                }}
            }}
            vector<int> ids;
            long long length=0;
            for(int i=0;i<n;++i)if(!omit[i]){{
                ids.push_back(i);
                length+=s[i].size();
            }}
            const int k=ids.size();
            vector w(k,vector<int>(k));
            for(int i=0;i<k;++i)for(int j=0;j<k;++j)w[i][j]=link[ids[i]][ids[j]];
            {subset_routes("-1", seeds, add)}
            auto best=*max_element(dp.end()-k,dp.end());
            return {self.start}LL+({self.unit}LL)*length-{self.gain}LL*best;
        }}"""


def infer_word_cost(s, oracle, model, seed, log):
    from identify import identify

    name = model.field
    spec = s.fields[name]
    t = spec["element"]
    n = spec["length"]
    low, high = s.small_bounds(n)
    a, b = s.word_bounds(t, False)
    if (
        low != 1
        or high < 4
        or a != 1
        or b < 4
        or len(t["alphabet"]) < 2
        or not t["alphabet"].isascii()
        or t.get("total", 12) < 12
        or s.domain.constraints
    ):
        return []

    def ask(*words):
        y = oracle.ask({n: len(words), name: list(words)})
        return y[-1] if model.vector else y

    A, B = t["alphabet"][:2]
    v = ask(A)
    slope = ask(A + A) - v
    c = v - slope
    if ask(B + B + A) != c + 3 * slope:
        return []
    pool = []
    if model.vector:
        active = []
        # An improvement over the singleton exposes the pair term
        # without censoring by the empty competitor.
        for u, w in (
            (A, A),
            (A + A, A + A),
            (A * 2 + B, A * 2),
            (B + A * 2, A * 2),
            (A * 2, A * 2 + B),
            (A, B),
            (A * 3, B + A * 2),
        ):
            diff = ask(u, w) - c - slope * len(w)
            if diff:
                active.append((u, w, diff))
        for rev in (False, True):
            rows = [([len(u), common(u[::-1], w[::-1]) if rev else common(u, w)], y) for u, w, y in active]
            if rows and (coeff := fit_integer(rows, unique=True)):
                base, delta = coeff
                if delta and base * delta <= 0:
                    pool.append(Neighbor(name, rev, (c, slope, base, delta), delta > 0))
    elif high <= 9 and slope > 0 and s.kind == "int64":
        gain = c + 4 * slope - ask(A + A, A + B)
        if gain > 0:
            pool = [WordRoute(name, slope, c, gain, omit) for omit in (True, False)]

    def probes():
        for words in (
            [A, B + A + B],
            [A, A, A],
            [A + B, A + A, B + B],
            [B + A, B + A + B, B + B + A],
            [A * 2 + B, B + A, B * 2 + A, A + B],
        ):
            yield {n: len(words), name: words}
        yield from examples(s, model, seed)

    return identify(s, oracle, pool, probes(), log)


@dataclass(frozen=True)
class Incidence:
    field: str
    words: bool
    weights: tuple = ()

    def describe(self):
        return dict(topology="multiset", operator="ternary incidence", **asdict(self))

    def features(self, x):
        from collections import Counter

        counts = Counter(map(int, x[self.field]))
        n = sum(counts.values())
        out = [1, n, n * n, n**3, 0, 0, 0]
        for a, p in counts.items():
            for b, q in counts.items():
                for j, c in enumerate((a + b, a * b, a ^ b), 4):
                    out[j] += p * q * counts[c]
        return out

    def evaluate(self, x):
        return sum(c * y for c, y in zip(self.weights, self.features(x), strict=True))

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 48 and (not self.words or all(len(t) < 500 for t in x[self.field])):
            return self.evaluate(x)

    def plans(self, s):
        a = s.fields[self.field]
        n = s.fields[a["length"]]["max"]
        digits = a["element"]["max_size"] if self.words else 19
        limbs = (digits * 3322 + 63999) // 64000
        if n**3 * sum(map(abs, self.weights)) >= 2**62 or max(n, digits) >= 2**30:
            return
        # Estimate word operations with an output-length rejection before
        # multiplication. If a product can occur, its factors have at most
        # limbs+2 words in total.
        work = 2 * digits * n * limbs
        for j, w in enumerate(self.weights[4:]):
            if w:
                work += n * (n + 1) // 2 * (2 * n.bit_length() + ((limbs + 2) ** 2 // 4 if j == 1 else limbs))
        yield Plan(
            "ternary-incidence",
            "O(N² (B² + B log N))",
            work,
            n,
            65536 + s.input_bytes() + n * (256 + 16 * limbs),
            "cpp_int",
            (
                "ordered triples with repetition",
                "exact keys for the value histogram",
                "tree comparisons counted separately from limb arithmetic",
            ),
        )

    def cpp(self, plan):
        if self.words:
            parse = """
            Big v=0;
            for(char c:t)v=v*10+(c-'0');
            ++freq[v];"""
        else:
            parse = "++freq[t];"
        expressions = []
        for j, (w, op) in enumerate(zip(self.weights[4:], ("+", "*", "^"), strict=True)):
            if not w:
                continue
            term = f"add(a{op}b,{w}LL);"
            if j == 1:
                term = "if(!a||!b||msb(a)+msb(b)<=top)" + term
            expressions.append(term)
        init = linear_cpp(self.weights[:4], ("1", "n", "n*n", "n*n*n"))
        return f"""#include <boost/multiprecision/cpp_int.hpp>
        Answer solve(const Input& x){{
            using Big=boost::multiprecision::cpp_int;
            map<Big,long long> freq;
            for(const auto& t:x.{self.field}){{{parse}}}
            long long n=x.{self.field}.size(),ans={init};
            {"auto top=freq.rbegin()->first==0?0U:msb(freq.rbegin()->first);" if self.weights[5] else ""}
            // 2 値を固定し、残りの値の出現数を調べる。異なる 2 値は両方の順序を数える。
            for(auto it=freq.begin();it!=freq.end();++it)for(auto jt=it;jt!=freq.end();++jt){{
                const auto& a=it->first;
                const auto& b=jt->first;
                long long ways=it->second*jt->second*(it==jt?1:2);
                auto add=[&](const Big& v,long long w){{
                    auto pos=freq.find(v);
                    if(pos!=freq.end())ans+=ways*pos->second*w;
                }};
                {"".join(expressions)}
            }}
            return ans;
        }}"""


def infer_incidence(s, oracle, log):
    from identify import identify
    from linear_fit import extend_basis

    if (
        s.domain.cases
        or s.domain.constraints
        or s.shifted
        or s.kind != "int64"
        or len(s.lengths) != 1
        or len(s.fields) != 2
    ):
        return []
    n = next(iter(s.lengths))
    (f,) = s.fields.keys() - {n}
    if s.fields[f]["type"] != "array" or s.small_bounds(n)[0] != 1 or not 4 <= s.small_bounds(n)[1] <= 24:
        return []
    e = s.fields[f]["element"]
    words = e["type"] == "word"
    if words:
        if (
            set(e["alphabet"]) != set("0123456789")
            or s.word_bounds(e, False)[0] != 1
            or s.word_bounds(e, False)[1] > 100
            or "total" in e
        ):
            return []
    elif (
        e["type"] not in ("int", "int64")
        or e["min"] < 0
        or s.small_bounds(f + "[$i]")[0] != 0
        or s.small_bounds(f + "[$i]")[1] < 7
    ):
        return []

    def case(seq):
        return {n: len(seq), f: list(map(str, seq)) if words else list(seq)}

    def probes():
        from itertools import combinations_with_replacement

        for t in ((2, 3, 6), (1, 2, 3), (2, 2, 4), (0, 0, 0), (1, 1, 1), (1, 2, 2, 4), (3, 4, 7), (2, 5, 7)):
            yield case(t)
        for i in range(1, 5):
            for t in combinations_with_replacement(range(6), i):
                yield case(t)

    shape = Incidence(f, words)
    pivots = {}
    rows = []
    for x in probes():
        features = shape.features(x)
        if extend_basis(pivots, features, 0) is False:
            continue
        rows.append((features, oracle.ask(x)))
        if len(rows) == 7:
            break
    weights = fit_integer(rows, unique=True)
    if not weights or not any(weights[4:]):
        return []
    model = replace(shape, weights=tuple(weights))
    return identify(s, oracle, [model], probes(), log)
