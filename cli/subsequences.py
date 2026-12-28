"""Invert the sum over position subsets and probe the contribution of one whole word."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from math import lcm
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from selected_join import Join
from selected_sum import Diagonal, Section


@dataclass(frozen=True)
class Predictor:
    key: str
    mod: int
    vector: bool
    rule: tuple

    def describe(self):
        return {"topology": "subsequence", "operator": "affine-continuation", **asdict(self)}

    def evaluate(self, x):
        # Direct semantics using the last d selected values.
        d = len(self.rule) - 1
        dp = {(0, ()): 1}
        for v in x[self.key]:
            for (k, tail), count in list(dp.items()):
                if k >= d and sum(c * t for c, t in zip(self.rule, (*tail, 1), strict=True)) != v:
                    continue
                state = (k + 1, (*tail, v)[-d:])
                dp[state] = (dp.get(state, 0) + count) % self.mod
        result = [0] * len(x[self.key])
        for (k, _), w in dp.items():
            if k:
                result[k - 1] = (result[k - 1] + w) % self.mod
        return result if self.vector else sum(result) % self.mod

    def plans(self, schema):
        f = schema.fields[self.key]
        n = schema.fields[f["length"]]["max"]
        d = len(self.rule) - 1
        top = max(abs(f["element"]["min"]), abs(f["element"]["max"]), 1)
        if n >= 2**30 or top * (1 + sum(map(abs, self.rule))) >= 2**62:
            return
        # For a fixed required symbol at most d-1 recent values remain free.
        # Scalar readout can discard the exact length as soon as the guard applies.
        layers = n if self.vector else d
        cells = (layers + 1) * n**d
        ops = n * (layers + 1) * (1 + n ** (d - 1)) * (4 + 2 * d * n.bit_length())
        yield Plan(
            "selection-prediction",
            "O(layers × N^d log N)",
            ops,
            cells,
            schema.input_bytes() + cells * (96 + 8 * d) + 65536,
            "modint",
            ("each window uniquely determines its next symbol",),
        )

    def cpp(self, plan):
        d = len(self.rule) - 1
        need = linear_cpp((1, -self.rule[-1]), ("v", "1"))
        step = []
        for j, c in enumerate(reversed(self.rule[:-1])):
            step.append(linear_cpp((c, int(j + 1 < d)), ("v", f"state[{j + 1}]")))
        # Scalar readout also updates the saturated layer. Buffer this range to
        # prevent newly inserted states from consuming the same symbol twice.
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int d={d};
            using State=array<long long,d>;
            const int n=x.{self.key}.size();
            vector<map<State,Mint>> ways({"n" if self.vector else "d"}+1);
            ways[0][{{}}]=1;
            {"vector<Mint> totals(n);" if self.vector else "Mint ans=0;"}
            int seen=0;
            for(long long v:x.{self.key}){{
                // 各状態には、次の d 個の予測に対する過去の要素の寄与を持つ。
                const long long need={need};
                State lower;
                lower.fill(LLONG_MIN);
                lower[0]=need;
                for(int k={"seen" if self.vector else "min(seen,d)"};k>=0;--k){{
                    // 今の要素で延長できる範囲だけを走査する。
                    auto& row=ways[k];
                    auto it=k<d?row.begin():row.lower_bound(lower);
                    {"vector<pair<State,Mint>> updates;" if not self.vector else ""}
                    for(;it!=row.end()&&(k<d||it->first[0]==need);++it){{
                        auto [state,count]=*it;
                        State next={{{", ".join(step)}}};
                        {"ways[k+1][next]+=count;totals[k]+=count;" if self.vector else "updates.emplace_back(next,count);ans+=count;"}
                    }}
                    {"for(auto [s,c]:updates)ways[min(k+1,d)][s]+=c;" if not self.vector else ""}
                }}
                ++seen;
            }}
            {"Answer ans;for(auto v:totals)ans.push_back(v.val());return ans;" if self.vector else "return ans.val();"}
        }}"""


def continuation(value, lo, hi):
    # Try successively longer suffixes. A rule must be determined by independent
    # positive rows, and classify every negative row on the same grid.
    grid = range(lo, min(lo + 5, hi + 1))
    if any(value((v,)) != 1 for v in grid):
        return
    for d in (1, 2):
        points = {a: value(a) for a in product(grid, repeat=d + 1)}
        if set(points.values()) == {1}:
            continue
        if not set(points.values()) <= {0, 1}:
            return
        rows = [((*a[:-1], 1), a[-1]) for a, b in points.items() if b]
        if len(rows) < d + 1:
            return
        rule = fit_integer(rows, unique=True)
        if not rule or not rule[0] or max(map(abs, rule)) > 64:
            return
        if all(
            (sum(c * v for c, v in zip(rule, (*a[:-1], 1), strict=True)) == a[-1]) == b
            for a, b in points.items()
        ):
            return rule
        return


def lattice(value, lo, hi):
    # Translate one selected value while the other k-1 coordinates are fixed.
    # Three hits fix a candidate period. Earlier misses also constrain its phase.
    rules = []
    for k in range(1, 5):
        hits = []
        for v in range(lo, min(lo + 36, hi + 1)):
            bit = value((lo,) * (k - 1) + (v,))
            if bit not in (0, 1):
                return
            if bit:
                hits.append(v)
                if len(hits) == 3:
                    break
        if len(hits) != 3:
            return
        a, b, c = hits
        p = b - a
        if c - b != p or a - lo >= p:
            return
        rules.append((k, p, (a + lo * (k - 1)) % p))
    period = fit_integer([((1, k), p) for k, p, _ in rules])
    if not period or period[1] < 0 or max(p for _, p, _ in rules) == 1:
        return
    # Distinct lifts of the phase must agree for all k, up to an integer
    # multiple of the period polynomial.
    phases = [
        (a, b)
        for a, b in product(range(-4, 5), repeat=2)
        if all((a + b * k - r) % p == 0 for k, p, r in rules)
    ]
    if not phases:
        return
    u, v = min(phases, key=lambda t: sum(map(abs, t)))
    c, d = period
    for a, b in phases:
        if d and ((b - v) % d or (a - u) * d != (b - v) * c):
            return
    return period, (u, v)


def infer_subsequences(schema, oracle, seed, log):
    if schema.domain.constraints and (runs := infer_run_words(schema, oracle, seed, log)):
        return runs
    if schema.kind == "modular" and schema.domain.structural:
        from selected_sum import infer_moments

        return infer_moments(schema, oracle, seed, log)
    shape = schema.integer_sequence(1)
    if shape and not shape[2] and schema.kind in ("int", "int64"):
        return infer_blocks(schema, oracle, seed, log, *shape[:2])
    if not shape or "modulus" not in schema.output:
        return []
    n, key, args = shape
    vector = schema.kind == "vector"
    if vector and (args or schema.output["length"] != n):
        return []
    low, high = schema.small_bounds(n)
    lo, hi = schema.small_bounds(key + "[$i]")
    if low != 1 or not 5 <= high <= 16 or hi - lo < 3 or schema.fields[n]["min"] != 1:
        return []
    mod = schema.output["modulus"]
    lo = max(lo, min(hi - 3, 1))
    rng = Random(seed ^ 0x3BD17)

    def ask(word, t=None):
        obj = {n: len(word), key: list(word)}
        if args:
            obj[args[0]] = t
        return oracle.ask(obj)

    @cache
    def value(word, t=None):
        # A length-indexed answer exposes the top coefficient directly.
        # Otherwise invert by inclusion-exclusion, preserving order and
        # multiplicity even when many index subsets give the same word.
        if vector:
            return ask(word)[-1]
        signed = Counter({(): 1})
        for v in word:
            nxt = Counter()
            for w, c in signed.items():
                nxt[w + (v,)] += c
                nxt[w] -= c
            signed = nxt
        return sum(c * ask(w, t) for w, c in signed.items() if w) % mod

    trials = []
    if args:
        low_t, high_t = schema.small_bounds(args[0])
        length = min(high, high_t, 8)
        if not (lo <= 1 <= hi and low_t <= 1 and length >= 5):
            return []
        # A repeated unit has sum k and idempotent join 1. Isolate the
        # cardinality weights on each candidate axis before combining them.
        for additive in (True, False):
            unit = [value((1,) * k, k if additive else 1) for k in range(1, length + 1)]
            q = next(
                (p for p in range(1, length // 2 + 1) if all(v == unit[i % p] for i, v in enumerate(unit))),
                None,
            )
            if not q or not any(unit):
                continue
            weights = (unit[q - 1], *unit[: q - 1])
            if additive:
                trials.append(Section(key, args[0], mod, weights))
            else:
                # Separate the two partial orders even if pairs have zero weight.
                k = next(i for i in range(2, length + 1) if weights[i % q])
                for a, b in product(range(1, min(hi, 8) + 1), repeat=2):
                    targets = (lcm(a, b), a | b)
                    if targets[0] == targets[1] or max(targets) > high_t:
                        continue
                    word = (a,) + (b,) * (k - 1)
                    hits = [value(word, t) for t in targets]
                    for j, op in enumerate(("lcm", "or")):
                        if hits[j] == weights[k % q] and not hits[1 - j]:
                            trials.append(Join(key, args[0], mod, weights, op))
                    break
    else:
        if rule := lattice(value, lo, hi):
            trials.append(Diagonal(key, mod, vector, *rule))
        if prediction := continuation(value, lo, hi):
            trials.append(Predictor(key, mod, vector, prediction))

    good = []
    for model in trials:
        if not list(model.plans(schema)) or not matches_observations(schema, model, oracle):
            continue
        probes = []
        for i in range(20):
            size = rng.randint(2, min(8, high))
            word = [rng.randint(lo, min(hi, lo + 8)) for _ in range(size)]
            if isinstance(model, Join):
                t = rng.randint(1, min(hi, high_t, 48))
                choices = [
                    v for v in range(1, t + 1) if (t % v == 0 if model.operation == "lcm" else v | t == t)
                ]
                if i % 2:
                    word = rng.choices(choices, k=size)
                probes.extend((word, z) for z in (t - 1, t, t + 1) if low_t <= z <= high_t)
            elif args:
                t = min(high_t, sum(word[: rng.randint(1, size)]))
                probes.extend((word, z) for z in (t - 1, t, t + 1) if low_t <= z <= high_t)
            elif isinstance(model, Predictor):
                d = len(model.rule) - 1
                if i % 2:
                    for j in range(d, size):
                        v = sum(c * t for c, t in zip(model.rule, (*word[j - d : j], 1), strict=True))
                        if lo <= v <= hi:
                            word[j] = v
                probes.append((word, None))
            else:
                p = model.period[0] + model.period[1] * size
                target = model.residue[0] + model.residue[1] * size
                v = word[-1] + (target - sum(word)) % p
                probes.extend((word[:-1] + [z], None) for z in (v, v + 1) if z <= hi)
        for word, t in probes:
            obj = {n: len(word), key: word}
            if args:
                obj[args[0]] = t
            if model.evaluate(obj) != ask(word, t):
                break
        else:
            good.append(model)
    good = [m for m in good if matches_observations(schema, m, oracle)]
    if good:
        log("subsequence-inversion", projection=vector, models=[m.describe() for m in good])
    return good


@dataclass(frozen=True)
class Lexicographic:
    field: str
    rank: str
    alphabet: str
    minimum: int
    gap: int
    missing: str

    def describe(self):
        return dict(topology="ordered language", operator="unrank", **asdict(self))

    def evaluate(self, x):
        s = x[self.field]
        words = set()

        def extend(i, prefix):
            for j in range(i, len(s)):
                t = prefix + s[j]
                words.add(t)
                extend(j + self.gap + 1, t)

        extend(0, "")
        k = x[self.rank] - self.minimum
        if k >= len(words):
            return self.missing
        return sorted(words, key=lambda t: tuple(map(self.alphabet.index, t)))[k]

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        if n < 2**30:
            yield Plan(
                "lexicographic",
                "O(N × alphabet)",
                n * (2 * len(self.alphabet) + 4),
                3 * n + 1,
                s.input_bytes() + 24 * n + 8192,
            )

    def cpp(self, plan):
        import json

        return f"""Answer solve(const Input& x){{
            const auto& s=x.{self.field};
            int n=s.size();
            unsigned long long k=x.{self.rank}{" + 1ULL" if not self.minimum else ""};
            constexpr string_view alphabet={json.dumps(self.alphabet)};
            constexpr int gap={self.gap};
            string ans;
            vector<unsigned long long> count(n+1,1);
            array<vector<int>,128> pos;
            // 各文字の最初の出現だけを使うと、同じ文字列を重複して数えない。
            // 空の続きを含め、指定順位を超える個数は切り詰める。
            for(int i=n-1;i>=0;--i){{
                pos[int(s[i])].push_back(i);
                for(int c:alphabet)if(!pos[c].empty()){{
                    auto v=count[min(n,pos[c].back()+1+gap)];
                    count[i]+=min(v,k-count[i]);
                }}
            }}
            // 先頭文字ごとの区間を順に飛ばし、目的の文字だけを確定する。
            for(int i=0;k;){{
                bool found=false;
                for(int c:alphabet){{
                    auto& a=pos[c];
                    while(!a.empty()&&a.back()<i)a.pop_back();
                    if(a.empty())continue;
                    int j=min(n,a.back()+1+gap);
                    if(k>count[j]){{k-=count[j];continue;}}
                    ans+=char(c); --k; i=j; found=true;
                    break;
                }}
                if(!found)return {json.dumps(self.missing)};
            }}
            return ans;
        }}"""


def infer_ordered(s, oracle, seed, log):
    from identify import identify

    if s.domain.constraints and not s.witness:
        from affine_selection import word_selection

        return word_selection(s, oracle, log)
    if s.witness or s.domain.constraints or len(s.fields) != 3:
        return []
    words = [k for k, v in s.fields.items() if v["type"] == "string"]
    if len(words) != 1:
        return []
    key = words[0]
    spec = s.fields[key]
    if spec.get("offset"):
        return []
    n = spec["length"]
    (k,) = set(s.fields) - {n, key}
    rank = s.fields[k]
    if rank["type"] not in ("int", "int64") or rank["min"] not in (0, 1):
        return []
    low, high = s.small_bounds(n)
    first, top = s.small_bounds(k)
    alphabet = "".join(sorted(set(spec["alphabet"])))
    if low > 1 or not 5 <= high <= 16 or first != rank["min"] or top < first + 3 or not alphabet.isascii():
        return []

    def obj(t, i):
        return {key: t, n: len(t), k: i + first}

    missing = oracle.ask(obj(alphabet[0], 1))
    if not missing.isascii() or len(missing) > 64:
        return []
    models = [
        Lexicographic(key, k, a, first, g, missing)
        for a in dict.fromkeys((alphabet, alphabet[::-1]))
        for g in range(4)
    ]

    def probes():
        rng = Random(seed)
        for t in (alphabet[0] * 5, (alphabet[-1] + alphabet[0]) * 2, alphabet[-1]):
            for i in range(4):
                yield obj(t, i)
        for _ in range(18):
            yield obj("".join(rng.choices(alphabet, k=rng.randint(2, high))), rng.randint(0, top - first))

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class Blocks:
    field: str
    low: int
    sizes: tuple
    rewards: tuple
    conflicts: tuple

    def describe(self):
        return {"topology": "subsequence", "operator": "ordered block exclusions", **asdict(self)}

    def evaluate(self, x):
        # Use the original subsequence semantics, without a next-position table.
        row = x[self.field]

        @cache
        def best(i, mask):
            if i == len(row):
                return 0
            y = best(i + 1, mask)
            a = row[i] - self.low
            if mask & self.conflicts[a]:
                return y
            left = self.sizes[a]
            for j in range(i, len(row)):
                left -= row[j] == row[i]
                if not left:
                    y = max(y, self.rewards[a] + best(j + 1, mask | (1 << a)))
                    break
            return y

        return best(0, 0)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        d = len(self.sizes)
        if n >= 2**29 or sum(self.rewards) >= 2 ** (31 if s.kind == "int" else 63):
            return
        states = 1 << d
        cells = states * 3 + (n + 1) * d
        yield Plan(
            "earliest-blocks",
            "O(D (N + 2^D))",
            5 * n * d + (3 * d + 8) * states,
            cells,
            4 * cells + s.input_bytes() + 65536,
        )

    def cpp(self, plan):
        from transducers import packed

        return f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.field};
            const int n=a.size();
            constexpr int d={len(self.sizes)};
            constexpr int need[]={{{packed(self.sizes)}}};
            constexpr long long gain[]={{{packed(self.rewards)}}};
            constexpr int forbid[]={{{packed(self.conflicts)}}};
            vector<array<int,d>> jump(n+1);
            jump[n].fill(n+1);
            // 各位置から同じ値を必要な回数選んだときの、最も早い終了位置を求める。
            for(int i=n-1;i>=0;--i){{
                jump[i]=jump[i+1];
                int v=a[i]-({self.low}LL),p=i+1;
                for(int j=1;j<need[v] && p<=n;++j){{
                    while(p<n && a[p]!=a[i])++p;
                    ++p;
                }}
                jump[i][v]=p;
            }}
            // 使用済みの値が同じなら、終了位置が早いほど残りの選択肢が多い。
            vector<int> finish(1<<d,n+1);
            vector<long long> score(1<<d);
            finish[0]=0;
            long long ans=0;
            for(int mask=0;mask<(1<<d);++mask){{
                int i=finish[mask];
                if(i>n)continue;
                ans=max(ans,score[mask]);
                for(int v=0;v<d;++v)if(!(mask&forbid[v])){{
                    int t=mask|(1<<v);
                    finish[t]=min(finish[t],jump[i][v]);
                    score[t]=score[mask]+gain[v];
                }}
            }}
            return ans;
        }}"""


def infer_blocks(s, oracle, seed, log, n, key):
    from identify import identify

    spec = s.fields[key]["element"]
    a, b = s.small_bounds(key + "[$i]")
    lo, hi = s.small_bounds(n)
    if (
        lo != 1
        or not 6 <= hi <= 20
        or a != spec["min"]
        or b != spec["max"]
        or not 2 <= b - a < 23
        or max(abs(a), abs(b)) >= 2**61
    ):
        return []

    def ask(row):
        return oracle.ask({key: row, n: len(row)})

    words = []
    rewards = []
    for v in range(a, b + 1):
        for d in range(1, min(hi // 3, 4) + 1):
            w = [v] * d
            y = ask(w)
            if y < 0:
                return []
            if not y:
                continue
            if ask(w + w) != y:
                return []
            words.append(w)
            rewards.append(y)
            break
        else:
            return []
    # The full two-block reward identifies a directed compatibility edge.
    # A conflicting pair can still yield the better of its individual blocks.
    masks = [0] * len(words)
    for i, u in enumerate(words):
        for j, v in enumerate(words):
            total = ask(u + v)
            if total == max(rewards[i], rewards[j]):
                masks[j] |= 1 << i
            elif total != rewards[i] + rewards[j]:
                return []
    if all(m == (1 << len(words)) - 1 for m in masks):
        return []
    model = Blocks(key, a, tuple(map(len, words)), tuple(rewards), tuple(masks))
    if not any(model.plans(s)):
        return []
    rng = Random(seed + 413)

    def probes():
        for i in range(25):
            row = [v for word in rng.choices(words, k=3) for v in word]
            if i % 2:
                rng.shuffle(row)
            if i % 3 == 0:
                row = rng.choices(range(a, b + 1), k=hi)
            yield {n: len(row), key: row}

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class RunWords:
    field: str
    lower: tuple
    upper: tuple
    order: str
    mod: int

    def describe(self):
        return dict(topology="distinct subsequences", operator="last run", **asdict(self))

    def evaluate(self, x):
        from itertools import groupby

        a = x[self.field]
        words = {()}
        for v in a:
            words.update([w + (v,) for w in words])

        def good(word):
            last = None
            for v, group in groupby(word):
                if last is not None and (self.order == "<" and last >= v or self.order == ">" and last <= v):
                    return False
                r = len(list(group))
                if (
                    r < self.lower[0] + v * self.lower[1]
                    or self.upper
                    and r > self.upper[0] + v * self.upper[1]
                ):
                    return False
                last = v
            return bool(word)

        return sum(map(good, words)) % self.mod

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 15:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        if n >= 1 << 28:
            return
        ordered = self.order != "!="
        yield Plan(
            "distinct-runs",
            "O(N log N)" if ordered else "O(N)",
            n * (20 + 3 * n.bit_length() * ordered),
            7 * n,
            s.input_bytes() + 96 * n + 65536,
            "modint",
            ("rightmost embedding for each final run size",),
        )

    def cpp(self, plan):
        low = linear_cpp(self.lower, ("1", "v"))
        high = linear_cpp(self.upper, ("1", "v")) if self.upper else "m"
        ordered = self.order != "!="
        prev = {"!=": "total-last[v]", "<": "tree.sum(1,v)", ">": "tree.sum(v+1,n+1)"}[self.order]
        return f"""#include <atcoder/modint>
        {"#include <atcoder/fenwicktree>" if ordered else ""}
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const auto& a=x.{self.field};
            int n=a.size();
            {"atcoder::fenwick_tree<Mint> tree(n+1);" if ordered else ""}
            vector<Mint> last(n+1);
            vector<vector<Mint>> prefixes(n+1);
            Mint total=0;
            for(long long v:a){{
                // v を末尾に付けられる列を、空列も含めて出現順に累積する。
                auto& p=prefixes[v];
                if(p.empty())p.push_back(0);
                p.push_back(p.back()+1+({prev}));
                // 末尾の v を右詰めで選ぶと、同じ列を一度だけ数えられる。
                long long m=p.size()-1,lo={low},hi=min(m,{high});
                Mint now=lo<=hi?p[m-lo+1]-p[m-hi]:Mint(0);
                total+=now-last[v];
                {"tree.add(v,now-last[v]);" if ordered else ""}
                last[v]=now;
            }}
            return total.val();
        }}"""


def infer_run_words(s, oracle, seed, log):
    from identify import identify

    if s.kind != "modular" or len(s.lengths) != 1 or len(s.fields) != 2 or s.domain.cases or s.shifted:
        return []
    (n,) = s.lengths
    (key,) = s.fields.keys() - {n}
    f = s.fields[key]
    if (
        s.domain.constraints != [{"kind": "bound", "left": key + "[*]", "right": n}]
        or f["type"] != "array"
        or f["element"]["type"] not in ("int", "int64")
        or f["element"]["min"] != 1
        or s.fields[n]["min"] != 1
    ):
        return []
    lo, h = s.small_bounds(n)
    u, v = s.small_bounds(key + "[$i]")
    if lo != 1 or u != 1 or not 6 <= h <= 13 or v < 5:
        return []
    d = min(h, v)

    def obj(a):
        return {n: len(a), key: list(a)}

    # Pad a short run only if it would violate symbol <= length. The
    # assumed neutrality of padding is checked again on mixed words.
    pairs = []
    for x in range(1, min(5, d - 1) + 1):
        counts = [0]
        for r in range(1, d + 1):
            w = [x] * r
            if r < x:
                w += [d] * (d - r)
            z = oracle.ask(obj(w))
            if z - counts[-1] not in (0, 1):
                return []
            counts.append(z)
        runs = [i for i in range(1, d + 1) if counts[i] != counts[i - 1]]
        if runs:
            if len(runs) != runs[-1] - runs[0] + 1:
                return []
            pairs.append((x, runs[0], runs[-1]))

    def fit(i):
        return fit_integer([((1, x), row[i]) for x, *row in pairs if not i or row[i] < d], unique=True)

    if len(pairs) < 3 or not (low := fit(0)):
        return []
    high = fit(1) if any(r < d for _, _, r in pairs) else ()
    if high is None:
        return []
    for a in (1, s.fields[n]["max"]):
        z = low[0] + a * low[1]
        if z < 1 or high and z > high[0] + a * high[1]:
            return []
    models = [RunWords(key, low, high, order, s.output["modulus"]) for order in ("!=", "<", ">")]
    rng = Random(seed ^ 0xA148)

    def probes():
        for a, b in ((1, 2), (2, 1), (2, 3), (3, 2)):
            w = [a] * (low[0] + a * low[1]) + [b] * (low[0] + b * low[1])
            if max(a, b) <= len(w) <= d:
                yield obj(w)
        for i in range(32):
            yield obj(rng.choices(range(1, 2 + i % (d - 1)), k=d))

    return identify(s, oracle, models, probes(), log)
