"""Infer where a word can be read and which runs it may contain from observed output sets."""

import json
from dataclasses import dataclass
from itertools import groupby
from math import comb, gcd
from pathlib import Path

from continuations import Unsupported, check
from image_count import Image
from image_register import recover
from indexed import Plan


def alphabet(s):
    if len(s.fields) != 2 or len(s.lengths) != 1 or s.kind not in ("int", "int64", "modular"):
        return
    n = next(iter(s.lengths))
    key = next(k for k in s.fields if k != n)
    a = s.fields[key]
    lo, hi = s.small_bounds(n)
    if lo > 1 and not (
        lo == 2
        and s.kind == "modular"
        and a["type"] == "string"
        and len(a["alphabet"]) == 2
        and 6 <= hi <= 12
    ):
        return
    if not 4 <= hi <= 64 or a.get("length") != n or a.get("offset"):
        return
    if a["type"] == "string":
        values = tuple(sorted(a["alphabet"]))
        if any(not (33 <= ord(c) < 127) for c in values):
            return
    elif a["type"] == "array" and a["element"]["type"] in ("int", "int64"):
        l, r = s.small_bounds(key + "[$i]")
        if l <= -(1 << 62) or r - l >= 32 or l != a["element"]["min"] or r != a["element"]["max"]:
            return
        values = tuple(range(l, r + 1))
    else:
        return
    if 2 <= len(values) <= 32:
        return n, key, values


@dataclass(frozen=True)
class Language(Image):
    key: str
    letters: tuple
    runs: tuple
    mod: int | None

    def table(self):
        return ", ".join(bin(sum(v << i for i, v in enumerate(row))) + "u" for row in self.runs)

    def predicate(self):
        rules = dict(zip(self.letters, self.runs, strict=True))
        if isinstance(self.letters[0], str):
            rules = {ord(v): row for v, row in rules.items()}

        def valid(w):
            for v, group in groupby(w):
                row = rules[v]
                if not row[min(len(list(group)), len(row)) - 1]:
                    return False
            return True

        return valid

    def count(self, x):
        return len(self.words(x))


class Factors(Language):
    def words(self, x):
        a = x[self.key]
        data = tuple(map(ord, a)) if isinstance(a, str) else tuple(a)
        valid = self.predicate()
        return {(data[i:j],) for i in range(len(a)) for j in range(i + 1, len(a) + 1) if valid(data[i:j])}

    def plans(self, s):
        n = s.fields[s.fields[self.key]["length"]]["max"]
        if n >= 2**30 or (s.kind == "int" and n * (n + 1) // 2 >= 2**31):
            return
        yield Plan(
            "image-factors",
            "O(N + |Σ| H)",
            100 * n + len(self.letters) * len(self.runs[0]),
            24 * n,
            s.input_bytes() + 96 * n + 65536,
            "int64",
            ("independent validity of each maximal run", "constant membership after observed run lengths"),
        )

    def cpp(self, plan):
        h = len(self.runs[0])
        return emit(
            self, "factors", H=h, TABLE=self.table(), ANSWER=f"ans % {self.mod}" if self.mod else "ans"
        )


def emit(model, name, **params):
    key = f"x.{model.key}[i]"
    setup = ""
    if isinstance(model.letters[0], str):
        setup = f"""
        constexpr string_view alphabet={json.dumps("".join(model.letters))};
        array<int, 128> id{{}};
        for(int i=0;i<ssize(alphabet);++i)id[(int)alphabet[i]]=i;"""
        encode = f"id[(int){key}]"
    else:
        encode = f"{key} - ({model.letters[0]}LL)"
    template = Path(__file__).with_name(f"image_{name}.cpp.in").read_text()
    params.update(
        KEY=model.key, SETUP=setup, UPPER=len(model.letters) - 1, SIGMA=len(model.letters), ENCODE=encode
    )
    params.update(LETTER=encode.replace("[i]", "[pos]"))
    for tag, value in params.items():
        template = template.replace(f"@{tag}@", str(value))
    return template


def rules(sizes, h):
    # Saturate a run only after the last observed change of membership.
    check(all(row and max(row) <= h and (h not in row or h - 1 in row) for row in sizes))
    rows = [tuple(i in row for i in range(1, h + 1)) for row in sizes]
    while h > 1 and all(r[h - 1] == r[h - 2] for r in rows):
        h -= 1
    return tuple(r[:h] for r in rows)


@dataclass(frozen=True)
class Tracks(Language):
    copies: int
    gap: int
    shown: int

    def words(self, x):
        # Keep only prefixes for which all remaining copies still fit.
        data = x[self.key]
        a = tuple(map(ord, data)) if isinstance(data, str) else tuple(data)
        valid = self.predicate() if len(self.runs[0]) > 1 else None
        image = set()

        def walk(w, begin):
            used = set()
            for i in range(begin, len(a)):
                v = a[i]
                if v in used:
                    continue
                used.add(v)
                word = w + (v,)
                # Removing a symbol from each copy preserves feasibility.
                # Invalid runs, in contrast, may be repaired by extending.
                p = i + self.gap
                try:
                    for symbol in word * (self.copies - 1):
                        p = a.index(symbol, p) + self.gap
                except ValueError:
                    continue
                if not valid or valid(word):
                    image.add((word * self.shown,))
                walk(word, i + self.gap)

        walk((), 0)
        return image

    def plans(self, s):
        n = s.fields[s.fields[self.key]["length"]]["max"]
        k = self.copies
        if n >= 2**30 or (not self.mod and n > (31 if s.kind == "int" else 62)):
            return
        h = len(self.runs[0])
        if k == 1 and h == 1:
            cells = len(self.letters) + self.gap + 4
            yield Plan(
                "image-last",
                "O(N + D + G)",
                10 * n + cells,
                cells,
                s.input_bytes() + 8 * cells + 65536,
                "modular" if self.mod else "int64",
                ("leftmost eligible occurrence of each symbol",),
            )
            return
        # Sum of products of (segment width + 1) over all splits. Relax
        # widths to zero for an upper bound, and use AM-GM for peak space.
        free = n - (k - 1) * (self.gap - 1)
        if free < k:
            return
        visits = comb(free + 2 * k - 1, 2 * k - 1)
        peak = ((free + k + k - 1) // k) ** k
        if peak >= 2**31:
            return
        sigma = len(self.letters)
        work = n * sigma + visits * (k * (12 + 9 * sigma) + 10 * h)
        cells = (n + 1) * sigma + peak * h
        yield Plan(
            "image-tracks" if h == 1 else "image-runs",
            "O((K D + H) binom(N+2K-1,2K-1))",
            work,
            cells,
            s.input_bytes() + 8 * cells + 65536,
            "modular" if self.mod else "int64",
            (
                "equal subsequence in consecutive segments",
                "uniform minimum index difference",
                "run membership on the common word",
            ),
        )

    def cpp(self, plan):
        h = len(self.runs[0])
        spec = {
            "RULE": "",
            "SEED": "vector<Count> dp(size); dp[0]=1;",
            "SKIP": "if(dp[mask]==0)continue;",
            "READOUT": "Count ways=dp[mask];",
            "PUSH": "dp[dest]+=ways;",
        }
        if h > 1:
            spec = {
                "RULE": f"constexpr int h={h}; constexpr unsigned allowed[]={{ {self.table()} }};",
                "SEED": "vector<array<Count,h>> dp(size); dp[0][0]=1;",
                "SKIP": "if(ranges::all_of(dp[mask], [](Count v){return v==0;}))continue;",
                "READOUT": """
                    // 共通部分列の末尾の記号は、最初の組で選んだ位置から分かる。
                    int pos=mask%(end[0]+1)-1;
                    int last=pos<0 ? -1 : @LETTER@;
                    Count ways=0;
                    for(int r=0;r<h;++r)
                        if(last<0 || (allowed[last]>>r&1)) ways+=dp[mask][r];""",
                "PUSH": """
                    // 別の記号に移るときに、直前の連続長が許されるか判定する。
                    if(c!=last)dp[dest][0]+=ways;
                    else for(int r=0;r<h;++r)dp[dest][min(r+1,h-1)]+=dp[mask][r];""",
            }
        return emit(
            self,
            "last" if plan.schedule == "image-last" else "tracks",
            COPIES=self.copies,
            GAP=self.gap,
            INCLUDE="#include <atcoder/modint>" if self.mod else "",
            COUNT=f"atcoder::static_modint<{self.mod}>" if self.mod else "long long",
            ANSWER="ans.val()" if self.mod else "ans",
            **spec,
        )


def embeddings(key, values, mod, h, lengths, ask):
    # The first possible input length for a root of size m is
    # 1 + gap * (copies * m - 1). Missing lengths need not be adjacent.
    witnesses = {m: v for v, row in zip(values, lengths, strict=True) for m in row}
    sizes = sorted(witnesses)
    if len(sizes) < 3:
        return

    def birth(size):
        lo, hi = 0, h
        while hi - lo > 1:
            mid = (lo + hi) // 2
            _, rows = ask([witnesses[size]] * mid)
            if any(len(w) == size for (w,) in rows):
                hi = mid
            else:
                lo = mid
        return hi

    first, last = sizes[0], sizes[-1]
    left, right = birth(first), birth(last)
    for shown in range(1, gcd(*sizes) + 1):
        if any(size % shown for size in sizes):
            continue
        step, rem = divmod((right - left) * shown, last - first)
        gap = 1 + step * (first // shown) - left
        if rem or gap < 1 or step % gap or step < shown * gap:
            continue
        cap = (h + gap - 1) // step
        try:
            rows = rules([{v // shown for v in row} for row in lengths], cap)
        except Unsupported:
            continue
        yield Tracks(key, values, rows, mod, step // gap, gap, shown)


def challenge(model, h, ask):
    # Realize each symbol together with a different symbol. A unary profile
    # cannot tell apart intervals, spaced embeddings and repeated words.
    values = model.letters
    shortest = {v: r.index(True) + 1 for v, r in zip(values, model.runs, strict=True)}
    a, b = sorted(values, key=shortest.get)[:2]
    for v in values:
        u = b if v == a else a
        both = [u] * shortest[u] + [v] * shortest[v]
        if isinstance(model, Tracks):
            repeated = both * model.copies
            both = [c for c in repeated[:-1] for _ in range(model.gap)] + [repeated[-1]]
        check(len(both) <= h)
        for seq in (both, (both + both[::-1])[:h]):
            x, rows = ask(seq)
            check(model.words(x) == rows)
    for seed in ([a, b], [a, b, a]):
        x, rows = ask((seed * h)[:h])
        check(model.words(x) == rows)


def infer(s, layout, probe):
    n, key, values = layout

    def ask(word):
        x = {n: len(word), key: "".join(word) if isinstance(word[0], str) else list(word)}
        return x, probe(x)

    if (
        s.kind == "modular"
        and isinstance(values[0], str)
        and len(values) == 2
        and 6 <= s.small_bounds(n)[1] <= 12
    ):
        models = infer_gaps(s, layout, ask)
        if models or s.small_bounds(n)[0] > 1:
            return models
    if isinstance(values[0], int) and s.small_bounds(n)[1] <= 16:
        h = min(s.small_bounds(n)[1], 6)
        v = values[0]
        _, sample = ask([v] * h)
        if sample and all(len(w) == h for (w,) in sample):
            anchors = sorted({v, values[len(values) // 2], values[-1]})
            models = []
            for backward in (False, True):
                try:
                    m = recover(key, anchors, s.output.get("modulus"), backward, ask)
                    for offset in range(len(values)):
                        word = [values[(offset + i) % len(values)] for i in range(h)]
                        x, rows = ask(word)
                        check(m.words(x) == rows)
                    models.append(m)
                except Unsupported:
                    pass
            if models:
                return models
    h = min(s.small_bounds(n)[1], 12)
    mod = s.output.get("modulus")
    sizes = [{len(w) for (w,) in ask([v] * h)[1]} for v in values]
    candidates = []
    try:
        candidates.append(Factors(key, values, rules(sizes, h), mod))
    except Unsupported:
        pass
    if s.small_bounds(n)[1] <= 16:
        candidates.extend(embeddings(key, values, mod, h, sizes, ask))
    live = []
    for model in candidates:
        try:
            challenge(model, h, ask)
            live.append(model)
        except Unsupported:
            pass
    return live


@dataclass(frozen=True)
class GapBounds(Image):
    key: str
    separator: str
    item: str
    backward: bool
    free_first: bool
    reverse_image: bool
    mod: int

    def words(self, x):
        from itertools import combinations

        word = x[self.key]
        if self.backward:
            word = word[::-1]
        if not word or word[-1] != self.separator:
            return set()
        m = word.count(self.separator)
        n = len(word)
        limits = [i - j for j, i in enumerate(i for i, c in enumerate(word) if c == self.separator)]
        out = set()
        for cuts in combinations(range(n - 1), m - 1):
            gaps = [j - i - 1 for i, j in zip((-1, *cuts), (*cuts, n - 1), strict=True)]
            mass = 0
            for v, cap in zip(sorted(gaps[1:] if self.free_first else gaps[:-1]), limits[:-1], strict=True):
                mass += v
                if mass > cap:
                    break
            else:
                t = "".join(self.item * v + self.separator for v in gaps)
                if self.reverse_image:
                    t = t[::-1]
                out.add((tuple(map(ord, t)),))
        return out

    def count(self, x):
        return len(self.words(x))

    def plans(self, s):
        n = s.fields[s.fields[self.key]["length"]]["max"]
        if n <= 350:
            yield Plan(
                "image-majorization",
                "O(N³ log N)",
                n**3 * (n.bit_length() + 2),
                2 * (n + 1) ** 2,
                s.input_bytes() + 12 * (n + 1) ** 2 + 65536,
                "modint",
                ("one residual gap", "other gaps exchangeable", "prefix bounds in increasing order"),
            )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto s=x.{self.key};
            {"reverse(s.begin(),s.end());" if self.backward else ""}
            if(s.empty()||s.back()!={ord(self.separator)})return 0;
            int total=0;
            vector<int> cap;
            for(char c:s){{
                if(c=={ord(self.separator)})cap.push_back(total);
                else ++total;
            }}
            int m=(int)cap.size()-1;
            vector choose(m+1,vector<Mint>(m+1)),dp(m+1,vector<Mint>(total+1));
            for(int i=0;i<=m;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
            }}
            // 長さ 0 の間隔を置く場所を選ぶ。残りの総和は特別な一箇所に入る。
            for(int i=0;i<=m;++i)dp[i][0]=choose[m][i];
            // 同じ長さを一括で置き、途中の累積和の制約も一つずつ検査する。
            for(int v=1;v<=total;++v)for(int i=m-1;i>=0;--i){{
                for(int j=0;j+v<=cap[i];++j)if(dp[i][j].val()){{
                    for(int k=1;i+k<=m&&j+k*v<=cap[i+k-1];++k)
                        dp[i+k][j+k*v]+=dp[i][j]*choose[m-i][k];
                }}
            }}
            return accumulate(dp[m].begin(),dp[m].end(),Mint(0)).val();
        }}"""


def infer_gaps(s, layout, ask):
    from itertools import product

    _n, key, values = layout
    pool = [
        GapBounds(key, values[i], values[1 - i], b, f, r, s.output["modulus"])
        for i, b, f, r in product(range(2), (True, False), (True, False), (True, False))
    ]
    tests = [
        "000",
        "111",
        "010",
        "001",
        "011",
        "100",
        "110",
        "11001",
        "010011",
        "101100",
        "011010",
        "100101",
        "110110",
        "001001",
    ]
    for case in tests:
        x, rows = ask([values[int(t)] for t in case])
        pool = [m for m in pool if m.words(x) == rows]
        if not pool:
            break
    return pool


@dataclass(frozen=True)
class ParentImage(Image):
    n: str
    key: str
    base: int
    shift: int
    backward: bool
    greater: bool
    strict: bool
    mod: int

    def words(self, x):
        from itertools import product

        bounds = x[self.key][::-1] if self.backward else x[self.key]
        n = len(bounds)
        answer = set()
        for a in product(*(range(min(n, b - self.base + 1)) for b in bounds)):
            parent = []
            for i, v in enumerate(a):
                j = i - 1
                while j >= 0 and (a[j] - v) * (1 if self.greater else -1) < int(self.strict):
                    j -= 1
                parent.append((n - 1 - j if self.backward else j) + self.shift)
            answer.add((tuple(parent[::-1] if self.backward else parent),))
        return answer

    def count(self, x):
        from functools import cache

        a = x[self.key][::-1] if self.backward else x[self.key]

        @cache
        def solve(l, r, h):
            if l == r:
                return 1
            if h < 1 or h > len(a):
                return 0
            total = 0
            for k in range(l, r):
                cap = a[k] - self.base + 1
                if not self.greater and h > cap:
                    continue
                root = min(h, cap) if self.greater else h
                step = -1 if self.greater else 1
                total += solve(l, k, root + (not self.strict) * step) * solve(
                    k + 1, r, root + self.strict * step
                )
            return total % self.mod

        return solve(0, len(a), len(a) if self.greater else 1)

    def bounded_evaluate(self, x):
        if x[self.n] <= 18:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        cells = (n + 1) ** 2 * (n + 2)
        yield Plan(
            "image-parents",
            "O(N⁴)",
            n * comb(n + 2, 3) * 9,
            cells,
            4 * cells + s.input_bytes() + 65536,
            "modint",
            (
                "intervals of allowed heights share the lower endpoint",
                "Cartesian tree with deterministic ties",
            ),
        )

    def cpp(self, plan):
        delta = -1 if self.greater else 1
        side = "右" if self.strict else "左"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.key};
            {"reverse(a.begin(),a.end());" if self.backward else ""}
            int n=a.size();
            vector<Mint> dp((n+1)*(n+1)*(n+2));
            auto get=[&](int l,int r,int h)->Mint&{{return dp[(l*(n+1)+r)*(n+2)+h];}};
            for(int i=0;i<=n;++i)for(int h=0;h<=n+1;++h)get(i,i,h)=1;
            // 高さの大小関係には n 段階あれば十分。極値を置く場所ごとに区間を分ける。
            for(int len=1;len<=n;++len)for(int l=0;l+len<=n;++l){{
                int r=l+len;
                for(int k=l;k<r;++k){{
                    int cap=min<long long>(n,1LL*a[k]-({self.base}LL)+1);
                    // 同じ高さのときに選ぶ根を一意にするため、{side}部分木だけ制約を一段厳しくする。
                    for(int h=1;h<={"n" if self.greater else "cap"};++h){{
                        int root={"min(h,cap)" if self.greater else "h"};
                        get(l,r,h)+=get(l,k,root+{int(not self.strict) * delta})*get(k+1,r,root+{int(self.strict) * delta});
                    }}
                }}
            }}
            return get(0,n,{"n" if self.greater else "1"}).val();
        }}"""


def parent_layout(s):
    if s.kind != "modular" or s.shifted or s.domain.cases or len(s.lengths) != 1 or len(s.fields) != 2:
        return
    (n,) = s.lengths
    (a,) = s.fields.keys() - {n}
    lo, hi = s.small_bounds(n)
    e = s.fields[a].get("element", {})
    if lo > 2 or not 5 <= hi <= 10 or e.get("type") not in ("int", "int64"):
        return
    l, h = s.small_bounds(a + "[$i]")
    if (
        l == e["min"]
        and abs(l) < 1 << 50
        and l + 2 <= h <= l + 8
        and e["max"] < 1 << 60
        and s.fields[n]["max"] <= 128
    ):
        return n, a, l


def infer_parents(s, layout, probe):
    from itertools import product

    n, key, base = layout
    models = [
        ParentImage(n, key, base, shift, b, g, t, s.output["modulus"])
        for shift, b, g, t in product((0, 1), repeat=4)
    ]
    for a in ((0, 0), (1, 0), (0, 1), (2, 2, 2), (2, 0, 1, 2), (0, 1, 2, 0, 2), (2, 2, 2, 2, 2)):
        x = {n: len(a), key: [base + v for v in a]}
        rows = probe(x)
        if not rows or any(len(w) != len(a) for (w,) in rows):
            return []
        models = [m for m in models if m.words(x) == rows and m.count(x) == len(rows) % m.mod]
        if not models:
            return []
    return models


@dataclass(frozen=True)
class LevelWords(Image):
    """Count distinct heights by inserting levels from high to low."""

    size: str
    unit: int
    rise: int
    peak: int
    padding: int
    mod: int

    def cost(self, word):
        ascent = sum(max(y - x, 0) for x, y in zip((0, *word), word))
        return self.unit * len(word) + self.rise * ascent + self.peak * max(word, default=0)

    def count(self, x):
        from functools import cache

        n = x[self.size]

        @cache
        def finish(k, left):
            if k <= 0 or left < 0:
                return 0
            value = int(k == 1 and left % self.padding == 0)
            next_cost = left - self.rise * k - self.peak
            value += finish(k, next_cost)
            # Insert one occurrence of the next smaller value. It can
            # touch none, one or both of its adjacent fragments.
            for j, t in ((k + 1, k + 1), (k, 2 * k), (k - 1, k - 1)):
                value += t * finish(j, next_cost - self.unit)
            return value

        return int(n % self.padding == 0) + finish(1, n - self.unit)

    def bounded_evaluate(self, x):
        if x[self.size] <= 60:
            return self.evaluate(x)

    def plans(self, s):
        from math import isqrt

        n = s.fields[self.size]["max"]
        if n > 1000000:
            return
        # Reaching k fragments and returning to one needs 2*k-1 letters
        # and at least (1+...+k-1)+(k+...+2) paid crossings.
        d = isqrt(n // self.rise + 1)
        cells = (d + 2) * (self.rise * d + self.peak + self.unit + 1)
        yield Plan(
            "level-words",
            "O(N sqrt(N))",
            7 * d * n,
            cells,
            4 * cells + 65536,
            "int64",
            (
                "distinct nonnegative letters",
                "level cost affine in the number of fragments",
                "periodic padding",
            ),
        )

    def cpp(self, plan):
        return f"""Answer solve(const Input& x){{
            constexpr int p={self.mod},unit={self.unit},pad={self.padding};
            int n=x.{self.size},d=1;
            auto least=[](long long k){{
                return (2*k-1)*unit+(k*k-1)*{self.rise}+(2*k-2)*{self.peak};
            }};
            while(least(d+1)<=n)d++;
            // 高い値から順に埋めたときの連続部分の個数を状態とする。
            int rows=d*{self.rise}+{self.peak}+unit+1;
            vector dp(rows,vector<int>(d+2));
            long long ans=n%pad==0;
            for(int t=0;t<=n-unit;t++){{
                auto& cur=dp[t%rows];
                for(int k=1;k<=d;k++){{
                    int r=t-{self.rise}*k-{self.peak};
                    long long v=(t==0&&k==1);
                    if(r>=0)v+=dp[r%rows][k];
                    // 次の値を単独で置く、片側につなぐ、両側をつなぐ場合を足す。
                    if(r>=unit){{
                        const auto& a=dp[(r-unit)%rows];
                        v+=(k+1LL)*a[k+1]+2LL*k*a[k]+(k-1LL)*a[k-1];
                    }}
                    cur[k]=v%p;
                }}
                if((n-t-unit)%pad==0)ans+=cur[1];
            }}
            return ans%p;
        }}"""


def infer_level_words(s, probe):
    (n,) = s.fields
    low, hi = s.small_bounds(n)
    if low > 1 or hi < 7 or hi > 40 or s.domain.cases or s.missing is not None:
        return []
    mod = s.output["modulus"]
    if not 4096 < mod < 2**31:
        return []
    # Read minimum sizes for singletons and repeated sizes for the
    # empty word. A peak and two separate rises distinguish level costs.
    images = {}
    for i in range(low, min(hi, 13)):
        words = {w for (w,) in probe({n: i})}
        if any(len(set(w)) != len(w) or min(w, default=0) < 0 for w in words):
            return []
        images[i] = words
        if i < 6:
            continue
        unit = next((m for m in images if (0,) in images[m]), 0)
        one = next((m for m in images if (1,) in images[m]), 0)
        pad = next((m for m in images if m > 0 and () in images[m]), 0)
        if not 0 < unit < one or not pad:
            continue
        if max((len(w) for seq in images.values() for w in seq), default=0) < 3:
            continue
        choices = []
        for rise in range(1, one - unit + 1):
            f = LevelWords(n, unit, rise, one - unit - rise, pad, mod)
            if all(
                all((z := m - f.cost(w)) >= 0 and z % pad == 0 for w in seq) and f.count({n: m}) == len(seq)
                for m, seq in images.items()
            ):
                choices.append(f)
        if len(choices) == 1:
            return choices
        if not choices:
            return []
    return []
