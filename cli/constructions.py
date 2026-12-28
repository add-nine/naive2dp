"""Use structured witnesses to recover a constraint and the order of reconstruction."""

import json
from dataclasses import asdict, dataclass
from itertools import pairwise, product
from math import gcd
from random import Random

from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class Split:
    word: str
    size: str
    failure: str
    inner: bool
    last: bool
    word_first: bool
    shift: int

    def describe(self):
        return {"topology": "overlap", "operator": "reflected-cut", **asdict(self)}

    def evaluate(self, x):
        t, n = x[self.word], x[self.size]
        for i in range(n, -1, -1) if self.last else range(n + 1):
            outside = t[:i] + t[i + n :]
            if outside[::-1] == t[i : n + i]:
                word = outside[::-1] if self.inner else outside
                pair = (word, str(i + self.shift))
                return " ".join(pair if self.word_first else pair[::-1])
        return self.failure

    def bounded_evaluate(self, x):
        if x[self.size] <= 512:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        if 2 * n >= 2**31:
            return
        yield Plan("reflected-cut", "O(N)", 18 * n, 6 * n, s.input_bytes() + 40 * n + 65536, "int32")

    def cpp(self, plan):
        result = "word+char(10)+pos" if self.word_first else "pos+char(10)+word"
        return f"""
        #include <atcoder/string>
        Answer solve(const Input& x){{
            int n=x.{self.size};
            const string& s=x.{self.word};
            string a=s.substr(0,n),b=s.substr(n);
            reverse(b.begin(),b.end());
            // 片方の接頭辞ともう片方の接尾辞が一致する長さを両方向で求める。
            auto left=atcoder::z_algorithm(a+b),right=atcoder::z_algorithm(b+a);
            for(int j=0;j<=n;++j){{
                int i={"n-j" if self.last else "j"};
                if(i && left[2*n-i]<i)continue;
                if(i<n && right[n+i]<n-i)continue;
                string word={"s.substr(i,n)" if self.inner else "s.substr(0,i)+s.substr(n+i)"};
                string pos=to_string(i+{self.shift});
                return {result};
            }}
            return {json.dumps(self.failure)};
        }}"""


def split(s, oracle, log, n, t):
    spec = s.fields[t]
    if spec.get("scale") != 2 or len(spec["alphabet"]) < 2 or s.fields[n]["min"] < 1:
        return []
    lo, hi = s.small_bounds(n)
    if lo > 3 or not 4 <= hi <= 120:
        return []
    a, b = spec["alphabet"][:2]

    def point(w):
        return {t: w, n: len(w) // 2}

    failure = oracle.ask(point(a * 5 + b))
    if not failure.isascii() or len(failure.split()) != 1 or len(failure) > 24:
        return []
    probes = [point(a * 6)]
    for w in (a + b + b, b + a + b + a, b + a + a):
        for i in range(len(w) + 1):
            probes.append(point(w[:i] + w[::-1] + w[i:]))
    models = [
        Split(t, n, failure, *args, shift) for args in product((False, True), repeat=3) for shift in (0, 1)
    ]
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class Collision:
    array: str
    size: str
    modulus: int
    bias: int
    success: str
    failure: str
    swapped: bool

    def describe(self):
        return {"topology": "subsets", "operator": "equal-residues", **asdict(self)}

    def evaluate(self, x):
        a = x[self.array]
        seen = {}
        for mask in range(1, min(1 << min(len(a), self.modulus.bit_length() + 1), self.modulus + 2)):
            ids = [j + 1 for j in range(mask.bit_length()) if mask >> j & 1]
            v = sum(a[j - 1] + self.bias for j in ids) % self.modulus
            row = " ".join(map(str, [len(ids), *ids]))
            if v in seen:
                pair = seen[v], row
                return " ".join((self.success, *(pair[::-1] if self.swapped else pair)))
            seen[v] = row
        return self.failure

    def plans(self, s):
        m = self.modulus
        yield Plan(
            "equal-residues",
            "O(N + M)",
            3 * m + 4 * m.bit_length(),
            2 * m + 2,
            s.input_bytes() + 8 * m + 65536,
            "int32",
            ("positive masks in ascending order",),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            constexpr int m={self.modulus};
            int n=min<int>(x.{self.size},{self.modulus.bit_length() + 1});
            auto row=[&](unsigned mask){{
                string out=to_string(popcount(mask));
                for(int j=0;j<n;++j)if(mask>>j&1)out+=" "+to_string(j+1);
                return out;
            }};
            // 余りは m 種類なので、空でない集合を高々 m+1 個調べればよい。
            int limit=min((1<<n)-1,m+1);
            vector<int> seen(m),value(limit+1);
            for(int mask=1;mask<=limit;++mask){{
                int j=countr_zero(unsigned(mask));
                long long v=x.{self.array}[j]%m;
                int r=(value[mask&(mask-1)]+v+({self.bias % self.modulus})+m)%m;
                if(seen[r]){{
                    int a=seen[r],b=mask;
                    {"swap(a,b);" if self.swapped else ""}
                    return string({json.dumps(self.success)})+char(10)+row(a)+char(10)+row(b);
                }}
                seen[r]=mask;
                value[mask]=r;
            }}
            return {json.dumps(self.failure)};
        }}"""


def differences(text, values):
    parts = text.split()
    if len(parts) < 5 or not parts[0].isascii() or not parts[0].isalnum() or len(parts[0]) > 24:
        return
    if any(not v.isascii() or not v.isdigit() or len(v) > 8 for v in parts[1:]):
        return
    tokens = list(map(int, parts[1:]))
    rows = []
    for _ in range(2):
        if not tokens or not 1 <= tokens[0] <= len(values):
            return
        size = tokens[0]
        row = tokens[1 : size + 1]
        tokens = tokens[1 + size :]
        if len(row) != size or row != sorted(set(row)) or not 1 <= row[0] <= row[-1] <= len(values):
            return
        rows.append(row)
    if tokens or rows[0] == rows[1]:
        return
    a, b = rows
    return parts[0], sum(values[i - 1] for i in a) - sum(values[i - 1] for i in b), len(a) - len(b)


def collisions(s, oracle, seed, log, n, a):
    col = s.fields[a].get("element", {})
    if (
        s.shifted
        or col.get("type") not in ("int", "int64")
        or s.fields[n]["type"] != "int"
        or s.fields[n]["min"] < 1
        or s.small_bounds(n)[0] > 2
        or not 8 <= s.small_bounds(n)[1] <= 22
    ):
        return []
    l, h = s.small_bounds(a + "[$i]")
    if h - l < 64:
        return []

    def point(v):
        return {n: len(v), a: v}

    eq = differences(oracle.ask(point([l, l])), [l, l])
    if not eq:
        return []
    ok = eq[0]
    missing = None
    rng = Random(seed)
    # Each pair reveals a multiple of the modulus, even when the collision is not the first one expected.
    equations = []
    for j in range(14):
        values = [l, l + j + 1] if j < 3 else [rng.randint(l, h) for _ in range(8)]
        text = oracle.ask(point(values))
        obs = differences(text, values)
        if obs and obs[0] == ok:
            equations.append(obs[1:])
        elif text.isascii() and text.isalnum() and len(text) <= 24 and missing in (None, text):
            missing = text
        else:
            return []
    if not missing:
        return []
    models = []
    probes = []
    for bias in range(-8, 9):
        m = gcd(*(v + bias * d for v, d in equations))
        if not 2 <= m <= 1000000 or bias != ((bias + m // 2) % m - m // 2):
            continue
        if l + m <= h:
            probes.append(point([l, l + m]))
        models.extend(Collision(a, n, m, bias, ok, missing, swap) for swap in (False, True))
    probes.extend(point([rng.randint(l, h) for _ in range(8)]) for _ in range(20))
    return identify(s, oracle, models, probes, log)


def infer_text(s, oracle, seed, log):
    if s.domain.cases or len(s.lengths) != 1:
        return []
    (n,) = s.lengths
    from rectangles import infer_shifted_pieces

    if boxes := infer_shifted_pieces(s, oracle, seed, log):
        return boxes
    if len(s.fields) == 2 and not s.domain.constraints:
        (t,) = s.fields.keys() - {n}
        if s.fields[t]["type"] == "string":
            return split(s, oracle, log, n, t)
        if s.fields[t]["type"] == "array":
            return settlement(s, oracle, seed, log, n, t) or collisions(s, oracle, seed, log, n, t)
    return paths(s, oracle, seed, log, n)


@dataclass(frozen=True)
class ChainPath:
    size: str
    axes: tuple
    cols: tuple
    letters: tuple
    unique: bool
    base: int
    gain: int

    def describe(self):
        return {"topology": "chain", "operator": "monotone-path", **asdict(self)}

    def evaluate(self, x):
        from collections import Counter

        h, w = (x[k] for k in self.axes)
        points = Counter(tuple(c.value(x, i) for c in self.cols) for i in range(x[self.size]))
        dp = {}
        for i in range(h, 0, -1):
            for j in range(w, 0, -1):
                a, b = dp.get((i + 1, j), (-1, "")), dp.get((i, j + 1), (-1, ""))
                z, tail = a if a[0] >= b[0] else b
                v = points[i, j]
                step = self.letters[a[0] < b[0]]
                dp[i, j] = (max(0, z) + (int(v > 0) if self.unique else v), step + tail if z >= 0 else "")
        score, path = dp[1, 1]
        return f"{self.base + self.gain * score} {path}"

    def bounded_evaluate(self, x):
        if max(x[t] for t in self.axes) <= 50:
            return self.evaluate(x)

    def plans(self, s):
        n, h, w = (s.fields[t]["max"] for t in (self.size, *self.axes))
        cells = 10 * n + 4 * w + h + w
        if abs(self.base) + abs(self.gain) * n >= 2**62:
            return
        yield Plan(
            "monotone-path",
            "O(H + W + N log(N+W))",
            n * (3 * n.bit_length() + 4 * w.bit_length()) + h + 5 * w,
            cells,
            s.input_bytes() + 4 * cells + 65536,
            "int32",
        )

    def cpp(self, plan):
        h, w = self.axes
        a, b = self.cols
        return f"""
        #include <atcoder/segtree>
        Answer solve(const Input& x){{
            int h=x.{h},w=x.{w};
            vector<pair<int,int>> points;
            for(int i=0;i<x.{self.size};++i)points.emplace_back({a.cpp()},{b.cpp()});
            sort(points.rbegin(),points.rend());
            {"points.erase(unique(points.begin(),points.end()),points.end());" if self.unique else ""}
            auto op=[](int a,int b){{return max(a,b);}};
            auto zero=[](){{return 0;}};
            atcoder::segtree<int,op,zero> best(w+1);
            vector<int> len;
            // 各点から終点までに通れる点の最大個数を後ろから求める。
            for(auto [r,c]:points){{
                int v=1+best.prod(c,w+1);
                len.push_back(v);
                best.set(c,v);
            }}
            int need=best.all_prod();
            string result=to_string({self.base}LL+{self.gain}LL*need)+char(10);
            int i=1,j=1;
            auto advance=[&](int r,int c){{
                result.append(r-i,'{self.letters[0]}');
                result.append(c-j,'{self.letters[1]}');
                i=r;j=c;
            }};
            // 最適値を保てる点の中で、優先する方向に最も遠い点を選ぶ。
            vector<int> head(need+1,-1),next(points.size());
            for(int k=int(points.size())-1;k>=0;--k){{
                next[k]=head[len[k]];
                head[len[k]]=k;
            }}
            for(;need>0;--need){{
                for(int k=head[need];k>=0;k=next[k]){{
                    auto [r,c]=points[k];
                    if(r>=i && c>=j){{
                        advance(r,c);
                        break;
                    }}
                }}
            }}
            advance(h,w);
            return result;
        }}"""


def paths(s, oracle, seed, log, n):
    from choices import columns, make_rows, ref

    cols = columns(s, n)
    if len(cols) != 2 or len(s.domain.constraints) != 2 or s.shifted:
        return []
    bound = {r["left"]: r["right"] for r in s.domain.constraints if r["kind"] == "bound" and "coeff" not in r}
    axes = tuple(bound.get(ref(c).replace("$i", "*")) for c in cols)
    if (
        len(set(axes)) != 2
        or set(axes) != s.fields.keys() - {n} - {c.array for c in cols}
        or any(
            c.minimum != 1 or s.small_bounds(ref(c))[0] != 1 or s.small_bounds(ref(c))[1] < 4 for c in cols
        )
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 100
        or any(s.fields[t]["type"] != "int" for t in (n, *axes))
        or any(
            not 2 <= s.fields[t]["min"] <= s.small_bounds(t)[0] <= 3 or not 4 <= s.small_bounds(t)[1] <= 30
            for t in axes
        )
    ):
        return []

    def point(rows):
        return {n: len(rows), axes[0]: 3, axes[1]: 4, **make_rows(cols, rows)}

    a = oracle.ask(point([(1, 1)])).split()
    b = oracle.ask(point([(1, 1), (3, 4)])).split()
    if (
        len(a) != 2
        or len(b) != 2
        or not all(v.isascii() and v.removeprefix("-").isdigit() and len(v) <= 12 for v in (a[0], b[0]))
        or not a[1].isascii()
        or not a[1].isalpha()
        or len(set(a[1])) != 2
        or len(a[1]) != 5
    ):
        return []
    gain = int(b[0]) - int(a[0])
    if gain <= 0:
        return []
    base = int(a[0]) - gain
    letters = tuple(sorted(set(a[1]), key=a[1].count))
    models = [
        ChainPath(n, axes[::d], cols[::d], letters[::d], u, base, gain)
        for u, d in product((False, True), (1, -1))
    ]
    rng = Random(seed)
    probes = [point([(1, 2), (2, 1)]), point([(2, 2)] * 2)]
    for i in range(16):
        probes.append(point([(rng.randint(1, 3), rng.randint(1, 4)) for _ in range(1 + i % 4)]))
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class Settlement:
    array: str
    size: str
    unit: int
    failure: str
    reverse: bool
    index: int

    def describe(self):
        return {"topology": "subsets", "operator": "balance-order", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        a = x[self.array]
        n = len(a)
        target, rem = divmod(sum(a), n)
        if rem:
            return self.failure

        @cache
        def order(left):
            if not left:
                return 0, ()
            balance = sum(target - a[i] for i in left)
            options = []
            for j, i in enumerate(left):
                if balance + a[i] < target:
                    continue
                score, rest = order(left[:j] + left[j + 1 :])
                options.append((score + (balance != 0), (i, *rest)))
            return min(options, key=lambda z: z[0])

        k, indices = order(tuple(range(n - 1, -1, -1) if self.reverse else range(n)))
        answer = [k]
        z = 0
        for i, j in pairwise(indices):
            z += a[i] - target
            if z:
                answer.extend((i + self.index, j + self.index, z * self.unit))
        return " ".join(map(str, answer))

    def bounded_evaluate(self, x):
        if x[self.size] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        spec = s.fields[self.array]["element"]
        if n > 23 or n * max(abs(spec["min"]), abs(spec["max"])) * self.unit >= 1 << 60:
            return
        yield Plan(
            "balance-order",
            "O(N 2^N)",
            (n + 4) * (1 << n),
            3 << n,
            16 * (1 << n) + 65536,
            "int64",
            ("nonnegative transfers", "any two positions can exchange a balance"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.size};
            const auto& a=x.{self.array};
            long long sum=accumulate(a.begin(),a.end(),0LL);
            if(sum%n)return {json.dumps(self.failure)};
            long long target=sum/n;
            int full=(1<<n)-1;
            vector<long long> balance(full+1);
            for(int mask=1;mask<=full;++mask){{
                int i=countr_zero(unsigned(mask));
                balance[mask]=balance[mask&(mask-1)]+a[i]-target;
            }}
            // 渡す順序の先頭に使った集合が決まると、次に渡せる量も決まる。
            vector<int> cost(full+1,n+1),pick(full+1);
            cost[full]=0;
            for(int mask=full-1;mask>=0;--mask){{
                if(balance[mask]<0)continue;
                for(int left=full^mask;left;){{
                    int j={"bit_width(unsigned(left))-1" if self.reverse else "countr_zero(unsigned(left))"};
                    left^=1<<j;
                    int next=mask|(1<<j);
                    int v=cost[next]+(balance[mask]!=0);
                    if(v<cost[mask])cost[mask]=v,pick[mask]=j;
                }}
            }}
            // 余りが 0 に戻ったところで区切り、必要な移動だけを出力する。
            string ans=to_string(cost[0]);
            int prev=-1;
            for(int mask=0;mask!=full;){{
                int j=pick[mask];
                if(balance[mask]){{
                    ans+=char(10)+to_string(prev+{self.index})+" "+to_string(j+{self.index});
                    ans+=" "+to_string(balance[mask]*{self.unit}LL);
                }}
                prev=j;
                mask|=1<<j;
            }}
            return ans;
        }}"""


def settlement(s, oracle, seed, log, n, a):
    col = s.fields[a].get("element", {})
    if (
        col.get("type") not in ("int", "int64")
        or s.shifted
        or s.fields[n]["max"] > 23
        or s.fields[n]["min"] < 1
        or s.small_bounds(n)[0] > 2
        or not 5 <= s.small_bounds(n)[1] <= 10
    ):
        return []
    lo, hi = s.small_bounds(a + "[$i]")
    if hi - lo < 4:
        return []

    def point(values):
        return {n: len(values), a: [lo + i for i in values]}

    if oracle.ask(point([0, 0])) != "0":
        return []
    missing = oracle.ask(point([0, 1]))
    parts = oracle.ask(point([2, 0])).split()
    if (
        not missing.isascii()
        or len(missing) > 16
        or len(missing.split()) != 1
        or len(parts) != 4
        or parts[0] != "1"
        or any(not t.isascii() or not t.isdigit() or len(t) > 8 for t in parts)
    ):
        return []
    _, i, j, unit = map(int, parts)
    if j != i + 1 or i not in (0, 1) or not unit:
        return []
    models = [Settlement(a, n, unit, missing, r, i) for r in (False, True)]
    probes = [
        point(w) for w in ([4, 0, 0, 4], [0, 0, 3], [2, 2, 2], [4, 1, 2, 1], [1, 3, 2], [2, 1, 1, 1, 0])
    ]
    rng = Random(seed)
    for _ in range(14):
        v = [0, 1, 2, 3, 4]
        rng.shuffle(v)
        probes.append(point(v))
    return identify(s, oracle, models, probes, log)


class ScoreJudge:
    """Compare valid permutations in one isolated call to the user's objective."""

    def __init__(self, oracle):
        self.oracle = oracle
        self.calls = 0

    def scores(self, x, answers):
        from contract import Failure

        api = self.oracle
        s = api.schema
        if any(not s.permutation(x, y) for y in answers):
            raise Failure("InvalidOutput", "cannot evaluate a malformed permutation")
        results = dict.fromkeys(tuple(p) for p in answers)
        if results:
            data = (
                s.encode(x)
                + "\n"
                + str(len(results))
                + "\n"
                + "".join(" ".join(map(str, p)) + "\n" for p in results)
            )
            out, _ = api.budget.execute(
                [api.binary, "--score"], data, api.timeout, api.memory, "Oracle", 64 * len(results) + 512
            )
            self.calls += 1
            try:
                results = dict(zip(results, map(int, out.split()), strict=True))
            except ValueError:
                raise Failure("InvalidOutput", "expected one integer per permutation from score") from None
        return [results[tuple(y)] for y in answers]

    def matches(self, x, expected, answers):
        s = self.oracle.schema
        if s.target:
            if not expected:
                return [y == [] for y in answers]
            values = iter(self.scores(x, [expected] + [y for y in answers if y]))
            reference = next(values)
            return [bool(y) and next(values) == reference == x[s.target] for y in answers]
        if all(y == expected for y in answers) and s.permutation(x, expected):
            return [True] * len(answers)
        reference, *ys = self.scores(x, [expected, *answers])
        return [v == reference for v in ys]

    def same(self, x, a, b):
        return self.matches(x, a, [b])[0]


@dataclass(frozen=True)
class OrderedWitness:
    n: str
    field: str
    base: int
    order: str
    reverse: bool
    operation: str

    def describe(self):
        return {"topology": "permutation", "operator": "ordered reconstruction", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        order = list(range(n))
        if self.order == "key":
            order.sort(key=x[self.field].__getitem__)
        elif self.order in ("leaves", "degree"):
            g = [[] for i in order]
            for a, b in x[self.field]:
                a -= self.base
                b -= self.base
                g[a].append(b)
                g[b].append(a)
            degree = list(map(len, g))
            if self.order == "degree":
                order.sort(key=degree.__getitem__)
            else:
                order = [i for i in order if degree[i] <= 1]
                for u in order:
                    for v in g[u]:
                        degree[v] -= 1
                        if degree[v] == 1:
                            order.append(v)
        if self.reverse:
            order.reverse()
        ans = [0] * n
        for j, u in enumerate(order):
            if self.operation == "order":
                ans[j] = u + 1
            elif self.operation == "rank":
                ans[u] = j + 1
            elif self.operation == "mirror":
                ans[u] = order[-1 - j] + 1
            elif self.operation == "cycle":
                ans[u] = order[(j + 1) % n] + 1
            else:
                ans[u] = order[j ^ 1 if (j ^ 1) < n else j] + 1
        return ans

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n >= 1 << 28:
            return
        sorting = self.order in ("degree", "key")
        yield Plan(
            "ordered-witness",
            "O(N log N)" if sorting else "O(N)",
            n * (24 + (n.bit_length() * 3 if sorting else 12 if self.order == "leaves" else 0)),
            8 * n,
            s.input_bytes() + 120 * n + 65536,
            assumptions=("score defines equivalence of valid permutations",),
        )

    def cpp(self, plan):
        setup = "vector<int> order(n);iota(order.begin(),order.end(),0);"
        if self.order == "key":
            setup += f"ranges::stable_sort(order,less{{}},[&](int i){{return x.{self.field}[i];}});"
        elif self.order in ("leaves", "degree"):
            tree = f"""
            vector<vector<int>> g(n);
            vector<int> degree(n);
            for(auto [u,v]:x.{self.field}){{
                u-={self.base};v-={self.base};
                g[u].push_back(v);
                g[v].push_back(u);
                degree[u]++;degree[v]++;
            }}"""
            if self.order == "leaves":
                setup = (
                    tree
                    + """
                // 葉を取り除き、新たに葉になった頂点を末尾に追加する。
                vector<int> order;
                for(int i=0;i<n;i++)if(degree[i]<=1)order.push_back(i);
                for(int j=0;j<n;j++){
                    int u=order[j];
                    for(int v:g[u])if(--degree[v]==1)order.push_back(v);
                }"""
                )
            else:
                setup += tree + "ranges::stable_sort(order,less{},[&](int i){return degree[i];});"
        body = {
            "order": "ans[j]=u+1;",
            "rank": "ans[u]=j+1;",
            "cycle": "ans[u]=order[(j+1)%n]+1;",
            "mirror": "ans[u]=order[n-1-j]+1;",
            "pairs": "ans[u]=order[(j^1)<n?(j^1):j]+1;",
        }[self.operation]
        return f"""Answer solve(const Input& x){{
            int n=x.{self.n};
            {setup}
            {"ranges::reverse(order);" if self.reverse else ""}
            // {"隣り合う二つを交換し、最後に一つ余ればそのまま残す。" if self.operation == "pairs" else "求めた順序から各位置の値を決める。"}
            Answer ans(n);
            for(int j=0;j<n;j++){{
                int u=order[j];
                {body}
            }}
            return ans;
        }}"""


def infer_permutations(s, oracle, seed, log):
    from identify import observations

    n = s.output["length"]
    if s.target:
        from target_order import infer_targets

        return infer_targets(s, oracle, seed, log)
    if s.fields[n]["min"] < 1:
        return []
    orders = [("", 0, "index")]
    for k, f in s.fields.items():
        if k in s.graphs:
            g = s.graphs[k]
            if g["type"] == "tree" and g["vertices"] == n and "factor" not in g:
                orders.extend((k, g.get("base", 1), name) for name in ("leaves", "degree"))
        elif (
            f["type"] == "array"
            and f["length"] == n
            and not any(v in f for v in ("offset", "scale", "add_length", "power_of_two"))
            and f["element"]["type"] in ("int", "int64")
        ):
            orders.append((k, 0, "key"))
    live = [
        OrderedWitness(n, *key, rev, op)
        for key in orders
        for rev in (False, True)
        for op in ("order", "rank", "pairs", "mirror", "cycle")
        if not (op == "mirror" and rev)
    ]
    if len(live) > 196:
        return []

    def filter_scores(x, y, models):
        answers = [m.evaluate(x) for m in models]
        flags = oracle.judge.matches(x, y, answers)
        return [m for m, ok in zip(models, flags, strict=True) if ok]

    for x, y in observations(s, oracle):
        live = filter_scores(x, y, live)
        if not live:
            return []
    rng = Random(seed)
    for i in range(24):
        x = s.draw(rng, i, size=s.small_bounds(n)[1] if i % 2 == 0 else None)
        live = filter_scores(x, oracle.ask(x), live)
        if not live:
            return []
    log("score", candidates=len(live), comparisons=oracle.judge.calls)
    return live
