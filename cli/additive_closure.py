"""Infer additive generators and readouts of reachable sums."""

from dataclasses import asdict, dataclass
from itertools import pairwise
from random import Random

from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


def merge_ranges_cpp(separate="next.back().second + 1 < z.first", mod=None):
    """Two sorted streams sharing the same translation, with optional multiplicities."""
    mass = ""
    if mod:
        mass = f"next.back().mass=(next.back().mass+z.mass)%{mod};"
    return f"""
    // 元の区間列と w だけずらした区間列を、左端の小さい順に併合する。
    vector<Range> next;
    next.reserve(2*runs.size());
    size_t i=0,j=0;
    while(i<runs.size()||j<runs.size()){{
        Range z;
        if(j==runs.size() || (i<runs.size() && runs[i].first<=runs[j].first+w))
            z=runs[i++];
        else{{
            z=runs[j++];
            z.first+=w;
            z.second+=w;
        }}
        if(next.empty()||({separate})) next.push_back(z);
        else{{
            next.back().second=max(next.back().second,z.second);
            {mass}
        }}
    }}
    runs.swap(next);"""


@dataclass(frozen=True)
class Complement:
    items: str
    count: str
    distinct: bool

    def describe(self):
        return {"topology": "scan", "operator": "complement", **asdict(self)}

    def evaluate(self, x):
        values = x[self.items]
        sums = {0}
        for v in set(values) if self.distinct else values:
            sums |= {t + v for t in sums}
        y = []
        i = 1
        while len(y) < x[self.count]:
            if i not in sums:
                y.append(i)
            i += 1
        return y

    def plans(self, s):
        a = s.fields[self.items]
        n = s.fields[a["length"]]["max"]
        k = s.fields[self.count]["max"]
        if n * a["element"]["max"] + k + 1 >= 1 << 63:
            return
        cells = (n + 1) * k + 1
        yield Plan(
            "gap-intervals",
            "O(N log N + K N²)",
            n * n * k * 10 + n * n.bit_length(),
            4 * cells,
            s.input_bytes() + 64 * cells + 65536,
            assumptions=("positive summands", "subset sums are symmetric around half the total"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            auto a=x.{self.items};
            sort(a.begin(),a.end());
            {"a.erase(unique(a.begin(),a.end()),a.end());" if self.distinct else ""}
            using Range=pair<long long,long long>;
            vector<Range> runs={{{{0,0}}}};
            int k=x.{self.count};
            for(long long w:a){{
                // w 未満の穴は、この先どの要素を加えても埋まらない。
                long long holes=w;
                for(auto [l,r]:runs){{
                    if(l>=w)break;
                    holes-=min(w,r+1)-l;
                }}
                if(holes>=k)break;
                {merge_ranges_cpp()}
            }}
            Answer ans;
            long long t=0;
            for(auto [l,r]:runs){{
                while(t<l&&int(ans.size())<k)ans.push_back(t++);
                t=r+1;
            }}
            while(int(ans.size())<k)ans.push_back(t++);
            return ans;
        }}"""


@dataclass(frozen=True)
class UnitCosts:
    query: str
    parameter: str
    divisor: int
    coefficients: tuple
    chain: tuple = ()

    def describe(self):
        return {"topology": "sum", "operator": "unit-generators", **asdict(self)}

    def weights(self, n):
        a, b, c = self.coefficients
        for i in range(1, n // self.divisor + 1):
            yield i * (a * n + b * i + c)

    def evaluate(self, x):
        if self.chain:
            t = x[self.query]
            total = 0
            for w in reversed(self.chain):
                q, t = divmod(t, w)
                total += q
            return total
        values = x[self.query]
        m = max(values)
        d = [0] + [m + 1] * m
        for w in self.weights(x[self.parameter]):
            if w > m:
                break
            for j in range(w, m + 1):
                d[j] = min(d[j], d[j - w] + 1)
        return [d[t] if d[t] <= m else -1 for t in values]

    def plans(self, s):
        if self.chain:
            k = len(self.chain)
            yield Plan("divisible-basis", "O(number of generators)", 3 * k, k, 65536 + 8 * k)
            return
        field = s.fields[self.query]
        n = s.fields[field["length"]]["max"]
        m = field["element"]["max"]
        d = self.divisor
        a, b, c = self.coefficients
        # w_i increases in the parameter. The least possible value is
        # attained at n=d*i. Its inverse bounds the production support.
        h = s.fields[self.parameter]["max"]
        if (
            a < 0
            or d * a + 2 * min(0, b) < 0
            or d * a + b + c < 1
            or h > 10**7
            or m >= 1 << 29
            or h * (h * (a + abs(b)) + abs(c)) >= 1 << 62
        ):
            return
        count = 0
        while count < h // d and (count + 1) * ((d * a + b) * (count + 1) + c) <= m:
            count += 1
            if count > 5000:
                return
        yield Plan(
            "additive-basis",
            "O(Q + max(A) generators)",
            n + count * (m + 1),
            n + m + 1,
            s.input_bytes() + 16 * n + 4 * (m + 1) + 65536,
        )

    def cpp(self, plan):
        if self.chain:
            values = ", ".join(f"{v}LL" for v in reversed(self.chain))
            return f"""
            Answer solve(const Input& x){{
                long long ans=0,t=x.{self.query};
                constexpr long long weights[]={{{values}}};
                // 小さい単位をまとめると次の単位になるので、大きい順に使う。
                for(auto w:weights){{ans+=t/w;t%=w;}}
                return ans;
            }}"""
        expr = linear_cpp(self.coefficients, ("n", "i", "1"))
        return f"""
        Answer solve(const Input& x){{
            long long n=x.{self.parameter};
            int limit=*max_element(x.{self.query}.begin(),x.{self.query}.end());
            vector<int> dp(limit+1,limit+1);
            dp[0]=0;
            // 1 回で作れる量を順に加え、各合計に必要な最小回数を求める。
            for(long long i=1;i<=n/{self.divisor};++i){{
                long long w=i*({expr});
                if(w>limit)break;
                for(int t=w;t<=limit;++t)dp[t]=min(dp[t],dp[t-w]+1);
            }}
            Answer ans;
            for(int t:x.{self.query})ans.push_back(dp[t]>limit?-1:dp[t]);
            return ans;
        }}"""


def infer_chain(s, oracle, log, name, lo, hi):
    if lo != 1 or hi < 48 or s.kind not in ("int", "int64") or s.domain.cases or s.missing is not None:
        return []

    # One unit of cost exposes an irreducible generator. Estimate the
    # multiplicative increments and test the next predicted generator.
    def f(i):
        return oracle.ask({name: i})

    if f(1) != 1:
        return []
    coins = [1]
    for i in range(2, min(hi, 64) + 1):
        if f(i) == 1:
            if i % coins[-1]:
                return []
            coins.append(i)
    if len(coins) < 4:
        return []
    ratios = [b // a for a, b in pairwise(coins)]
    step = ratios[1] - ratios[0]
    if step < 0 or any(t != ratios[0] + j * step for j, t in enumerate(ratios)):
        return []
    u = ratios[-1]
    maximum = s.fields[name]["max"]
    while (w := coins[-1] * (u + step)) <= maximum:
        coins.append(w)
        u += step
    if len(coins) < 5 or coins[4] > hi or f(coins[4]) != 1:
        return []
    model = UnitCosts(name, "", 1, (), tuple(coins))
    probes = ({name: i} for w in reversed(coins) if w <= hi for i in range(min(w + 4, hi), max(0, w - 6), -1))
    return identify(s, oracle, [model], probes, log)


def infer_closure(s, oracle, seed, log):
    if s.kind == "modular":
        return infer_carries(s, oracle, seed, log)
    if s.kind in ("int", "int64"):
        return infer_radix(s, oracle, seed, log)
    if s.kind != "vector" or s.output.get("modulus") or s.output.get("modulus_field") or s.labels:
        return []
    layout = s.integer_sequence(1)
    if not layout:
        return []
    n, key, params = layout
    if len(params) != 1 or s.fields[key]["element"]["min"] != 1:
        return []
    p = params[0]
    a, b = s.small_bounds(n)
    lo, hi = s.small_bounds(p)
    first, top = s.small_bounds(key + "[$i]")
    if a != 1 or first != 1 or b < 3 or top < 4 or lo < 1:
        return []
    if s.output["length"] == p and b <= 14 and hi <= 1024:
        models = [Complement(key, p, d) for d in (False, True)]
        rng = Random(seed)

        def probes():
            for i in range(25):
                t = 2 + i % (b - 1)
                row = [1] * t if i == 0 else rng.choices(range(1, min(top, 10) + 1), k=t)
                yield {n: t, p: hi, key: row}

        return identify(s, oracle, models, probes(), log)
    if s.output["length"] != n or not 4 <= hi - lo <= 16 or not 9 <= top <= 128 or hi > 64:
        return []
    axes = {}
    for value in range(lo, hi + 1):
        row = []
        for i in range(1, top + 1, b):
            q = list(range(i, min(i + b, top + 1)))
            row.extend(oracle.ask({p: value, key: q, n: len(q)}))
        if any(t == 0 or t < -1 or t > i for i, t in enumerate(row, 1)):
            return []
        axes[value] = [i for i, t in enumerate(row, 1) if t == 1]
    equations = [((i * v, i * i, i), w) for v, row in axes.items() for i, w in enumerate(row, 1)]
    if len(equations) < 6 or not (coeff := fit_integer(equations, unique=True)):
        return []
    candidates = []
    for d in range(1, 7):
        if any(len(row) != v // d for v, row in axes.items()):
            continue
        model = UnitCosts(key, p, d, tuple(coeff))
        if any(model.plans(s)):
            candidates.append(model)
    rng = Random(seed)
    tests = ({p: rng.randint(lo, hi), n: b, key: rng.choices(range(1, top + 1), k=b)} for _ in range(18))
    return identify(s, oracle, candidates, tests, log)


@dataclass(frozen=True)
class Radix:
    n: str
    field: str
    base: int
    low: int
    high: int

    def describe(self):
        return {"topology": "range", "operator": "radix sum", **asdict(self)}

    def evaluate(self, x):
        data = x[self.field]
        total = 0
        for i in range(len(data)):
            digits = {}
            for v in data[i:]:
                while digits.get(v, 0) == self.base - 1:
                    del digits[v]
                    v += 1
                digits[v] = digits.get(v, 0) + 1
                total += len(digits) == 1 and digits[v] == 1
        return total

    def bounded_evaluate(self, x):
        if x[self.n] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n >= 2**28:
            return
        width = 1 << (self.high - self.low + n.bit_length()).bit_length()
        if s.kind == "int" and n * (n + 1) // 2 >= 2**31:
            return
        depth = width.bit_length()
        # Every carry consumes at least one previously inserted unit.
        cells = (4 * depth + 90) * n + 36 * width
        work = n * (n.bit_length() ** 2 * 3 + depth * 38) + 8 * width
        yield Plan(
            "radix-intervals", "O(U + N log U + N log^2 N)", work, cells, 4 * cells + s.input_bytes() + 65536
        )

    def cpp(self, plan):
        from pathlib import Path

        return (
            Path(__file__)
            .with_name("radix_intervals.cpp.in")
            .read_text()
            .replace("@BASE", str(self.base))
            .replace("@FIELD", self.field)
        )


def infer_radix(s, oracle, seed, log):
    if not (layout := s.integer_sequence()):
        return []
    n, p, _ = layout
    f = s.fields[p]["element"]
    a, b = s.small_bounds(p + "[$i]")
    lo, hi = s.small_bounds(n)
    if (
        s.fields[n]["min"] < 1
        or lo != 1
        or not 6 <= hi <= 32
        or f["min"] < 0
        or f["max"] >= 2**30
        or b - a < 4
    ):
        return []
    if oracle.ask({n: 1, p: [a]}) != 1 or oracle.ask({n: 2, p: [a, a + 1]}) != 2:
        return []
    # For a constant input the first nonsingleton contribution determines
    # the radix. Sparse exponent gaps test the carry law independently.
    for t in range(2, min(hi, 7)):
        y = oracle.ask({n: t, p: [a] * t})
        if y == t:
            continue
        if y != t + 1:
            return []
        model = Radix(n, p, t, f["min"], f["max"])
        if not any(model.plans(s)):
            return []
        rng = Random(seed)
        probes = [{n: t + 1, p: [a] * t + [a + 1]}, {n: t + 1, p: [b - 1] * t + [b]}]
        for i in range(28):
            l = rng.randint(3, hi)
            probes.append({n: l, p: [a + rng.randrange(4) for j in range(l)]})
        return identify(s, oracle, [model], probes, log)
    return []


@dataclass(frozen=True)
class CarrySupport:
    """Distinct subset outcomes under a learned carry to a larger generator."""

    field: str
    limit: str
    low: int
    end: int
    base: int
    scale: int
    offset: int
    mod: int

    def describe(self):
        return {
            "topology": "disjoint chains",
            "operator": "cardinality of reachable residues",
            **asdict(self),
        }

    def evaluate(self, x):
        from collections import Counter

        hi = x[self.limit] + self.end
        freq = Counter(x[self.field])
        answer = 1
        visited = set()
        for root in sorted(freq):
            if root in visited:
                continue
            # In each nonempty low-digit class the remaining quotients
            # are an interval starting at 0. Its size differs by at most 1
            # across classes, so the size of the union suffices.
            total = classes = 1
            u = root
            while u <= hi:
                visited.add(u)
                total += freq[u] * classes
                classes = min(total, classes * self.base)
                u = u * self.scale + self.offset
            answer = answer * (classes % self.mod) % self.mod
        return answer

    def bounded_evaluate(self, x):
        if x[self.limit] <= 2048:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.limit]["max"] + self.end + 1
        m = s.fields[s.fields[self.field]["length"]]["max"]
        if n >= 1 << 28 or m >= 1 << 29 or self.scale * n + abs(self.offset) >= 2**31:
            return
        yield Plan(
            "carry-support",
            "O(N + M)",
            n * 60 + m,
            n + 12,
            s.input_bytes() + n * 8 + 65536,
            "modint",
            (
                "different chains have independent choices",
                "the inferred radix and successor apply up to the truncation boundary",
            ),
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        using Mint=atcoder::static_modint<{self.mod}>;
        Answer solve(const Input& x){{
            int hi=x.{self.limit}+({self.end});
            vector<int> count(hi+1);
            for(int v:x.{self.field})++count[v];
            constexpr int base={self.base};
            Mint ans=1;
            for(int root={self.low};root<=hi;++root){{
                if(!count[root])continue;
                // 確定した下位桁ごとに、次へ繰り上がる個数は 0 から上限までの連続区間。
                // 上限は高々二種類なので、同じ上限の下位桁をまとめて数える。
                struct State{{int cap;Mint ways;}};
                array<State,2> dp;
                dp[0]={{0,1}};
                int size=1;
                for(int v=root;v<=hi;v=v*{self.scale}+({self.offset})){{
                    array<State,2> next{{}};
                    int len=0;
                    auto add=[&](int cap,Mint weight){{
                        for(int i=0;i<len;++i)if(next[i].cap==cap){{
                            next[i].ways+=weight;
                            return;
                        }}
                        next[len++]={{cap,weight}};
                    }};
                    for(int j=0;j<size;++j){{
                        auto [cap,ways]=dp[j];
                        int limit=cap+count[v]+1;
                        int q=limit/base,r=limit%base;
                        if(r)add(q,ways*r);
                        if(q)add(q-1,ways*(base-r));
                    }}
                    count[v]=0;
                    dp=next;
                    size=len;
                }}
                Mint ways=0;
                for(int i=0;i<size;++i)ways+=dp[i].ways;
                ans*=ways;
            }}
            return ans.val();
        }}"""


def infer_carries(s, oracle, seed, log):
    if s.domain.cases or len(s.domain.constraints) != 1 or len(s.fields) != 3 or s.missing is not None:
        return []
    e = s.domain.constraints[0]
    if e["kind"] != "bound" or not e["left"].endswith("[*]"):
        return []
    f = e["left"][:-3]
    if f not in s.fields:
        return []
    spec = s.fields[f]
    if (
        spec["type"] != "array"
        or spec["element"]["type"] not in ("int", "int64")
        or spec.get("offset")
        or spec.get("scale")
        or spec.get("power_of_two")
    ):
        return []
    n, m = e["right"], spec["length"]
    coeff = e.get("coeff", [0, 1, 0, 1])
    if n not in s.fields or m == n or coeff[:2] != [0, 1] or coeff[3] != 1:
        return []
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(m)
    low, high = s.small_bounds(f + "[$i]")
    p = s.output.get("modulus", 0)
    end = coeff[2]
    if (
        not 8 <= hi <= 256
        or a != 1
        or not 4 <= b <= 24
        or low < 0
        or low != spec["element"]["min"]
        or hi + end > high
        or hi + end < low + 6
        or s.fields[n]["min"] + end < low
        or not 32 < p < 1 << 31
    ):
        return []
    last = hi + end

    def ask(seq):
        return oracle.ask({n: hi, m: len(seq), f: seq})

    # At the rightmost value every carry disappears. The first repeated
    # cardinality reveals how many copies make one unit of the next value.
    for base in range(1, min(8, b)):
        y = ask([last] * base)
        if y == base:
            break
        if y != base + 1:
            return []
    else:
        return []
    if base < 2:
        return []
    # A mixed multiset has fewer outcomes than the product of the two
    # counts exactly when the new value receives the carry.
    hits = []
    for u in range(low, low + 3):
        if ask([u] * base) != base + 1:
            return []
        row = [v for v in range(u + 1, last + 1) if ask([u] * base + [v]) != 2 * (base + 1)]
        if len(row) != 1:
            return []
        hits.append(row[0])
    scale = hits[1] - hits[0]
    offset = hits[0] - scale * low
    if scale < 1 or hits[2] != hits[1] + scale:
        return []
    model = CarrySupport(f, n, low, end, base, scale, offset, p)
    rng = Random(seed)

    def probes():
        for t in range(36):
            size = rng.randint(lo, hi)
            root = rng.randint(low, size + end)
            chain = []
            while root <= size + end:
                chain.append(root)
                root = scale * root + offset
            seq = rng.choices(chain if t % 2 else range(low, size + end + 1), k=b)
            yield {n: size, m: b, f: seq}

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class SeparatedSums:
    items: str
    numerator: int
    denominator: int
    strict: bool
    mod: int | None

    def describe(self):
        return dict(topology="ranked gaps", operator="translated intervals", **asdict(self))

    def evaluate(self, x):
        from heapq import merge

        runs = [(0, 0, 1)]
        p, q = self.numerator, self.denominator
        for w in x[self.items]:
            new = []
            for a, b, c in merge(runs, ((a + w, b + w, c) for a, b, c in runs)):
                if new and q * (a - new[-1][1]) < p * new[-1][1] + self.strict:
                    l, r, m = new.pop()
                    a, b, c = l, max(r, b), c + m
                new.append((a, b, c))
            runs = new
        out = []
        rank = 0
        for (_, b, m), (a, _, _) in pairwise(runs):
            out.extend((b, a))
            if self.mod:
                rank = (rank + m) % self.mod
                out.append(rank)
        return out

    def bounded_evaluate(self, x):
        if len(x[self.items]) <= 24:
            return self.evaluate(x)

    def plans(self, s):
        arr = s.fields[self.items]
        n = s.fields[arr["length"]]["max"]
        total = n * arr["element"]["max"]
        if total >= 1 << 63:
            return
        # (1+p/q)^ceil(q/p) >= 2. All but the first block start above zero.
        step = (self.denominator + self.numerator - 1) // self.numerator
        bound = 2 + step * (total // arr["element"]["min"]).bit_length()
        yield Plan(
            "relative-gaps",
            "O(N (1+q/p) log(sum A))",
            14 * bound * n,
            4 * bound,
            s.input_bytes() + 256 * bound + 65536,
            "int64 + int128",
            ("positive summands used at most once", "translation preserves every merged gap"),
        )

    def cpp(self, plan):
        p, q = self.numerator, self.denominator
        compare = ">" if self.strict else ">="
        gap = f"(__int128){q}*(z.first-next.back().second) {compare} (__int128){p}*next.back().second"
        value = "long long mass;" if self.mod else ""
        add = f"rank=(rank+runs[i-1].mass)%{self.mod};" if self.mod else ""
        return f"""
        Answer solve(const Input& x){{
            struct Range{{long long first,second; {value} }};
            vector<Range> runs={{{{0,0{",1" if self.mod else ""}}}}};
            for(long long w:x.{self.items}){{
                // 加算によって区間内の相対的な差が広がることはない。
                {merge_ranges_cpp(gap, self.mod)}
            }}
            Answer ans;
            {"long long rank=0;" if self.mod else ""}
            for(size_t i=1;i<runs.size();++i){{
                {add}
                ans.push_back({{runs[i-1].second,runs[i].first{",rank" if self.mod else ""}}});
            }}
            return ans;
        }}"""


def rank_modulus(s, fragment):
    """Small enumerations may never wrap. Read the explicit modulus of the last column."""
    from choice_source import Reader, nodes, part, text, unwrap
    from continuations import Unsupported

    try:
        todo = Reader(s, fragment).body.copy()
        mods = []
        while todo:
            node = todo.pop()
            todo.extend(nodes(node))
            if node.type != "initializer_list" or len(nodes(node)) != 3:
                continue
            last = unwrap(nodes(node)[-1])
            if last.type != "binary_expression" or text(part(last, "operator")) != "%":
                return
            m = text(unwrap(part(last, "right"))).replace("'", "")
            if not m.isdecimal() or len(m) > 10 or not 2 <= int(m) < 1 << 31:
                return
            mods.append(int(m))
        if len(mods) == 1:
            return mods[0]
    except Unsupported:
        return


def infer_separation(s, oracle, source):
    from fractions import Fraction
    from math import isqrt

    from identify import consistent, valid_probe

    width = s.output.get("width")
    if width not in (2, 3) or "height" in s.output or len(s.fields) != 2 or s.domain.constraints:
        return []
    items = next((k for k, v in s.fields.items() if v["type"] == "array"), None)
    if not items:
        return []
    arr = s.fields[items]
    n = arr["length"]
    elem = arr["element"]
    if elem["type"] not in ("int", "int64") or elem["min"] <= 0 or "add_length" in arr:
        return []
    low, high = s.small_bounds(items + "[$i]")
    scale = min(1 << 20, high // 3)
    if low > 1 or scale < 64 or not valid_probe(s, {n: 2, items: [scale, scale]}):
        return []
    mod = rank_modulus(s, source) if width == 3 and source else None
    if width == 3 and not mod:
        return []

    def split(a, d):
        ans = oracle.ask({n: 2, items: [a, a + d]})
        return any(ans[i : i + 2] == [a, a + d] for i in range(0, len(ans), width))

    # The two middle sums are adjacent. Vary only their distance to locate
    # the decision boundary, then probe a point exactly on the recovered line.
    left, right = 0, 2 * scale
    if split(scale, left) or not split(scale, right):
        return []
    while left + 1 < right:
        d = (left + right) // 2
        if split(scale, d):
            right = d
        else:
            left = d
    ratio = Fraction(left + right, 2 * scale).limit_denominator(isqrt(scale // 3))
    p, q = ratio.numerator, ratio.denominator
    if p <= 0 or not left * q <= p * scale <= right * q:
        return []
    strict = not split(q, p)
    model = SeparatedSums(items, p, q, strict, mod)
    for a in [
        [q, q + p - 1],
        [q, q + p + 1],
        [2 * q + p, 2 * q],
        [1, 1, 1],
        [3, 5, 2, 3],
        [q, p, q + p, 1, 1],
    ]:
        x = {n: len(a), items: a}
        if valid_probe(s, x) and oracle.ask(x) != model.evaluate(x):
            return []
    return consistent(s, oracle, [model])
