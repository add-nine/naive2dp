"""Recover symmetric quadratic statistics under independent row choices."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import gcd, isqrt, prod
from operator import and_, or_
from random import Random

from cell_pairs import infer_cells
from choices import columns, make_rows, ref
from flow_algebra import zeta_axis
from identify import identify
from indexed import Plan
from linear_fit import solve_mod
from recurrence import weighted_sum

REDUCE = {"gcd": gcd, "&": and_, "|": or_}
POWERS = tuple(product(range(3), repeat=2))


def measure(rows, distinct, mod):
    """Expected singleton and unordered pair counts, directly from the sample space."""
    if not rows:
        return (), ()
    k = len(rows[0])
    inv = pow(k, -1, mod)
    if not distinct:
        pairs = ((u, v, inv * inv) for a, b in combinations(rows, 2) for u, v in product(a, b))
        return [(u, inv) for row in rows for u in row], list(pairs)
    freq = list(map(Counter, rows))
    scale = pow(inv, len(rows), mod)
    absent = {u: prod(k - f[u] for f in freq) * scale % mod for u in set().union(*freq)}
    pairs = []
    for u, v in combinations(absent, 2):
        both = prod(k - f[u] - f[v] for f in freq) * scale
        pairs.append((u, v, (1 - absent[u] - absent[v] + both) % mod))
    return [(u, 1 - p) for u, p in absent.items()], pairs


@dataclass(frozen=True)
class PairKernel:
    axis: str = ""
    power: int = 0
    reciprocal: bool = False

    def features(self, data, mod):
        singles, pairs = data
        terms = [0] * (len(POWERS) if not self.axis else 3 + self.reciprocal)
        for a, b, weight in pairs:
            if self.axis:
                z = REDUCE[self.axis](a, b)
                weight *= (a * b) ** self.power
                values = [1, z, z * z]
                if self.reciprocal:
                    values.append(pow(z, -1, mod))
            else:
                a, b = sorted((a, b))
                values = (a**i * b**j for i, j in POWERS)
            for i, v in enumerate(values):
                terms[i] += weight * v
        return [1, *(sum(p * a**j for a, p in singles) for j in range(3)), *terms]


@dataclass(frozen=True)
class Statistic:
    length: str
    cols: tuple
    mod: int
    distinct: bool
    scale: int
    kernel: PairKernel
    weights: tuple

    def describe(self):
        return {
            "topology": "symmetric statistic",
            "summary": "support" if self.distinct else "multiplicity",
            "basis": ["constant", "singleton degrees 0..2", self.kernel.axis or "sorted pair degrees 0..2"],
            **asdict(self),
        }

    def evaluate(self, x):
        n = x[self.length]
        rows = [tuple(c.value(x, i) for c in self.cols) for i in range(n)]
        terms = self.kernel.features(measure(rows, self.distinct, self.mod), self.mod)
        return (
            sum(w * t for w, t in zip(self.weights, terms, strict=True))
            * pow(self.scale, n, self.mod)
            % self.mod
        )

    @property
    def extent(self):
        hi = max(c.maximum for c in self.cols)
        if not self.kernel.axis:
            return 0
        return hi + 1 if self.kernel.axis == "gcd" else 1 << hi.bit_length()

    def plans(self, schema):
        n, k, d = schema.fields[self.length]["max"], len(self.cols), self.extent
        if max(n, d) >= 1 << 29:
            return
        cells = n * k + (n * k * (k - 1) // 2 if self.distinct and any(self.weights[4:]) else 0)
        work = 4 * n * k * k * (n.bit_length() + 8) + 4 * d * (d.bit_length() + 10)
        yield Plan(
            "pair-zeta" if d else "pair-moments" if any(self.weights[4:]) else "row-mass",
            "O(N K² log(N K+1)" + (" + D log(D+1))" if d else ")"),
            work,
            cells + d,
            96 * cells + 4 * d + schema.input_bytes() + 65536,
            "modint",
        )

    def cpp(self, plan):
        k = len(self.cols)
        keys = ", ".join(c.cpp() for c in self.cols)
        base, *coeff = self.weights

        def linear(weights, terms):
            return weighted_sum([(w, t) for w, t in zip(weights, terms, strict=True) if w], self.mod)

        single = linear(coeff[:3], ("Mint(1)", "v", "v*v"))
        weights = coeff[3:]
        axis = self.kernel.axis
        adjust = init = finish = scan = kernel = ""
        paired = any(weights)
        constant = not axis and not any(weights[1:])

        def score(x):
            return f"Mint({weights[0]})" if constant else f"pair_score(u,{x})"

        if axis:
            z = "gcd(u,w)" if axis == "gcd" else f"(u{axis}w)"
            poly = linear(weights, ("Mint(1)", "z", "z*z", "z.inv()")[: len(weights)])
            factor = ("Mint(1)", "v", "v*v")[self.kernel.power]
            kernel = f"""
            auto weight=[](Mint v){{return {factor};}};
            auto score=[](Mint z){{return {poly};}};
            auto pair_score=[&](long long u,long long w){{return weight(u)*weight(w)*score({z});}};
            """
            first = int(self.kernel.reciprocal)
            if self.distinct:
                adjust = "ans-=p*p*pair_score(u,u)*half;"
            finish = f"""
            if(mass.size()<=64){{
                // 種類数が少なければ、値の組を直接調べる。
                for(auto [u,p]:mass)for(auto [v,q]:mass)ans+=p*q*pair_score(u,v)*half;
            }}else{{
                // 重みを累積して二乗し、逆変換で組ごとの寄与を取り出す。
                vector<Mint> count({self.extent});
                for(auto [v,p]:mass)count[v]=p*weight(v);
                auto transform=[&](bool inverse){zeta_axis(axis, self.extent - 1, 1, self.extent)};
                transform(false);
                for(auto& a:count)a*=a;
                transform(true);
                for(int i={first};i<ssize(count);++i)ans+=count[i]*score(i)*half;
            }}"""
        elif paired:

            def terms(left, right):
                return ["*".join(filter(None, (left[i], right[j]))) or "Mint(1)" for i, j in POWERS]

            poly = linear(weights, terms(("", "a", "a*a"), ("", "b", "b*b")))
            kernel = (
                f"""
            auto pair_score=[](long long u,long long w){{
                Mint a=min(u,w), b=max(u,w);
                return {poly};
            }};"""
                if not constant and (not self.distinct or k > 1)
                else ""
            )
            degree = max((i for w, (i, j) in zip(weights, POWERS, strict=True) if w), default=0)
            init = "Mint " + ",".join(f"s{i}=0" for i in range(degree + 1)) + ";"
            total = linear(weights, terms(("s0", "s1", "s2"), ("", "v", "v*v")))
            scan = f"""
            // 小さい値の重みを次数ごとにまとめ、現在の値との組を加える。
            ans+=p*({total});
            """ + "".join(f"s{i}+=p" + ("*v" * i) + ";" for i in range(degree + 1))
            if not self.distinct:
                adjust = f"ans+=p*p*{score('u')}*half;"
        body = distribution(k, keys, self.distinct, paired, score)
        if any(coeff[:3]):
            scan = ("ans+=p;" if single == "Mint(1)" else f"ans+=p*({single});") + scan
        if adjust or scan:
            value = "Mint v=u;" if any(coeff[1:3]) or not axis and any(weights[1:]) else ""
            scan = f"for(auto [u,p]:mass){{{value}{adjust}{scan}}}"
        result = "ans" if self.scale == 1 else f"(ans*Mint({self.scale}).pow(n))"
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.length};
            {"const Mint half=Mint(1)/2;" if axis or paired and not self.distinct else ""}
            Mint ans={base};
            {kernel}
            map<long long,Mint> mass;
            {body}
            {init}
            {scan}
            {finish}
            return {result}.val();
        }}"""


def distribution(k, keys, distinct, paired, score):
    if not paired:
        update = "mass.try_emplace(u,1).first->second*=1-a*unit;" if distinct else "mass[u]+=a*unit;"
        return f"""
        // 各行から一つずつ選ぶときの、値ごとの重みを求める。
        const Mint unit=Mint(1)/{k};
        for(int i=0;i<n;++i){{
            map<long long,int> freq;
            for(long long u:array<long long,{k}>{{{keys}}})++freq[u];
            for(auto [u,a]:freq){update}
        }}
        {"for(auto& [u,p]:mass)p=1-p;" if distinct else ""}"""
    if k == 1:
        if distinct:
            return f"for(int i=0;i<n;++i)mass[{keys}]=1;"
        return f"""
        // 同じ位置を二度選んだ組を除く。
        for(int i=0;i<n;++i){{
            long long u={keys};
            ++mass[u];
            ans-={score("u")}*half;
        }}"""
    if not distinct:
        return f"""
        // 同じ行の選択肢どうしは組にできないため、独立な積から除く。
        const Mint unit=Mint(1)/{k};
        for(int i=0;i<n;++i){{
            array<long long,{k}> row={{{keys}}};
            for(auto u:row){{
                mass[u]+=unit;
                for(auto v:row)ans-=unit*unit*{score("v")}*half;
            }}
        }}"""
    return f"""
    // 同じ行でともに選択肢となる値の組だけ、非出現確率の積を補正する。
    map<pair<long long,long long>,Mint> ratio;
    for(int i=0;i<n;++i){{
        map<long long,int> freq;
        for(long long u:array<long long,{k}>{{{keys}}})++freq[u];
        for(auto [u,a]:freq){{
            mass.try_emplace(u,1).first->second*=Mint({k}-a)/{k};
            for(auto [v,b]:freq)if(u<v)
                ratio.try_emplace(pair(u,v),1).first->second*=Mint({k})*({k}-a-b)/(({k}-a)*({k}-b));
        }}
    }}
    for(auto [uv,r]:ratio){{
        auto [u,v]=uv;
        ans+=mass[u]*mass[v]*(r-1)*{score("v")};
    }}
    // 一度でも出現する確率に変換する。
    for(auto& [u,p]:mass)p=1-p;
    """


def infer_statistics(s, oracle, seed, log):
    if s.kind == "vector" and s.output.get("modulus") and (live := infer_prefix_pairs(s, oracle, seed, log)):
        return live
    if any(v["type"] == "row" for v in s.columns.values()):
        return infer_cells(s, oracle, seed, log)
    cols = columns(s)
    if s.kind in ("int", "int64") and not s.shifted and len(cols) == 1:
        return digit_pairs(s, oracle, seed, log, cols[0])
    if (
        s.kind != "modular"
        or s.shifted
        or s.domain.structural
        or not 1 <= len(cols) <= 4
        or len(s.fields) != 1 + len({c.array for c in cols})
    ):
        return []
    (n,) = s.lengths
    low, high = s.small_bounds(n)
    lo = max(s.small_bounds(ref(c))[0] for c in cols)
    hi = min(s.small_bounds(ref(c))[1] for c in cols)
    k, mod = len(cols), s.output["modulus"]
    if (
        low > 3
        or not 6 <= high <= 32
        or hi - lo < 5
        or mod <= 7
        or any(mod % d == 0 for d in range(2, isqrt(mod) + 1))
    ):
        return []

    def point(rows):
        return {n: len(rows), **make_rows(cols, rows)}

    rng = Random(seed ^ 0x293D56)

    def probes(mixed=False):
        # Distinct pairs with several common divisors are rare on tiny alphabets.
        # Force them without relaxing any length-dependent input constraints.
        if not mixed and lo >= 0:
            for v in range(max(1, lo), max(1, lo) + 4):
                rows = [(v,) * k, (2 * v,) * k] * 2
                if 2 * v <= hi and s.domain.legal(point(rows)):
                    yield rows
        for t in range(36):
            size = 3 + t % (min(8, high) - 2 if mixed else 4)
            # Deliberately give different rows overlapping supports, even on
            # domains where independent uniform draws almost never collide.
            d = min(hi - lo + 1, 2 + t % 7)
            a = list(range(lo, lo + d))
            if mixed and t % 2:
                a = [rng.randint(lo, hi) for _ in a]
            if t % 3:
                rows = [tuple(rng.choices(a, k=k)) for _ in range(size)]
            else:
                rows = [(v,) * k for v in rng.choices(a, k=size)]
            if s.domain.legal(point(rows)):
                yield rows

    data = []
    for rows in probes():
        y = oracle.ask(point(rows))
        if len(data) < 7 and rows != rows[::-1]:
            if oracle.ask(point(rows[::-1])) != y:
                return []
            alt = [rows[0][1:] + rows[0][:1], *rows[1:]]
            if s.domain.legal(point(alt)) and oracle.ask(point(alt)) != y:
                return []
        data.append((rows, y))
    if len(data) < 16 or len({y for _, y in data}) <= 1:
        return []
    kernels = [PairKernel()]
    if min(c.minimum for c in cols) >= 0:
        inv = min(c.minimum for c in cols) > 0 and max(c.maximum for c in cols) < mod
        kernels.extend(PairKernel(op, p, inv and op == "gcd") for op in REDUCE for p in range(3))
    live = []
    for distinct in (False, True):
        samples = [(measure(rows, distinct, mod), len(rows), y) for rows, y in data]
        for kernel in kernels:
            oracle.budget.remaining()
            matrix = [(kernel.features(m, mod), length, y) for m, length, y in samples]
            for scale in dict.fromkeys((1, k)):
                weights = solve_mod(([*f, y * pow(scale, -length, mod)] for f, length, y in matrix), mod)
                # Constant functions of the reduction already belong to the sorted basis.
                if weights and any(weights[1:]) and (not kernel.axis or any(weights[5:])):
                    live.append(Statistic(n, cols, mod, distinct, scale, kernel, weights))
    return identify(s, oracle, live, (point(rows) for rows in probes(mixed=True)), log)


@dataclass(frozen=True)
class DigitPairs:
    field: str
    radix: int
    table: tuple
    invert: bool
    size: int

    def describe(self):
        return {"topology": "digit pair product", **asdict(self)}

    def evaluate(self, x):
        def match(a, b):
            while a or b:
                if not self.table[a % self.radix][b % self.radix]:
                    return False
                a //= self.radix
                b //= self.radix
            return True

        return sum(match(a, b) != self.invert for a, b in combinations(x[self.field], 2))

    def transform(self):
        from sparse_rows import SparseRows

        rows = tuple(tuple((j, 1) for j, c in enumerate(r) if c) for r in self.table)
        return SparseRows((rows,), None)

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        if self.size > 2**26 or n >= 2**30 or n * (n - 1) // 2 >= 2 ** (31 if s.kind == "int" else 63):
            return
        d = 0
        size = 1
        while size < self.size:
            size *= self.radix
            d += 1
        for shared in (False, True):
            work, cells = self.transform().cost(shared)
            yield Plan(
                "digit-pairs",
                "O(D (V B + N))",
                d * (n * 4 + size // self.radix * (work + 2 * self.radix)) + 4 * n,
                size + cells,
                s.input_bytes() + 8 * size + 65536,
                "int64",
                ("shared sums" if shared else "independent rows",),
            )

    def cpp(self, plan):
        from transducers import packed

        arrays, update = self.transform().cpp("shared sums" in plan.assumptions)
        return f"""
        Answer solve(const Input& x){{
            constexpr int b={self.radix},size={self.size},a=0;
            {arrays}
            vector<long long> freq(size);
            for(auto v:x.{self.field})++freq[v];
            // 一桁ずつ、組にできる相手の出現回数を足し合わせる。
            for(int stride=1;stride<size;stride*=b){{
                for(int base=0;base<size;base+=stride*b)for(int i=base;i<base+stride;++i){{
                    array<long long,b> dp,next;
                    for(int j=0;j<b;++j)dp[j]=freq[i+stride*j];
                    {update}
                    for(int j=0;j<b;++j)freq[i+stride*j]=next[j];
                }}
            }}
            // 同じ位置を二度選ぶ組を除き、順序の違いをまとめる。
            constexpr bool diagonal[]={{{packed([int(row[i]) for i, row in enumerate(self.table)])}}};
            long long total=0;
            for(auto v:x.{self.field}){{
                bool same=true;
                for(auto t=v;t;t/=b)same&=diagonal[t%b];
                total+=freq[v]-same;
            }}
            {"long long n=x." + self.field + ".size();total=n*(n-1)-total;" if self.invert else ""}
            return total/2;
        }}"""


def digit_pairs(s, oracle, seed, log, field):
    if len(s.fields) != 2 or s.domain.constraints or s.domain.cases or field.attr or field.minimum != 0:
        return []
    (n,) = s.lengths
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(ref(field))
    if lo > 2 or not 4 <= hi <= 24 or a != 0 or b < 7 or field.maximum > 2**25:
        return []

    def obj(items):
        return {n: len(items), field.array: items}

    y = oracle.ask(obj([0, 0]))
    if y not in (0, 1) or oracle.ask(obj([0, 0, 0])) != 3 * y:
        return []

    def same(i, j):
        return oracle.ask(obj([i, j])) == y

    rng = Random(seed ^ 7913)
    # Check disjoint coordinates before paying for an entire digit table.
    # Splitting off the leading digit must preserve the two-coordinate product.
    for base in range(2, min(16, b // 2) + 1):
        if any(
            same(base + i, j) != (same(1, 0) and same(i, j))
            for i, j in ((0, 1), (1, 1), (0, base - 1), (base - 1, 1), (base - 1, base - 1))
        ):
            continue
        if any(
            same(base * i, base * j) != same(i, j) for i, j in ((1, 1), (1, 2), (2, 2)) if max(i, j) < base
        ):
            continue
        table = tuple(tuple(same(min(i, j), max(i, j)) for j in range(base)) for i in range(base))
        if all(all(r) for r in table):
            continue
        size = base
        while size <= field.maximum:
            size *= base
        m = DigitPairs(field.array, base, table, not bool(y), size)
        if not any(m.plans(s)):
            continue

        def probes(base=base):
            for i in range(18):
                bound = min(b, base**2 - 1) if i % 2 else b
                vals = rng.choices(range(bound + 1), k=min(hi, 4 + i % 5))
                if i % 3 == 0:
                    vals[-1] = vals[0]
                yield obj(vals)

        if result := identify(s, oracle, [m], probes(), log):
            return result
    return []


@dataclass(frozen=True)
class PrefixPairs:
    n: str
    field: str
    mod: int
    coeff: tuple
    rates: tuple
    upper: int
    feedback: bool = False
    power: int = 0

    def describe(self):
        return {
            "topology": "pair measure",
            "operator": "prefix series",
            "summary": "divisor sums",
            **asdict(self),
        }

    def score(self, a, b):
        d = gcd(a, b)
        u, v, w = self.coeff[:3]
        value = u + d * (v + w * d)
        if len(self.coeff) == 4:
            value += self.coeff[3] * pow(d, -1, self.mod)
        return value * (a * b) ** self.power

    def evaluate(self, x):
        if self.feedback:
            path = [1]
            seq = x[self.field]
            for i, v in enumerate(seq[1:], 1):
                path.append(sum(path[j] * self.score(seq[j], v) for j in range(i)) % self.mod)
            return path[1:]
        a, b, c = self.rates
        result = []
        total = 0
        for i, item in enumerate(x[self.field]):
            total = total * a
            for j, prev in enumerate(x[self.field][:i]):
                total += pow(b, i - 1 - j, self.mod) * pow(c, j, self.mod) * self.score(prev, item)
            total %= self.mod
            result.append(total)
        return result

    def bounded_evaluate(self, x):
        if x[self.n] <= 120:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        u = self.upper
        # Factor exponents in a maximum-divisor number are decreasing
        # along the primes. Enumerating these patterns gives a safe cap.
        primes = (2, 3, 5, 7, 11, 13, 17, 19)

        def count(i, r, high):
            best = 1
            if i == len(primes):
                return best
            for t in range(1, high + 1):
                r //= primes[i]
                if not r:
                    break
                best = max(best, (t + 1) * count(i + 1, r, t))
            return best

        visits = count(0, u, u.bit_length())
        cells = u * (u.bit_length() + 4) + n
        yield Plan(
            "path-divisors" if self.feedback else "prefix-divisors",
            "O(N log N)" if self.feedback else "O(U log U + N max_tau(U))",
            u * (u.bit_length() * 12 + 96)
            if self.feedback
            else u * u.bit_length() * 5 + n * (4 * visits + 12),
            cells,
            12 * cells + 48 * u + 8 * n + s.input_bytes() + 65536,
            "modint",
        )

    def cpp(self, plan):
        from recurrence import residue_cpp

        terms = weighted_sum(
            [(w, t) for w, t in zip(self.coeff, ("Mint(1)", "Mint(i)", "(Mint(i)*i)", "Mint(i).inv()")) if w],
            self.mod,
        )
        if self.feedback:
            factor = ("Mint(1)", "Mint(v)", "Mint(v)*v")[self.power]
            scan = f"""
            bool first=true;
            for(int v:x.{self.field}){{
                // 既に確定した経路の重みを共通の約数で集計し、次の位置を新たな出発点に加える。
                Mint factor={factor},value=1;
                if(!first){{
                    value=0;
                    for(int d:divisors[v])value+=weight[d]*sums[d];
                    value*=factor;
                    ans.push_back(value.val());
                }}
                for(int d:divisors[v])sums[d]+=value*factor;
                first=false;
            }}"""
        else:
            a, b, c = [residue_cpp(t, self.mod) for t in self.rates]
            scan = f"""
            Mint total=0,power=Mint({b}).inv(),ratio=Mint({c})*power,term=1;
            for(int v:x.{self.field}){{
                // 直前の要素の候補を約数ごとにまとめ、現在の位置との組を加える。
                Mint add=0;
                for(int d:divisors[v]){{
                    add+=weight[d]*sums[d];
                    sums[d]+=term;
                }}
                total=total*Mint({a})+add*power;
                ans.push_back(total.val());
                term*=ratio;
                power*=Mint({b});
            }}
            """
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int upper=*max_element(x.{self.field}.begin(),x.{self.field}.end());
            vector<vector<int>> divisors(upper+1);
            vector<Mint> weight(upper+1),sums(upper+1);
            // 最大公約数に応じた得点を、共通の約数ごとの寄与に分解する。
            for(int i=1;i<=upper;++i){{
                weight[i]+={terms};
                for(int j=i;j<=upper;j+=i){{
                    divisors[j].push_back(i);
                    if(j>i)weight[j]-=weight[i];
                }}
            }}
            Answer ans;
            {scan}
            return ans;
        }}"""


def infer_prefix_pairs(s, oracle, seed, log):
    from series_product import prime
    from state_summary import samples

    if s.output.get("offset") == -1:
        return infer_path_pairs(s, oracle, seed, log)
    if not (layout := s.integer_sequence()):
        return []
    n, p, _ = layout
    mod = s.output.get("modulus", 0)
    elem = s.fields[p]["element"]
    lo, hi = s.small_bounds(n)
    a, b = s.small_bounds(p + "[$i]")
    if (
        s.output.get("length") != n
        or s.output.get("offset")
        or s.fields[n]["min"] != 1
        or lo != 1
        or not 5 <= hi <= 16
        or elem["min"] != 1
        or elem["max"] > 2000000
        or a != 1
        or b < 7
        or not 100 < mod < 2**31
        or not prime(mod)
    ):
        return []

    def ask(*seq):
        return oracle.ask({n: len(seq), p: list(seq)})[-1]

    if ask(1) or ask(3):
        return []
    weights = solve_mod([[1, i, i * i, ask(i, i)] for i in range(1, 5)], mod)
    if not weights or not any(weights[1:]):
        return []
    raw = PrefixPairs(n, p, mod, tuple(weights), (), elem["max"])
    for u, v in ((2, 3), (2, 4), (4, 6), (3, 6)):
        if raw.score(u, v) % mod != ask(u, v):
            return []
    # Three positions isolate the contribution before, inside and after
    # the scored pair without having to enumerate the missing choices.
    rows = [
        [raw.score(i, j), raw.score(i, k), raw.score(j, k), ask(i, j, k)]
        for i, j, k in ((2, 3, 4), (3, 3, 2), (4, 2, 2), (1, 2, 2), (2, 2, 1))
    ]
    rates = solve_mod(rows, mod)
    if not rates or not rates[1]:
        return []
    model = PrefixPairs(n, p, mod, tuple(weights), tuple(rates), elem["max"])
    return identify(s, oracle, [model], samples(s, seed), log)


def infer_path_pairs(s, oracle, seed, log):
    from series_product import prime
    from state_summary import samples

    n = s.output["length"]
    mod = s.output["modulus"]
    if s.domain.cases or n not in s.lengths or len(s.fields) != 2 or len(s.domain.constraints) != 1:
        return []
    (a,) = s.fields.keys() - {n}
    if s.domain.constraints[0] != {"kind": "permutation", "array": a, "base": 1}:
        return []
    lo, hi = s.small_bounds(n)
    if s.fields[a].get("offset") or not 1 <= lo <= 4 or hi < 8 or s.fields[n]["max"] >= mod or not prime(mod):
        return []
    # Feed observed prefixes back as weights. Each position supplies an
    # equation for the same pair kernel, even when isolated pairs are illegal.
    rows = []
    for seq in (list(range(1, 9)), list(range(8, 0, -1)), [4, 8, 6, 3, 5, 1, 7, 2]):
        ys = [1, *oracle.ask({n: len(seq), a: seq})]
        for i, v in enumerate(seq[1:], 1):
            rows.append((((), [(u, v, ys[j]) for j, u in enumerate(seq[:i])]), ys[i]))
    models = []
    for p in range(3):
        kernel = PairKernel("gcd", p, True)
        coeff = solve_mod(([*kernel.features(data, mod)[4:], y] for data, y in rows), mod)
        if coeff and any(coeff):
            models.append(PrefixPairs(n, a, mod, tuple(coeff), (), s.fields[n]["max"], True, p))
    return identify(s, oracle, models, samples(s, seed, 36), log) if models else []
