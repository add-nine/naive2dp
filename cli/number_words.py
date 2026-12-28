"""Identify how a word represents its integer input via operators and literal probes."""

from dataclasses import asdict, dataclass
from functools import cache, cached_property, lru_cache
from math import isqrt

from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class Expression:
    key: str
    unit: str
    add: str
    mul: str
    brackets: str
    repeated: bool
    lexical: bool

    def describe(self):
        return {"topology": "expression", "operator": "shortest-derivation", **asdict(self)}

    @cached_property
    def row(self):
        return lru_cache(maxsize=128)(self.spell)

    def spell(self, n):
        # A parenthesized sum can only be useful as an operand of a product.
        # Store the best unrestricted, multiplicative, and atomic spelling.
        def choose(seq):
            return min(
                (v for v in seq if v), key=(lambda v: (len(v), v)) if self.lexical else len, default=""
            )

        literal = self.unit * len(str(n)) if (self.repeated or n == 1) and str(n).strip("1") == "" else ""
        terms = [literal]
        for i in range(2, n):
            if n % i:
                continue
            a, b = self.row(i), self.row(n // i)
            terms.append(choose(a[1:]) + self.mul + b[2])
        t = choose(terms)
        v = choose(
            [t] + [self.row(i)[0] + self.add + self.row(n - i)[1] for i in range(1, n) if self.row(n - i)[1]]
        )
        return v, t, literal or self.brackets[0] + v + self.brackets[1]

    def evaluate(self, x):
        return self.row(x[self.key])[0]

    def bounded_evaluate(self, x):
        if x[self.key] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.key]["max"]
        # Doubling and appending a unit gives a logarithmic length bound.
        size = 8 * n.bit_length() + 4
        yield Plan(
            "shortest-derivation",
            "O(N² log N)",
            n * n * size,
            3 * (n + 1),
            6 * (n + 1) * (size + 64) + 65536,
            "string",
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.key};
            vector<string> expr(n+1),term(n+1),atom(n+1);
            auto update=[](string& dst,const string& s){{
                if(!s.empty() && (dst.empty() || s.size()<dst.size()
                      {"|| (s.size()==dst.size() && s<dst)" if self.lexical else ""}))dst=s;
            }};
            for(int v=1;v<=n;++v){{
                // 数字を直接並べる場合と、積で表す場合を比較する。
                string digits=to_string(v);
                if({"digits.find_first_not_of('1')==string::npos" if self.repeated else "v==1"})
                    atom[v]=term[v]=string(digits.size(),'{self.unit}');
                for(int i=2;i<v;++i)if(v%i==0){{
                    string a=term[i];
                    update(a,atom[i]);
                    update(term[v],a+'{self.mul}'+atom[v/i]);
                }}
                // 和を最後の演算で分ける。積の中で和を使うときだけ括弧が必要になる。
                expr[v]=term[v];
                for(int i=1;i<v;++i)if(!term[v-i].empty())
                    update(expr[v],expr[i]+'{self.add}'+term[v-i]);
                if(atom[v].empty())atom[v]='{self.brackets[0]}'+expr[v]+'{self.brackets[1]}';
            }}
            return expr[n];
        }}"""


def maximum_divisors(n):
    # Rearranging prime powers into decreasing exponent order never
    # increases their product, so a maximizer occurs among these prefixes.
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)

    def visit(i, k, left):
        if i == len(primes):
            return 1
        best = 1
        for e in range(1, k + 1):
            left //= primes[i]
            if not left:
                break
            best = max(best, (1 + e) * visit(i + 1, e, left))
        return best

    return visit(0, n.bit_length(), n)


@dataclass(frozen=True)
class MirroredProduct:
    key: str
    join: str
    failure: str
    digits: str

    def describe(self):
        return {"topology": "expression", "operator": "factor-pairs", **asdict(self)}

    def evaluate(self, x):
        def valid(word):
            return all(c in self.digits for c in word)

        @cache
        def solve(n):
            w = str(n)
            if w == w[::-1] and valid(w):
                return w
            for i in range(2, isqrt(n) + 1):
                t = str(i)
                if n % i or not valid(t):
                    continue
                v = i * int(t[::-1])
                if not n % v and (inside := solve(n // v)):
                    return self.join.join((t, inside, t[::-1]))
            return ""

        return solve(x[self.key]) or self.failure

    def plans(self, s):
        n = s.fields[self.key]["max"]
        bound = maximum_divisors(n)
        yield Plan(
            "factor-pairs",
            "O(sqrt N + max_tau(N)²)",
            isqrt(n) + 5 * bound**2,
            bound * 3,
            bound * 512 + 65536,
            "string",
            ("outer literals contain no zeros",),
        )

    def cpp(self, plan):
        import json

        return f"""
        Answer solve(const Input& x){{
            long long n=x.{self.key};
            auto valid=[](const string& s){{return s.find_first_not_of("{self.digits}")==string::npos;}};
            vector<pair<long long,string>> parts;
            // 左右を反転した二つの因子で割り切れる組だけを残す。
            for(long long i=2;i*i<=n;++i)if(n%i==0){{
                string s=to_string(i);
                if(!valid(s))continue;
                long long v=i*stoll(string(s.rbegin(),s.rend()));
                if(n%v==0)parts.emplace_back(v,s);
            }}
            // 中央に残った積が等しければ、外側の選び方は以後の探索に影響しない。
            unordered_set<long long> failed;
            auto build=[&](auto&& self,long long v)->string{{
                if(failed.contains(v))return "";
                string w=to_string(v);
                if(valid(w) && w==string(w.rbegin(),w.rend()))return w;
                for(auto& [a,s]:parts)if(v%a==0){{
                    string t=self(self,v/a);
                    if(!t.empty())return s+'{self.join}'+t+'{self.join}'+string(s.rbegin(),s.rend());
                }}
                failed.insert(v);
                return "";
            }};
            string ans=build(build,n);
            return ans.empty()?{json.dumps(self.failure)}:ans;
        }}"""


def infer_number_word(s, oracle, log):
    if (
        s.kind != "string"
        or s.labels
        or s.witness
        or len(s.fields) != 1
        or s.domain.cases
        or s.domain.constraints
    ):
        return []
    ((key, spec),) = s.fields.items()
    if spec["type"] not in ("int", "int64") or spec["min"] != 1:
        return []
    lo, hi = s.small_bounds(key)
    if lo != 1 or not 15 <= hi <= 5000:
        return []

    def ask(n):
        return oracle.ask({key: n})

    unit = ask(1)
    pair = ask(2)
    models = []
    operators = "+-*xX/|&^~:"
    if (
        len(unit) == 1
        and unit.isascii()
        and unit.isalnum()
        and len(pair) == 3
        and pair[0] == pair[2] == unit
        and pair[1] in operators
        and hi <= 120
    ):
        text = "".join(ask(i) for i in range(3, min(20, hi) + 1))
        for brackets in ("()", "[]", "{}"):
            if not all(c in text for c in brackets):
                continue
            other = set(text) - set(brackets + pair)
            if len(other) != 1:
                continue
            (op,) = other
            if op not in operators:
                continue
            models.extend(
                Expression(key, unit, pair[1], op, brackets, ask(11) == unit * 2, lex)
                for lex in (True, False)
            )
    elif unit == "1" and pair == "2" and spec["max"] <= 10**12 and hi >= 25:
        failure = ask(10)
        digits = "".join(str(i) for i in range(1, 10) if ask(i) == str(i))
        if failure.isascii() and len(failure) <= 12 and failure != "10":
            for i in range(12, 26):
                word = ask(i)
                sep = set(word) - set(digits)
                if word != failure and len(sep) == 1 and word == word[::-1]:
                    (op,) = sep
                    if op in operators:
                        models.append(MirroredProduct(key, op, failure, digits))
                        break
    probes = [{key: i} for i in range(1, min(hi - 1, 56) + 1)]
    return identify(s, oracle, models, probes, log)


@dataclass(frozen=True)
class AlternatingPath:
    width: str
    index: str
    slope: int
    offset: int
    alphabet: str
    mirror: str

    def describe(self):
        return {"topology": "layered path", "operator": "alternating adjacent projections", **asdict(self)}

    def evaluate(self, x):
        # Advance the actual stream for short examples, independently of
        # the block decomposition used in the submission.
        h = self.slope * x[self.width] + self.offset
        rows = [[0] * (d + 1) for d in range(1, h + 1)]
        for _ in range(x[self.index]):
            v = 0
            bits = []
            for row in rows:
                higher = row[v] == row[v + 1]
                v += higher
                row[v] += 1
                bits.append(higher)
        return "".join(self.alphabet[b] for b in bits) + (
            "".join(self.mirror[b] for b in reversed(bits)) if self.mirror else ""
        )

    def bounded_evaluate(self, x):
        if (self.slope * x[self.width] + self.offset) * x[self.index] <= 50000:
            return self.evaluate(x)

    def plans(self, s):
        h = self.slope * s.fields[self.width]["max"] + self.offset
        yield Plan(
            "alternating-path",
            "O(H³)",
            6 * h**3,
            4 * h + 4,
            s.input_bytes() + h * 32 + 65536,
            assumptions=(
                "the visits to each pair of adjacent positions alternate at every depth",
                "the bit for a forward step has a fixed encoding and the suffix is a reflected copy if present",
            ),
        )

    def cpp(self, plan):
        from contract import cpp_char

        def letters(s):
            return "{" + ", ".join(map(cpp_char, s)) + "}"

        suffix = ""
        if self.mirror:
            suffix = f"""
                constexpr char back[]={letters(self.mirror)};
                for(int j=h-1;j>=0;--j)ans+=back[steps[j]];
            """
        return f"""
        Answer solve(const Input& x){{
            int h={self.slope}*x.{self.width}+({self.offset});
            constexpr char letters[]={letters(self.alphabet)};
            vector<long long> counts={{x.{self.index}-1}};
            vector<int> steps;
            string ans;
            int pos=0;
            for(int d=1;d<=h;++d){{
                // 全位置に d+1 回ずつ到着すると、次の段の全位置に d 回ずつ伝わる。
                long long rounds=counts[0]/(d+1);
                vector<long long> next(d+1,rounds*d);
                // 隣り合う位置への到着順を保ち、同じ回数の訪問を右から左にまとめる。
                for(long long t=rounds*(d+1);t<counts.back();++t){{
                    for(int j=d-1;j>=0 && counts[j]>t;--j){{
                        int dest=j+(next[j]==next[j+1]);
                        ++next[dest];
                    }}
                }}
                // ここまでの訪問数から、指定された回の一歩を復元する。
                int step=next[pos]==next[pos+1];
                pos+=step;
                steps.push_back(step);
                ans+=letters[step];
                counts.swap(next);
            }}
            {suffix}
            return ans;
        }}"""


def infer_alternation(s, oracle, seed, log):
    from random import Random

    if (
        s.kind != "string"
        or s.labels
        or s.witness
        or s.domain.cases
        or s.domain.constraints
        or len(s.fields) != 2
        or any(f["type"] not in ("int", "int64") or f["min"] < 1 for f in s.fields.values())
    ):
        return []
    models = []
    probes = []
    for w, k in (tuple(s.fields), tuple(reversed(s.fields))):
        lo, hi = s.small_bounds(w)
        a, b = s.small_bounds(k)
        if a != 1 or not 8 <= b <= 4096 or not lo + 2 <= hi <= 64:
            continue

        def read(u, v, w=w, k=k):
            return oracle.ask({w: u, k: v})

        first = read(hi, 1)
        second = read(hi, 2)
        if not first or not second or first[0] == second[0] or len(first) > 512:
            continue
        alphabet = second[0] + first[0]
        for mirror in ("", alphabet, alphabet[::-1]):
            scale = 2 if mirror else 1
            height = len(first) // scale
            slope = height - len(read(hi - 1, 1)) // scale
            offset = height - hi * slope
            if not 4 <= height <= 128 or not 1 <= slope or lo * slope + offset < 1:
                continue
            if first != alphabet[1] * height + mirror[1:] * height:
                continue
            # Decode the path at each time. After projecting onto any
            # adjacent positions, the next position is forced by parity.
            rows = [[0] * (d + 1) for d in range(1, height + 1)]
            for t in range(1, min(b, 18) + 1):
                y = read(hi, t)
                if len(y) != height * scale or set(y) - set(alphabet):
                    break
                bits = [c == alphabet[1] for c in y[:height]]
                if mirror and y[height:] != "".join(mirror[j] for j in reversed(bits)):
                    break
                u = 0
                for row, bit in zip(rows, bits):
                    u += bit
                    if (u and row[u] != row[u - 1]) or (u + 1 < len(row) and row[u + 1] != row[u] + 1):
                        break
                    row[u] += 1
                else:
                    continue
                break
            else:
                models.append(AlternatingPath(w, k, slope, offset, alphabet, mirror))
        probes.extend({w: i, k: j} for i in (lo, hi - 1, hi) for j in (1, 2, b // 2, b))
    if not models:
        return []
    rng = Random(seed)
    probes.extend(s.draw(rng, j) for j in range(16))
    return identify(s, oracle, models, probes, log)
