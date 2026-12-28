"""Identify a digit fold and a polynomial payoff independently from prefix differences."""

from dataclasses import asdict, dataclass
from functools import cache
from math import comb

from digit_product import DIGITS, Domain, digits, fold_layouts
from identify import consistent
from indexed import Plan
from linear_fit import solve_mod
from recurrence import weighted_sum


@dataclass(frozen=True)
class Fold:
    domain: Domain
    law: str
    weights: tuple
    predicate: str
    payoff: tuple

    def describe(self):
        return {"topology": "digit-scan", "operator": "register", **asdict(self)}

    def step(self, s, d):
        w = self.weights[d]
        if self.law == "union":
            return s | w
        return s * w if self.law == "multiply" else s + w

    def accepts(self, n, k):
        # All three monoids commute, so the oracle-side interpreter may read
        # from the least significant end without string allocation.
        x = int(self.law == "multiply")
        while n:
            n, d = divmod(n, self.domain.base)
            x = self.step(x, d)
        if self.law == "union":
            required = sum(1 << d for d in set(k))
            if self.predicate == "all":
                return x & required == required
            return bool(x & required) == (self.predicate == "any")
        return x == k if self.predicate == "==" else x <= k if self.predicate == "<=" else x >= k

    def term(self, n, k):
        if not self.accepts(n, k):
            return 0
        y = sum(w * n**i for i, w in enumerate(self.payoff))
        return y % self.domain.mod if self.domain.mod else y

    def evaluate(self, obj):
        n, k = self.domain.decode(obj)
        y = sum(self.term(v, k) for v in range(1, n + 1))
        return y % self.domain.mod if self.domain.mod else y

    def states(self, schema):
        b, length = self.domain.base, self.domain.limit
        if self.law == "union":
            return (1 << b) + 1
        bound = schema.fields[self.domain.parameter]["max"]
        if self.law == "add":
            return min(bound + 1, length * max(self.weights)) + 2
        # Clamping at K+1 is a congruence even for zero factors. A larger
        # K only splits classes. Count reachable products at the largest K.
        seen, layer = {1}, {1}
        for _ in range(length):
            layer = {min(x * w, bound + 1) for x in layer for w in self.weights} - seen
            seen.update(layer)
            if not layer or len(seen) > 50000:
                break
        if len(seen) <= 50000:
            return len(seen) + 1

    def plans(self, schema):
        q = self.states(schema)
        if not q or q >= 2**30:
            return
        b, length = self.domain.base, self.domain.limit
        m = len(self.payoff)
        work = q * b * (24 + length * m * m)
        yield Plan(
            "digit-fold",
            "O(L B Q D²)",
            work,
            q * (b + 2 * m),
            q * (4 * b + 16 * m + 192) + 8 * length,
            "modint" if self.domain.mod else "int64",
        )

    def cpp(self, plan):
        dom = self.domain
        b, mod = dom.base, dom.mod
        if dom.length:
            upper = f'constexpr string_view alphabet="{DIGITS[:b]}"; vector<int> upper; for(char c:x.{dom.field}) upper.push_back(alphabet.find(c));'
        else:
            upper = f"auto n=x.{dom.field}; vector<int> upper; while(n){{upper.push_back(n%{b});n/={b};}} reverse(upper.begin(),upper.end());"
        if self.law == "union":
            target = f"int target=0; for(int d:x.{dom.parameter})target|=1<<d;"
            take = {"all": "(s & target)==target", "any": "(s & target)!=0", "none": "(s & target)==0"}[
                self.predicate
            ]
            advance = "s | w"
        else:
            target = f"const long long target=x.{dom.parameter};"
            take = f"s {self.predicate} target"
            op = "+" if self.law == "add" else "*"
            advance = f"min(s {op} w, target+1)"
        include = "#include <atcoder/modint>" if mod else ""
        typ = f"atcoder::static_modint<{mod}>" if mod else "long long"
        width = len(self.payoff)

        def expr(i):
            # The binomial expansion keeps only the moments needed by the
            # inferred payoff, irrespective of the digit recognizer.
            terms = []
            for j in range(i + 1):
                a = comb(i, j) * b**j
                terms.append(("" if a == 1 else f"{a}*") + "d*" * (i - j) + f"src[{j}]")
            return f"to[{i}]+=" + "+".join(terms) + ";"

        result = (
            weighted_sum([(a, f"row[{i}]") for i, a in enumerate(self.payoff) if a], mod) if mod else "row[0]"
        )
        return f"""{include}
        Answer solve(const Input& x){{
            using Value={typ};
            using Row=array<Value,{width}>;
            {upper}
            {target}
            constexpr int weight[] = {{{", ".join(map(str, self.weights))}}};
            // 先頭の 0 だけを読んだ状態を番号 0 とし、到達する値にだけ番号を振る。
            vector<long long> state={{-1}};
            unordered_map<long long,int> index;
            vector<array<int,{b}>> go;
            int begin=0;
            for(int left=upper.size(); left>0 && begin<int(state.size()); --left){{
                int end=state.size();
                go.resize(end);
                for(int i=begin;i<end;++i)for(int d=0;d<{b};++d){{
                    if(!i && !d)continue;
                    long long s=i?state[i]:{int(self.law == "multiply")},w=weight[d];
                    long long t={advance};
                    auto [it,fresh]=index.emplace(t,state.size());
                    if(fresh)state.push_back(t);
                    go[i][d]=it->second;
                }}
                begin=end;
            }}
            // 桁を追加したときの各次数の和を、二項展開で更新する。
            auto add=[](Row& to,const Row& src,int d){{
                {" ".join(map(expr, range(width)))}
            }};
            vector<Row> dp(state.size()),next(state.size());
            int tight=0;
            Row exact={{1}};
            for(int hi:upper){{
                fill(next.begin(),next.end(),Row{{}});
                for(int i=0;i<int(go.size());++i)
                    for(int d=0;d<{b};++d)add(next[go[i][d]],dp[i],d);
                // 上限と初めて異なる桁を選び、一致し続ける接頭辞は別に持つ。
                for(int d=0;d<hi;++d)add(next[go[tight][d]],exact,d);
                tight=go[tight][hi];
                Row tmp={{}};
                add(tmp,exact,hi);
                exact=tmp;
                dp.swap(next);
            }}
            for(int j=0;j<{width};++j)dp[tight][j]+=exact[j];
            Value ans=0;
            for(int i=1;i<int(state.size());++i){{
                auto s=state[i];
                const auto& row=dp[i];
                if({take})ans+={result};
            }}
            return ans{".val()" if mod else ""};
        }}"""


def payoffs(samples, mod):
    if len(samples) < 4:
        return
    if set(samples.values()) == {1}:
        return (1,)
    if mod:
        for degree in range(3):
            c = solve_mod(
                [[*(pow(n, i, mod) for i in range(degree + 1)), v] for n, v in samples.items()], mod
            )
            if c is not None:
                return tuple(c)


def candidates(domain, upper, schema, oracle):
    """Recover the cut of each row in the (n,k) difference table."""

    samples = {}

    @cache
    def delta(n, k):
        def query(n):
            return oracle.ask(domain.input(n, k)) if n else 0

        d = query(n) - query(n - 1)
        return d % domain.mod if domain.mod else d

    if domain.length:
        b = domain.base
        for n in range(1, b + 2):
            for d in (n % b, (n + 1) % b):
                if (v := delta(n, (d,))) and samples.setdefault(n, v) != v:
                    return
        coeff = payoffs(samples, domain.mod)
        if not coeff:
            return
        for test in ("any", "all", "none"):
            model = Fold(domain, "union", tuple(1 << i for i in range(b)), test, coeff)
            for k in ((0, 1), (1, 2), (0, b - 1)):
                if len(k) > schema.small_bounds(domain.size)[1]:
                    continue
                if any(model.term(n, k) != delta(n, k) for n in (1, b, 2 * b - 1)):
                    break
            else:
                yield model
        return

    lo, hi = schema.small_bounds(domain.parameter)
    limit = min(hi, 12)
    bases = range(2, min(10, limit) + 1)
    # Scan consecutive endpoints at fixed k. Adjacent differences share a query.
    rows = {}
    for k in range(lo, limit + 1):
        complete = len(rows) == max(bases)
        for n in range(1, max(bases) + 1):
            if v := delta(n, k):
                if samples.setdefault(n, v) != v:
                    return
                rows.setdefault(n, []).append(k)
        # One more column beyond the last first hit separates equality
        # from an upper cut. Lower cuts must be observed to their end.
        if complete and k >= 4 and (len(rows.get(1, ())) == 1 or rows.get(1, [0])[-1] < k):
            limit = k
            break
    coeff = payoffs(samples, domain.mod)
    if not coeff:
        return
    for op in ("==", "<=", ">="):
        if op == "==" and any(len(v) > 1 for v in rows.values()):
            continue
        if op == "<=" and any(v != list(range(v[0], limit + 1)) for v in rows.values()):
            continue
        if op == ">=" and any(v != list(range(lo, v[-1] + 1)) for v in rows.values()):
            continue
        values = [0] + [
            rows[n][-1 if op == ">=" else 0] if n in rows else 0 for n in range(1, max(bases) + 1)
        ]
        for b in bases:
            # For nonzero digits the singleton response is the digit weight.
            # Recover the zero action by appending zero to a nonempty prefix.
            span = len(digits(schema.fields[domain.field]["max"], b))
            dom = Domain(domain.field, "", domain.parameter, b, span, domain.mod)
            for law in ("add", "multiply"):
                if law == "add":
                    zeros = (values[b] - values[1],)
                else:
                    zeros = (0, 1) if values[b] <= 1 else (values[b],)
                for w in zeros:
                    if w < 0 or not any(values[1:b]):
                        continue
                    model = Fold(dom, law, (w, *values[1:b]), op, coeff)
                    if all(
                        model.term(n, k) == delta(n, k)
                        for n in range(1, max(bases) + 1)
                        for k in range(lo, limit + 1)
                    ):
                        yield model


def infer_fold(schema, oracle, log):
    if models := infer_digit_sets(schema, oracle, log):
        return models

    for domain, upper in fold_layouts(schema):
        live = list(candidates(domain, upper, schema, oracle))
        if not live:
            continue
        # Probe transitions near carries and both sides of their predicted cuts.
        for m in list(live):
            if m not in live:
                continue
            b = m.domain.base
            for n in dict.fromkeys((b + 1, 2 * b, 2 * b + 1, b * b - 1, b * b, b * b + 2, upper)):
                if n > upper:
                    continue
                if domain.size:
                    params = [(0,), (b - 1,), (0, 1)]
                else:
                    lo, hi = schema.small_bounds(domain.parameter)
                    s, v = int(m.law == "multiply"), n
                    while v:
                        v, d = divmod(v, b)
                        s = m.step(s, d)
                    params = tuple(dict.fromkeys(max(lo, min(k, hi)) for k in (s, s - 1, s + 1)))
                for k in params:
                    x = domain.input(n, k)
                    y = oracle.ask(x)
                    live = [c for c in live if c.evaluate(x) == y]
                    if m not in live:
                        break
                if m not in live:
                    break
        live = consistent(schema, oracle, live)
        if live:
            log(
                "factorization",
                operator="digit-fold",
                candidates=len(live),
                bases=sorted({m.domain.base for m in live}),
            )
            return live
    return []


@dataclass(frozen=True)
class DigitSets:
    field: str
    bound: str
    base: int
    allowed: dict
    upper: bool
    reverse: bool
    missing: int

    def describe(self):
        return dict(topology="positional number", operator="digit domains", **asdict(self))

    def evaluate(self, x):
        word = x[self.field][::-1] if self.reverse else x[self.field]
        limit = x[self.bound]
        opt = max if self.upper else min
        # Keep the best prefix on each side of the corresponding
        # prefix of the bound, independently of the greedy schedule.
        states = {0: 0}
        place = self.base ** len(word)
        for c in word:
            place //= self.base
            step = limit // place
            dest = {}
            for v in states.values():
                for d in self.allowed[c]:
                    z = self.base * v + d
                    key = (z > step) - (z < step)
                    dest[key] = opt(dest.get(key, z), z)
            states = dest
        return opt(
            (v for v in states.values() if (v <= limit if self.upper else v >= limit)), default=self.missing
        )

    def plans(self, s):
        n = s.fields[s.fields[self.field]["length"]]["max"]
        if n > 62 or self.base**n >= 2**63 or not -(2**62) < self.missing < 2**62:
            return
        yield Plan(
            "digit-domains",
            "O(N B)",
            n * (self.base + 10),
            256,
            s.input_bytes() + 65536,
            "int64",
            (
                "independent digit sets",
                "positional weights",
            ),
        )

    def cpp(self, plan):
        from contract import cpp_char

        assign = "".join(f"mask[{cpp_char(c)}]={sum(1 << d for d in a)};" for c, a in self.allowed.items())
        ok = "<=" if self.upper else ">="
        start = "lo" if self.upper else "hi"
        loop = "int v=hi;v>=lo;--v" if self.upper else "int v=lo;v<=hi;++v"
        return f"""Answer solve(const Input& x){{
            int mask[256]={{}};
            {assign}
            auto s=x.{self.field};
            {"reverse(s.begin(),s.end());" if self.reverse else ""}
            // 未決定の桁を最も制約を満たしやすい値にしておく。
            long long value=0,place=1;
            for(unsigned char c:s){{
                int d={"countr_zero((unsigned)mask[c])" if self.upper else "bit_width((unsigned)mask[c])-1"};
                value=value*{self.base}+d;
                place*={self.base};
            }}
            if(!(value{ok}x.{self.bound}))return {self.missing}LL;
            // 上位の桁から順に、残りの桁で実現可能な最良の値を確定する。
            for(unsigned char c:s){{
                place/={self.base};
                int lo=countr_zero((unsigned)mask[c]),hi=bit_width((unsigned)mask[c])-1;
                for({loop})if((mask[c]>>v)&1){{
                    long long t=value+(v-{start})*place;
                    if(t{ok}x.{self.bound}){{value=t;break;}}
                }}
            }}
            return value;
        }}"""


def infer_digit_sets(s, oracle, log):
    from identify import identify

    if s.kind != "int64" or len(s.fields) != 3 or s.domain.constraints or s.domain.cases or s.shifted:
        return []
    key = next((k for k, t in s.fields.items() if t["type"] == "string"), None)
    if not key:
        return []
    t = s.fields[key]
    n = t["length"]
    (k,) = s.fields.keys() - {key, n}
    if s.fields[k]["type"] not in ("int", "int64") or s.fields[n]["max"] > 62:
        return []
    lo, hi = s.small_bounds(k)
    letters = t["alphabet"]
    if not (
        2 <= len(letters) <= 12
        and "0" in letters
        and "1" in letters
        and lo in (0, 1)
        and hi >= 6
        and s.small_bounds(n)[0] == 1
        and s.small_bounds(n)[1] >= 3
    ):
        return []

    def point(word, cap):
        return {n: len(word), key: word, k: cap}

    def ask(word, cap):
        return oracle.ask(point(word, cap))

    if ask("1", 1) != 1:
        return []
    # A forced string exposes its radix. Equality to the bound is
    # a membership query for the permitted digits, in either direction.
    for upper in (True, False):
        missing = ask("11", 1) if upper else ask("0", 1)
        if missing >= 0:
            continue
        base = ask("11", hi if upper else 1) - 1
        if not 2 <= base <= min(16, hi - 1) or base ** s.fields[n]["max"] >= 2**63:
            continue
        reverse = ask("10", base) != base
        allowed = {}
        for c in letters:
            zero = ask("1" + c if reverse else c + "1", 1) == 1
            allowed[c] = tuple(d for d in range(int(not zero), base) if not d or ask(c, d) == d)
        if not all(allowed.values()) or allowed["1"] != (1,) or allowed["0"] != (0,):
            continue
        model = DigitSets(key, k, base, allowed, upper, reverse, missing)
        probes = (
            point(word, b)
            for c in letters
            for word in (c + "01", "1" + c + c, "0" + c + "1")
            for b in (1, base, hi)
        )
        return identify(s, oracle, [model], probes, log)
    return []


@dataclass(frozen=True)
class RadixPlan(Plan):
    cutoff: int = 0
    digits: int = 0


@dataclass(frozen=True)
class RadixCount:
    key: str
    allowed: tuple

    def describe(self):
        return dict(topology="positional number", operator="admissible bases", **asdict(self))

    def evaluate(self, x):
        n = x[self.key]
        total = 0
        for base in range(2, n + 1):
            v = n
            while v and v % base in self.allowed:
                v //= base
            total += v == 0
        return total

    def bounded_evaluate(self, x):
        if x[self.key] < 10000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.key]["max"]
        bits = n.bit_length()
        cases = (s.domain.cases or {}).get("max", 1)
        # Beyond a cutoff only a few digits fit. Minimize a bound on
        # direct divisions plus monotone polynomial evaluations.
        for b in range(4, 17):
            cutoff = 1 << b
            length = 1 + (bits - 1) // b
            count = sum(len(self.allowed) ** i for i in range(2, length + 1))
            work = cases * (cutoff * bits + count * bits * length * 3)
            yield RadixPlan(
                "radix-split",
                "O(T (C + B^L L) log N)",
                work,
                length + 1,
                65536,
                "int128",
                (f"base cutoff {cutoff}", f"at most {length} digits above cutoff"),
                cutoff,
                length,
            )

    def cpp(self, plan):
        cutoff = plan.cutoff
        digits = ", ".join(map(str, self.allowed))
        return f"""Answer solve(const Input& x){{
            long long n=x.{self.key},ans=0;
            constexpr int limit={cutoff};
            constexpr int allowed[]={{{digits}}};
            bool use[16]={{}};
            for(int d:allowed)use[d]=true;
            // 小さい基数は割り算で各桁を直接確認する。
            for(int b=2;b<=min<long long>(limit,n);++b){{
                long long v=n;
                while(v&&v%b<16&&use[v%b])v/=b;
                ans+=v==0;
            }}
            // 大きい基数では桁数が少ない。各桁を固定すると値は基数に対して単調増加する。
            vector<int> a;
            auto visit=[&](auto&& self)->void{{
                if(a.size()>=2){{
                    auto value=[&](long long b){{
                        __int128 v=0;
                        for(int d:a){{
                            v=v*b+d;
                            if(v>n)break;
                        }}
                        return v;
                    }};
                    long long lo=limit+1,hi=n;
                    while(lo<=hi){{
                        long long mid=lo+(hi-lo)/2;
                        auto v=value(mid);
                        if(v==n){{++ans;break;}}
                        if(v<n)lo=mid+1;
                        else hi=mid-1;
                    }}
                }}
                if(a.size()=={plan.live_cells - 1})return;
                for(int d:allowed)if(d||!a.empty()){{
                    a.push_back(d);self(self);a.pop_back();
                }}
            }};
            visit(visit);
            return ans;
        }}"""


def infer_radices(s, oracle, log, name, lo, hi):
    from identify import identify

    if not (lo == 2 and 40 <= hi <= 5000 and s.kind == "int64"):
        return []
    # The first number that can have a nonleading digit d>=2 is
    # (1,d) in base d+1. No larger digit is possible at this point.
    zero = oracle.ask({name: 2})
    if zero not in (0, 1) or oracle.ask({name: 3}) != zero + 1:
        return []
    allowed = [0, 1] if zero else [1]
    for d in range(2, 16):
        x = {name: 2 * d + 1}
        delta = oracle.ask(x) - RadixCount(name, tuple(allowed)).evaluate(x)
        if delta not in (0, 1):
            return []
        if delta:
            allowed.append(d)
    model = RadixCount(name, tuple(allowed))
    probes = ({name: k} for k in range(hi, hi - 18, -1))
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class QuotientEnvelope:
    name: str
    terminal: tuple
    rules: tuple
    minimize: bool

    def describe(self):
        return {"topology": "digit-scan", "operator": "quotient-envelope", **asdict(self)}

    def evaluate(self, x):
        b = len(self.rules)
        best = min if self.minimize else max

        @cache
        def f(n):
            if n < b:
                return self.terminal[n]
            q, r = divmod(n, b)
            return best(f(q + shift) + delta for shift, delta in self.rules[r])

        return f(x[self.name])

    def plans(self, s):
        b = len(self.rules)
        n = s.fields[self.name]["max"]
        cost = max(abs(w) for row in self.rules for _, w in row)
        depth = 0
        while n >= b:
            n = 1 if b == 2 and n == 2 else n // b + 1
            depth += 1
        bits = 31 if s.kind == "int" else 63
        if max(map(abs, self.terminal)) + depth * cost >= (1 << bits) - 1:
            return
        cases = (s.domain.cases or {}).get("max", 1)
        yield Plan(
            "quotient-envelope",
            "O(log N)",
            cases * depth * 36,
            4 * depth + 5 * b,
            65536 + depth * 1024 + 64 * b,
        )

    def cpp(self, plan):
        b = len(self.rules)
        best = "min" if self.minimize else "max"

        def emit(row):
            return "{" + ", ".join("{" + str(t) + ", " + str(w) + "LL}" for t, w in row) + "}"

        rules = ",\n".join(emit(r) for r in self.rules)
        return f"""
        Answer solve(const Input& x){{
            constexpr int base={b};
            constexpr long long small[]={{{", ".join(str(t) + "LL" for t in self.terminal)}}};
            const vector<pair<int,long long>> rule[]={{
                {rules}
            }};
            // 商とその近傍だけに分岐するので、同じ引数の計算を共有する。
            unordered_map<long long,long long> memo;
            auto value=[&](auto&& self,long long n)->long long{{
                if(n<base)return small[n];
                if(auto it=memo.find(n);it!=memo.end())return it->second;
                long long ans={"LLONG_MAX" if self.minimize else "LLONG_MIN"};
                for(auto [shift,add]:rule[n%base])
                    ans={best}(ans,self(self,n/base+shift)+add);
                return memo[n]=ans;
            }};
            return value(value,x.{self.name});
        }}"""


def envelope_row(triples, minimize):
    # The tightest intercept of each translated column must touch every
    # observation somewhere on the envelope. Prefer an exact single column.
    sign = 1 if minimize else -1
    delta = [max(sign * (y - x[i]) for y, x in triples) for i in range(2)]
    tight = [{j for j, (y, x) in enumerate(triples) if sign * (y - x[i]) == d} for i, d in enumerate(delta)]
    for i, hit in enumerate(tight):
        if len(hit) == len(triples):
            return ((i, sign * delta[i]),)
    if len(tight[0] | tight[1]) == len(triples):
        return tuple((i, sign * d) for i, d in enumerate(delta))
    return ()


def infer_envelopes(s, oracle, log, name, lo, hi):
    from identify import identify

    if lo not in (0, 1) or hi < 64 or "missing" in s.output:
        return []

    def f(i):
        return oracle.ask({name: i})

    models = []
    for b in range(2, min(17, (hi + 1) // 9 + 1)):
        top = (hi + 1) // b - 1
        probes = sorted({*range(1, 8), top // 2, top - 1, top})
        options = {True: [], False: []}
        for r in range(b):
            data = [(f(q * b + r), (f(q), f(q + 1))) for q in probes]
            for mode in list(options):
                row = envelope_row(data, mode)
                if not row or (b == 2 and r == 0 and any(t for t, _ in row)):
                    del options[mode]
                else:
                    options[mode].append(row)
            if not options:
                break
        for mode, rows in options.items():
            if not mode and True in options and rows == options[True]:
                continue
            terminal = tuple(f(i) if i >= lo else 0 for i in range(b))
            m = QuotientEnvelope(name, terminal, tuple(rows), mode)
            if any(m.plans(s)):
                models.append(m)
    test = ({name: i} for i in range(hi, hi - 23, -1))
    return identify(s, oracle, models, test, log) if models else []


@dataclass(frozen=True)
class PrefixDigits:
    length: str
    choices: tuple
    weights: tuple
    maximize: bool

    def describe(self):
        return dict(topology="digit-scan", operator="prefix carries", **asdict(self))

    def evaluate(self, x):
        base = len(self.weights)
        select = max if self.maximize else min

        @cache
        def best(i, c):
            if not i:
                v = 0
                while c:
                    c, r = divmod(c, base)
                    v += self.weights[r]
                return v
            return select(
                best(i - 1, v // base) + self.weights[v % base]
                for v in (x[k][i - 1] + c for k in self.choices)
            )

        return [best(i, 0) for i in range(1, x[self.length] + 1)]

    def bounded_evaluate(self, x):
        if x[self.length] <= 40:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        b = len(self.weights)
        r = len(self.choices)
        high = max(s.fields[k]["element"]["max"] for k in self.choices)
        bound = high // (b - 1)
        if (
            bound + high >= 1 << 63
            or bound >= 1 << 31
            or n >= 1 << 30
            or (n + 64) * max(map(abs, self.weights)) >= 1 << 61
        ):
            return
        # A fixed block of l choices maps all incoming carries into an
        # interval of diameter ceil(bound / b**l). Include shorter prefixes.
        size = bound + 1
        power, count, short = 1, 1, 0
        for _ in range(1, 65):
            short += count
            power *= b
            count *= r
            size = min(size, short + count * (1 + (bound + power - 1) // power))
            if short >= size or power >= bound:
                break
        cells = (n + 1) * size
        yield Plan(
            "prefix-digits",
            "O(N R² C)",
            cells * r * (r + 8),
            cells,
            4 * cells + 64 * (size + n) + s.input_bytes() + 65536,
            "int64",
            (f"at most {size} reachable carries per layer", "one nonnegative addend per digit"),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        return Template(Path(__file__).with_name("prefix_digits.cpp.in").read_text()).substitute(
            N=self.length,
            R=len(self.choices),
            B=len(self.weights),
            W=", ".join(map(str, self.weights)),
            ROW=", ".join("x." + k + "[i]" for k in self.choices),
            EXTREME="LLONG_MIN" if self.maximize else "LLONG_MAX",
            BETTER="max" if self.maximize else "min",
        )


def infer_prefix_digits(s, oracle, seed, log):
    from random import Random

    from identify import identify

    n = s.output.get("length")
    if (
        s.kind != "vector"
        or s.domain.constraints
        or s.domain.cases
        or s.shifted
        or n not in s.lengths
        or set(s.output) - {"length", "line", "type"}
        or not 2 <= len(s.fields) <= 5
        or s.fields[n]["min"] != 1
        or s.small_bounds(n)[0] != 1
        or not 4 <= s.small_bounds(n)[1] <= 36
    ):
        return []
    keys = tuple(k for k in s.fields if k != n)
    for k in keys:
        f = s.fields[k]
        if (
            f["type"] != "array"
            or f["length"] != n
            or f["element"]["type"] not in ("int", "int64")
            or f["element"]["min"] < 0
            or s.small_bounds(k + "[$i]")[0] > 1
        ):
            return []
    upper = min(s.small_bounds(k + "[$i]")[1] for k in keys)
    if upper < 8:
        return []

    def fixed(v):
        return oracle.ask({n: 1, **{k: [v] for k in keys}})[0]

    # Singletons force each digit. In particular the representation 10
    # tells us the contribution of a zero inside a nonempty number.
    one = fixed(1)
    models = []
    for b in range(2, min(17, upper // 2 + 1)):
        if fixed(b + 1) != 2 * one:
            continue
        weights = (fixed(b) - one, *(fixed(i) for i in range(1, b)))
        if not any(weights):
            continue
        for maximize in [False, True] if len(keys) > 1 else [False]:
            models.append(PrefixDigits(n, keys, weights, maximize))
    if not models:
        return []
    rng = Random(seed)

    def probes():
        for i in range(32):
            m = rng.randint(2, min(7, s.small_bounds(n)[1]))
            yield {n: m, **{k: [rng.randint(1, upper) for _ in range(m)] for k in keys}}

    return identify(s, oracle, models, probes(), log)
