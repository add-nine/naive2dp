"""Recover a weighted sum over cuts using just legal prefix responses."""

import itertools
from dataclasses import asdict, dataclass
from math import gcd
from random import Random

from challenges import sum_witness
from history import matches_observations
from indexed import Plan
from linear_fit import ObservedSystem, select_probe
from recurrence import sparse_laws, weighted_sum


# For a proposed right endpoint r=n-delay, observe all linear forms
#   sum_{0<=j<r} y[j+s] q^(r-j-1) T(a[j:r])    (0 <= s <= delay).
# No oracle call exposes a cut or an internal state.
def stats(a, end, parameter):
    lo = hi = a[end - 1]
    total = 0
    for i in range(end - 1, -1, -1):
        total += a[i]
        lo = min(lo, a[i])
        hi = max(hi, a[i])
        values = {"one": 1, "lo": lo, "hi": hi, "sum": total, "zero": int(total == 0)}
        if parameter is not None:
            values["hit"] = int(total == parameter)
        yield i, values


def equation(a, parameter, y, delay, q, columns, mod):
    end = len(a) - delay
    row = [y[-1]] + [0] * len(columns)
    power = 1
    for j, values in stats(a, end, parameter):
        for col, (key, s) in enumerate(columns, 1):
            row[col] = (row[col] + values[key] * power * y[j + s]) % mod
        power = power * q % mod
    return row


@dataclass(frozen=True)
class Cut:
    array: str
    parameter: str | None
    mod: int
    delay: int
    q: int
    seed: tuple
    previous: int
    terms: tuple

    def describe(self):
        return {"topology": "cut-series", **asdict(self)}

    def evaluate(self, x):
        # Deliberately quadratic and independent of the fast implementation.
        a = x[self.array]
        y = [1]
        if self.delay:
            y.append((self.seed[0] + self.seed[1] * a[0]) % self.mod)
        for end in range(1, len(a) + 1 - self.delay):
            total = self.previous * y[-1]
            power = 1
            for j, values in stats(a, end, x.get(self.parameter)):
                for key, weights in self.terms:
                    total += power * values[key] * sum(c * y[j + s] for s, c in enumerate(weights))
                power = power * self.q % self.mod
            y.append(total % self.mod)
        return y[-1]

    def plans(self, schema):
        n = schema.fields[schema.fields[self.array]["length"]]["max"]
        if n >= 2**31 - 1:
            return
        stacks = sum(k in ("lo", "hi") for k, _ in self.terms)
        maps = sum(k in ("zero", "hit") for k, _ in self.terms)
        complexity = "O(N log N)" if maps else "O(N)"
        ops = n * (16 + 12 * len(self.terms) + 12 * stacks + 3 * maps * n.bit_length())
        peak = schema.input_bytes() + (n + 1) * (4 + 16 * stacks + 112 * maps) + 65536
        yield Plan(
            "cut-series",
            complexity,
            ops,
            (n + 1) * (1 + 2 * stacks + 2 * maps),
            peak,
            "modint",
            ("only sampled observations justify the inferred recurrence",),
        )

    def cpp(self, plan):
        # Each independently inferred feature lowers to a streaming accumulator.
        pre = ["dp[0] = 1;"]
        if self.delay:
            init = weighted_sum(
                [(c, e) for c, e in zip(self.seed, ["Mint(1)", "Mint(a[0])"], strict=True) if c], self.mod
            )
            pre.append(f"dp[1] = {init};")
        steps = []
        advance = []
        parts = []
        if self.q == self.mod - 1 and self.q != 1:
            pre.append("// 区間長によって交互に変わる符号を両端の符号に分ける。\nMint power=1;")
            advance.append("power=-power;")
        elif self.q != 1:
            pre.append(f"Mint power=1, inverse=1; const Mint ratio={self.q}, back=ratio.inv();")
            advance.append("power*=ratio; inverse*=back;")
        if any(k in ("hit", "zero") for k, _ in self.terms):
            pre.append("__int128 prefix=0;")
            advance.append("prefix+=value;")
        for key, weights in self.terms:
            w = weighted_sum(
                [(c, "dp[i]" if s == 0 else "dp[i+1]") for s, c in enumerate(weights) if c], self.mod
            )
            if self.q != 1:
                if len(weights) > 1:
                    w = f"({w})"
                w += "*power" if self.q == self.mod - 1 else "*inverse"
            if key in ("lo", "hi"):
                comp = ">=" if key == "lo" else "<="
                label = "最小" if key == "lo" else "最大"
                pre.append(f"vector<pair<long long,Mint>> {key}; {key}.reserve(n); Mint {key}Sum=0;")
                steps.append(f"""
                // 末尾に値を加え、区間の{label}値が同じになる切れ目をまとめる。
                {{
                    Mint weight={w};
                    while(!{key}.empty()&&{key}.back().first {comp} value) {{
                        auto [v, count]={key}.back();
                        {key}.pop_back();
                        {key}Sum-=count*v;
                        weight+=count;
                    }}
                    {key}.emplace_back(value,weight);
                    {key}Sum+=weight*value;
                }}
                """)
                parts.append(key + "Sum")
            elif key in ("zero", "hit"):
                target = "" if key == "zero" else f"-x.{self.parameter}"
                pre.append(f"map<__int128,Mint> {key};")
                steps.append(f"""
                // 区間和の条件を満たす切れ目を、左端の累積和で検索する。
                {key}[prefix] += {w};
                Mint {key}Sum=0;
                if(auto it={key}.find(prefix+value{target});it!={key}.end()) {key}Sum=it->second;
                """)
                parts.append(key + "Sum")
            elif key == "one":
                pre.append("Mint total=0;")
                steps.append(f"// 全ての切れ目の重みを累積する。\ntotal+={w};")
                parts.append("total")
            else:
                assert key == "sum"
                pre.append("Mint mass=0, moment=0;")
                steps.append(f"// 全区間の和が末尾の値だけ増える。\nmass+={w}; moment+=value*mass;")
                parts.append("moment")
        before = "dp[i]" if self.delay == 0 else "dp[i+1]"
        total = "+".join(parts)
        if self.q != 1:
            total = f"power*({total})" if len(parts) > 1 else f"power*{total}"
        if self.previous:
            total = weighted_sum([(self.previous, before)], self.mod) + "+" + total
        last = "i+1" if not self.delay else "i+2"
        until = "i+1<n" if self.delay else "i<n"
        lines = "\n".join(pre)
        updates = "\n".join(steps)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            const auto& a=x.{self.array};
            const int n=a.size();
            vector<Mint> dp(n+1);
            {lines}
            for(int i=0;{until};++i){{
                long long value=a[i];
                {updates}
                dp[{last}]={total};
                {" ".join(advance)}
            }}
            return dp[n].val();
        }}
        """


def boundary_words(witness, left, right, kl, kr, low):
    # Exercise the equality and its two sides without changing the rest of the input.
    width, target = witness
    q, r = divmod(target, width)
    a = [q] * (width - r) + [q + 1] * r
    if width < low:
        a.append(left)
    yield a, target
    for d in (-1, 1):
        if kl <= target + d <= kr:
            yield a, target + d
        elif left <= a[0] + d <= right:
            yield [a[0] + d, *a[1:]], target


def infer_cuts(schema, oracle, seed, log):
    if schema.kind != "modular" or schema.exponential or not (layout := schema.integer_sequence(1)):
        return []
    n, key, parameters = layout
    param = parameters[0] if parameters else None
    low, high = schema.small_bounds(n)
    if low not in (1, 2) or low != schema.fields[n]["min"] or high < 7:
        return []
    mod = schema.output["modulus"]
    left, right = schema.small_bounds(key + "[$i]")
    start = min(max(-2, left), max(left, right - 4))
    vals = list(range(start, min(start + 5, right + 1)))
    if len(vals) < 2:
        return []
    kl, kr = schema.small_bounds(param) if param else (0, 0)
    fixed = min(kr, max(kl, 0))
    targets = []
    if param:
        spec, k = schema.fields[key]["element"], schema.fields[param]
        witness = sum_witness(left, right, kl, kr, min(16, high))
        if witness:
            targets = list(boundary_words(witness, left, right, kl, kr, low))
        elif full := sum_witness(spec["min"], spec["max"], k["min"], k["max"], schema.fields[n]["max"]):
            log(
                "linear-probes",
                family="cut-series",
                status="unobserved-hit",
                witness_length=full[0],
                target=full[1],
                limit=min(16, high),
                values=[left, right],
                parameter=[kl, kr],
            )
            return []

    def item(a, p):
        x = {n: len(a), key: a}
        if param:
            x[param] = p
        return x

    known = {}

    def ask(a, p):
        k = (tuple(a), p)
        if k not in known:
            known[k] = oracle.ask(item(a, p))
        return known[k]

    def ratio(a, b):
        return a * pow(b, -1, mod) % mod if gcd(b, mod) == 1 else None

    # On constant strings an idempotent interval statistic is unchanged by
    # extension. If y2 = u*(q+u), y3 = u*(q+u)^2, the missing singleton u and
    # the geometric multiplier q can both be recovered. Treat this as a
    # proposal only, and reject it unless it predicts nonconstant strings.
    proposals = {1}
    single = []
    for x in vals:
        b = ask([x, x], fixed)
        c = ask([x, x, x], fixed)
        u = ask([x], fixed) if low == 1 else ratio(b * b, c)
        if u is not None:
            single.append((x, u))
            factor = ratio(c, b)
            if factor is not None:
                q = (factor - u) % mod
                if gcd(q, mod) == 1:
                    proposals.add(q)
    initial = ()
    for (x, v), (z, w) in itertools.pairwise(single):
        slope = ratio(w - v, z - x)
        if slope is not None and all((v + (a - x) * slope - b) % mod == 0 for a, b in single):
            initial = ((v - slope * x) % mod, slope)
            break
    if low == 2 and not initial:
        return []
    # Isolate a two-letter kernel before repeating its last symbol. This
    # also works when every constant string has answer zero.
    if low == 1:
        for a, b in itertools.pairwise(vals):
            u, v = ask([a], fixed), ask([b], fixed)
            k = (ask([a, b], fixed) - u * v) % mod
            if k:
                q = ratio(ask([a, b, b], fixed) - u * ask([b, b], fixed) - k * v, k)
                if q and gcd(q, mod) == 1:
                    proposals.add(q)
    if len(proposals) > 6:
        # A failed proposal for a geometric multiplier does not preclude q=1.
        proposals = {1}
    hi = min(10, high)

    def probes(rng, number, audit):
        for i in range(number):
            size = rng.randint(hi - 1, hi) if audit else rng.randint(4, min(hi, 6))
            a = rng.choices(vals, k=size)
            if i % 5 == 1:
                a = sorted(a, reverse=i % 2 == 1)
            elif i % 5 == 2 and left <= 0 <= right:
                a[rng.randrange(size)] = 0
            elif i % 5 == 3 and left < 0 < right:
                j = rng.randrange(size - 1)
                a[j + 1] = min(right, max(left, -a[j]))
            elif audit and i % 5 == 4:
                a = [rng.randint(left, right) for _ in a]
            l = rng.randrange(size)
            r = rng.randrange(l + 1, size + 1)
            # Hits in a wide parameter range require correlated probes.
            k = sum(a[l:r]) if i % 3 != 0 else (rng.randint(kl, kr) if audit else rng.choice(vals))
            yield a, min(kr, max(kl, k))

    features = ["one", "lo", "hi", "sum"]
    if left <= 0 <= right:
        features.append("zero")
    if param:
        features.append("hit")
    spaces = {}
    for delay in range(1 + bool(initial)):
        columns = [(op, s) for op in features for s in range(delay + 1)]
        for q in sorted(proposals):
            spaces[delay, q] = columns, ObservedSystem(1 + len(columns), mod)

    observed = {}

    def forms(a, p, y):
        for (delay, q), (columns, system) in spaces.items():
            if not system.failure and len(a) > delay:
                yield system, equation(a, p, y, delay, q, columns, mod)

    def prefix(a, p):
        y = [1]
        if low == 2:
            y.append((initial[0] + initial[1] * a[0]) % mod)
        y.extend(observed[a[:i], p][1] for i in range(low, len(a)))
        return y

    def observe(a, p):
        for i in range(low, len(a) + 1):
            w = tuple(a[:i])
            if (w, p) in observed:
                continue
            y = prefix(w, p)
            v = ask(list(w), p)
            observed[w, p] = (y, v)
            for system, row in forms(w, p, y):
                system.add(row, v, (w, p))

    # The ratio probes also supply equations. Replay them in prefix order.
    for a, p in sorted(known, key=lambda k: len(k[0])):
        observe(a, p)

    def report():
        log(
            "linear-probes",
            family="cut-series",
            modulus=mod,
            features=features,
            singleton=initial,
            min_length=low,
            observed=len(observed),
            systems=[dict(delay=d, ratio=q, **s.evidence()) for (d, q), (_, s) in spaces.items()],
            answers=[(a, p, v) for (a, p), (_, v) in observed.items()],
        )

    # All queries are actual legal inputs. Predicted answers only decide
    # which prefix to ask next and never enter the observation table.
    for a, p in targets:
        observe(a, p)
    train = list(probes(Random(seed ^ 0x1142), 16, False))
    stalled = 0
    while any(not s.failure for _, s in spaces.values()):
        oracle.budget.remaining()
        frontier = {}
        for a, p in train:
            for i in range(low, len(a) + 1):
                w = tuple(a[:i])
                if (w, p) not in observed:
                    frontier[w, p] = None
                    break
        if not frontier:
            break

        def proposals_for(point):
            a, p = point
            return forms(a, p, prefix(a, p))

        best, useful = select_probe(sorted(frontier, key=lambda t: len(t[0])), proposals_for)
        stalled = 0 if useful else stalled + 1
        # Some columns are identically dependent. Leave the choice of a
        # sparse solution to sparse_laws, then challenge it on longer words.
        if stalled > 3:
            break
        observe(*best)
    audit = list(probes(Random(seed ^ 0xAD71), 24, True))
    for turn in range(4):
        candidates = []
        for (delay, q), (columns, system) in spaces.items():
            if system.failure:
                continue
            oracle.budget.remaining()
            law = next(sparse_laws(list(system.pivots.values()), mod, oracle.budget, max_terms=5), None)
            if not law:
                continue
            coefficients = dict(law)
            terms = []
            for op in features:
                weights = tuple(coefficients.get(k, 0) for k, (f, _) in enumerate(columns, 1) if f == op)
                if any(weights):
                    terms.append((op, weights))
            if not terms:
                continue
            model = Cut(
                key, param, mod, delay, q, initial if delay else (), coefficients.get(0, 0), tuple(terms)
            )
            if all(model.evaluate(item(list(a), p)) == v for (a, p), (_, v) in observed.items()):
                candidates.append(model)
        if not candidates or len({v for _, v in observed.values()}) <= 1:
            report()
            return []
        # Challenge the inferred equations on longer arrays before normal CLI validation.
        for a, p in audit:
            predicted = [m.evaluate(item(a, p)) for m in candidates]
            target = ask(a, p)
            candidates = [m for m, v in zip(candidates, predicted, strict=True) if v == target]
            if not candidates:
                observe(a, p)
                log("cut-counterexample", length=len(a), round=turn)
                break
        if candidates:
            candidates = [m for m in candidates if matches_observations(schema, m, oracle)]
            if candidates:
                log(
                    "cut-series",
                    equations=len(observed),
                    inferred_singleton=initial,
                    ratios=sorted(proposals),
                    candidates=len(candidates),
                    round=turn,
                )
            report()
            return candidates
    report()
    return []


def recent_code(data, depth):
    history = []
    for v in data:
        if history:
            yield history.index(v) if v in history else depth
        if v in history:
            history.remove(v)
        history.insert(0, v)
        del history[depth:]


@dataclass(frozen=True)
class CutLanguage:
    n: str
    array: str
    depth: int
    mod: int
    control: object

    def describe(self):
        return {"topology": "cut series", "operator": "residual language", **asdict(self)}

    def evaluate(self, x):
        # Work from each possible left endpoint separately. In the scan
        # schedule below equal residuals are combined after every step.
        data = x[self.array]
        dp = [1] + [0] * (len(data) - 1)
        for i in range(len(data) - 1):
            q = 0
            for j, symbol in enumerate(recent_code(data[i:], self.depth), i + 1):
                edge = self.control.edges[q][symbol]
                if edge is None:
                    break
                q = edge[0]
                if self.control.final[q] is not None:
                    dp[j] = (dp[j] + dp[i]) % self.mod
        return dp[-1]

    def bounded_evaluate(self, x):
        if x[self.n] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        states = len(self.control.edges)
        n = s.fields[self.n]["max"]
        yield Plan(
            "cut-language",
            "O(N (D+R))",
            n * (8 * states + 6 * self.depth + 5),
            states * 2 + self.depth,
            s.input_bytes() + 65536,
            "modint",
        )

    def cpp(self, plan):
        c = self.control
        states = len(c.edges)
        final = ", ".join("true" if v is not None else "false" for v in c.final)
        edges = ", ".join("{" + ", ".join(str(e[0]) if e else "-1" for e in row) + "}" for row in c.edges)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr int states={states},depth={self.depth};
            constexpr int go[states][depth+1]={{{edges}}};
            constexpr bool accept[states]={{{final}}};
            const auto& a=x.{self.array};
            vector<long long> recent{{a[0]}};
            array<Mint,states> row{{}};
            Mint ways=1;
            for(int i=1;i<x.{self.n};++i){{
                // 最近現れた異なる値のうち、今回の値が何番目かを求める。
                auto it=find(recent.begin(),recent.end(),a[i]);
                int symbol=it==recent.end()?depth:int(it-recent.begin());
                if(it!=recent.end())recent.erase(it);
                recent.insert(recent.begin(),a[i]);
                if(int(recent.size())>depth)recent.pop_back();
                // 前の位置から始める分を加え、残りの条件が同じ区間をまとめて延ばす。
                row[0]+=ways;
                array<Mint,states> next{{}};
                for(int j=0;j<states;++j)if(go[j][symbol]>=0)next[go[j][symbol]]+=row[j];
                row=next;
                ways=0;
                for(int j=0;j<states;++j)if(accept[j])ways+=row[j];
            }}
            return ways.val();
        }}"""


def infer_cut_language(s, oracle, seed, log):
    from functools import cache

    from identify import identify
    from residual import Unobservable, Unsupported, discover
    from state_summary import samples

    if (
        s.kind != "modular"
        or not (layout := s.integer_sequence(constraints=("bound",)))
        or len(s.domain.constraints) != 1
    ):
        return []
    n, p, _ = layout
    lo, hi = s.small_bounds(n)
    mod = s.output["modulus"]
    if (
        s.domain.constraints[0] != {"kind": "bound", "left": p + "[*]", "right": n}
        or s.fields[n]["min"] != 2
        or lo != 2
        or not 7 <= hi <= 14
        or s.small_bounds(p + "[$i]")[0] != 1
        or s.small_bounds(p + "[$i]")[1] < hi
        or mod >= 2**31
    ):
        return []

    @cache
    def total(a):
        relabel = {}
        row = [relabel.setdefault(v, len(relabel) + 1) for v in a]
        return oracle.ask({n: len(row), p: row})

    @cache
    def prime_interval(a):
        # Adjacent blocks overlap in one endpoint. Subtract all choices
        # with an earlier cut to expose the last irreducible interval.
        value = (
            total(a) - sum(total(a[: i + 1]) * prime_interval(a[i:]) for i in range(1, len(a) - 1))
        ) % mod
        if value not in (0, 1):
            raise Unsupported("non-Boolean interval")
        return value

    if total((1, 1)) != 1 or total((1, 2)) != 1:
        return []
    rng = Random(seed)
    for depth in (1, 2, 3):

        def member(word, depth=depth):
            if len(word) >= hi:
                raise Unobservable("continuation outside observed length")
            if not word:
                return None
            order = list(range(depth + 1))
            row = [0]
            for symbol in word:
                v = order.pop(symbol)
                row.append(v)
                order.insert(0, v)
            return 0 if prime_interval(tuple(row)) else None

        words = [w for t in range(1, 5) for w in itertools.product(range(depth + 1), repeat=t)]
        words.extend(
            tuple(rng.randrange(depth + 1) for _ in range(rng.randint(5, hi - 1))) for _ in range(44)
        )
        try:
            c, info = discover(member, words, lambda *_: None, max_states=12, max_words=640, arity=depth + 1)
        except Unsupported:
            continue
        # A block may start with an unknown incoming history. Quotient it
        # out by requiring indistinguishable transitions for all unseen ranks.
        if not invariant_history(c, depth):
            continue
        candidate = CutLanguage(n, p, depth, mod, c)
        if live := identify(s, oracle, [candidate], samples(s, seed, 40), log):
            log(
                "cut-residual", depth=depth, histories=info["tested_histories"], witnesses=len(info["splits"])
            )
            return live
    return []


def invariant_history(c, depth):
    pending = [(0, 1)]
    seen = set()
    while pending:
        q, known = pending.pop()
        if (q, known) in seen:
            continue
        seen.add((q, known))
        row = c.edges[q]
        if len(set(row[known:])) > 1:
            return False
        for i, e in enumerate(row):
            if e:
                pending.append((e[0], min(depth, known + (i >= known))))
    return True
