"""Recover a weighted sum over cuts using just legal prefix responses."""

import itertools
from dataclasses import asdict, dataclass
from math import gcd
from random import Random

from history import matches_observations
from indexed import Plan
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


def infer_cuts(schema, oracle, seed, log):
    if schema.kind != "modular" or not (layout := schema.integer_sequence(1)):
        return []
    n, key, parameters = layout
    param = parameters[0] if parameters else None
    low, high = schema.small_bounds(n)
    if low not in (1, 2) or low != schema.fields[n]["min"] or high < 7:
        return []
    mod = schema.output["modulus"]
    left, right = schema.small_bounds(key + "[$i]")
    vals = sorted({i for i in range(-4, 6) if left <= i <= right})
    if len(vals) < 4 or gcd(vals[1] - vals[0], mod) != 1:
        return []
    kl, kr = schema.small_bounds(param) if param else (0, 0)
    fixed = min(kr, max(kl, 0))

    def item(a, p):
        x = {n: len(a), key: a}
        if param:
            x[param] = p
        return x

    def ask(a, p):
        return oracle.ask(item(a, p))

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

    observed = {}

    def observe(word, p):
        y = [1]
        for i in range(1, len(word) + 1):
            a = word[:i]
            if i < low:
                y.append((initial[0] + initial[1] * a[0]) % mod)
            else:
                value = ask(a, p)
                observed[tuple(a), p] = (tuple(y), value)
                y.append(value)

    train = list(probes(Random(seed ^ 0x1142), 16, False))
    for a, p in train:
        observe(a, p)
    if len({v for _, v in observed.values()}) <= 1:
        return []
    audit = list(probes(Random(seed ^ 0xAD71), 24, True))
    features = ["one", "lo", "hi", "sum"]
    if left <= 0 <= right:
        features.append("zero")
    if param:
        features.append("hit")
    for turn in range(4):
        candidates = []
        for delay in range(2):
            if delay and not initial:
                continue
            columns = [(op, s) for op in features for s in range(delay + 1)]
            for q in sorted(proposals):
                oracle.budget.remaining()
                rows = [
                    [*equation(a, p, y, delay, q, columns, mod), v]
                    for (a, p), (y, v) in observed.items()
                    if len(a) > delay
                ]
                # Reuse the existing field solver. Its consistency check uses
                # every equation, including those from earlier counterexamples.
                law = next(sparse_laws(rows, mod, oracle.budget, max_terms=5), None)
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
        if not candidates:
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
            return candidates
    return []
