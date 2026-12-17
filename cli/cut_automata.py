"""Recover a block weight whose only assumed feature is the set of letters in the block."""

from dataclasses import asdict, dataclass
from math import gcd
from random import Random

from history import matches_observations
from indexed import Plan


@dataclass(frozen=True)
class LatentCut:
    array: str
    offset: int
    mod: int
    q: int
    weight: tuple
    start: tuple
    step: tuple

    def describe(self):
        return {"topology": "latent-cut", **asdict(self)}

    def evaluate(self, x):
        # Explicitly inspect every suffix, unlike the streaming implementation.
        a = [t - self.offset for t in x[self.array]]
        dp = [1]
        for end, letter in enumerate(a):
            state = self.start[letter]
            total = dp[end] * self.weight[state]
            power = 1
            for i in range(end - 1, -1, -1):
                power = power * self.q % self.mod
                state = self.step[state][a[i]]
                total += power * dp[i] * self.weight[state]
            dp.append(total % self.mod)
        return dp[-1]

    def plans(self, schema):
        n = schema.fields[schema.fields[self.array]["length"]]["max"]
        m = len(self.start)
        cells = (m + 1) * len(self.weight) + 3 * m
        yield Plan(
            "latent-cut",
            "O(N * alphabet)",
            n * (18 * m + 8),
            cells,
            schema.input_bytes() + cells * 8 + 65536,
            "modint",
            ("the recovered block weight depends only on the set of symbols",),
        )

    def cpp(self, plan):
        def row(values):
            return "{" + ", ".join(map(str, values)) + "}"

        rows = ",\n        ".join(row(r) for r in self.step)
        delta = f"{-self.offset:+}" if self.offset else ""
        advance = "-ways" if self.q == self.mod - 1 else f"ways*{self.q}"
        m = len(self.start)
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x) {{
            using Mint = atcoder::static_modint<{self.mod}>;
            // 区間の状態ごとに、重みと各記号を加えたときの遷移を持つ。
            static constexpr int weight[] = {row(self.weight)};
            static constexpr int start[] = {row(self.start)};
            // clang-format off
    static constexpr int step[][{m}] = {{
        {rows}
    }};
            // clang-format on
            // 末尾で終わる区間を長い順に並べると、記号の集合は包含関係をなす。
            // 同じ状態が続く間は重みを合算できる。
            pair<int, Mint> cuts[{m}];
            int size=0;
            Mint dp=1;
            for(auto value:x.{self.array}) {{
                const int a=value{delta};
                int used=0;
                auto add=[&](int state, Mint ways) {{
                    if(used && cuts[used-1].first==state) cuts[used-1].second+=ways;
                    else cuts[used++]={{state,ways}};
                }};
                for(int i=0;i<size;++i) {{
                    auto [state, ways]=cuts[i];
                    add(step[state][a],{advance});
                }}
                add(start[a],dp);
                size=used;
                dp=0;
                for(int i=0;i<size;++i) dp+=cuts[i].second*weight[cuts[i].first];
            }}
            return dp.val();
        }}
        """


def quotient(block, m):
    # Equality in every continuation is stable under adjoining a letter.
    ids = {}
    representatives = {}
    states = [None]
    for s in range(1, 1 << m):
        signature = tuple(block[s | t] for t in range(1 << m))
        state = ids.setdefault(signature, len(ids))
        states.append(state)
        representatives.setdefault(state, s)
    weight = tuple(block[s] for s in representatives.values())
    start = tuple(states[1 << j] for j in range(m))
    step = tuple(tuple(states[s | (1 << j)] for j in range(m)) for s in representatives.values())
    for s in range(1, 1 << m):
        assert weight[states[s]] == block[s]
        assert all(step[states[s]][j] == states[s | (1 << j)] for j in range(m))
    return weight, start, step


def infer_latent(schema, oracle, seed, log):
    if schema.kind != "modular" or not (layout := schema.integer_sequence()):
        return []
    n, key, _ = layout
    col = schema.fields[key]
    left, right = schema.small_bounds(key + "[$i]")
    m = right - left + 1
    low, high = schema.small_bounds(n)
    if (
        not 2 <= m <= 7
        or left < -(10**9)
        or right > 10**9
        or low not in (1, 2)
        or high < max(m + 1, 6)
        or low != schema.fields[n]["min"]
        or (left, right) != (col["element"]["min"], col["element"]["max"])
    ):
        return []
    high = min(high, 10)
    p = schema.output["modulus"]

    def obj(word):
        return {n: len(word), key: word}

    def ask(word):
        return oracle.ask(obj(word))

    alphabet = list(range(left, right + 1))
    y = [1] + [0] * ((1 << m) - 1)
    ratios = set()
    for i, a in enumerate(alphabet):
        b, c = ask([a, a]), ask([a, a, a])
        if low == 1:
            u = ask([a])
        elif gcd(c, p) == 1:
            u = b * b * pow(c, -1, p) % p
        else:
            return []
        if gcd(b, p) == 1:
            ratios.add((c * pow(b, -1, p) - u) % p)
        y[1 << i] = u
    if len(ratios) != 1 or gcd(q := ratios.pop(), p) != 1:
        return []

    # Remove contributions from every proper suffix of the canonical word.
    # No collected response gives a block weight or a state directly.
    inv = pow(q, -1, p)
    block = [0] * (1 << m)
    for s in range(1, 1 << m):
        digits = [i for i in range(m) if s >> i & 1]
        if len(digits) > 1:
            y[s] = ask([alphabet[i] for i in digits])
        suffix = 0
        residual = y[s]
        for i in reversed(digits[1:]):
            suffix |= 1 << i
            residual = (residual - y[s ^ suffix] * block[suffix]) * inv % p
        block[s] = residual
    model = LatentCut(key, left, p, q, *quotient(block, m))
    if len(model.weight) == 1 or not matches_observations(schema, model, oracle):
        return []
    rng = Random(seed ^ 0xDCC1)
    tests = [alphabet[::-1], alphabet + [alphabet[0]]]
    tests += [rng.choices(alphabet, k=rng.randint(max(low, high - 1), high)) for _ in range(24)]
    for word in tests:
        if model.evaluate(obj(word)) != ask(word):
            return []
    log("latent-cut", states=len(model.weight), subsets=len(block) - 1, ratio=q, weights=block[1:])
    return [model]
