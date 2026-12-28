"""Summarize a radix-ordered interval by composing the effects of its leaves."""

from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

from digit_product import digits
from identify import identify
from indexed import Plan


def block_table(base, levels, states):
    return f"""
    // 同じ残り桁数と状態を持つ区間は、下位桁の全列挙を一度にまとめられる。
    constexpr int radix={base}, levels={levels};
    auto build=[&](){{
        const int states={states};
        vector<vector<Summary>> table(levels,vector<Summary>(states));
        for(int s=0;s<states;++s)table[0][s]=leaf(s);
        for(int h=1;h<levels;++h){{
            for(int s=0;s<states;++s){{
                auto acc=identity();
                for(int d=0;d<radix;++d)
                    acc=join(acc,table[h-1][advance_state(s,d,h-1)]);
                table[h][s]=acc;
            }}
        }}
        return table;
    }};
    """


@dataclass(frozen=True)
class JumpCount:
    key: str
    base: int
    action: str
    height: int

    def describe(self):
        return dict(topology="ordered digit blocks", operator="forward transfers", **asdict(self))

    def step(self, mask, d):
        if self.action == "decreasing":
            d = self.base - 1 - d
        bit = 1 << d
        if self.action != "distinct":
            above = mask & -bit
            mask ^= above & -above
        return mask | bit

    @cached_property
    def prefix(self):
        return [0], [0], [1] * self.base

    def evaluate(self, obj):
        # Lazy prefix extension keeps probing short inputs cheap. Even
        # across calls, a jump always lands in the next base slots.
        n = obj[self.key]
        mass, masks, pending = self.prefix
        for i in range(len(mass), n + 1):
            q, d = divmod(i, self.base)
            masks.append(self.step(masks[q], d))
            mass.append(pending[i % self.base])
            pending[i % self.base] = 1
            pending[(i + masks[i].bit_count()) % self.base] += mass[i]
        return mass[n]

    def bounded_evaluate(self, obj):
        if obj[self.key] <= 10000:
            return self.evaluate(obj)

    def plans(self, s):
        b = self.base
        entries = self.height << b
        t = (s.domain.cases or {}).get("max", 1)
        yield Plan(
            "digit-transfer",
            "O((2^B + T) B² log_B N)",
            (entries + t * self.height) * b * b,
            entries * b * 2,
            entries * (12 * b + 8) + 65536,
            "int64",
            ("each starting position sends one unit along a single positive jump",),
        )

    def cpp(self, plan):
        body = Path(__file__).with_name("digit_transfers.cpp.in").read_text()
        return (
            body.replace("@TABLE", block_table(self.base, self.height, "1 << width"))
            .replace("@WIDTH", str(self.base))
            .replace("@INDEX", "x." + self.key)
            .replace("@DIGIT", "width-1-d" if self.action == "decreasing" else "d")
            .replace(
                "@REPLACE",
                "" if self.action == "distinct" else "int above=mask & -bit;mask ^= above & -above;",
            )
        )


def infer_transfers(s, oracle, log, name, lo, hi):
    if not (
        s.kind == "int64" and lo == 1 and 64 <= hi <= 10000 and not s.domain.constraints and s.missing is None
    ):
        return []
    if oracle.ask({name: 1}) != 1 or oracle.ask({name: 2}) != 2:
        return []
    models = [
        JumpCount(name, b, rule, len(digits(s.fields[name]["max"], b)))
        for b in range(2, 13)
        for rule in ("distinct", "increasing", "decreasing")
    ]
    # A jump is only visible when its destination loses or gains mass.
    # Include the first two digit boundaries, then let disagreement drive the search.
    probes = dict.fromkeys(
        [hi, hi // 2, *range(3, 17), *(b * b + 2 for b in range(2, 13)), *range(17, min(hi, 512) + 1)]
    )
    return identify(s, oracle, models, ({name: i} for i in probes if i <= hi), log)


def block_height(base, length, stride, threshold, reward):
    # A prefix consisting solely of a highest-scoring digit certifies
    # an entire valid interval, regardless of the lower digits.
    tail = 0
    while base**tail <= stride * (length - 1):
        tail += 1
    return tail + (threshold + reward - 1) // reward


@dataclass(frozen=True)
class DigitRun:
    length: str
    stride: str
    threshold: str
    scores: tuple
    height: int
    ceiling: int
    limit: int

    def describe(self):
        return dict(topology="ordered digit blocks", operator="progression run", **asdict(self))

    def evaluate(self, x):
        # Direct reference for small inputs. The first run to finish
        # also has the smallest starting point because all strides agree.
        n, c, k = (x[f] for f in (self.length, self.stride, self.threshold))
        runs = [0] * c
        values = [0]
        for i in range(1, 1_000_001):
            q, d = divmod(i, len(self.scores))
            values.append(values[q] + self.scores[d])
            runs[i % c] = runs[i % c] + 1 if values[i] >= k else 0
            if runs[i % c] == n:
                return i - (n - 1) * c
        return None

    def bounded_evaluate(self, x):
        if x[self.stride] <= 64 and x[self.threshold] <= 10 and x[self.length] <= 64:
            return self.evaluate(x)

    def plans(self, s):
        b = len(self.scores)
        if b**self.height > 1 << 63 or self.limit >= 2**30:
            return
        c = s.fields[self.stride]["max"]
        t = (s.domain.cases or {}).get("max", 1)
        rows = (self.height + 1) * (self.ceiling + 1)
        cells = rows * min(t * c, c * (c + 1) // 2)
        yield Plan(
            "digit-runs",
            "O(B log_B X (K C² + T C))",
            b * (cells + t * c * self.height),
            cells * 4,
            cells * 16 + (self.height + 1) * 64 * (c + 1) + 65536,
            "int64",
            (
                "nonnegative digit scores",
                "residue classes share the same stride",
            ),
        )

    def cpp(self, plan):
        body = Path(__file__).with_name("digit_runs.cpp.in").read_text()
        return (
            body.replace("@TABLE", block_table(len(self.scores), self.height + 1, "stride*(cap+1)"))
            .replace("@SCORES", ", ".join(map(str, self.scores)))
            .replace("@HEIGHT", str(self.height))
            .replace("@BASE", str(len(self.scores)))
            .replace("@CAP", str(self.ceiling))
            .replace("@LIMIT", str(self.limit))
            .replace("@LENGTH", "x." + self.length)
            .replace("@STRIDE", "x." + self.stride)
            .replace("@THRESHOLD", "x." + self.threshold)
        )


def infer_runs(s, oracle, log):
    from itertools import permutations, product

    if (
        s.kind != "int64"
        or s.domain.constraints
        or s.missing is not None
        or len(s.fields) != 3
        or any(f["type"] not in ("int", "int64") or f["min"] != 1 for f in s.fields.values())
    ):
        return []
    small = {f: s.small_bounds(f) for f in s.fields}
    if any(lo != 1 or hi < 4 or hi > 64 for lo, hi in small.values()):
        return []
    one = dict.fromkeys(s.fields, 1)
    if oracle.ask(one) != 1:
        return []
    models = []
    for n, c, k in permutations(s.fields):
        if s.fields[c]["max"] > 128 or s.fields[k]["max"] > 64 or small[k][1] > 12:
            continue
        if oracle.ask({**one, n: 2}) != 1 or oracle.ask({**one, c: 2}) != 1:
            continue
        # With only one term the answer is the least number attaining
        # each digit score. This identifies the radix independently of stride.
        first = [oracle.ask({**one, k: j}) for j in range(2, 5)]
        for b in range(2, 11):
            for score in dict.fromkeys((tuple(range(b)), (0,) + (1,) * (b - 1))):
                if (
                    block_height(b, small[n][1], small[c][1], small[k][1], max(score))
                    > len(digits(1_000_000, b)) - 1
                ):
                    continue
                limit = s.fields[n]["max"]
                cap = s.fields[k]["max"]
                height = block_height(b, limit, s.fields[c]["max"], cap, max(score))
                model = DigitRun(n, c, k, score, height, cap, limit)
                if all(model.evaluate({**one, k: j}) == v for j, v in enumerate(first, 2)):
                    models.append(model)
    if not models:
        return []
    probes = (
        dict(zip(s.fields, t, strict=True)) for t in product(*[(m, 2, m - 1, 1) for _, m in small.values()])
    )
    return identify(s, oracle, models, probes, log)
