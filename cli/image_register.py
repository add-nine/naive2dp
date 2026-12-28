"""Recognize optional updates whose result is also the emitted symbol."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from continuations import check
from image_count import Image
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


@dataclass(frozen=True)
class Register(Image):
    key: str
    initial: int
    weights: tuple
    backward: bool
    mod: int | None

    def update(self, q, v):
        a, b, c = self.weights
        return a * q + b * v + c

    def read(self, x):
        return reversed(x[self.key]) if self.backward else x[self.key]

    def words(self, x):
        # Preserve every hidden choice until the final projection.
        rows = [((), self.initial)]
        for v in self.read(x):
            choices = []
            for w, q in rows:
                y = self.update(q, v)
                choices.append((w + (v,), q))
                choices.append((w + (y,), y))
            rows = choices
        return {(w[::-1] if self.backward else w,) for w, q in rows}

    def count(self, x):
        # Subset construction. A prefix belongs to exactly one set of possible registers.
        dp = {frozenset([self.initial]): 1}
        for v in self.read(x):
            nxt = Counter()
            for states, count in dp.items():
                moves = {v: set(states)}
                for q in states:
                    y = self.update(q, v)
                    moves.setdefault(y, set()).add(y)
                for target in moves.values():
                    nxt[frozenset(target)] += count
            dp = nxt
        return sum(dp.values())

    def plans(self, s):
        f = s.fields[self.key]
        n = s.fields[f["length"]]["max"]
        if not self.mod and n > (30 if s.kind == "int" else 62):
            return
        a, b, c = map(abs, self.weights)
        if max(a, b, c, abs(self.initial)) >= 2**61:
            return
        e = f["element"]
        offset = b * max(abs(e["min"]), abs(e["max"])) + c
        radius = abs(self.initial)
        if a == 1:
            radius += n * offset
        else:
            if n > 61:
                return
            radius = radius * a**n + offset * (a**n - 1) // (a - 1)
        width = 2 * radius + 1
        if width >= 2**30:
            return
        # For a fixed input, at most one singleton can have a hidden update.
        # All non-copy emissions lead back to a singleton.
        work = n * (20 * width + 16 * (n + 1))
        cells = 3 * width + n + 2 * n * ((n + 63) // 64)
        yield Plan(
            "image-register",
            "O(N R + N²)",
            work,
            cells,
            s.input_bytes() + 8 * cells + 48 * width + 128 * n + 65536,
            "modular" if self.mod else "int64",
            ("injective update in the register", "a visible update reveals the new state"),
        )

    def cpp(self, plan):
        template = Path(__file__).with_name("image_register.cpp.in").read_text()
        for key, value in {
            "INCLUDE": "#include <atcoder/modint>" if self.mod else "",
            "COUNT": f"atcoder::static_modint<{self.mod}>" if self.mod else "long long",
            "ANSWER": "ans.val()" if self.mod else "ans",
            "KEY": self.key,
            "INDEX": "n-1-i" if self.backward else "i",
            "INITIAL": str(self.initial) + "LL",
            "UPDATE": linear_cpp(self.weights, ("q", "v", "1")),
        }.items():
            template = template.replace(f"@{key}@", value)
        return template


def recover(key, values, mod, backward, ask):
    # When the updated and original symbols agree, the first choice is
    # hidden. Use a second symbol whose output on the initial state is known.
    seen = {}

    def responses(*word):
        x, rows = ask(word[::-1] if backward else word)
        check(all(len(w) == len(word) for (w,) in rows))
        seen[word] = x, rows
        return {w[::-1] if backward else w for (w,) in rows}

    def changed(v, choices):
        check(v in choices and len(choices) <= 2)
        return next(iter(choices - {v}), v)

    first = {v: changed(v, {a for (a,) in responses(v)}) for v in values}
    equations = []
    for u, v in product(values, repeat=2):
        q = first[u]
        if q == u and first[v] != v:
            continue
        result = changed(v, {b for a, b in responses(u, v) if a == q})
        equations.append(((q, v, 1), result))
    weights = fit_integer(equations, unique=True)
    check(weights and weights[0])
    a, b, c = weights
    starts = {first[v] - b * v - c for v in values}
    check(len(starts) == 1)
    target = starts.pop()
    check(target % a == 0)
    model = Register(key, target // a, weights, backward, mod)
    check(all(model.words(x) == rows for x, rows in seen.values()))
    return model
