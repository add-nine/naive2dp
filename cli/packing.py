"""A separable capacity objective with marginal rewards and optional classes."""

import re
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from indexed import Column, Plan
from linear_fit import linear_cpp


def linear(coeff, features):
    return coeff[0] + sum(w * x for w, x in zip(coeff[1:], features, strict=True))


@dataclass(frozen=True)
class Packing:
    length: str
    capacity: str
    weight: Column
    gain: Column
    params: tuple
    first: tuple
    # Each further copy earns 'drop' less. No explicit stock means
    # unlimited supply for a repeated action, or one copy otherwise.
    repeated: bool = False
    drop: int = 0
    stock: Column | None = None
    radix: int = 0
    label: Column | None = None
    opening: tuple = ()
    minimum: bool = False
    quota: str = ""

    def describe(self):
        return {"topology": "packing", "operator": "marginal-rewards", **asdict(self)}

    def evaluate(self, x):
        # Independent semantics: try every allowable number of copies,
        # retaining used labels or their separate totals where necessary.
        cap = x[self.capacity]
        params = tuple(x[k] for k in self.params)
        classes = self.label.maximum - self.label.minimum + 1 if self.minimum else 0
        initial = (0,) * classes if self.minimum else frozenset() if self.label else 0
        dp = {(0, initial): 0}
        for i in range(x[self.length]):
            cost = self.weight.value(x, i)
            if self.radix:
                cost = self.radix**cost
            gain = linear(self.first, (self.gain.value(x, i), *params))
            stock = self.stock.value(x, i) if self.stock else (cap // cost if self.repeated else 1)
            tag = self.label.value(x, i) if self.label else None
            nxt = dp.copy()
            for (w, history), v in dp.items():
                for j in range(1, min(stock, (cap - w) // cost) + 1):
                    profit = j * gain - self.drop * (j * (j - 1) // 2)
                    if self.minimum:
                        k = tag - self.label.minimum
                        h = list(history)
                        h[k] += profit
                        key = (w + j * cost, tuple(h))
                        y = min(h)
                    elif self.label:
                        used = history
                        if self.quota and tag not in used and len(used) >= x[self.quota]:
                            continue
                        key = (w + j * cost, used | {tag})
                        y = v + profit + (0 if tag in used else linear(self.opening, params))
                    else:
                        key = (w + j * cost, 0)
                        y = v + profit
                    nxt[key] = max(y, nxt.get(key, y))
            dp = nxt
        return max(dp.values())

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        cap = schema.fields[self.capacity]["max"]
        if n >= 2**30 or max(map(abs, (*self.first, *self.opening, self.drop))) >= 2**60:
            return
        limits = [(schema.fields[k]["min"], schema.fields[k]["max"]) for k in self.params]
        v = [self.gain.minimum, self.gain.maximum]
        earns = [linear(self.first, row) for row in product(v, *limits)]
        bonuses = [linear(self.opening, row) for row in product(*limits)] if self.opening else [0]
        if min(bonuses) < 0:
            return
        # Guard intermediate terms too, even if they cancel in the result.
        maximum = [1, self.gain.maximum, *(b for _, b in limits)]
        safe = sum(abs(a) * b for a, b in zip(self.first, maximum, strict=True))
        if self.opening:
            safe += sum(abs(a) * b for a, b in zip(self.opening, [1, *maximum[2:]], strict=True))
        if safe >= 2**62:
            return
        unit = 1 if self.radix else self.weight.minimum
        amount = min(cap // unit, n * self.stock.maximum if self.stock else cap if self.repeated else n)
        total = amount * (max(0, max(earns)) + max(bonuses))
        if total >= 2 ** (31 if schema.kind == "int" else 63):
            return
        base = schema.input_bytes() + 65536
        if self.radix:
            if self.weight.maximum > 62 or self.repeated or n * max(earns) >= 2**63:
                return
            yield Plan(
                "packing-carry",
                "O(N log N + log W)",
                12 * n * (n.bit_length() + 3) + 512,
                4 * n + 128,
                base + 72 * n,
            )
            return
        if self.label:
            if cap >= 2**28:
                return
            if self.minimum:
                classes = self.label.maximum - self.label.minimum + 1
                ops = 4 * n * (cap + 1) + classes * 64 * (cap.bit_length() + 1)
                yield Plan(
                    "packing-floor",
                    "O(N W + G log V log W)",
                    ops,
                    classes * (cap + 1),
                    base + 8 * classes * (cap + 1),
                )
            else:
                layers = min(n, schema.fields[self.quota]["max"]) if self.quota else 1
                cells = (layers + 1 + bool(self.quota)) * (cap + 1)
                ops = 9 * n * (cap + 1) * max(1, layers) + 3 * n * n.bit_length()
                yield Plan(
                    "packing-open",
                    "O(N W G + N log N)" if self.quota else "O(N W + N log N)",
                    ops,
                    cells,
                    base + 8 * cells + 32 * (n + 1),
                )
            return
        if self.drop:
            # Products of intercept and slope differences must also fit.
            if cap < 2**28 and 64 * self.drop * cap * (total + cap * safe + self.drop * cap**2) < 2**125:
                yield Plan(
                    "packing-hull",
                    "O(N W)",
                    n * (cap + 1) * 24,
                    2 * (cap + 1),
                    base + 56 * (cap + 1),
                    "__int128",
                )
            return
        if cap < 2**28:
            yield Plan(
                "packing-window",
                "O(N W)",
                n * (cap + 1) * 12,
                3 * (cap + 1),
                base + 64 * (cap + 1),
                "__int128",
            )
        b = self.weight.maximum
        if b < 128:
            r = 2 * b * b + b
            residual = b * r + b
            count = sum(2 * (r // i) for i in range(1, b + 1))
            yield Plan(
                "packing-density",
                "O(N log N + B⁵ log(B+1))",
                n * (14 + 6 * n.bit_length()) + 3 * residual * count,
                n + residual + count,
                base + 64 * n + 8 * (residual + 1) + 32 * count,
                assumptions=("positive integral weights bounded by B",),
            )

    def cpp(self, plan):
        terms = ["1", *("(long long)x." + p for p in self.params)]
        gain = linear_cpp(self.first, ["1", "(long long)" + self.gain.cpp(), *terms[1:]])
        stock = self.stock.cpp() if self.stock else ("capacity" if self.repeated else "1")
        text = Path(__file__).with_name(plan.schedule + ".cpp.in").read_text()
        if self.drop:
            text = Path(__file__).with_name("monotone_hull.cpp.in").read_text() + text
        substitutions = {
            "COIN": self.weight.cpp(),
            "REWARD": gain,
            "LIMIT": stock,
            "RADIX": str(self.radix),
            "LOSS": str(self.drop) + "LL",
            "MAXW": str(self.weight.maximum),
        }
        if self.label:
            substitutions["QUOTA"] = f"min<long long>(n,x.{self.quota})" if self.quota else "0"
            substitutions["CHARGE"] = str(int(bool(self.quota)))
            substitutions["CLASS"] = self.label.cpp()
            substitutions["LOW"] = str(self.label.minimum) + "LL"
            substitutions["GROUPS"] = str(self.label.maximum - self.label.minimum + 1)
            if self.opening:
                substitutions["BONUS"] = linear_cpp(self.opening, terms)
        text = re.sub(r"\b[A-Z]+\b", lambda m: substitutions.get(m[0], m[0]), text)
        return f"""Answer solve(const Input& x){{
            int n=x.{self.length};
            long long capacity=x.{self.capacity};
            {text}
        }}"""
