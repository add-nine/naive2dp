"""Recover modular weights of whole choice histories from isolated subset sums."""

from dataclasses import asdict, dataclass
from itertools import product
from math import gcd

from history import MaskOracle, challenges, matches_observations
from indexed import Column, Plan, layouts
from residual import Unobservable, Unsupported


def multiply(row, matrix, mod):
    return tuple(sum(a * b for a, b in zip(row, col, strict=True)) % mod for col in zip(*matrix, strict=True))


def basis(table, modulus, *, limit=8):
    """Select an invertible minor. Over composite rings only use unit pivots."""
    rows = []
    echelon = {}
    for i, raw in enumerate(table):
        row = list(raw)
        for j, v in echelon.items():
            row = [(a - row[j] * b) % modulus for a, b in zip(row, v, strict=True)]
        if not any(row):
            continue
        j = next((k for k, a in enumerate(row) if gcd(a, modulus) == 1), None)
        if j is None or len(rows) >= limit:
            raise Unsupported("no small invertible observational basis")
        inv = pow(row[j], -1, modulus)
        echelon[j] = [v * inv % modulus for v in row]
        rows.append(i)
    if not rows:
        raise Unsupported("no nonzero observations")
    return rows, list(echelon)


def inverse(matrix, mod):
    n = len(matrix)
    rows = [list(row) + [int(j == i) for j in range(n)] for i, row in enumerate(matrix)]
    # Rows and columns are in the order in which basis() accepted the pivots.
    for i in range(n):
        scale = pow(rows[i][i], -1, mod)
        rows[i] = [a * scale % mod for a in rows[i]]
        for k in range(n):
            if k != i:
                rows[k] = [(a - rows[k][i] * b) % mod for a, b in zip(rows[k], rows[i], strict=True)]
    return [row[n:] for row in rows]


@dataclass(frozen=True)
class WeightedHistory:
    length: str
    target: str
    weight: Column
    modulus: int
    initial: tuple
    final: tuple
    matrices: tuple
    prefixes: tuple
    suffixes: tuple

    def describe(self):
        return {
            "learner": "weighted-history",
            "topology": "scan",
            "dimension": len(self.initial),
            **asdict(self),
        }

    def predict(self, word):
        row = self.initial
        for bit in word:
            row = multiply(row, self.matrices[int(bit)], self.modulus)
        return sum(a * b for a, b in zip(row, self.final, strict=True)) % self.modulus

    def evaluate(self, obj):
        dp = {0: self.initial}
        for i in range(obj[self.length]):
            after = {}
            weight = self.weight.value(obj, i)
            for s, row in dp.items():
                for t, mat in enumerate(self.matrices):
                    key = s + t * weight
                    if key > obj[self.target]:
                        continue
                    moved = multiply(row, mat, self.modulus)
                    if key in after:
                        moved = tuple((a + b) % self.modulus for a, b in zip(moved, after[key], strict=True))
                    after[key] = moved
            dp = after
        row = dp.get(obj[self.target], (0,) * len(self.initial))
        return sum(a * b for a, b in zip(row, self.final, strict=True)) % self.modulus

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        k = schema.fields[self.target]["max"]
        dim = len(self.initial)
        if max(n, k) >= 2**31 - 1 or self.weight.maximum + k >= 2**63:
            return
        cells = 2 * dim * (k + 1)
        edges = sum(v != 0 for m in self.matrices for row in m for v in row)
        yield Plan(
            "weighted-history", "O(N (K+1) (rank + nonzeros))", n * (k + 1) * (edges + dim), cells, 8 * cells
        )

    def cpp(self, plan):
        def vector(v):
            return "{" + ", ".join(map(str, v)) + "}"

        d = len(self.initial)
        code = f"""
        Answer solve(const Input& x){{
            constexpr long long mod={self.modulus};
            using Row=array<long long,{d}>;
            const int k=x.{self.target};
            vector<Row> dp(k+1),next(k+1);
            dp[0]=Row{vector(self.initial)};
            for(int i=0;i<x.{self.length};++i){{
                fill(next.begin(),next.end(),Row{{}});
                long long w={self.weight.cpp()};
                for(int s=0;s<=k;++s){{
                    const auto& row=dp[s];
        """
        for bit, mat in enumerate(self.matrices):
            code += "// 選んで和を増やす。\n" if bit else "// 見送る場合も履歴を更新する。\n"
            code += "if(s+w<=k){auto& take=next[s+w];" if bit else "{auto& skip=next[s];"
            name = "take" if bit else "skip"
            for i, row in enumerate(mat):
                for j, v in enumerate(row):
                    if v:
                        term = f"row[{i}]" if v == 1 else f"row[{i}]*{v}LL"
                        code += f"{name}[{j}]=({name}[{j}]+{term})%mod;\n"
            code += "}\n"
        return (
            code
            + f"""
                }}
                dp.swap(next);
            }}
            // 指定した和に届いた履歴の寄与を終端ベクトルで集計する。
            constexpr Row last={vector(self.final)};
            long long answer=0;
            for(int j=0;j<{d};++j)answer=(answer+dp[k][j]*last[j])%mod;
            return answer;
        }}"""
        )


def recover(probe, depth, modulus):
    def query(word):
        if not word or ("1" not in word and probe.k_range[0] > 0):
            return 0
        return probe.read(word)

    words = ["".join(t) for k in range(depth + 1) for t in product("01", repeat=k)]
    table = [[query(p + s) for s in words] for p in words]
    rows, cols = basis(table, modulus)
    prefixes = tuple(words[i] for i in rows)
    suffixes = tuple(words[j] for j in cols)
    inv = inverse([[table[i][j] for j in cols] for i in rows], modulus)

    # The state after p is the row (f(p s)) indexed by the selected suffixes.
    def shift(bit):
        moved = [[query(p + bit + s) for s in suffixes] for p in prefixes]
        return tuple(multiply(row, moved, modulus) for row in inv)

    initial = tuple(query(s) for s in suffixes)
    final = tuple(multiply(row, [[query(p)] for p in prefixes], modulus)[0] for row in inv)
    return WeightedHistory(
        probe.n, probe.k, probe.col, modulus, initial, final, (shift("0"), shift("1")), prefixes, suffixes
    )


def infer_weighted(schema, oracle, seed, log):
    if schema.kind != "modular" or schema.domain.constraints:
        return []
    for n, k, cols in layouts(schema):
        low, high = schema.small_bounds(n)
        if low > 1 or high < 3 or schema.fields[k]["min"] <= 0:
            continue
        for col in cols:
            if col.minimum <= 0:
                continue
            probe = MaskOracle(schema, oracle, n, k, col, None)
            for depth in range(1, min(3, (high - 1) // 2) + 1):
                try:
                    model = recover(probe, depth, schema.output["modulus"])
                    for word in challenges(min(10, high), seed):
                        if "1" not in word:
                            continue
                        try:
                            value = probe.read(word)
                        except Unobservable:
                            continue
                        if model.predict(word) != value:
                            break
                    else:
                        if matches_observations(schema, model, oracle):
                            log("weighted-history", dimension=len(model.initial), probes=len(probe.results))
                            return [model]
                except Unsupported:
                    continue
    return []
