"""Lift forced selections into a family of linear objectives over ranked elements."""

from dataclasses import asdict, dataclass
from itertools import product

from choices import ref
from history import matches_observations
from indexed import Plan
from subset import Layout


@dataclass(frozen=True)
class Form:
    # Coefficients of 1, rank within the selection, and required cardinality.
    terms: tuple[tuple[int, int, int], ...]
    bias: int

    def value(self, fields, x, i, j, k):
        return self.bias + sum(
            (a + b * j + c * k) * field.value(x, i)
            for field, (a, b, c) in zip(fields, self.terms, strict=True)
        )

    def expression(self, fields):
        terms = [f"{self.bias}LL"] if self.bias else []
        for field, (a, b, c) in zip(fields, self.terms, strict=True):
            coefficient = "+".join(
                t
                for t in (
                    f"{a}LL" if a else "",
                    f"{b}LL*j" if b else "",
                    f"{c}LL*k" if c else "",
                )
                if t
            ).replace("+-", "-")
            if coefficient:
                terms.append(f"({coefficient})*{field.cpp()}")
        return "+".join(terms) or "0LL"


@dataclass(frozen=True)
class Envelope:
    layout: Layout
    forms: tuple[Form, ...]
    maximum: bool

    def describe(self):
        return {"learner": "ranked-envelope", "topology": "scan", **asdict(self)}

    def evaluate(self, x):
        n, k = x[self.layout.length], x[self.layout.parameters[0]]
        if k > n:
            return 0
        choose = max if self.maximum else min
        answers = []
        for f in self.forms:
            dp = {0: 0}
            for i in range(n):
                after = dp.copy()
                for j, v in dp.items():
                    if j < k:
                        s = v + f.value(self.layout.fields, x, i, j + 1, k)
                        after[j + 1] = choose(after.get(j + 1, s), s)
                dp = after
            answers.append(dp[k])
        return choose(answers)

    def plans(self, schema):
        n = schema.fields[self.layout.length]["max"]
        k = min(n, schema.fields[self.layout.parameters[0]]["max"])
        if n >= 2**31 - 1:
            return
        ordered = False
        for form in self.forms:
            bound = abs(form.bias)
            for col, (a, b, c) in zip(self.layout.fields, form.terms, strict=True):
                bound += (abs(a) + k * (abs(b) + abs(c))) * max(1, abs(col.minimum), abs(col.maximum))
                ordered |= b != 0
            if max(1, k) * bound >= 1 << (31 if schema.kind == "int" else 63):
                return
        count = len(self.forms)
        if ordered:
            yield Plan("ranked-scan", "O(F N K)", count * n * (k + 1), k + 1, 8 * (k + 1))
        else:
            yield Plan("linear-sort", "O(F N log(N+1))", count * n * (1 + n.bit_length()), n, 8 * n)

    def cpp(self, plan):
        op, init, compare = (
            ("max", "LLONG_MIN", "greater<>") if self.maximum else ("min", "LLONG_MAX", "less<>")
        )
        code = f"""Answer solve(const Input& x){{
            const int n=x.{self.layout.length};
            if(x.{self.layout.parameters[0]}>n)return 0;
            const int k=x.{self.layout.parameters[0]};
            long long best={init};
        """
        if plan.schedule == "linear-sort":
            code += """// 順位によらない得点なら、各式で得点の良い順に k 個取る。
            vector<long long> scores(n);
            """
            for f in self.forms:
                code += f"""
                for(int i=0;i<n;++i)scores[i]={f.expression(self.layout.fields)};
                sort(scores.begin(),scores.end(),{compare}());
                best={op}(best,accumulate(scores.begin(),scores.begin()+k,0LL));
                """
        else:
            code += """// 選んだ個数を添字にして、同じ要素を二度選ばないよう降順に更新する。
            vector<long long> dp(k+1);
            """
            for f in self.forms:
                code += f"""
                dp[0]=0;
                for(int i=0;i<n;++i)for(int j=min(k,i+1);j>0;--j){{
                    long long v=dp[j-1]+({f.expression(self.layout.fields)});
                    dp[j]=j>i?v:{op}(dp[j],v);
                }}
                best={op}(best,dp[k]);
                """
        return code + "return best;}"


def differentiate(layout, oracle, center):
    # At N = K a fixed-size selection has no freedom. Vary one coordinate
    # at one rank, and fit its discrete derivative as an affine function.
    gradients = {}
    base = {}

    def ask(rows):
        return oracle.ask(layout.point({layout.parameters[0]: len(rows)}, rows))

    for k in (1, 2, 3):
        rows = [list(center) for _ in range(k)]
        base[k] = ask(rows)
        for i, row in enumerate(rows):
            for t in range(len(row)):
                row[t] += 1
                gradients[k, i + 1, t] = ask(rows) - base[k]
                row[t] -= 1
    terms = []
    for t in range(len(center)):
        b = gradients[2, 2, t] - gradients[2, 1, t]
        c = gradients[2, 1, t] - gradients[1, 1, t]
        a = gradients[1, 1, t] - b - c
        if any(a + b * j + c * 3 != gradients[3, j, t] for j in (1, 2, 3)):
            return None
        terms.append((a, b, c))
    bias = base[1] - sum(v * gradients[1, 1, t] for t, v in enumerate(center))
    for k in (2, 3):
        if base[k] != bias * k + sum(
            v * gradients[k, j, t] for j in range(1, k + 1) for t, v in enumerate(center)
        ):
            return None
    return Form(tuple(terms), bias)


def infer_envelope(schema, oracle, log):
    layout = Layout.from_schema(schema)
    if (
        not layout
        or schema.kind not in ("int", "int64")
        or schema.domain.structural
        or schema.domain.bounds.rows
        or len(layout.parameters) != 1
        or len(layout.fields) > 4
    ):
        return []
    k = layout.parameters[0]
    if schema.fields[k]["min"] < 0:
        return []
    for name in (layout.length, k):
        low, high = schema.small_bounds(name)
        if low > 1 or high < 3:
            return []
    if any(not schema.domain.legal({layout.length: i, k: i}) for i in (1, 2, 3)):
        return []
    anchors = []
    for field in layout.fields:
        low, high = schema.small_bounds(ref(field))
        if low == high:
            return []
        anchors.append(tuple(dict.fromkeys(min(high - 1, max(low, v)) for v in (-3, 2))))
    forms = []
    for point in product(*anchors):
        f = differentiate(layout, oracle, point)
        if f is None:
            return []
        if f not in forms:
            forms.append(f)
    if not any(any(t) for f in forms for t in f.terms):
        return []
    candidates = [Envelope(layout, tuple(forms), op) for op in (True, False)]
    result = [m for m in candidates if matches_observations(schema, m, oracle)]
    log("ranked-envelope", pieces=len(forms), consistent=len(result))
    return result
