"""Learn symmetric pair contributions from aggregate answers on short collections."""

import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from identify import observations
from indexed import Plan
from linear_fit import fit_integer, linear_cpp


def basis(x):
    return (1, x, x * (x - 1) // 2)


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@dataclass(frozen=True)
class Overlap:
    field: str
    collection: bool
    vector: bool
    reverse: bool
    weights: tuple = ()

    def features(self, x):
        text = x[self.field]
        if self.collection:
            words = [s[::-1] for s in text] if self.reverse else text
        else:
            words = [text[: i + 1][::-1] if self.reverse else text[i:] for i in range(len(text))]
        rows = [list(basis(len(w))) + [0] * 3 for w in words]
        for i, a in enumerate(words):
            for j in range(i):
                for k, v in enumerate(basis(common(a, words[j])), 3):
                    rows[i][k] += v
                    if self.vector:
                        rows[j][k] += v
        return rows if self.vector else [[sum(row[k] for row in rows) for k in range(6)]]

    def evaluate(self, x):
        values = [sum(w * v for w, v in zip(self.weights, row, strict=True)) for row in self.features(x)]
        return values if self.vector else values[0]

    def describe(self):
        return {
            "topology": "pairwise",
            "basis": ["1", "length", "binomial(length,2)"],
            "diagonal": self.weights[:3],
            "overlap": self.weights[3:],
            **asdict(self),
        }

    def plans(self, schema):
        s = schema.fields[self.field]
        n = schema.fields[s["length"]]["max"]
        if self.collection:
            spec = s["element"]
            total = min(n * spec["max_size"], spec.get("total", n * spec["max_size"]))
            width = min(total, spec["max_size"])
            size = total + n
        else:
            size = width = n
            total = n * (n + 1) // 2
        if size >= 2**30:
            return

        def bound(coeff):
            return sum(abs(w) * v for w, v in zip(coeff, basis(width), strict=True))

        # A pair's common length cannot exceed either member's length.
        # For the scalar readout charge each pair to both endpoints.
        if self.vector:
            limit = bound(self.weights[:3]) + max(0, n - 1) * bound(self.weights[3:])
        else:
            diag = n * bound(self.weights[:3])
            a, b, c = map(abs, self.weights[3:])
            pairs = max(0, n - 1) * (n * a + total * (b + c * width)) // 2
            limit = diag + pairs
        if (
            limit >= 2 ** (31 if schema.kind == "int" else 63)
            or max(bound(self.weights[:3]), bound(self.weights[3:]) * max(1, n - 1)) >= 2**63
        ):
            return
        yield Plan("lcp-stack", "O(total length + N)", 120 * size, size, 96 * size + 64 * n)

    def cpp(self, plan):
        terms = ("1", "h", "(h * (h - 1) / 2)")
        src = Path(__file__).with_name("overlap.cpp.in").read_text()
        if self.collection:
            prepare = """
            // 各単語の開始位置と長さを保存し、区切り文字を入れて連結する。
            for(int i=0;i<n;++i){
                auto word = x.@FIELD[i];
                @REVERSE
                start.push_back(text.size());
                width.push_back(word.size());
                text += word;
                text += char(0);
            }"""
        else:
            prepare = """
            // 各位置からの接尾辞を一つの要素として扱う。
            auto word = x.@FIELD;
            @REVERSE
            text = move(word);
            for(int i=0;i<n;++i){
                int j = @POSITION;
                start.push_back(j);
                width.push_back(n-j);
            }"""
        for key, value in {
            "PREPARE": prepare,
            "REVERSE": "ranges::reverse(word);" if self.reverse else "",
            "FIELD": self.field,
            "POSITION": "n-1-i" if self.reverse else "i",
            "DIAGONAL": linear_cpp(self.weights[:3], terms),
            "PAIR": linear_cpp(self.weights[3:], terms),
            "RESULT": "Answer result(n);" if self.vector else "Answer result = 0;",
            "ADD": "result[i] +=" if self.vector else "result +=",
            "RIGHT": "scan(-1);" if self.vector else "",
        }.items():
            src = src.replace("@" + key, value)
        return src


def layout(schema):
    if (
        schema.kind not in ("vector", "int64", "int")
        or schema.output.get("modulus")
        or schema.shifted
        or len(schema.fields) != 2
    ):
        return None
    for key, spec in schema.fields.items():
        collection = spec["type"] == "array" and spec["element"]["type"] == "word"
        if not collection and (spec["type"] != "string" or spec.get("offset") or spec.get("spaced")):
            continue
        name = spec["length"]
        if schema.kind == "vector" and schema.output["length"] != name:
            continue
        if schema.small_bounds(name)[1] > 48 or (
            collection and schema.word_bounds(spec["element"], False)[1] > 64
        ):
            continue
        return Overlap(key, collection, schema.kind == "vector", False)
    return None


def examples(schema, model, seed):
    rng = random.Random(seed)
    key = model.field
    spec = schema.fields[key]
    length = spec["length"]
    low, high = schema.small_bounds(length)
    if model.collection:
        elem = spec["element"]
        a, b = schema.word_bounds(elem, False)
    else:
        elem = spec
    alphabet = elem["alphabet"]
    for i in range(32):
        n = max(low, min(high, 1 + i % 9))
        if model.collection:
            h = rng.randint(a, b)
            words = [alphabet[0] * h] * n
            if i >= 9:
                # Intervene on just one side of a pair to distinguish direction
                # and separate self-contributions from interactions.
                words = [alphabet[0] * rng.randint(a, b) for _ in words]
                j = rng.randrange(n)
                w = words[j]
                k = rng.randrange(len(w))
                words[j] = w[:k] + alphabet[-1] + w[k + 1 :]
            if "total" in elem and sum(map(len, words)) > elem["total"]:
                continue
        else:
            words = "".join(rng.choices(alphabet[: 1 + i // 9], k=n))
        x = {length: n, key: words}
        if schema.domain.legal(x):
            yield x


def infer_overlap(schema, oracle, seed, log):
    model = layout(schema)
    if not model:
        return []
    for x in examples(schema, model, seed):
        oracle.ask(x)
    samples = list(observations(schema, oracle))
    found = []
    for reverse in (False, True):
        hypothesis = replace(model, reverse=reverse)

        def rows(hypothesis=hypothesis):
            for x, y in samples:
                oracle.budget.remaining()
                yield from zip(hypothesis.features(x), y if model.vector else [y], strict=True)

        weights = fit_integer(rows())
        if weights and any(weights[4:]):
            found.append(replace(hypothesis, weights=weights))
    log("pairwise", consistent=len(found), observations=len(samples))
    return found
