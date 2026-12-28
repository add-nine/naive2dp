"""Invert interval sums before discovering the language of a whole word."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from random import Random

from identify import consistent
from indexed import Plan
from residual import Unobservable, Unsupported, discover


@dataclass(frozen=True)
class Predicate:
    edges: tuple
    final: tuple

    @classmethod
    def from_control(cls, c):
        sink = len(c.edges)
        return cls(
            tuple(tuple(sink if arc is None else arc[0] for arc in row) for row in c.edges) + ((sink, sink),),
            tuple(v is not None for v in c.final) + (False,),
        )

    def reduce_check(self, table, budget=65536):
        """Find the shortest violation of L(w) = OR L(one contraction of w).

        Before appending b, keep the unresolved last letter a, the state
        immediately before it, and every state reachable by contracting
        once earlier. This checks arbitrary lengths by finite reachability.
        """
        edge = self.edges
        seen = {}
        queue = []
        for a in range(2):
            key = (0, a, frozenset())
            seen[key] = (a,)
            queue.append(key)
        for key in queue:
            pre, a, old = key
            now = edge[pre][a]
            for b in range(2):
                after = frozenset(edge[q][b] for q in old) | {edge[pre][table[2 * a + b]]}
                if self.final[edge[now][b]] != any(self.final[q] for q in after):
                    return seen[key] + (b,)
                k = (now, b, after)
                if k not in seen:
                    if len(seen) >= budget or len(seen[key]) > 512:
                        raise Unsupported("reduction proof budget")
                    seen[k] = seen[key] + (b,)
                    queue.append(k)
        return None


@dataclass(frozen=True)
class Substrings:
    name: str
    alphabet: str
    machines: tuple
    width: int
    count: int
    empty: int
    reductions: tuple
    flat: bool

    def describe(self):
        return {"topology": "language", "operator": "substring-projections", **asdict(self)}

    def evaluate(self, x):
        word = [self.alphabet.index(c) for c in x[self.name]]
        out = []
        for m in self.machines:
            total = 0
            best = self.empty
            for i in range(len(word)):
                q = 0
                for j in range(i, len(word)):
                    q = m.edges[q][word[j]]
                    if m.final[q]:
                        total += 1
                        best = max(best, j - i + 1)
            row = [best] * self.width
            row[self.count] = total
            out.extend(row)
        return out

    def bounded_evaluate(self, x):
        if len(x[self.name]) <= 40:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[s.fields[self.name]["length"]]["max"]
        k = sum(len(m.edges) for m in self.machines)
        if n >= 1 << 30 or k > 4096:
            return
        yield Plan(
            "substring-projections",
            "O(N S)",
            n * k * 12,
            k * 7,
            s.input_bytes() + 80 * k + 65536,
            "int64",
            ("counts include repeated occurrences", "each language has a finite right congruence"),
        )

    def cpp(self, plan):
        starts = [0]
        rows = []
        for m in self.machines:
            start = starts[-1]
            rows.append(
                ", ".join(
                    f"{{{start + a}, {start + b}, {int(accept)}}}"
                    for (a, b), accept in zip(m.edges, m.final, strict=True)
                )
            )
            starts.append(start + len(m.edges))
        code = ",\n".join(rows)
        values = ["best"] * self.width
        values[self.count] = "count"
        emit = (
            "ans.insert(ans.end(), {" + ", ".join(values) + "});"
            if self.flat
            else "ans.push_back({" + ", ".join(values) + "});"
        )
        return f"""
        Answer solve(const Input& x){{
            // 各行の判定器を一つの遷移表に並べる。末尾の列は受理する状態を表す。
            constexpr int start[]={{{", ".join(map(str, starts))}}};
            constexpr int go[][3]={{
                {code}
            }};
            long long ways[{starts[-1]}]={{}},next[{starts[-1]}];
            int length[{starts[-1]}]={{}},longest[{starts[-1]}];
            Answer ans;
            for(int r=0;r<{len(self.machines)};++r){{
                int l=start[r],h=start[r+1],best={self.empty};
                long long count=0;
                for(unsigned char c:x.{self.name}){{
                    fill(next+l,next+h,0);
                    fill(longest+l,longest+h,0);
                    // この位置から始まる部分文字列を追加し、同じ状態の個数と最長の長さをまとめる。
                    ++ways[l];
                    for(int i=l;i<h;++i)if(ways[i]){{
                        int j=go[i][c=={ord(self.alphabet[1])}];
                        next[j]+=ways[i];
                        longest[j]=max(longest[j],length[i]+1);
                    }}
                    for(int i=l;i<h;++i){{
                        ways[i]=next[i]; length[i]=longest[i];
                        if(go[i][2]&&ways[i]){{
                            count+=ways[i];
                            best=max(best,length[i]);
                        }}
                    }}
                }}
                {emit}
            }}
            return ans;
        }}"""


def infer_substring_rows(s, oracle, seed, log):
    if (
        s.kind not in ("rows", "vector")
        or s.exponential
        or s.labels
        or "modulus" in s.output
        or "modulus_field" in s.output
        or s.domain.constraints
        or s.domain.cases
        or len(s.fields) != 2
        or len(s.lengths) != 1
        or (s.kind == "rows" and s.output["width"] not in (1, 2))
        or (s.kind == "vector" and not isinstance(s.output["length"], int))
    ):
        return []
    (n,) = s.lengths
    (name,) = s.fields.keys() - {n}
    spec = s.fields[name]
    if (
        spec["type"] != "string"
        or spec.get("scale")
        or spec.get("offset")
        or len(spec["alphabet"]) != 2
        or s.small_bounds(n)[0] != 1
        or not 5 <= s.small_bounds(n)[1] <= 32
    ):
        return []
    alpha = spec["alphabet"]
    width = s.output.get("width", 2)
    limit = s.small_bounds(n)[1]

    def make(w):
        return {name: "".join(alpha[c] for c in w), n: len(w)}

    size = len(oracle.ask(make((0,))))
    if not size or size > 64 or size % width:
        return []

    @cache
    def response(w):
        if not w:
            return [0] * size
        if len(w) > limit:
            raise Unobservable("longer substring needed")
        row = oracle.ask(make(w))
        if len(row) != size:
            raise Unsupported("variable number of predicates")
        return row

    rng = Random(seed)
    words = [w for j in range(1, min(5, limit) + 1) for w in product((0, 1), repeat=j)]
    for j in range(6, min(limit, 10) + 1):
        words.extend([(0,) * j, (1,) * j, tuple(i % 2 for i in range(j))])
        words.extend(tuple(rng.choices((0, 1), k=j)) for _ in range(4))
    results = []
    for count in range(width):
        try:
            tables = []
            machines = []
            empty = None
            for offset in range(0, size, width):

                @cache
                def accepts(w, offset=offset, idx=count):
                    nonlocal empty
                    if not w:
                        return None
                    j = offset + idx
                    # Subtract all proper intervals touching either boundary,
                    # then add back the common interior once.
                    value = response(w)[j] - response(w[1:])[j] - response(w[:-1])[j] + response(w[1:-1])[j]
                    if value not in (0, 1):
                        raise Unsupported("non-Boolean interval contribution")
                    if width == 2:
                        m = response(w)[offset + 1 - idx]
                        if response(w)[j] == 0:
                            if m not in (-1, 0) or empty not in (None, m):
                                raise Unsupported("inconsistent empty length")
                            empty = m
                        if (m == len(w)) != bool(value):
                            raise Unsupported("length and count disagree")
                    return 0 if value else None

                single = [accepts((a,)) is not None for a in range(2)]
                table = None
                if sum(single) == 1:
                    table = tuple(single.index(accepts(w) is not None) for w in product((0, 1), repeat=2))

                def challenge(control, ask, table=table):
                    if table is not None:
                        p = Predicate.from_control(control)
                        w = p.reduce_check(table)
                        if w and len(w) <= limit and control.predict(w) != ask(w):
                            return w

                control, _ = discover(accepts, words, challenge, max_states=20, arity=2)
                pred = Predicate.from_control(control)
                if table and pred.reduce_check(table):
                    table = None
                machines.append(pred)
                tables.append(table)
            if width == 2 and empty is None:
                raise Unsupported("unobserved empty output")
            m = Substrings(
                name, alpha, tuple(machines), width, count, empty or 0, tuple(tables), s.kind == "vector"
            )
            results.append(m)
        except Unsupported:
            continue
    matches = consistent(s, oracle, results)
    if len(matches) != 1:
        return []
    log(
        "substring-predicates",
        languages=len(matches[0].machines),
        closed_under_reduction=sum(t is not None for t in matches[0].reductions),
    )
    return matches


@dataclass(frozen=True)
class RankedFactors:
    words: str
    ranks: str
    direction: int
    occurrence: str
    base: int
    end_offset: int

    def describe(self):
        return dict(operator="ranked substring occurrences", **asdict(self))

    def evaluate(self, x):
        from collections import defaultdict

        by_word = defaultdict(list)
        for i, text in enumerate(x[self.words]):
            for j in range(len(text)):
                for r in range(j + 1, len(text) + 1):
                    by_word[text[j:r]].append(
                        (i + self.base, j + self.base, r - 1 + self.base + self.end_offset)
                    )
        rows = []
        for key in sorted(by_word, reverse=self.direction < 0):
            group = by_word[key]
            if self.occurrence == "first":
                group = [group[0]] * len(group)
            if self.occurrence == "last":
                group = [group[-1]] * len(group)
            if self.occurrence == "descending":
                group.reverse()
            rows.extend(group)
        return [v for k in x[self.ranks] for v in rows[k - 1]]

    def bounded_evaluate(self, x):
        if sum(map(len, x[self.words])) <= 90 and len(x[self.ranks]) <= 256:
            return self.evaluate(x)

    def plans(self, s):
        rows = s.fields[self.words]
        e = rows["element"]
        total = s.fields[rows["length"]]["max"] * e["max_size"]
        n = min(total, e.get("total", total))
        q = s.fields[s.fields[self.ranks]["length"]]["max"]
        if max(n, q) >= 1 << 27:
            return
        b = (2 * n).bit_length()
        yield Plan(
            "factor-ranks",
            "O((L+Q) log (L+Q))",
            (n + q) * (6 * b + 96),
            n * (b + 28) + 6 * q,
            s.input_bytes() + n * (400 + 4 * b) + q * 128 + 65536,
            "int64",
            ("nonempty factors with multiplicity", "lexicographic order", "positional tie break"),
        )

    def cpp(self, plan):
        from pathlib import Path
        from string import Template

        position = {
            "first": "0",
            "last": "width-1",
            "ascending": "shift%width",
            "descending": "width-1-shift%width",
        }[self.occurrence]
        return Template(Path(__file__).with_name("factor_ranks.cpp.in").read_text()).substitute(
            asdict(self), pick=position
        )


def infer_factor_ranks(s, oracle, seed, log):
    from identify import identify, valid_probe

    if s.domain.cases or s.kind != "rows" or len(s.fields) != 4 or len(s.domain.structural) != 1:
        return []
    rule = s.domain.structural[0]
    if rule["kind"] != "substring_bound":
        return []
    w, r = rule["words"], rule["array"]
    n, q = (s.fields[k]["length"] for k in (w, r))
    if s.output != {"type": "rows", "height": q, "width": 3}:
        return []
    e = s.fields[w]["element"]
    a, b = s.word_bounds(e, False)
    if (
        a != 1
        or b < 3
        or b * s.small_bounds(n)[1] > 90
        or s.small_bounds(q)[1] > 256
        or len(e["alphabet"]) < 2
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(n)[1] < 2
        or s.small_bounds(q)[0] != 1
    ):
        return []
    c, d = e["alphabet"][:2]

    def probes():
        for words in ([c], [c, c], [c * 3, d + c], [d + c + d, c + d + c]):
            m = sum(len(v) * (len(v) + 1) // 2 for v in words)
            ranks = list(range(1, m + 1))
            step = s.small_bounds(q)[1]
            for i in range(0, m, step):
                part = ranks[i : i + step]
                if sum(map(len, words)) <= e.get("total", 100):
                    yield {w: words, n: len(words), r: part, q: len(part)}
        rng = Random(seed)
        for j in range(24):
            yield s.draw(rng, j)

    models = [
        RankedFactors(w, r, *args)
        for args in product((1, -1), ("ascending", "descending", "first", "last"), (1, 0), (0, 1))
    ]
    return identify(s, oracle, models, (x for x in probes() if valid_probe(s, x)), log, audit=14)
