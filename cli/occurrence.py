"""Infer an extremum over partitions and compile marginal changes into range actions."""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
from random import Random

from history import matches_observations
from indexed import Plan
from linear_fit import fit_integer


def normals(a, parts, order):
    """One row per distinct histogram of excess occurrences over all cuts."""
    rows = set()
    for cuts in combinations(range(1, len(a)), parts - 1):
        row = [0] * order
        left = 0
        for right in (*cuts, len(a)):
            for count in Counter(a[left:right]).values():
                for t in range(min(count - 1, order)):
                    row[t] += count - t - 1
            left = right
        rows.add(tuple(row))
    return tuple(sorted(rows))


def fit_envelope(samples, width, maximum, budget):
    """An optimal split must make at least one inequality tight per sample."""
    visited = 0

    def visit(basis):
        nonlocal visited
        visited += 1
        if visited > 256:
            return
        budget.remaining()
        if len(basis) == width:
            result = fit_integer(basis)
            if result and result[-1]:
                best = max if maximum else min
                if all(
                    best(sum(a * b for a, b in zip(row, result, strict=True)) for row in rows) == v
                    for rows, v in samples
                ):
                    yield result
            return
        # Reduce the supporting hyperplanes relative to the current affine space.
        pivots = {}

        def reduce_row(row, v):
            r = [*row, v]
            for j, prev in pivots.items():
                # Keep signs intact: inequalities must not flip.
                r = [a * prev[j] - r[j] * b for a, b in zip(r, prev, strict=True)]
            return r

        for row, v in basis:
            r = reduce_row(row, v)
            j = next(i for i in range(width) if r[i])
            pivots[j] = r if r[j] > 0 else [-a for a in r]
        branch = None
        for rows, v in samples:
            tight = False
            choices = []
            for row in rows:
                r = reduce_row(row, v)
                if any(r[:-1]):
                    choices.append((row, v))
                elif not r[-1]:
                    tight = True
                elif (r[-1] < 0) == maximum:
                    return
            if not tight:
                if not choices:
                    return
                if branch is None or len(choices) < len(branch):
                    branch = choices
        if branch:
            for equation in branch:
                yield from visit([*basis, equation])

    yield from visit([])


@dataclass(frozen=True)
class Occurrence:
    key: str
    parts: int
    maximum: bool
    base: int
    changes: tuple[int, ...]

    def describe(self):
        return {"topology": "occurrence-cuts", **asdict(self)}

    def evaluate(self, x):
        # Direct quadratic recurrence, independent of the range implementation.
        a = x[self.key]
        n = len(a)
        dp = [0] + [None] * n
        best = max if self.maximum else min
        for _ in range(self.parts):
            nxt = [None] * (n + 1)
            for left, old in enumerate(dp[:-1]):
                if old is None:
                    continue
                count = Counter()
                score = old
                for i in range(left, n):
                    score += self.base + sum(self.changes[: count[a[i]]])
                    count[a[i]] += 1
                    nxt[i + 1] = score if nxt[i + 1] is None else best(score, nxt[i + 1])
            dp = nxt
        return dp[n]

    def plans(self, schema):
        n = schema.fields[schema.fields[self.key]["length"]]["max"]
        h = len(self.changes)
        if n >= 2**30 or n * (abs(self.base) + sum(map(abs, self.changes))) >= 1 << (
            31 if schema.kind == "int" else 62
        ):
            return
        layers = max(0, self.parts - 2)
        work = n * (
            4 * n.bit_length()
            + 8 * h
            + layers * (4 * (1 + sum(map(bool, self.changes))) * n.bit_length() + 12)
        )
        size = n * (120 + 8 * h + (72 if layers else 0))
        yield Plan(
            "occurrence-range" if layers else "occurrence-scan",
            "O(K H N log N)" if layers else "O(N log N)",
            work,
            n * (6 + h + 8 * bool(layers)),
            schema.input_bytes() + size + 65536,
            assumptions=("piecewise constant marginal gain per occurrence",),
        )

    def cpp(self, plan):
        h = len(self.changes)
        op, unit = ("max", "LLONG_MIN") if self.maximum else ("min", "LLONG_MAX")
        header = ""
        middle = ""
        if self.parts > 2:
            header = f"""
            #include <atcoder/lazysegtree>
            using V=long long;
            V combine(V a,V b){{return {op}(a,b);}}
            V empty_score(){{return {unit};}}
            V shift_score(V d,V x){{return x==empty_score()?x:x+d;}}
            V compose(V f,V g){{return f+g;}}
            V no_change(){{return 0;}}
            using Tree=atcoder::lazy_segtree<V,combine,empty_score,V,shift_score,compose,no_change>;
            """
            middle = f"""
            // 切れ目ごとの得点を持ち、追加した値の出現回数が変わる範囲に差分を加える。
            for(int k=2;k<{self.parts};++k){{
                Tree seg(dp);
                for(int i=0;i<n;++i){{
                    for(int j=0;j<{h};++j){{
                        if(prev[i][j] && delta[j]) seg.apply(0,prev[i][j],delta[j]);
                    }}
                    if(i+1>=k) dp[i+1]=seg.prod(k-1,i+1);
                }}
            }}
            """
        result = "return dp[n]+base*n;"
        if self.parts > 1:
            result = f"""
            // 最後の区間は右端が固定なので、右から伸ばしながら切れ目を試す。
            long long ans={unit}, suffix=0;
            map<long long,int> freq;
            for(int i=n-1;i>={self.parts - 1};--i){{
                int count=freq[a[i]]++;
                for(int j=0;j<min(count,{h});++j) suffix+=delta[j];
                ans={op}(ans,dp[i]+suffix);
            }}
            return ans+base*n;
            """
        return (
            header
            + f"""
        Answer solve(const Input& x){{
            const auto& a=x.{self.key};
            const int n=a.size();
            constexpr long long base={self.base};
            constexpr long long delta[]={{{", ".join(map(str, self.changes))}}};
            vector<long long> dp(n+1);
            vector<array<int,{h}>> prev(n);
            // 同じ値の直近の出現位置を記録し、先頭からの得点を求める。
            {{
                map<long long,array<int,{h}>> seen;
                for(int i=0;i<n;++i){{
                    auto& pos=seen[a[i]];
                    prev[i]=pos;
                    dp[i+1]=dp[i];
                    for(int j={h - 1};j>=0;--j){{
                        if(pos[j]) dp[i+1]+=delta[j];
                        pos[j]=j?pos[j-1]:i+1;
                    }}
                }}
            }}
            {middle}
            {result}
        }}
        """
        )


def infer_occurrences(schema, oracle, seed, log):
    if schema.kind not in ("int", "int64") or not (layout := schema.integer_sequence(constraints=("bound",))):
        return []
    n, key, _ = layout
    lo, hi = schema.small_bounds(n)
    hi = min(10, hi)
    left, right = schema.small_bounds(key + "[$i]")
    start = max(left, min(1, right - hi + 1))
    if lo < 1 or lo > 4 or hi < lo + 4 or right - left + 1 < hi:
        return []

    def obj(a):
        return {n: len(a), key: a}

    def legal(a):
        return schema.within_small(obj(a)) and schema.domain.legal(obj(a))

    alphabet = list(range(start, start + hi))
    distinct = alphabet[: lo + 2]
    if not all(legal(a) for a in (distinct, distinct[::-1], alphabet[:lo])):
        return []
    base, rem = divmod(oracle.ask(obj(distinct)), len(distinct))
    if (
        rem
        or oracle.ask(obj(distinct[::-1])) != base * len(distinct)
        or oracle.ask(obj(alphabet[:lo])) != base * lo
    ):
        return []
    rng = Random(seed ^ 0x24D65)
    samples = {}
    for size in range(lo, hi + 1):
        for a in (
            [start] * size,
            [start + i % 2 for i in range(size)],
            rng.choices(alphabet[: min(size, 3)], k=size),
        ):
            if legal(a):
                samples[tuple(a)] = oracle.ask(obj(a)) - base * size
    if not any(samples.values()):
        return []
    for width in range(1, min(4, hi - lo)):
        candidates = []
        for parts in range(1, min(schema.fields[n]["min"], 4) + 1):
            constraints = [(normals(a, parts, width), v) for a, v in samples.items()]
            for maximum in (True, False) if parts > 1 else (True,):
                for changes in fit_envelope(constraints, width, maximum, oracle.budget):
                    model = Occurrence(key, parts, maximum, base, changes)
                    if matches_observations(schema, model, oracle):
                        candidates.append(model)
        if not candidates:
            continue
        for i in range(24):
            size = rng.randrange(lo + 2, hi + 1)
            a = rng.choices(alphabet[: rng.randint(2, size)], k=size)
            if i % 3 == 1:
                a.sort()
            if not legal(a):
                continue
            y = oracle.ask(obj(a))
            samples[tuple(a)] = y - base * size
            candidates = [m for m in candidates if m.evaluate(obj(a)) == y]
            if not candidates:
                break
        if candidates:
            log("occurrence-cuts", cases=len(samples), history=width, candidates=len(candidates))
            return candidates
    return []
