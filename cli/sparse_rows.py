"""Schedule a family of exact linear maps in either scan direction."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property

from transducers import packed


def deltas(matrix, mod):
    """Build a straight-line program, always permitting the zero row as parent.

    An inverted index suggests a few parents with overlapping entries. It
    only affects cost: subtract the entire chosen row, including coordinates
    absent from the target. Repeated rows share the same temporary.
    """

    def normalize(v):
        return v if mod is None else v % mod

    ids = {(): 0}
    inputs = [{}]
    postings = {}
    steps = []
    output = []
    for row in matrix:
        key = tuple((j, normalize(c)) for j, c in row if normalize(c))
        if key not in ids:
            current = dict(key)
            parent = 0
            diff = key
            if len(key) > 2:
                hits = Counter(i for item in key for i in postings.get(item, ()))
                for i, common in hits.most_common(3):
                    base = inputs[i]
                    if len(base) > len(key) + len(diff) or len(key) - common >= len(diff):
                        continue
                    alt = tuple(
                        (j, v)
                        for j in sorted(current.keys() | base.keys())
                        if (v := normalize(current.get(j, 0) - base.get(j, 0)))
                    )
                    if len(alt) < len(diff):
                        parent, diff = i, alt
            ids[key] = len(inputs)
            inputs.append(current)
            for item in key:
                bucket = postings.setdefault(item, [])
                if len(bucket) < 6:
                    bucket.append(ids[key])
            steps.append((parent, diff))
        output.append(ids[key])
    return steps, output


def constants(name, values):
    return f"""
        static constexpr int {name}[]={{
            {packed(values or [0])}
        }};"""


@dataclass(frozen=True)
class SparseRows:
    # letter -> output coordinate -> sorted (input coordinate, multiplier)
    matrices: tuple
    mod: int | None

    @cached_property
    def programs(self):
        return [deltas(matrix, self.mod) for matrix in self.matrices]

    def rows(self, shared):
        if shared:
            for program, _ in self.programs:
                yield [diff for _, diff in program]
        else:
            yield from self.matrices

    def weighted(self, shared):
        return any(w != 1 for block in self.rows(shared) for row in block for _, w in row)

    def cost(self, shared):
        q = len(self.matrices[0])
        weighted = self.weighted(shared)
        size = 1
        work = 0
        for rows in self.rows(shared):
            edges = sum(map(len, rows))
            size += len(rows) + (2 if weighted else 1) * edges
            work = max(work, (3 if weighted else 1) * edges + 2 * len(rows))
            if shared:
                size += q + len(rows) + 1
        return work + q, size + (q + 2 if shared else 0)

    def cpp(self, shared):
        q = len(self.matrices[0])
        offsets = [0]
        column = []
        weight = []
        for rows in self.rows(shared):
            for row in rows:
                for j, w in row:
                    column.append(j)
                    weight.append(w if self.mod is None or w <= self.mod // 2 else w - self.mod)
                offsets.append(len(column))
        arrays = constants("offset", offsets) + constants("column", column)
        term = "dp[column[j]]"
        if self.weighted(shared):
            arrays += constants("weight", weight)
            term += "*weight[j]"
        if shared:
            start = [0]
            parent = []
            output = []
            for program, ids in self.programs:
                parent.extend(i for i, _ in program)
                start.append(len(parent))
                output.extend(ids)
            arrays += constants("start", start) + constants("parent", parent) + constants("output_id", output)
            update = f"""
                // 同じ行の和を共有し、既に計算した行との差だけを加える。
                array<Mint,{q + 1}> partial;
                partial[0]=0;
                for(int row=start[a];row<start[a+1];++row){{
                    Mint sum=partial[parent[row]];
                    for(int j=offset[row];j<offset[row+1];++j)sum+={term};
                    partial[row-start[a]+1]=sum;
                }}
                for(int q=0;q<{q};++q)next[q]=partial[output_id[a*{q}+q]];
            """
        else:
            update = f"""
                for(int q=0;q<{q};++q){{
                    int row=a*{q}+q;
                    Mint sum=0;
                    for(int j=offset[row];j<offset[row+1];++j)sum+={term};
                    next[q]=sum;
                }}"""
        return (
            f"""
            // 記号ごとに非零成分の位置を並べる。
            // clang-format off
            {arrays}
            // clang-format on
        """,
            update if self.mod else update.replace("Mint", "long long"),
        )
