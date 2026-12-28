"""Recover additive actions from witnesses, then factor their image into binary axes."""

from dataclasses import asdict, dataclass, replace
from itertools import permutations, product
from math import gcd, isqrt
from random import Random

from choices import columns, make_rows, ref
from contract import cpp_char
from identify import identify
from indexed import Plan
from linear_fit import fit_integer, linear_cpp
from route_fold import valid


def dot(a, b):
    return sum(u * v for u, v in zip(a, b, strict=True))


def factor(effects):
    """Find c_a(r)=c_0(r)+B bits(a) w(r). Require a bijection onto the full cube.

    Rows of the action differences must be multiples of a common primitive
    integer form w. All axes may then share one subset-sum computation.
    """
    base = effects[0]
    d = len(base)
    differences = [
        tuple(tuple(x - y for x, y in zip(p, q, strict=True)) for p, q in zip(m, base, strict=True))
        for m in effects
    ]
    first = next((p for m in differences for p in m if any(p)), None)
    if first is None:
        return
    weight = tuple(x // gcd(*first) for x in first)
    j = next(i for i, v in enumerate(weight) if v)
    vectors = []
    for rows in differences:
        v = tuple(p[j] // weight[j] for p in rows)
        if any(tuple(a * b for b in weight) != p for a, p in zip(v, rows, strict=True)):
            return
        vectors.append(v)
    if d == 1:
        inverse = ((1,),)
        det = vectors[1][0]
        if det:
            return weight, inverse, det, (0, 1)
        return
    for a, b, c in permutations((1, 2, 3)):
        u, v = vectors[a], vectors[b]
        det = u[0] * v[1] - u[1] * v[0]
        if det and vectors[c] == (u[0] + v[0], u[1] + v[1]):
            inverse = ((v[1], -v[0]), (-u[1], u[0]))
            return weight, inverse, det, tuple((0, a, b, c).index(i) for i in range(4))


@dataclass(frozen=True)
class ActionWords:
    length: str
    cols: tuple
    targets: tuple
    letters: tuple
    effects: tuple
    weight: tuple
    inverse: tuple
    determinant: int
    masks: tuple
    order: tuple

    def describe(self):
        return {"topology": "affine action cube", **asdict(self)}

    def holdouts(self, s, seed):
        # Uniform random goals almost never hit the image of the actions.
        # Sample paths independently of the inverse map and perturb the goals.
        rng = Random(seed)
        for _ in range(8):
            n = rng.randint(2, min(16, s.small_bounds(self.length)[1]))
            rows = [tuple(rng.randint(*s.small_bounds(ref(c))) for c in self.cols) for _ in range(n)]
            actions = rng.choices(self.effects, k=n)
            obj = {self.length: n, **make_rows(self.cols, rows)}
            for j, k in enumerate(self.targets):
                obj[k] = sum(dot((*r, 1), effect[j]) for r, effect in zip(rows, actions, strict=True))
            if valid(s, obj):
                yield obj
                k = rng.choice(self.targets)
                near = {**obj, k: obj[k] + rng.choice((-1, 1))}
                if valid(s, near):
                    yield near

    def evaluate(self, x):
        n = x[self.length]
        rows = [tuple(c.value(x, i) for c in self.cols) + (1,) for i in range(n)]
        goals = [
            x[k] - sum(dot(row, v) for row in rows)
            for k, v in zip(self.targets, self.effects[0], strict=True)
        ]
        scaled = [dot(v, goals) for v in self.inverse]
        if any(z % self.determinant for z in scaled):
            return ""
        steps = [dot(row, self.weight) for row in rows]
        lo = sum(min(z, 0) for z in steps)
        goals = [v // self.determinant - lo for v in scaled]
        if min(goals) < 0 or max(goals) > sum(map(abs, steps)):
            return ""
        # At most two square-root blocks of bitsets are live at once.
        block = isqrt(n) + 1
        checkpoint = {}
        reach = 1
        for i in reversed(range(n)):
            if i == n - 1 or (i + 1) % block == 0:
                checkpoint[i // block] = reach
            reach |= reach << abs(steps[i])
        if any(not (reach >> t & 1) for t in goals):
            return ""
        result = []
        for l in range(0, n, block):
            r = min(n, l + block)
            suffix = [0] * (r - l + 1)
            suffix[-1] = checkpoint.pop(l // block)
            for i in range(r - 1, l, -1):
                v = suffix[i + 1 - l]
                suffix[i - l] = v | (v << abs(steps[i]))
            for i in range(l, r):
                w = steps[i]
                for k in self.order:
                    mask = self.masks[k]
                    rest = [t - abs(w) * ((mask >> j & 1) ^ (w < 0)) for j, t in enumerate(goals)]
                    if all(t >= 0 and (suffix[i + 1 - l] >> t & 1) for t in rest):
                        goals = rest
                        result.append(self.letters[k])
                        break
        return "".join(result)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        spans = [(c.minimum, c.maximum) for c in self.cols] + [(1, 1)]
        weight = max(
            abs(sum(op(a * x, b * x) for (a, b), x in zip(spans, self.weight, strict=True)))
            for op in (min, max)
        )
        w = n * weight
        limit = max(max(abs(s.fields[k][side]) for side in ("min", "max")) for k in self.targets)
        magnitude = tuple(max(abs(a), abs(b)) for a, b in spans)
        limit += n * max(dot(tuple(map(abs, row)), magnitude) for row in self.effects[0])
        if (
            w >= 1 << 30
            or dot(tuple(map(abs, self.weight)), magnitude) >= 1 << 61
            or 8 * (2 * isqrt(n) + 9) * ((w // 2) // 64 + 1) >= 1 << 28
            or n >= 1 << 29
            or abs(self.determinant) >= 1 << 60
            or limit * (1 + max(sum(map(abs, v)) for v in self.inverse)) + w >= 1 << 61
        ):
            return
        words = (w // 2) // 64 + 1
        cells = (2 * isqrt(n) + 9) * words
        yield Plan(
            "subset-witness",
            "O(N W / 64) time, O(sqrt(N) W / 64) words",
            n * (8 * words + 50),
            cells,
            65536 + s.input_bytes() + 8 * cells + 16 * n,
            "uint64",
            (
                "bijective affine cube",
                "fixed action precedence",
            ),
        )

    def cpp(self, plan):
        d = len(self.targets)
        terms = [f"(long long){c.cpp()}" for c in self.cols] + ["1"]
        initial = ", ".join("x." + k for k in self.targets)
        offset = "".join(f"offset[{j}]-={linear_cpp(v, terms)};" for j, v in enumerate(self.effects[0]))
        projected = ", ".join(linear_cpp(v, [f"offset[{i}]" for i in range(d)]) for v in self.inverse)
        actions = ", ".join(
            "{" + cpp_char(self.letters[k]) + ", " + str(self.masks[k]) + "}" for k in self.order
        )
        return f"""#include <boost/dynamic_bitset.hpp>
        Answer solve(const Input& x){{
            int n=x.{self.length};
            constexpr int dim={d};
            constexpr pair<char,int> actions[]={{ {actions} }};
            // 基準の操作との差を取り、各軸で同じ重みを選ぶ部分和に変換する。
            array<long long,dim> offset={{{initial}}};
            vector<int> step(n);
            int low=0, total=0;
            for(int i=0;i<n;++i){{
                {offset}
                step[i]={linear_cpp(self.weight, terms)};
                low+=min(0,step[i]);
                total+=abs(step[i]);
            }}
            array<long long,dim> goal={{{projected}}};
            constexpr long long det={self.determinant}LL;
            int flip=0, limit=0;
            for(int j=0;j<dim;++j){{
                auto& t=goal[j];
                if(t%det!=0)return {{}};
                t=t/det-low;
                if(t<0 || t>total)return {{}};
                if(2*t>total){{t=total-t;flip|=1<<j;}}
                limit=max(limit,(int)t);
            }}
            // 区間の右端だけに接尾辞の到達集合を保存する。
            using Bits=boost::dynamic_bitset<uint64_t>;
            int block=max(1,(int)ceil(sqrt(n)));
            vector<Bits> checkpoint((n+block-1)/block);
            Bits reach(limit+1);reach.set(0);
            for(int i=n-1;i>=0;--i){{
                if(i==n-1 || (i+1)%block==0)checkpoint[i/block]=reach;
                reach|=reach<<abs(step[i]);
            }}
            for(auto t:goal)if(!reach[t])return {{}};
            // 必要な区間を再計算し、残りの目標を満たせる最初の操作を選ぶ。
            string answer;
            for(int l=0;l<n;l+=block){{
                int r=min(n,l+block);
                vector<Bits> tail(r-l+1);
                tail.back()=std::move(checkpoint[l/block]);
                for(int i=r-1;i>l;--i){{
                    auto& bits=tail[i-l];
                    bits=tail[i-l+1];
                    bits|=bits<<abs(step[i]);
                }}
                for(int i=l;i<r;++i){{
                    for(auto [letter,mask]:actions){{
                        auto rest=goal;
                        bool ok=true;
                        for(int j=0;j<dim;++j){{
                            if((((mask^flip)>>j)&1) != (step[i]<0))rest[j]-=abs(step[i]);
                            if(rest[j]<0 || !tail[i-l+1][rest[j]])ok=false;
                        }}
                        if(ok){{goal=rest;answer+=letter;break;}}
                    }}
                }}
            }}
            return answer;
        }}"""


def infer_words(s, oracle, seed, log):
    cols = columns(s)
    if not 1 <= len(cols) <= 2:
        return []
    n = next(iter(s.lengths))
    targets = tuple(k for k, v in s.fields.items() if k != n and v["type"] in ("int", "int64"))
    d = len(targets)
    if (
        d not in (1, 2)
        or len(s.fields) != 1 + len({c.array for c in cols}) + d
        or s.fields[n]["min"] < 1
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(n)[1] < 2
        or any(s.fields[c.array].get("offset") for c in cols)
    ):
        return []
    rng = Random(seed)
    bounds = [s.small_bounds(ref(c)) for c in cols]

    def instance(rows, t):
        return {n: len(rows), **make_rows(cols, rows), **dict(zip(targets, t, strict=True))}

    # Query singleton outputs at signed coordinate projections. A letter
    # identifies an entire action, including its effect on the other axes.
    seen = {}
    for row in product(*(range(max(1, l), min(3, h) + 1) for l, h in bounds)):
        coordinates = sorted({0, *row, *(-v for v in row)})
        for t in product(coordinates, repeat=d):
            x = instance([row], t)
            if not valid(s, x):
                continue
            letter = oracle.ask(x)
            if letter:
                if len(letter) != 1 or not letter.isascii() or not letter.isprintable():
                    return []
                seen.setdefault(letter, []).append(((*row, 1), t))
                if len(seen) > 1 << d:
                    return []
    if len(seen) != 1 << d:
        return []
    letters = tuple(sorted(seen))
    effects = []
    for letter in letters:
        matrix = tuple(fit_integer(((r, t[j]) for r, t in seen[letter]), unique=True) for j in range(d))
        if None in matrix:
            return []
        effects.append(matrix)
    decomposition = factor(effects)
    if not decomposition:
        return []
    base = ActionWords(n, cols, targets, letters, tuple(effects), *decomposition, ())
    if not list(base.plans(s)):
        return []

    def probe(rows, ids):
        t = tuple(
            sum(dot((*row, 1), effects[a][j]) for row, a in zip(rows, ids, strict=True)) for j in range(d)
        )
        return instance(rows, t)

    def probes():
        # A permutation of equal rows creates collisions between witnesses.
        # Also force positive, out-of-basis examples even on very sparse images.
        for a, b in product(range(len(letters)), repeat=2):
            if a < b:
                yield probe([(1,) * len(cols)] * 2, (a, b))
        for i in range(80):
            count = rng.randint(2, min(7, s.small_bounds(n)[1]))
            rows = [tuple(rng.randint(l, min(h, l + 18)) for l, h in bounds) for _ in range(count)]
            x = probe(rows, rng.choices(range(len(letters)), k=count))
            yield x
            if i % 2 == 0:
                yield {**x, targets[0]: x[targets[0]] + 1}

    # Independent residual targets always allow a face of the cube. Two
    # orders selecting the same vertex on every face are indistinguishable
    # for every input, even when their total orders differ.
    orders = {}
    faces = [
        {sum(1 << j for j, t in enumerate(v) if t) for v in product(*axes)}
        for axes in product(((0,), (1,), (0, 1)), repeat=d)
    ]
    for p in permutations(range(len(letters))):
        signature = tuple(next(k for k in p if base.masks[k] in face) for face in faces)
        orders.setdefault(signature, p)
    models = [replace(base, order=p) for p in orders.values()]
    return identify(s, oracle, models, (x for x in probes() if valid(s, x)), log)
