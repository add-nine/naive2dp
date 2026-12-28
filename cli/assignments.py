"""Existential constraints on a hidden permutation. No witness enters the input stream."""

from dataclasses import dataclass
from functools import cache

from contract import require


@dataclass(frozen=True)
class Relation:
    size: str
    array: str
    left: str
    right: str
    value: str
    op: str

    def components(self, x):
        # Each equation determines either endpoint given the other. Enumerating
        # one root value therefore enumerates the whole connected component.
        n = x[self.size]
        graph = [[] for _ in range(n)]
        for row in x[self.array]:
            a, b, c = row[self.left] - 1, row[self.right] - 1, row[self.value]
            if not (0 <= a < n and 0 <= b < n):
                return None
            graph[a].append((b, c))
            graph[b].append((a, -c if self.op == "-" else c))
        groups = []
        visited = set()
        for root in range(n):
            if root in visited:
                continue
            options = []
            for first in range(1, n + 1):
                labels = {root: first}
                mask = 1 << (first - 1)
                queue = [root]
                for u in queue:
                    v0 = labels[u]
                    for v, c in graph[u]:
                        z = v0 - c if self.op == "-" else c - v0 if self.op == "+" else v0 ^ c
                        if v in labels:
                            if labels[v] != z:
                                break
                        elif not 1 <= z <= n or mask & (1 << (z - 1)):
                            break
                        else:
                            labels[v] = z
                            mask |= 1 << (z - 1)
                            queue.append(v)
                    else:
                        continue
                    break
                else:
                    options.append((mask, labels))
            if not options:
                return None
            visited.update(options[0][1])
            groups.append(options)
        return sorted(groups, key=len)

    def project(self, x, existence_only=False):
        """Union of the labels supported at each vertex over ALL exact covers."""
        n = x[self.size]
        groups = self.components(x)
        if groups is None:
            return None
        possible = [0] * n

        @cache
        def extend(i, used):
            if i == len(groups):
                return True
            ok = False
            for mask, labels in groups[i]:
                if used & mask or not extend(i + 1, used | mask):
                    continue
                if existence_only:
                    return True
                ok = True
                for v, z in labels.items():
                    possible[v] |= 1 << (z - 1)
            return ok

        ok = extend(0, 0)
        extend.cache_clear()
        return possible if ok else None

    def rows(self, schema, n, order, production):
        values = schema.fields[self.array]["element"]["fields"]

        def limits(key):
            spec = values[key]
            return (
                (spec["min"], spec["max"]) if production else schema.small_bounds(self.array + "[$i]." + key)
            )

        lo, hi = limits(self.value)
        a, b = limits(self.left)
        u, v = limits(self.right)
        for i, x in enumerate(order, 1):
            for j, y in enumerate(order, 1):
                if not (a <= i <= b and u <= j <= v):
                    continue
                z = x - y if self.op == "-" else x + y if self.op == "+" else x ^ y
                if lo <= z <= hi:
                    yield {self.left: i, self.right: j, self.value: z}


class Witness:
    def __init__(self, schema, rule):
        self.schema = schema
        self.relation = rel = Relation(**{key: rule[key] for key in Relation.__annotations__})
        self.unique = rule.get("distinct", False)
        require(rel.op in ("-", "+", "^"), "unsupported permutation equation")
        n = schema.fields.get(rel.size, {})
        require(
            n.get("type") in ("int", "int64") and 1 <= n["min"] <= n["max"] <= 18,
            "permutation witness needs 1..18 vertices",
        )
        spec = schema.fields.get(rel.array, {})
        require(
            spec.get("type") == "array" and spec["element"]["type"] == "record",
            "expected an array of triples",
        )
        self.count = spec["length"]
        require(
            self.count != rel.size and not spec.get("offset"), "use separate sizes for vertices and records"
        )
        fields = spec["element"]["fields"]
        require(
            len(fields) == 3
            and set(fields) == {rel.left, rel.right, rel.value}
            and all(v["type"] in ("int", "int64") for v in fields.values()),
            "use three different integer columns in the permutation equation",
        )
        require(
            sum(s.get("length") == self.count for s in schema.fields.values()) == 1
            and not any(
                col.get("length") == self.count
                or col.get("edges") == self.count
                or col.get("vertices") == self.count
                for col in schema.columns.values()
            )
            and self.count not in schema.derived,
            "record count must be independent",
        )
        require(schema.fields[self.count]["max"] <= 1000000, "too many permutation records")

    def legal(self, x):
        rel = self.relation
        rows = x[rel.array]
        if self.unique and len({(row[rel.left], row[rel.right]) for row in rows}) != len(rows):
            return False
        return rel.project(x, existence_only=True) is not None

    def construct(self, x, rng, trial, production):
        rel = self.relation
        n = x[rel.size]
        order = list(range(1, n + 1))
        if trial == 1:
            order.reverse()
        elif trial > 1:
            rng.shuffle(order)
        choices = list(rel.rows(self.schema, n, order, production))
        if trial > 1:
            rng.shuffle(choices)
        m = x[self.count]
        if self.unique or not choices:
            m = min(m, len(choices))
        low = self.schema.fields[self.count]["min"] if production else self.schema.small_bounds(self.count)[0]
        require(m >= low, "not enough feasible permutation records for the declared minimum")
        x[self.count] = m
        x[rel.array] = [choices[i % len(choices)].copy() for i in range(m)]


@dataclass(frozen=True)
class PairBlocks:
    """Complete a partially observed permutation of paired endpoints."""

    n: str
    array: str
    first: str
    second: str
    ordered: bool
    layouts: tuple

    def describe(self):
        from dataclasses import asdict

        return dict(topology="paired positions", operator="block concatenation", **asdict(self))

    def evaluate(self, x):
        n = x[self.n]
        positions = {}
        for i, row in enumerate(x[self.array]):
            for side, key in enumerate((self.first, self.second)):
                t = row[key]
                if t < 1:
                    continue
                if t in positions:
                    return False
                positions[t] = (i, side)

        def matches(a, b):
            for pos, other, side in ((a, b, 0), (b, a, 1)):
                if pos not in positions:
                    continue
                i, s = positions[pos]
                if self.ordered and s != side:
                    return False
                t = x[self.array][i][self.first if s else self.second]
                if t > 0 and t != other or other in positions and positions[other][0] != i:
                    return False
            return True

        @cache
        def solve(l):
            if l == n:
                return True
            for d in range(1, n - l + 1):
                for flip in self.layouts if d > 1 else (False,):
                    if all(
                        matches(2 * l + i + 1, 2 * l + (2 * d - i if flip else d + i + 1)) for i in range(d)
                    ) and solve(l + d):
                        return True
            return False

        return solve(0)

    def bounded_evaluate(self, x):
        if x[self.n] <= 40:
            return self.evaluate(x)

    def plans(self, s):
        from indexed import Plan

        n = s.fields[self.n]["max"]
        if n <= 1000:
            yield Plan(
                "paired-blocks",
                "O(N³)",
                3 * n**3 + 9 * n * n,
                6 * n,
                s.input_bytes() + 48 * n + 65536,
                assumptions=(
                    "all positions occur once",
                    "independent contiguous blocks",
                ),
            )

    def cpp(self, plan):
        layouts = ",".join("true" if f else "false" for f in self.layouts)
        loop = f"for(bool flip:{{{layouts}}})" if layouts else "if(d==1)"
        mate = "flip?l+2*d-1-i:l+d+i" if layouts else "l+1"
        order = "if(a>0 && b>0 && a>b)return false;" if self.ordered else ""
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n};
            // 各位置の持ち主と、その相手の位置を記録する。
            vector<int> owner(2*n+1,-1),other(2*n+1),side(2*n+1,-1);
            for(int i=0;i<n;++i){{
                int a=x.{self.array}[i].{self.first},b=x.{self.array}[i].{self.second};
                {order}
                for(int k=0;k<2;++k){{
                    if(a>0){{
                        if(owner[a]!=-1)return false;
                        owner[a]=i;
                        other[a]=b;
                        side[a]=k;
                    }}
                    swap(a,b);
                }}
            }}
            auto ok=[&](int a,int b){{
                {"if(side[a]==1 || side[b]==0)return false;" if self.ordered else ""}
                if(other[a]>0 && other[a]!=b)return false;
                if(other[b]>0 && other[b]!=a)return false;
                return owner[a]<0 || owner[b]<0 || owner[a]==owner[b];
            }};
            // 記録に矛盾しない区間を、確定済みの接頭辞の後ろに足す。
            vector<bool> dp(n+1);
            dp[0]=true;
            for(int p=0;p<n;++p)if(dp[p]){{
                int l=2*p+1;
                for(int d=1;p+d<=n;++d){{
                    {loop}{{
                        bool valid=true;
                        for(int i=0;i<d;++i)if(!ok(l+i,{mate})){{
                            valid=false;
                            break;
                        }}
                        if(valid)dp[p+d]=true;
                    }}
                }}
            }}
            return dp[n];
        }}"""


def infer_pairs(s, oracle, seed, log):
    from random import Random

    from identify import identify, valid_probe
    from state_summary import samples

    if len(s.fields) != 2 or len(s.lengths) != 1 or s.kind != "bool" or s.shifted:
        return []
    (n,) = s.lengths
    (key,) = s.fields.keys() - {n}
    f = s.fields[key]
    fields = f.get("element", {}).get("fields", {})
    if len(fields) != 2 or f.get("offset") or s.small_bounds(n)[0] != 1 or s.small_bounds(n)[1] < 3:
        return []
    for attr, col in fields.items():
        if col.get("min") not in (-1, 0) or col["type"] != "int":
            return []
        if {
            "kind": "bound",
            "left": f"{key}[*].{attr}",
            "right": n,
            "coeff": [0, 2, 0, 1],
        } not in s.domain.constraints:
            return []
        if col["min"] < 0 and not any(
            r["kind"] == "occurrence_cap"
            and r["array"] == key
            and r["member"] == attr
            and r["value"] == r["max"] == 0
            for r in s.domain.constraints
        ):
            return []
    a, b = fields

    def point(pairs):
        return {n: len(pairs), key: [{a: u, b: v} for u, v in pairs]}

    tests = [point([(1, 2)]), point([(2, 1)])]
    if not all(valid_probe(s, x) for x in tests):
        return []
    forward, backward = map(oracle.ask, tests)
    if not forward and not backward:
        return []
    if not forward:
        a, b = b, a

    def matchings(positions):
        if not positions:
            yield ()
            return
        for i in range(1, len(positions)):
            for suffix in matchings(positions[1:i] + positions[i + 1 :]):
                yield ((positions[0], positions[i]),) + suffix

    # Factor complete matchings at every prefix closed under taking mates.
    # Identify how the right half is ordered in indecomposable factors.
    layouts = None
    for width in (2, 3):
        found = set()
        for pairs in matchings(tuple(range(1, 2 * width + 1))):
            obj = point(pairs)
            if not valid_probe(s, obj):
                return []
            if not oracle.ask(obj):
                continue
            if any(all(v <= 2 * j for _, v in pairs[:j]) for j in range(1, width)):
                continue
            if [u for u, _ in pairs] != list(range(1, width + 1)):
                return []
            ends = [v for _, v in pairs]
            if ends == sorted(ends):
                found.add(False)
            elif ends == sorted(ends, reverse=True):
                found.add(True)
            else:
                return []
        if layouts is not None and layouts != found:
            return []
        layouts = found
    model = PairBlocks(n, key, a, b, not (forward and backward), tuple(sorted(layouts)))

    def probes():
        rng = Random(seed)
        for i in range(20):
            size = rng.randint(2, min(5, s.small_bounds(n)[1]))
            l = 0
            rows = []
            while l < size:
                d = rng.randint(1, size - l)
                flip = bool(layouts and rng.choice(sorted(layouts)))
                for j in range(d):
                    u, v = 2 * l + j + 1, 2 * l + (2 * d - j if flip else d + j + 1)
                    rows.append(
                        (
                            u if rng.randrange(2) else fields[a]["min"],
                            v if rng.randrange(2) else fields[b]["min"],
                        )
                    )
                l += d
            rng.shuffle(rows)
            x = point(rows)
            if valid_probe(s, x):
                yield x
        yield from samples(s, seed)

    return identify(s, oracle, [model], probes(), log)


@dataclass(frozen=True)
class EndInsertions:
    """Complete a prescribed subsequence by growing two ordered streams of missing ranks."""

    size: str
    length: str
    array: str
    base: int
    reverse: bool
    first: int
    left: int
    right: int
    mod: int

    def describe(self):
        from dataclasses import asdict

        return {"topology": "partial order", "operator": "weighted endpoint insertion", **asdict(self)}

    def evaluate(self, x):
        n = x[self.size]
        a = [v - self.base for v in x[self.array]]
        if self.reverse:
            a = [n - 1 - v for v in a]
        m = len(a)
        pos = {v: i for i, v in enumerate(a)}

        # Choose a gap for each unobserved rank. A later rank can only
        # extend a side, and must also clear all lower prescribed ranks.
        @cache
        def grow(t, l, r):
            if t == n:
                return 1
            if t in pos:
                j = pos[t]
                return grow(t + 1, min(l, j), min(r, m - 1 - j))
            return (
                self.left * sum(grow(t + 1, u, r) for u in range(l + 1))
                + self.right * sum(grow(t + 1, l, v) for v in range(r + 1))
            ) % self.mod

        if 0 in pos:
            return grow(1, pos[0], m - 1 - pos[0])
        return self.first * sum(grow(1, j, m - j) for j in range(m + 1)) % self.mod

    def bounded_evaluate(self, x):
        if x[self.size] <= 32:
            return self.evaluate(x)

    def plans(self, s):
        from indexed import Plan

        n = s.fields[self.size]["max"]
        m = min(n, s.fields[self.length]["max"])
        # A fixed rank only tightens the next insertion bound. The costly
        # scans occur exactly at the missing ranks.
        dim = min(m, 2 * (n + 2) // 3 - 1)
        cells = (m + 1) ** 2
        work = (n - dim + 1) * (dim + 1) ** 2
        if cells < 1 << 28:
            yield Plan(
                "end-insertions",
                "O(N + (N-M+1) M^2)",
                18 * work + 6 * n,
                2 * cells + n + m,
                s.input_bytes() + 12 * cells + 8 * n + 65536,
                "modint",
                (
                    "a missing rank extends either end of the previous ranks",
                    "the weight depends only on its direction or on starting the order",
                ),
            )

    def cpp(self, plan):
        v = f"x.{self.array}[i]-{self.base}"
        if self.reverse:
            v = f"n-1-({v})"
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.size},m=x.{self.length},s=m+1;
            vector<int> pos(n,-1);
            for(int i=0;i<m;++i)pos[{v}]=i;
            vector<Mint> dp(s*s),next(s*s),column(s);
            // 最初の値が未指定なら、前後の指定要素の個数で場合分けする。
            if(pos[0]<0){{
                for(int i=0;i<=m;++i)dp[i*s+m-i]={self.first};
            }}else dp[pos[0]*s+m-1-pos[0]]=1;
            int l=m,r=m;
            for(int t=1;t<n;++t){{
                if(pos[t]>=0){{
                    // 指定された位置の外側だけが、次の挿入先になる。
                    l=min(l,pos[t]);
                    r=min(r,m-1-pos[t]);
                    continue;
                }}
                fill(column.begin(),column.end(),0);
                for(int i=m;i>=0;--i){{
                    Mint row=0;
                    for(int j=m;j>=0;--j){{
                        // 片方の端だけを外側に移す遷移を、行と列の累積和でまとめる。
                        int k=i*s+j;
                        row+=dp[k];
                        column[j]+=dp[k];
                        next[k]=(i<=l?column[j]*{self.left}:Mint(0))+
                                (j<=r?row*{self.right}:Mint(0));
                    }}
                }}
                dp.swap(next);
            }}
            return accumulate(dp.begin(),dp.end(),Mint(0)).val();
        }}"""


def infer_insertions(s, oracle, seed, log):
    from random import Random

    from identify import identify
    from series_product import prime

    p = s.output.get("modulus", 0)
    if (
        s.kind != "modular"
        or s.domain.cases
        or s.missing is not None
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or not 3 < p < 1 << 31
        or not prime(p)
    ):
        return []
    arrays = [k for k, t in s.fields.items() if t["type"] == "array"]
    if len(arrays) != 1:
        return []
    a = arrays[0]
    f = s.fields[a]
    m = f["length"]
    (n,) = s.fields.keys() - {m, a}
    if f.keys() - {"type", "element", "length"} or f["element"]["type"] not in ("int", "int64"):
        return []
    base = f["element"]["min"]
    if base not in (0, 1):
        return []
    top = {"kind": "bound", "left": a + "[*]", "right": n}
    if base == 0:
        top["coeff"] = [0, 1, -1, 1]
    if (
        len(s.domain.constraints) != 3
        or top not in s.domain.constraints
        or {"kind": "distinct", "array": a} not in s.domain.constraints
        or {"kind": "bound", "left": m, "right": n} not in s.domain.constraints
    ):
        return []
    l, h = s.small_bounds(n)
    lo, hi = s.small_bounds(m)
    u, v = s.small_bounds(a + "[$i]")
    if l > 2 or lo != 1 or h < 5 or hi < 4 or h > 24 or u != base or v < base + 4:
        return []

    def point(size, order, rev=False):
        return {n: size, m: len(order), a: [base + (size - 1 - i if rev else i) for i in order]}

    models = []
    for rev in (False, True):
        # Omit the second rank. Sliding the first rank by one transfers
        # a single insertion gap from the right to the left.
        first = oracle.ask(point(2, [1], rev)) * pow(2, -1, p) % p
        x = oracle.ask(point(3, [0, 2], rev))
        y = oracle.ask(point(3, [2, 0], rev))
        left = (2 * y - x) * pow(3, -1, p) % p
        right = (2 * x - y) * pow(3, -1, p) % p
        if left or right:
            models.append(EndInsertions(n, m, a, base, rev, first, left, right, p))

    def probes():
        for t in range(5):
            a1 = [i for i in range(5) if i != t]
            yield point(5, a1)
            yield point(5, a1[1:] + a1[:1])
            yield point(5, a1[::2])
        rng = Random(seed)
        for i in range(24):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)
