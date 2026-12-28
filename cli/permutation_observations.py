"""Measure predicates on permutations before the final sum erases their structure."""

import re
from dataclasses import asdict, dataclass
from itertools import combinations, pairwise, permutations
from math import factorial

from choice_source import Reader, ident, nodes, returned, text, unwrap
from continuations import check
from experiments import image_observer
from indexed import Plan
from series_product import prime, product_tree, uniform_product_plan
from tree_series import Rooted


def instrument(schema, fragment):
    r = Reader(schema, fragment)
    check(len(r.body) >= 3)
    acc = ident(unwrap(returned(r.body[-1])))
    outer = r.body[-2]
    loop = outer
    names = []
    while loop.type == "do_statement":
        body, condition = nodes(loop)
        check(body.type == "compound_statement")
        cond = re.sub(r"\s|std::", "", text(unwrap(condition)))
        found = re.fullmatch(r"next_permutation\((\w+)\.begin\(\),\1\.end\(\)\)", cond)
        check(found and found[1] not in names)
        names.append(found[1])
        if len(nodes(body)) != 1:
            break
        loop = nodes(body)[0]
    check(1 <= len(names) <= 2)
    # Observe the tuple itself, so the order of enumeration is immaterial.
    prefix = "std::string n2_perms;"
    trace = "auto n2_start=static_cast<long long>(" + acc + ");"
    for p in names:
        trace += f"""
        for(auto n2_digit:{p}){{
            if(n2_digit<0||n2_digit>12||n2_perms.size()>=524288)throw std::runtime_error("permutation domain");
            n2_perms+=char('A'+n2_digit);
        }}"""
    trace += f"""
    auto n2_delta=[&](){{
        auto d=static_cast<long long>({acc})-n2_start;
        n2_perms+=d==0?'0':d==1?'1':'!';
    }};
    struct N2Record{{decltype(n2_delta)& record;~N2Record(){{record();}}}} n2_guard{{n2_delta}};
    """
    buf = fragment.encode()
    for pos, code in (
        (outer.end_byte, "std::cout<<n2_perms<<char(10);"),
        (body.start_byte + 1, trace),
        (outer.start_byte, prefix),
    ):
        buf = buf[:pos] + code.encode() + buf[pos:]
    mod = None
    if schema.kind != "modular":
        # A runtime modulus is an input only to the accumulator reduction.
        for k, f in schema.fields.items():
            if f["type"] not in ("int", "int64") or f["min"] <= 1000:
                continue
            pattern = rf"\b{r.input}\s*\.\s*{k}\b"
            if len(re.findall(pattern, fragment)) == 1 and re.search(
                rf"\b{acc}\s*%=\s*" + pattern + r"\s*;", fragment
            ):
                check(mod is None)
                mod = k
        check(mod is not None)
    return buf.decode(), len(names), mod


def decode_permutations(lines, y, n, d, alphabet=None):
    check(len(lines) == 1 and 1 <= n <= 8)
    row = lines[0]
    width = n * d + 1
    arrangements = factorial(n)
    if alphabet is not None:
        from collections import Counter

        for v in Counter(alphabet).values():
            arrangements //= factorial(v)
    check(len(row) == width * arrangements**d and row.count("1") == y)
    out = {}
    for i in range(0, len(row), width):
        key = []
        for j in range(i, i + d * n, n):
            values = row[j : j + n]
            base = min(values)
            p = tuple(ord(c) - ord(base) for c in values)
            if alphabet is None:
                check(base in "AB" and sorted(p) == list(range(n)))
            else:
                p = tuple(ord(c) - ord("A") for c in values)
                check(sorted(p) == alphabet)
            key.append(p)
        k = tuple(key)
        check(k not in out and row[i + width - 1] in "01")
        out[k] = int(row[i + width - 1])
    return out


@image_observer("permutation_observations")
def observe(s, oracle, fragment, measure, log):
    if (
        s.function != "naive"
        or s.domain.cases
        or (s.shifted and not any(f.get("offset") == -1 for f in s.fields.values()))
        or s.kind not in ("modular", "int64", "int")
        or s.labels
        or s.missing is not None
    ):
        return []
    code, d, mod = instrument(s, fragment)
    n = next(iter(s.fields))
    check(s.fields[n]["type"] in ("int", "int64") and s.fields[n]["min"] >= 1)
    low, hi = s.small_bounds(n)
    check(1 <= low <= 2 and 4 <= hi <= 9 and s.fields[n]["max"] < 2**30)
    if mod is None:
        check(1024 < s.output["modulus"] < 2**31)
    raw = [k for k, f in s.fields.items() if f["type"] == "array" and f["element"]["type"] == "int"]
    slots = len(s.fields) == 3 and len(raw) == 1 and not s.domain.constraints and not s.shifted
    records = len(s.fields) == 4 and len(raw) == 1 and not s.shifted
    if slots:
        check(s.fields[next(iter(s.fields.keys() - {n, *raw}))]["type"] == "int")

    def decode(x, lines, y, query):
        table = decode_permutations(lines, y, x[n], d, sorted(x[raw[0]]) if slots or records else None)
        query.update({"tuples": len(table), "accepted": y})
        return table

    probe = measure(code, decode)
    if s.lengths:
        check(d == 1 and mod is None and s.lengths == {n})
        if records:
            model = record_counts(s, n, raw[0], probe, s.output["modulus"])
        elif slots:
            model = adjacency(s, n, probe, s.output["modulus"])
        elif s.shifted:
            model = rank_letters(s, n, probe, s.output["modulus"])
        else:
            model = structural(s, n, probe)
    else:
        model = statistic(s, n, d, mod, probe)
    log("permutation-increments", model=model.describe(), queries=len(probe.cache))
    return [model]


@dataclass(frozen=True)
class TreeOrder:
    tree: Rooted
    allowed: tuple
    mod: int

    def describe(self):
        return {"topology": "tree", "operator": "incident comparisons", **asdict(self)}

    def accept(self, x, p):
        near = [[] for _ in p]
        for a, b in x[self.tree.field]:
            a -= self.tree.base
            b -= self.tree.base
            near[a].append(p[b] < p[a])
            near[b].append(p[a] < p[b])
        return all(self.allowed[u + v] for row in near for u, v in combinations(row, 2))

    def evaluate(self, x):
        return sum(self.accept(x, p) for p in permutations(range(x[self.tree.size]))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.tree.size]["max"]
        if n >= self.mod or not prime(self.mod):
            return
        yield Plan(
            "tree-order-statistics", "O(N²)", 20 * n * n, 24 * n, s.input_bytes() + 328 * n + 65536, "modint"
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            {self.tree.traversal()}
            vector<Mint> fact(n+1,1),inv(n+1,1);
            for(int i=1;i<=n;++i)fact[i]=fact[i-1]*i;
            inv[n]=fact[n].inv();
            for(int i=n;i;--i)inv[i-1]=inv[i]*i;
            auto choose=[&](int a,int b){{return fact[a]*inv[b]*inv[a-b];}};
            // mask は既に見た隣接点が頂点より大きいか小さいかを記録する。
            static constexpr bool allow[]={{{",".join(map(str, self.allowed))}}};
            auto valid=[](int mask,int d){{
                return (!(mask&1)||allow[d])&&(!(mask&2)||allow[1+d]);
            }};
            using Counts=array<Mint,4>;
            vector<vector<Counts>> dp(n);
            for(int v:order|views::reverse){{
                auto& row=dp[v];
                row.resize(1);
                row[0][0]=1;
                for(int u:g[v])if(parent[u]==v){{
                    int a=row.size(),b=dp[u].size();
                    // 子の部分木から親より前に j 頂点を置く。子の順位について累積和を取る。
                    vector<array<Mint,2>> ways(b+1);
                    for(int j=0;j<b;++j)for(int m=0;m<4;++m){{
                        if(valid(m,0))ways[j+1][1]+=dp[u][j][m];
                        if(valid(m,1))ways[j][0]+=dp[u][j][m];
                    }}
                    for(int j=1;j<=b;++j)ways[j][1]+=ways[j-1][1];
                    for(int j=b;j>0;--j)ways[j-1][0]+=ways[j][0];
                    vector<Counts> next(a+b);
                    for(int i=0;i<a;++i)for(int j=0;j<=b;++j){{
                        // 親より前と後で独立に二つの順序を混ぜる。
                        Mint mix=choose(i+j,i)*choose(a+b-i-j-1,b-j);
                        for(int d=0;d<2;++d){{
                            auto w=mix*ways[j][d];
                            for(int m=0;m<4;++m)if(valid(m,d))next[i+j][m|1<<d]+=row[i][m]*w;
                        }}
                    }}
                    row.swap(next);
                    vector<Counts>().swap(dp[u]);
                }}
            }}
            Mint ans=0;
            for(auto row:dp[0])for(auto w:row)ans+=w;
            return ans.val();
        }}"""


def structural(s, n, probe):
    mod = s.output["modulus"]
    if len(s.fields) == 2 and not s.domain.constraints:
        (k,) = s.fields.keys() - {n}
        f = s.fields[k]
        check(f["type"] == "tree" and f["vertices"] == n)
        tree = Rooted(n, k, f["base"], False)
        labels = {}
        for (p,), y in probe(tree.plant([0, 0])).items():
            r = p[0]
            check(labels.setdefault(r, y) == y)
        model = TreeOrder(tree, tuple(labels[i] for i in range(3)), mod)
        for parents in ([0], [0, 1, 2], [0, 0, 0]):
            x = tree.plant(parents)
            check(all(model.accept(x, p) == y for (p,), y in probe(x).items()))
        return model
    return assignments(s, n, probe, mod)


@dataclass(frozen=True)
class RookTable:
    n: str
    axes: tuple
    allowed: tuple
    mod: int

    def describe(self):
        return {"topology": "permutation", "operator": "allowed cells", **asdict(self)}

    def signature(self, x, p):
        return [
            sum((v == x[name][i] - base) << j for j, (name, base) in enumerate(self.axes))
            for i, v in enumerate(p)
        ]

    def evaluate(self, x):
        return (
            sum(all(self.allowed[t] for t in self.signature(x, p)) for p in permutations(range(x[self.n])))
            % self.mod
        )

    def bounded_evaluate(self, x):
        if x[self.n] <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if 2 * n >= self.mod or not prime(self.mod):
            return
        yield Plan("rook-components", "O(N²)", 8 * n * n, 16 * n, s.input_bytes() + 128 * n + 65536, "modint")

    def cpp(self, plan):
        (a, i), (b, j) = self.axes
        flags = [int(v != self.allowed[0]) for v in self.allowed]
        result = (
            """Mint answer=0;
        for(int k=0;k<=n;++k)answer+=dp[k]*fac[n-k]*(k%2?-1:1);
        return answer.val();"""
            if self.allowed[0]
            else "return dp[n].val();"
        )
        return f"""
        #include <atcoder/modint>
        #include <atcoder/dsu>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            // 行と値を頂点とする二部グラフを作る。各頂点の次数は高々 2。
            atcoder::dsu dsu(2*n);
            vector<int> degree(2*n);
            auto add=[&](int i,int v){{dsu.merge(i,n+v);++degree[i];++degree[n+v];}};
            for(int i=0;i<n;++i){{
                int a=x.{a}[i]-{i},b=x.{b}[i]-{j};
                if(a==b){{if({flags[3]})add(i,a);}}
                else{{if({flags[1]})add(i,a);if({flags[2]})add(i,b);}}
            }}
            vector<Mint> fac(2*n+1,1),inv(2*n+1,1);
            for(int i=1;i<=2*n;++i)fac[i]=fac[i-1]*i;
            inv.back()=fac.back().inv();
            for(int i=2*n;i>0;--i)inv[i-1]=inv[i]*i;
            auto choose=[&](int a,int b){{return fac[a]*inv[b]*inv[a-b];}};
            // 道では隣り合わない辺を選ぶ。閉路では端を結ぶ辺を選ぶ場合を加える。
            vector<Mint> dp(n+1);
            dp[0]=1;
            int degree_sum=0;
            for(auto& group:dsu.groups()){{
                int size=group.size();
                if(size==1)continue;
                bool cycle=all_of(group.begin(),group.end(),[&](int v){{return degree[v]==2;}});
                for(int i=degree_sum;i>=0;--i)for(int k=1;k<=size/2;++k){{
                    Mint ways=choose(size-k,k);
                    if(cycle)ways+=choose(size-k-1,k-1);
                    dp[i+k]+=dp[i]*ways;
                }}
                degree_sum+=size/2;
            }}
            // {"禁止された対応を固定し、残りの並べ方を包除原理で数える。" if self.allowed[0] else "すべての行が異なる値に対応する場合を数える。"}
            {result}
        }}"""


def assignments(s, n, probe, mod):
    if len(s.fields) == 2:
        return projections(s, n, probe, mod)
    check(
        len(s.fields) == 3
        and len(s.domain.constraints) == 2
        and all(c["kind"] == "permutation" for c in s.domain.constraints)
    )
    axes = tuple((c["array"], c["base"]) for c in s.domain.constraints)
    check({k for k, _ in axes} == s.fields.keys() - {n} and all(s.fields[k]["length"] == n for k, _ in axes))
    model = RookTable(n, axes, (), mod)
    rows = []
    live = set()
    for left, right in [
        ([1, 2, 0, 3], [1, 2, 0, 3]),
        ([1, 3, 0, 2], [2, 3, 0, 1]),
        ([0, 2, 3, 1], [3, 1, 2, 0]),
    ]:
        x = {n: 4}
        for (name, base), data in zip(axes, (left, right), strict=True):
            x[name] = [v + base for v in data]
        for (p,), y in probe(x).items():
            row = model.signature(x, p)
            rows.append((row, y))
            if y:
                live.update(row)
    check(live and len(live) < 4 and all(all(t in live for t in row) == y for row, y in rows))
    return RookTable(n, axes, tuple(i in live for i in range(4)), mod)


@dataclass(frozen=True)
class RecordWeights:
    n: str
    field: str
    wild: int
    reverse: bool
    complement: bool
    from_right: bool
    factor: int
    mod: int

    def describe(self):
        return {"topology": "permutation", "operator": "weighted records", **asdict(self)}

    def orient(self, data):
        n = len(data)
        a = [n + 1 - y if self.complement and y != self.wild else y for y in data]
        if self.reverse:
            a.reverse()
        return a

    def weight(self, data):
        a = self.orient(data)
        if a.pop() != len(data):
            return 0
        if self.from_right:
            a.reverse()
        best = 0
        w = 1
        for v in a:
            if v > best:
                w *= self.factor
                best = v
        return w

    def evaluate(self, x):
        # Integrate over still-unfixed output entries.
        f = self.orient(x[self.field])
        n = len(f)
        if f.pop() not in (self.wild, n):
            return 0
        if self.from_right:
            f.reverse()
        known = {v for v in f if v != self.wild}
        if not known <= set(range(1, n)) or len(known) + f.count(self.wild) != len(f):
            return 0
        row = {len(f): 1}
        for v in reversed(range(1, n)):
            dest = {}
            for prev, t in row.items():
                if v in known:
                    choices = [(f.index(v), 1)]
                else:
                    choices = [(i, 1) for i in range(prev) if f[i] == self.wild]
                    choices.append((prev, v - len([q for q in known if q <= v]) - len(choices)))
                for i, w in choices:
                    j = min(i, prev)
                    dest[j] = dest.get(j, 0) + w * t * (self.factor if i < prev else 1)
            row = dest
        return sum(row.values()) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 30:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        yield Plan("record-frontier", "O(N²)", 7 * n * n, 6 * n, 48 * n + s.input_bytes() + 65536, "modint")

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.field};
            int n=x.{self.n};
            constexpr int wild={self.wild},factor={self.factor};
            {"for(auto& v:a)if(v!=wild)v=n+1-v;" if self.complement else ""}
            {"reverse(a.begin(),a.end());" if self.reverse else ""}
            if(a.back()!=wild&&a.back()!=n)return 0;
            a.pop_back();
            --n;
            {"reverse(a.begin(),a.end());" if self.from_right else ""}
            vector<int> pos(n+1,-1),empty(n+1);
            for(int i=0;i<n;++i){{
                empty[i+1]=empty[i]+(a[i]==wild);
                if(a[i]==wild)continue;
                if(a[i]<1||a[i]>n||pos[a[i]]!=-1)return 0;
                pos[a[i]]=i;
            }}
            // 大きい値から位置を決め、これまでの最左位置より左に置くときだけ倍率を掛ける。
            int remain=empty[n];
            vector<Mint> dp(n+1),next(n+1);
            dp[n]=1;
            for(int v=n;v>0;--v){{
                fill(next.begin(),next.end(),0);
                if(pos[v]!=-1){{
                    int i=pos[v];
                    for(int j=0;j<=n;++j)next[min(i,j)]+=dp[j]*(i<j?factor:1);
                }}else{{
                    // 最左位置より前の空欄はすべて未使用。右側は残りの個数だけで扱える。
                    Mint suffix=0;
                    for(int j=n;j>=0;--j){{
                        if(j<n&&a[j]==wild)next[j]+=suffix*factor;
                        if(remain>empty[j])next[j]+=dp[j]*(remain-empty[j]);
                        suffix+=dp[j];
                    }}
                    --remain;
                }}
                dp.swap(next);
            }}
            return dp[0].val();
        }}"""


def projections(s, n, probe, mod):
    from collections import Counter
    from itertools import product

    (a,) = s.fields.keys() - {n}
    check(s.domain.constraints == [{"kind": "bound", "left": a + "[*]", "right": n}])
    check(s.fields[a]["type"] == "array" and s.fields[a]["element"]["type"] == "int")
    wild, end = s.small_bounds(a + "[$i]")
    check(wild == s.fields[a]["element"]["min"] and wild in (-1, 0) and end >= 4 and s.fields[n]["min"] >= 2)
    choices = [
        RecordWeights(n, a, wild, *orient, ratio, mod)
        for orient in product((False, True), repeat=3)
        for ratio in range(2, 5)
    ]
    for m in range(3, min(5, s.small_bounds(n)[1]) + 1):
        # Project one output coordinate at a time, keeping the input permutation
        # as a join key. Each tuple must be in precisely one fiber at each index.
        images = {key: [] for key in permutations(range(m))}
        for i in range(m):
            for j in range(1, m + 1):
                data = [wild] * m
                data[i] = j
                for (p,), hit in probe({n: m, a: data}).items():
                    if hit:
                        check(len(images[p]) == i)
                        images[p].append(j)
        counts = Counter(tuple(v) for v in images.values())
        check(all(sorted(key) == list(range(1, m + 1)) for key in counts))
        choices = [c for c in choices if all(c.weight(p) == counts[p] for p in permutations(range(1, m + 1)))]
        check(choices)
    check(len(choices) == 1)
    return choices[0]


@dataclass(frozen=True)
class InsertionScore:
    n: str
    k: str
    mod: int
    start: int
    low: bool
    moves: tuple

    def describe(self):
        return {"topology": "permutation", "operator": "insert extremum", **asdict(self)}

    def evaluate(self, x):
        dp = {self.start: 1}
        for size in range(1, x[self.n]):
            after = {}
            for t, v in dp.items():
                for c, w in zip(self.moves, (1, size - 1, 1), strict=True):
                    after[t + c] = (after.get(t + c, 0) + v * w) % self.mod
            dp = after
        return dp.get(x[self.k], 0)

    def bounded_evaluate(self, x):
        if x[self.n] <= 60:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        width = max(self.moves) - min(self.moves)
        yield from uniform_product_plan("insertion-product", self.mod, n - 1, width, s.input_bytes())

    def cpp(self, plan):
        a, b, c = self.moves
        lo = min(self.moves)
        hi = max(self.moves)
        leaf = f"""vector<Mint> f({hi - lo + 1});
            f[{a - lo}]+=1;
            f[{b - lo}]+=l;
            f[{c - lo}]+=1;"""
        return f"""
        #include <atcoder/convolution>
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            // 新しい{"最小" if self.low else "最大"}値の挿入位置を左端・内部・右端に分けて得点の分布を掛ける。
            {product_tree(leaf)}
            auto row=product(product,0,n-1);
            long long k=1LL*x.{self.k}-({self.start})-({lo})*(n-1);
            return k<0||k>=ssize(row)?0:row[k].val();
        }}"""


@dataclass(frozen=True)
class PairRanks:
    n: str
    k: str
    mod: int | str
    step: tuple

    def describe(self):
        return {"topology": "permutation", "operator": "rank comparisons", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        mod = self.mod if isinstance(self.mod, int) else x[self.mod]
        dp = {(0, 0, 0): 1}
        for i in range(1, n):
            out = {}
            for (p, q, t), v in dp.items():
                for a in range(i + 1):
                    for b in range(i + 1):
                        key = (a, b, t + self.step[2 * (p < a) + (q < b)])
                        out[key] = out.get(key, 0) + v
            dp = out
        return sum(v for (_, _, k), v in dp.items() if k == x[self.k]) % mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        size = n + 1
        yield Plan(
            "rank-rectangles",
            "O(N⁴)",
            4 * size**4,
            2 * size**3,
            s.input_bytes() + 8 * size**3 + 65536,
            "modint",
        )

    def cpp(self, plan):
        setup = (
            f"using Mint=atcoder::modint;Mint::set_mod(x.{self.mod});"
            if isinstance(self.mod, str)
            else f"using Mint=atcoder::static_modint<{self.mod}>;"
        )
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            {setup}
            int n=x.{self.n},k=x.{self.k};
            if(k<0||k>=n)return 0;
            bool flip=k>n-1-k;
            if(flip)k=n-1-k;
            constexpr int step[]={{{",".join(map(str, self.step))}}};
            vector<Mint> dp(k+1);
            dp[0]=1;
            for(int m=1;m<n;++m){{
                int w=m+1;
                vector<Mint> next(w*w*(k+1)),sum(w*w);
                for(int t=0;t<=min(k,m-1);++t){{
                    // 新しい末尾を挿入する順位で、直前の二つの順位を四つの長方形に分ける。
                    for(int i=0;i<m;++i)for(int j=0;j<m;++j)
                        sum[(i+1)*w+j+1]=sum[i*w+j+1]+sum[(i+1)*w+j]-sum[i*w+j]+dp[t*m*m+i*m+j];
                    for(int i=0;i<w;++i)for(int j=0;j<w;++j){{
                        Mint a=sum[i*w+j],b=sum[i*w+m],c=sum[m*w+j];
                        Mint ways[]={{sum.back()-b-c+a,c-a,b-a,a}};
                        for(int d=0;d<4;++d){{
                            int u=t+(step[d]^flip);
                            if(u<=k)next[u*w*w+i*w+j]+=ways[d];
                        }}
                    }}
                }}
                dp.swap(next);
            }}
            return accumulate(dp.begin()+k*n*n,dp.end(),Mint(0)).val();
        }}"""


def statistic(s, n, d, mod, probe):
    check(len(s.fields) == 2 + (mod is not None) and s.fields[n]["type"] == "int")
    (k,) = s.fields.keys() - {n, mod}
    check(s.fields[k]["type"] == "int")
    lo, hi = s.small_bounds(k)
    low, end = s.small_bounds(n)
    if s.domain.constraints:
        (bound,) = s.domain.constraints
        check(bound == {"kind": "bound", "left": k, "right": n, "coeff": [0, 1, -1, 1]})
    extra = {}
    if mod is not None:
        check(15000 < s.fields[mod]["min"] <= s.fields[mod]["max"] < 2**31)
        extra[mod] = s.small_bounds(mod)[0]
    else:
        check(s.output["modulus"] > 15000)

    def scores(m):
        found = {}
        for v in range(max(lo, 1 - m), min(hi, m - 1) + 1):
            for key, y in probe({n: m, k: v, **extra}).items():
                if y:
                    check(key not in found)
                    found[key] = v
        check(len(found) == factorial(m) ** d)
        return found

    if d == 2:
        if mod is None and not s.domain.constraints and lo >= 1:
            return pool_law(s, n, k, probe, s.output["modulus"])
        check(lo == 0 and hi >= 3 and s.fields[k]["min"] >= 0)
        step = [None] * 4
        for m in range(2, min(4, end) + 1):
            for (a, b), score in scores(m).items():
                signs = [2 * (a[i - 1] < a[i]) + (b[i - 1] < b[i]) for i in range(1, m)]
                if m == 2:
                    step[signs[0]] = score
                check(score == sum(step[i] for i in signs))
        return PairRanks(n, k, mod or s.output["modulus"], tuple(step))
    check(low == 1 and lo <= 0 <= hi and mod is None)
    prev = scores(1)
    start = next(iter(prev.values()))
    candidates = {True: {}, False: {}}
    for m in range(2, min(end, 5) + 1):
        table = scores(m)
        for (p,), value in table.items():
            for minimum, rules in list(candidates.items()):
                j = p.index(0 if minimum else m - 1)
                parent = tuple(v - minimum for i, v in enumerate(p) if i != j)
                delta = value - prev[(parent,)]
                pos = 0 if j == 0 else 2 if j == m - 1 else 1
                if rules.setdefault(pos, delta) != delta:
                    del candidates[minimum]
            check(candidates)
        prev = table
    check(len({tuple(r[i] for i in range(3)) for r in candidates.values()}) == 1)
    minimum, rules = next(iter(candidates.items()))
    return InsertionScore(n, k, s.output["modulus"], start, minimum, tuple(rules[i] for i in range(3)))


@dataclass(frozen=True)
class NeighborSlots:
    n: str
    array: str
    radius: str
    slope: int
    bias: int
    sign: int
    mod: int

    def describe(self):
        return {"topology": "permutation", "operator": "neighbor-slots", **asdict(self)}

    def accepts(self, x, p):
        return all(self.sign * (u - v) <= self.slope * x[self.radius] + self.bias for u, v in pairwise(p))

    def evaluate(self, x):
        return sum(self.accepts(x, p) for p in set(permutations(x[self.array]))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 7:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n < self.mod and prime(self.mod):
            yield Plan(
                "neighbor-slots",
                "O(N log N)",
                n * (20 + n.bit_length()),
                n,
                s.input_bytes() + 8 * n + 4096,
                "modint",
                ("one-sided neighboring bound", "indistinguishable repeated entries"),
            )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.array};
            sort(a.begin(),a.end());
            long long limit={self.slope}LL*x.{self.radius}+({self.bias});
            Mint ways=1,repeated=1;
            // 最大値を挿入できる隙間を数える。同じ値を区別した分は最後に割る。
            int l=0;
            for(int i=0,k=0;i<(int)a.size();++i){{
                while(1LL*a[i]-a[l]>limit)++l;
                ways*=i-l+1;
                k=(i&&a[i]==a[i-1])?k+1:1;
                repeated*=k;
            }}
            return (ways/repeated).val();
        }}"""


def adjacency(s, n, probe, mod):
    (a,) = [k for k, f in s.fields.items() if f["type"] == "array"]
    (r,) = s.fields.keys() - {n, a}
    lo, hi = s.small_bounds(a + "[$i]")
    u, v = s.small_bounds(r)
    check(
        s.fields[a]["element"]["type"] == "int"
        and s.fields[r]["type"] == "int"
        and s.fields[r]["min"] >= 0
        and lo <= 1
        and hi >= 10
        and u <= 1
        and v >= 4
        and s.small_bounds(n)[1] >= 5
        and prime(mod)
        and mod > s.fields[n]["max"]
    )
    # Recover a directional cutoff from allowed adjacent pairs. A constraint
    # on the other side is equivalent by reversing the permutation.
    candidates = [
        NeighborSlots(n, a, r, m, c, t, mod)
        for m in range(1, 4)
        for c in range(-2, 3)
        if m * s.fields[r]["min"] + c >= 0
        for t in (1, -1)
    ]
    for radius in (1, 2, 3, 4):
        for values in ([1, 2, 4, 7, 10], [1, 3, 6, 8, 9]):
            x = {n: len(values), a: values, r: radius}
            table = probe(x)
            candidates = [f for f in candidates if all(f.accepts(x, p) == bit for (p,), bit in table.items())]
            check(candidates)
    check(len(candidates) == 1)
    (model,) = candidates
    for values in ([1, 1], [1, 1, 3, 4], [5, 1, 5, 1, 2]):
        x = {n: len(values), a: list(values), r: 2}
        check(probe.oracle.ask(x) == model.evaluate(x))
    return model


# The insertion rank is one of the two extreme ranks or one of the
# interchangeable remaining ranks. Learn the letter it emits in each case.
LABELS = ("distance", "previous", "previous+1", "length", "1")


def labels(distance, previous, length):
    return (distance, previous, previous + 1, length, 1)


@dataclass(frozen=True)
class RankLetters:
    n: str
    array: str
    forward: bool
    low: bool
    rules: tuple
    mod: int

    def describe(self):
        return {
            "topology": "permutation",
            "operator": "rank-letters",
            **asdict(self),
            "emissions": [LABELS[i] for i in self.rules],
        }

    def evaluate(self, x):
        dp = {1: 1}
        prev = 0
        for m, d in enumerate(x[self.array][:: 1 if self.forward else -1], 1):
            nx = {}
            for j, v in dp.items():
                out = labels(j, prev, m)
                for q, (r, count) in enumerate(zip(self.rules, (1, 1, m - 1), strict=True)):
                    if count and out[r] == d:
                        k = 1 if not q else j + 1
                        nx[k] = (nx.get(k, 0) + count * v) % self.mod
            dp, prev = nx, d
        return sum(dp.values()) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 160:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n < 1 << 28:
            yield Plan(
                "rank-letters",
                "O(N log N)",
                n * (8 + 18 * n.bit_length()),
                6 * n,
                s.input_bytes() + 32 * n + 4096,
                "modint",
                ("one extremal position survives insertion", "single letter per inserted rank"),
            )

    def cpp(self, plan):
        # Store distance j at index m-j. Aging a position is then free.
        begin, end, bulk = self.rules

        def source(c):
            return "one" if c == 0 else f"(d=={LABELS[c]}?all:Mint(0))"

        def mul(c, w):
            return "0" if c == 0 else f"(d=={LABELS[c]}?{w}:0)"

        extra = ("1" if end == 0 else "0") + "+" + ("length-1" if bulk == 0 else "0")
        return f"""
        #include <atcoder/modint>
        #include <atcoder/lazysegtree>
        using Mint=atcoder::static_modint<{self.mod}>;
        Mint add(Mint a,Mint b){{return a+b;}}
        Mint zero(){{return 0;}}
        Mint multiply(Mint a,Mint b){{return a*b;}}
        Mint unit(){{return 1;}}
        Answer solve(const Input& x){{
            int n=x.{self.n};
            // 端からの距離を挿入時刻で表す。古い位置を一つずつずらす必要はない。
            atcoder::lazy_segtree<Mint,add,zero,Mint,multiply,multiply,unit> dp(n);
            dp.set(0,1);
            int previous=0;
            for(int length=1;length<n;++length){{
                int d=x.{self.array}[{"length-1" if self.forward else "n-1-length"}];
                if(d<1||d>length)return 0;
                int at=length-d;
                Mint all=dp.all_prod(),one=dp.get(at);
                // 順位ごとの通り数を、一括更新と指定された距離だけの更新に分ける。
                Mint fresh={source(begin)},times={mul(end, "1")}+{mul(bulk, "length-1")};
                dp.apply(0,length,times);
                dp.set(at,one*(times+({extra})));
                dp.set(length,fresh);
                previous=d;
            }}
            return dp.all_prod().val();
        }}"""


def rank_letters(s, n, probe, mod):
    from itertools import product

    check(len(s.fields) == 2)
    (a,) = s.fields.keys() - {n}
    f = s.fields[a]
    check(
        f.get("offset") == -1
        and f["type"] == "array"
        and f["element"]["type"] == "int"
        and f["element"]["min"] == 1
        and s.fields[n]["min"] == 2
        and 5 <= s.small_bounds(n)[1] <= 8
        and s.small_bounds(a + "[$i]")[0] == 1
        and s.small_bounds(a + "[$i]")[1] >= 5
        and (
            not s.domain.constraints
            or s.domain.constraints == [{"kind": "bound", "left": a + "[*]", "right": n}]
        )
    )
    # Invert the output partition. The union of the two orders has fewer
    # than twice (m-1)! words and detects any missing or duplicate images.
    prev = {(0,): ()}
    candidates = {
        (order, low): [set(range(len(LABELS))) for _ in range(3)]
        for order, low in product((False, True), repeat=2)
    }
    for m in range(2, 6):
        images = {}
        words = set(product(*(range(1, i + 1) for i in range(1, m))))
        for w in sorted(words | {w[::-1] for w in words}):
            for (p,), hit in probe({n: m, a: list(w)}).items():
                if hit:
                    check(p not in images)
                    images[p] = w
        check(len(images) == factorial(m))
        for (forward, low), rules in list(candidates.items()):
            for p, w in images.items():
                step = 1 if forward else -1
                row = p[::step]
                rank = row[-1]
                old = tuple(v - (v > rank) for v in row[:-1])[::step]
                history = prev[old][::step]
                out = w[::step]
                if out[:-1] != history or out[-1] > m - 1:
                    del candidates[forward, low]
                    break
                j = m - 1 - history_position(old[::step], low)
                visible = labels(j, history[-1] if history else 0, m - 1)
                r = min(2, rank if low else m - 1 - rank)
                rules[r].intersection_update(i for i, y in enumerate(visible) if y == out[-1])
                if not rules[r]:
                    del candidates[forward, low]
                    break
        check(candidates)
        prev = images
    check(len(candidates) == 1)
    (((forward, low), rules),) = candidates.items()
    check(all(len(c) == 1 for c in rules))
    return RankLetters(n, a, forward, low, tuple(min(c) for c in rules), mod)


def history_position(row, low):
    return row.index(0 if low else len(row) - 1)


@dataclass(frozen=True)
class RecordCounts:
    n: str
    field: str
    left: str
    right: str
    sign: int
    mod: int

    def describe(self):
        return {"topology": "multiset permutation", "operator": "two record counts", **asdict(self)}

    def accepts(self, x, p):
        def count(order):
            best = None
            total = 0
            for u in order:
                if best is None or self.sign * (u - best) > 0:
                    best = u
                    total += 1
            return total

        return count(p) == x[self.left] and count(reversed(p)) == x[self.right]

    def evaluate(self, x):
        return sum(self.accepts(x, p) for p in set(permutations(x[self.field]))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n < self.mod and prime(self.mod):
            yield Plan(
                "record-gaps",
                "O(N³)",
                8 * n * (n + 1) * (2 * n + 1) // 6 + 12 * n * n,
                2 * (n + 1) ** 2,
                12 * (n + 1) ** 2 + s.input_bytes() + 65536,
                "modint",
                ("strict records", "equal letters indistinguishable"),
            )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            auto a=x.{self.field};
            sort(a.begin(),a.end(),{"greater" if self.sign > 0 else "less"}<>());
            int n=x.{self.n},l=x.{self.left},r=x.{self.right};
            if(l+r>n+1)return 0;
            vector choose(n+1,vector<Mint>(n+1));
            for(int i=0;i<=n;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
            }}
            vector dp(l+1,vector<Mint>(r+1));
            dp[1][1]=1;
            // 同じ値を挿入すると、両端の空き場所だけが極値の更新回数に影響する。
            for(int i=0,j;i<n;i=j){{
                j=i+1;
                while(j<n&&a[j]==a[i])++j;
                if(!i)continue;
                Mint inside=i>1?choose[j-2][i-2]:Mint(0);
                Mint one=choose[j-2][i-1];
                Mint both=j-i>=2?choose[j-2][i]:Mint(0);
                for(int u=min(i+1,l);u>0;--u)for(int v=min(i+1,r);v>0;--v)
                    dp[u][v]=inside*dp[u][v]+one*(dp[u-1][v]+dp[u][v-1])+both*dp[u-1][v-1];
            }}
            return dp[l][r].val();
        }}"""


def record_counts(s, n, a, probe, mod):
    left, right = sorted(s.fields.keys() - {a, n})
    check(
        s.fields[n]["min"] == s.small_bounds(n)[0] == 1
        and 5 <= s.small_bounds(n)[1] <= 8
        and s.fields[a]["length"] == n
        and not s.fields[a].get("offset")
        and len(s.domain.constraints) == 3
    )
    for key in (a + "[*]", left, right):
        check({"kind": "bound", "left": key, "right": n} in s.domain.constraints)
    for key in (left, right):
        check(
            s.fields[key]["type"] == "int"
            and s.fields[key]["min"] == s.small_bounds(key)[0] == 1
            and s.small_bounds(key)[1] >= 4
        )
    low, high = s.small_bounds(a + "[$i]")
    check(low == 1 and high >= 4)
    models = [
        RecordCounts(n, a, l, r, sign, mod) for l, r in ((left, right), (right, left)) for sign in (-1, 1)
    ]
    for seq in ([1, 1, 2, 3], [1, 2, 3, 3], [1, 2, 2, 3, 4], [1, 1, 1, 1], [2, 2, 2, 1, 1]):
        for l, r in ((1, 2), (2, 1), (2, 2), (1, 3), (3, 2), (1, 1)):
            x = {n: len(seq), a: list(seq), left: l, right: r}
            table = probe(x)
            models = [m for m in models if all(m.accepts(x, p) == y for (p,), y in table.items())]
            check(models)
    (model,) = models
    return model


@dataclass(frozen=True)
class CommonPool:
    """Two bijections drawing from nested sets released at a constant rate."""

    n: str
    parameter: str
    scale: int
    intercept: int
    reverse: bool
    comparison: str
    mod: int

    def describe(self):
        return {"topology": "permutation", "operator": "common available labels", **asdict(self)}

    def evaluate(self, x):
        # Use the same transition rule even during the shrinking final
        # segment. The generated code instead sums its completions at once.
        n = x[self.n]
        h = cap = min(n, self.scale * x[self.parameter] + self.intercept)
        dp = {h: 1}
        for i in range(n):
            release = int(i + cap < n)
            out = {}
            for j, v in dp.items():
                same = j if self.comparison != "different" else 0
                choices = [(j - 1, same)]
                if self.comparison != "equal":
                    choices.extend(((j - 2, j * (j - 1)), (j - 1, 2 * j * (h - j)), (j, (h - j) ** 2)))
                for t, m in choices:
                    if m:
                        z = t + release
                        out[z] = (out.get(z, 0) + m * v) % self.mod
            h += release - 1
            dp = out
        return dp.get(0, 0)

    def bounded_evaluate(self, x):
        if x[self.n] <= 144:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        z = s.fields[self.parameter]
        h = min(n, self.scale * z["max"] + self.intercept)
        if not 1 <= self.scale * z["min"] + self.intercept <= h or h >= self.mod:
            return
        if self.comparison != "different":
            yield Plan("pool-powers", "O(M + log N)", 5 * h + 8 * n.bit_length(), 5, 65536, "modint")
            return
        width = 1 << (2 * h + 2).bit_length()
        if (self.mod - 1) % width or not prime(self.mod):
            return
        b = h.bit_length()
        work = 6 * h * b * b + 2 * n.bit_length() * width * b + 5 * width + 16 * h
        cells = 40 * width + 48 * h
        yield Plan(
            "pool-resolvent",
            "O(M log M (log M + log N))",
            work,
            cells,
            4 * cells + 65536,
            "modint",
            (
                "a shared initial pool has affine size and admits one new label per step",
                "the two choices must be different at every rank",
            ),
        )

    def cpp(self, plan):
        from series_product import matrix_product, rational_halving

        setup = f"""
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n},h=min<long long>(n,{self.scale}LL*x.{self.parameter}+({self.intercept}));
            int k=n-h;
        """
        if self.comparison != "different":
            return f"""
            #include <atcoder/modint>
            Answer solve(const Input& x){{
                {setup}
                // 候補数が一定の区間と、残った値の並べ方を掛け合わせる。
                Mint v=Mint(h).pow(k);
                for(int i=2;i<=h;++i)v*=i;
                return v.pow({2 if self.comparison == "free" else 1}).val();
            }}"""
        leaf = """
        // 共通する候補が i 個のとき、一つずつ選んだ後の個数は i-1、i、i+1 のいずれか。
        int i=h-l;
        Mint down=Mint(i)*(i-1),flat=Mint(2)*i*(h-i);
        Mint prev_up=Mint(h-i+1)*(h-i+1);
        a[0][0]={1,-flat};
        a[0][1]={0,0,-prev_up*down};
        a[1][0]={1};
        a[2][0]={tail[i]};
        a[2][2]={0,down};
        """
        return f"""
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            {setup}
            using Poly=vector<Mint>;
            Poly fac(h+1,1),inv(h+1,1);
            for(int i=1;i<=h;++i)fac[i]=fac[i-1]*i;
            inv[h]=fac[h].inv();
            for(int i=h;i;--i)inv[i-1]=inv[i]*i;
            // 値が補充されなくなった後は、同じ位置で一致する値の個数で包除する。
            Poly row(h+1);
            for(int i=0;i<=h;++i)row[i]=(i%2?-fac[h-i]:fac[h-i])*inv[i];
            auto tail=atcoder::convolution(row,inv);
            for(int i=0;i<=h;++i)tail[i]*=fac[i]*fac[h];
            if(!k)return tail[h].val();
            // 三重対角の遷移から、行列式と末尾の重みを含む分子を同時に計算する。
            {matrix_product(leaf, 3, "h")}
            auto p=move(a[2][0]),q=move(a[0][0]);
            {rational_halving()}
            return (p[0]/q[0]).val();
        }}"""


def pool_law(s, n, k, probe, mod):
    """Read a displacement threshold and an equality condition before aggregating."""
    low, high = s.small_bounds(k)
    start, end = s.small_bounds(n)
    check(start <= 3 and end >= 5 and 0 <= low <= high - 2 and high <= 100 and mod > 15000)
    conditions = {
        (reverse, comparison) for reverse in (False, True) for comparison in ("free", "equal", "different")
    }
    observed = []
    for size in (4, 5):
        for v in range(low, min(high, low + 3) + 1):
            packed = {}
            for (p, q), hit in probe({n: size, k: v}).items():
                agree = [a == b for a, b in zip(p, q, strict=True)]
                key = (
                    max(max(a, b) - i for i, (a, b) in enumerate(zip(p, q, strict=True))),
                    max(i - min(a, b) for i, (a, b) in enumerate(zip(p, q, strict=True))),
                    any(agree),
                    all(agree),
                )
                check(packed.setdefault(key, hit) == hit)
            observed.append((size, v, packed))
    models = []
    for rev, comp in sorted(conditions):
        exact = {}
        for size, v, table in observed:
            if not any(table.values()):
                continue
            w = max(row[rev] for row, b in table.items() if b)
            if w < size - 1:
                exact[v] = w + 1
        if len(exact) < 2:
            continue
        (x, a), (y, b) = sorted(exact.items())[:2]
        step, rem = divmod(b - a, y - x)
        if rem or step < 1:
            continue
        intercept = a - x * step

        def predicts(row, v, rev=rev, comp=comp, step=step, intercept=intercept):
            return row[rev] < step * v + intercept and (
                comp == "free" or (row[3] if comp == "equal" else not row[2])
            )

        if all(hit == predicts(row, v) for _, v, table in observed for row, hit in table.items()):
            models.append(CommonPool(n, k, step, intercept, rev, comp, mod))
    check(len(models) == 1)
    return models[0]
