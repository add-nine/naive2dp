"""Observe the family counted by a power-set loop, before summation hides its structure."""

import re
from dataclasses import asdict, dataclass

from choice_source import Reader, ident, nodes, part, returned, text, unwrap
from continuations import check
from experiments import image_observer
from indexed import Plan
from series_product import prime


def tracked(schema, fragment):
    r = Reader(schema, fragment)
    check(len(r.body) >= 3)
    acc = ident(unwrap(returned(r.body[-1])))
    loop = r.body[-2]
    check(loop.type == "for_statement")
    init, test, advance, body = nodes(loop)
    check(body.type == "compound_statement" and init.type == "declaration")
    decl = part(init, "declarator")
    check(text(part(decl, "value")) == "0")
    index = ident(part(decl, "declarator"))
    check(re.fullmatch(rf"(?:\+\+{index}|{index}\+\+)", re.sub(r"\s", "", text(advance))))
    check(ident(part(test, "left")) == index and text(part(test, "operator")) == "<")
    limit = unwrap(part(test, "right"))
    check(text(part(limit, "operator")) == "<<" and text(part(limit, "left")).lower().rstrip("ul") == "1")
    # Destruction also records a rejected mask when the body uses continue.
    # A missing index, early exit or unexpected increment invalidates the trace.
    start = """
    std::string n2_bits;
    """
    trace = f"""
        auto n2_before=static_cast<long long>({acc});
        auto n2_leave=[&]() {{
            const auto delta=static_cast<long long>({acc})-n2_before;
            if(n2_bits.size()>=524288||n2_bits.size()!=static_cast<size_t>({index})||delta<0||delta>1)
                throw std::runtime_error("unsupported mask enumeration");
            n2_bits.push_back(char('0'+delta));
        }};
        struct N2Trace {{decltype(n2_leave)& emit; ~N2Trace() noexcept(false){{emit();}}}} n2_watch{{n2_leave}};
    """
    end = """std::cout<<n2_bits<<char(10);"""
    buf = fragment.encode()
    for pos, code in ((loop.end_byte, end), (body.start_byte + 1, trace), (loop.start_byte, start)):
        buf = buf[:pos] + code.encode() + buf[pos:]
    mod = None
    if schema.kind != "modular" and not schema.domain.constraints:
        stack = list(r.body)
        while stack:
            node = stack.pop()
            if node.type == "field_expression" and text(part(node, "argument")) == r.input:
                name = r.field(node)
                parent = node.parent
                if (
                    parent.type == "binary_expression"
                    and text(part(parent, "operator")) == "%"
                    and part(parent, "right") == node
                    and parent.parent.type == "assignment_expression"
                    and text(part(parent.parent, "left")) == acc
                ):
                    check(mod is None)
                    mod = name
            stack.extend(nodes(node))
        check(
            mod is not None
            and len(re.findall(rf"\b{re.escape(r.input)}\s*\.\s*{re.escape(mod)}\b", fragment)) == 1
        )
    return buf.decode(), mod


def read_masks(lines, answer):
    check(len(lines) == 1)
    w = lines[0]
    check(len(w) > 1 and len(w).bit_count() == 1 and not set(w) - set("01") and w.count("1") == answer)
    return w.encode()


@dataclass(frozen=True)
class Extensions:
    n: str
    mod: int
    base: int
    shift: int

    def describe(self):
        return {"topology": "mask family", "operator": "extension counts", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        ways = total = 1
        for k in range(n + self.shift):
            forbidden = 0 if k < self.shift else pow(self.base, k - self.shift, self.mod)
            ways = ways * (pow(self.base, n, self.mod) - forbidden) * pow(k + 1, -1, self.mod) % self.mod
            total += ways
        return total % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] < 1000:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n + self.shift >= self.mod:
            return
        yield Plan("extension-counts", "O(N)", n * 12, n + 3, s.input_bytes() + 8 * n + 65536, "modint")

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            Mint universe=Mint({self.base}).pow(n),ways=1,total=1,blocked=1;
            vector<Mint> inv(n+{self.shift + 1});
            inv[1]=1;
            // 大きさ k の集合を 1 要素だけ拡張し、最後に選んだ要素の重複を除く。
            for(int k=0;k<n+{self.shift};++k){{
                int i=k+1;
                if(i>1)inv[i]=-inv[Mint::mod()%i]*(Mint::mod()/i);
                ways*=universe-(k<{self.shift}?Mint(0):blocked);
                ways*=inv[i];
                total+=ways;
                if(k>={self.shift})blocked*={self.base};
            }}
            return total.val();
        }}"""


def degrees(bits):
    n = len(bits).bit_length() - 1
    check(bits[0] == 49)
    result = {}
    for mask, flag in enumerate(bits):
        if flag != 49:
            continue
        accepted = 0
        for i in range(n):
            # Every deletion must lead to a counted set for the
            # double-counting argument to be applicable.
            hit = bits[mask ^ (1 << i)] == 49
            if mask >> i & 1:
                check(hit)
            else:
                accepted += hit
        k = mask.bit_count()
        check(result.setdefault(k, accepted) == accepted)
    return tuple(result[i] for i in range(len(result)))


def extensions(s, probe, log):
    (n,) = s.fields
    mod = s.output["modulus"]
    l, h = s.small_bounds(n)
    check(s.fields[n]["min"] >= 1 and 1 <= l <= 2 and h >= 4 and mod <= 2**31 - 1 and prime(mod))
    bases = None
    shift = None
    for i in range(l, min(4, h)):
        bits = probe({n: i})
        size = len(bits).bit_length() - 1
        d = degrees(bits)
        q = len(d) - 1 - i
        check(0 <= q <= 2 and (shift is None or shift == q))
        shift = q
        bases = [
            b
            for b in bases or range(2, 10)
            if b**i == size and all(v == size - (0 if k < q else b ** (k - q)) for k, v in enumerate(d))
        ]
        check(bases)
        log("mask-extensions", size=size, degree=d)
    check(len(bases) == 1)
    return [Extensions(n, mod, bases[0], shift)]


@image_observer("mask_observations")
def observe(s, oracle, fragment, measure, log):
    if (
        s.function != "naive"
        or s.domain.cases
        or s.shifted
        or (
            s.lengths
            and not (
                len(s.domain.constraints) == 1
                and s.domain.constraints[0]["kind"] == "permutation"
                and len(s.fields) == 2
                and s.kind == "modular"
            )
        )
        or (
            not s.lengths
            and any(f["type"] not in ("int", "int64") or f["min"] < 0 for f in s.fields.values())
        )
        or "<<" not in fragment
    ):
        return []
    if not (
        s.kind in ("int", "int64")
        and len(s.fields) == 1
        and not s.domain.constraints
        or s.kind == "modular"
        and len(s.fields) in (1, 2)
        and not s.domain.constraints
        or s.kind in ("int64", "int", "modular")
        and len(s.fields) == 2
        and len(s.domain.constraints) == 1
        or s.kind in ("int", "int64")
        and len(s.fields) == 2
        and not s.domain.constraints
    ):
        return []
    if s.lengths:
        return infer_deletions(s, oracle, fragment, measure, log)
    if len(s.fields) == 1 and s.kind in ("int", "int64"):
        return infer_cover(s, oracle, fragment, measure, log)
    code, mod = tracked(s, fragment)

    def decode(x, lines, y, query):
        bits = read_masks(lines, y)
        query.update({"masks": len(bits), "accepted": y})
        return bits

    probe = measure(code, decode)
    if mod is not None:
        (n,) = set(s.fields) - {mod}
        return graph_models(s, probe, n, mod, log)
    if len(s.fields) == 2 and not s.domain.constraints:
        return cyclic_observations(s, probe, log)
    if len(s.fields) == 2:
        return occupation_models(s, probe, log)
    (n,) = s.fields
    lo, hi = s.small_bounds(n)
    if lo >= 3 or (1 <= lo <= 2 and 5 <= hi <= 6 and len(probe({n: 3})) == 8):
        return graph_models(s, probe, n, s.output["modulus"], log)
    return extensions(s, probe, log)


@dataclass(frozen=True)
class LayeredGraphs:
    n: str
    modulus: str | int
    fan: str
    horizontal: bool
    terminal: str

    def describe(self):
        return {"topology": "mask family", "operator": "graph layers", **asdict(self)}

    def evaluate(self, x):
        # Small interpreter enumerates ordered compositions of n-1.
        from math import comb

        n = x[self.n]
        mod = x[self.modulus] if isinstance(self.modulus, str) else self.modulus
        free = n - 1 - int(self.terminal != "open")

        def visit(prev, rest):
            choices = {"any": (1 << prev) - 1, "one": prev, "all": 1, "odd": 1 << (prev - 1)}[self.fan]

            def links(k):
                exponent = k * (k - 1) // 2 if self.horizontal else 0
                return pow(choices, k, mod) * pow(2, exponent, mod) % mod

            result = int(self.terminal == "open" and rest == 0)
            if self.terminal == "far" or self.terminal == "unique" and not rest:
                result += links(rest + 1)
            for k in range(1, rest + 1):
                result += comb(rest, k) * links(k) * visit(k, rest - k)
            return result % mod

        return visit(1, free)

    def bounded_evaluate(self, x):
        if x[self.n] <= 14:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        cells = 3 * (n + 1) ** 2
        yield Plan(
            "graph-widths", "O(N^3)", n**3 * 2 + 20 * n * n, cells, 4 * cells + 1024 * n + 65536, "modint"
        )

    def cpp(self, plan):
        setup = (
            f"using Mint=atcoder::modint;Mint::set_mod(x.{self.modulus});"
            if isinstance(self.modulus, str)
            else f"using Mint=atcoder::static_modint<{self.modulus}>;"
        )
        fan = {"any": "Mint(2).pow(i)-1", "one": "i", "all": "1", "odd": "Mint(2).pow(i-1)"}[self.fan]
        terminal = {
            "open": "if(!rem)ans+=ways;",
            "far": "ans+=ways*link[width][rem+1];",
            "unique": "if(!rem)ans+=ways*link[width][1];",
        }[self.terminal]
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            {setup}
            const int n=x.{self.n},m=n-{int(self.terminal != "open")};
            vector choose(n+1,vector<Mint>(n+1)),link=choose,dp=choose;
            choose[0][0]=1;
            // 幅 i の層から幅 j の層への辺と、新しい層の内部の辺の選び方をまとめる。
            for(int i=1;i<=n;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
                Mint fan={fan},within=1;
                link[i][0]=1;
                for(int j=1;j<=n;++j){{
                    link[i][j]=link[i][j-1]*fan*within;
                    {"within+=within;" if self.horizontal else ""}
                }}
            }}
            // 使用済み頂点数と直前の層の幅ごとに、次の層へ進む方法を数える。
            dp[1][1]=1;
            Mint ans=0;
            for(int used=1;used<=m;++used)for(int width=1;width<=used;++width){{
                Mint ways=dp[used][width];
                if(!ways.val())continue;
                int rem=m-used;
                {terminal}
                for(int k=1;k<=rem;++k)
                    dp[used+k][k]+=ways*choose[rem][k]*link[width][k];
            }}
            return ans.val();
        }}"""


def matches_graph(bits, n, order, first):
    # Summarize each graph by local edge tests. Retain only rules whose
    # acceptance set is exactly the observed set, not just its cardinality.
    from itertools import product

    root = 0 if first else n - 1
    target = 1 << (n - 1 - root)
    pairs = [(j, i) for i in range(n) for j in range(i)]
    if order:
        pairs.sort()
    live = list(product(("any", "one", "all", "odd"), (False, True), ("open", "far", "unique")))
    for mask, flag in enumerate(bits):
        g = [0] * n
        for j, (a, b) in enumerate(pairs):
            if mask >> j & 1:
                g[a] |= 1 << b
                g[b] |= 1 << a
        layer = used = 1 << root
        unit = full = odd = True
        internal = False
        while layer:
            nxt = 0
            for i, row in enumerate(g):
                if layer >> i & 1:
                    internal |= bool(row & layer)
                if not (used >> i) & 1 and row & layer:
                    nxt |= 1 << i
                    count = (row & layer).bit_count()
                    unit &= count == 1
                    full &= count == layer.bit_count()
                    odd &= bool(count % 2)
            if not nxt:
                break
            layer = nxt
            used |= nxt
        good = flag == 49
        if used.bit_count() < n:
            if good:
                return set()
            continue
        fans = {"any": True, "one": unit, "all": full, "odd": odd}
        tails = {"open": True, "far": bool(layer & target), "unique": layer == target}
        live = [(a, b, c) for a, b, c in live if (fans[a] and (b or not internal) and tails[c]) == good]
        if not live:
            break
    return set(live)


def graph_models(s, probe, n, mod, log):
    from itertools import product

    lo, hi = s.small_bounds(n)
    check(1 <= s.fields[n]["min"] and lo <= 4 and 5 <= hi <= 6 and s.fields[n]["max"] <= 620)
    if isinstance(mod, str):
        check(
            1024 < s.small_bounds(mod)[0]
            and s.fields[mod]["max"] <= 2_000_000_000
            and s.fields[mod]["min"] >= 1
        )
    else:
        check(1024 < mod <= 2_000_000_000)
    live = {}
    for size in (4, 5):
        x = {n: size}
        if isinstance(mod, str):
            x[mod] = s.small_bounds(mod)[0]
        bits = probe(x)
        check(len(bits) == 1 << (size * (size - 1) // 2))
        for key in product((False, True), repeat=2):
            candidates = matches_graph(bits, size, *key)
            live[key] = live[key] & candidates if key in live else candidates
    # Relabelling the source and sink, or changing the edge enumeration
    # order, preserves the count over all labelled graphs.
    all_rules = set.union(*live.values())
    check(len(all_rules) == 1)
    (rule,) = all_rules
    check(rule[2] == "open" or s.fields[n]["min"] >= 2)
    result = LayeredGraphs(n, mod, *rule)
    log("graph-language", rules=result.describe(), orders=sum(bool(c) for c in live.values()))
    return [result]


def occupation(mask, n):
    from collections import Counter

    seen = Counter({0: 1})
    pos = 0
    for i in range(2 * n):
        pos += 1 if mask >> i & 1 else -1
        seen[pos] += 1
    return seen.values()


@dataclass(frozen=True)
class Occupation:
    n: str
    k: str
    mod: int
    costs: tuple

    def describe(self):
        return {"topology": "mask family", "operator": "level occupation", **asdict(self)}

    def evaluate(self, x):
        from itertools import combinations

        n = x[self.n]
        ans = 0
        for up in combinations(range(2 * n), n):
            mask = sum(1 << i for i in up)
            ans += sum(self.costs[t] for t in occupation(mask, n)) == x[self.k]
        return ans % self.mod if self.mod else ans

    def bounded_evaluate(self, x):
        if x[self.n] <= 8:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        k = s.fields[self.k]["max"]
        cells = (n + 1) ** 2 * (k + 1)
        yield Plan(
            "level-occupation",
            "O(N^3 K)",
            (n + 1) * cells * 3,
            cells,
            8 * cells + 128 * (n + 2) ** 2 + 65536,
            "modint" if self.mod else "int64",
        )

    def cpp(self, plan):
        include = "#include <atcoder/modint>" if self.mod else ""
        value = f"atcoder::static_modint<{self.mod}>" if self.mod else "long long"
        return f"""
        {include}
        Answer solve(const Input& x){{
            using Value={value};
            const int n=x.{self.n},k=x.{self.k};
            constexpr int cost[]={{{", ".join(map(str, self.costs))}}};
            vector choose(n+1,vector<Value>(n+1));
            choose[0][0]=1;
            for(int i=1;i<=n;++i){{
                choose[i][0]=1;
                for(int j=1;j<=i;++j)choose[i][j]=choose[i-1][j-1]+choose[i-1][j];
            }}
            // 原点の片側で計 t 回往復し、最初の辺を a 回往復する歩き方を集計する。
            vector side(n+1,vector(n+1,vector<Value>(k+1)));
            side[0][0][0]=1;
            for(int t=1;t<=n;++t)for(int a=1;a<=t;++a)for(int b=0;b<=t-a;++b){{
                // 一つ先の辺の b 往復を、a 回の訪問に振り分ける。
                int d=cost[a+b];
                Value ways=choose[a+b-1][b];
                for(int j=d;j<=k;++j)side[t][a][j]+=ways*side[t-a][b][j-d];
            }}
            // 正負両側への往復を並べ、始点を含む原点の訪問回数を加味する。
            Value ans=0;
            for(int t=0;t<=n;++t)for(int a=0;a<=t;++a)for(int b=0;b<=n-t;++b){{
                int rest=k-cost[a+b+1];
                Value ways=0;
                for(int j=0;j<=rest;++j)ways+=side[t][a][j]*side[n-t][b][rest-j];
                ans+=choose[a+b][a]*ways;
            }}
            return ans{".val()" if self.mod else ""};
        }}"""


def occupation_models(s, probe, log):
    from math import comb

    from linear_fit import fit_integer

    (bound,) = s.domain.constraints
    check(bound["kind"] == "bound")
    n, k = bound["right"], bound["left"]
    check(n != k and {n, k} == set(s.fields))
    size = s.fields[n]["max"]
    mod = s.output.get("modulus", 0)
    check(1 <= s.fields[n]["min"] <= s.small_bounds(n)[0] <= 2 and s.small_bounds(n)[1] >= 4 and size <= 80)
    check(s.small_bounds(k)[0] <= 1)
    # All partial counts inject into binary words of length at most 2*size.
    check(512 < mod <= 2_000_000_000 if mod else 2 * size < (31 if s.kind == "int" else 63))
    rows = []
    for length in range(s.small_bounds(n)[0], 5):
        scores = {}
        for score in range(s.small_bounds(k)[0], min(s.small_bounds(k)[1], 32) + 1):
            x = {n: length, k: score}
            if not s.domain.legal(x):
                continue
            bits = probe(x)
            check(len(bits) == 1 << (2 * length))
            for m, flag in enumerate(bits):
                if flag == 49:
                    check(m.bit_count() == length and m not in scores)
                    scores[m] = score
        check(len(scores) == comb(2 * length, length))
        for m, val in scores.items():
            hist = occupation(m, length)
            rows.append(([sum(comb(t, j) for t in hist) for j in range(4)], val))
    weights = fit_integer(rows, unique=True)
    check(weights is not None and any(weights[2:]))
    costs = (0,) + tuple(sum(w * comb(t, j) for j, w in enumerate(weights)) for t in range(1, size + 2))
    check(min(costs) >= 0 and max(costs) < 2**30)
    log("occupation", walks=len(rows), weights=weights)
    return [Occupation(n, k, mod, costs)]


@dataclass(frozen=True)
class CircularBlocks:
    n: str
    width: str
    mod: int
    left: int
    right: int

    def describe(self):
        return {"topology": "mask family", "operator": "equal cyclic scores", **asdict(self)}

    def accepts(self, mask, n, d):
        prev = None
        for i in range(n):
            l = i * d
            h = (i + 1) % n * d
            v = (
                self.left * (mask >> l & 1)
                + self.right * (mask >> h & 1)
                + (mask >> (l + 1) & ((1 << (d - 1)) - 1)).bit_count()
            )
            if prev is not None and prev != v:
                return False
            prev = v
        return True

    def evaluate(self, x):
        n, d = x[self.n], x[self.width]
        return sum(self.accepts(mask, n, d) for mask in range(1 << (n * d))) % self.mod

    def bounded_evaluate(self, x):
        if x[self.n] * x[self.width] <= 16:
            return self.evaluate(x)

    def plans(self, s):
        n, d = s.fields[self.n]["max"], s.fields[self.width]["max"]
        if d >= self.mod or not prime(self.mod):
            return
        yield Plan(
            "cyclic-levels",
            "O(D log(N+1))",
            36 * (d + abs(self.left) + abs(self.right)) * n.bit_length(),
            d + 40,
            s.input_bytes() + 8 * d + 65536,
            "modint",
        )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int d=x.{self.width};
            vector<Mint> choose(d,1);
            for(int i=1;i<d;++i)choose[i]=choose[i-1]*(d-i)/i;
            using Matrix=array<array<Mint,2>,2>;
            auto mul=[](Matrix a,Matrix b){{
                Matrix c{{}};
                for(int i=0;i<2;++i)for(int j=0;j<2;++j)
                    c[i][j]=a[i][0]*b[0][j]+a[i][1]*b[1][j];
                return c;
            }};
            Mint ans=0;
            // 共通の得点と両端を固定すると、内部は選ぶ個数だけで決まる。
            for(int t={min(0, self.left) + min(0, self.right)};t<d+{max(0, self.left) + max(0, self.right)};++t){{
                Matrix a{{}},v{{}};
                v[0][0]=v[1][1]=1;
                for(int i=0;i<2;++i)for(int j=0;j<2;++j){{
                    int k=t-({self.left})*i-({self.right})*j;
                    if(0<=k&&k<d)a[i][j]=choose[k];
                }}
                // 一周したとき始点と終点が一致する項だけを加える。
                for(long long m=x.{self.n};m;m>>=1,a=mul(a,a))if(m&1)v=mul(v,a);
                ans+=v[0][0]+v[1][1];
            }}
            return ans.val();
        }}"""


def cyclic_observations(s, probe, log):
    from itertools import permutations

    from linear_fit import fit_integer

    mod = s.output["modulus"]
    for n, d in permutations(s.fields):
        a, b = s.small_bounds(n)
        c, e = s.small_bounds(d)
        if (
            a > 3
            or c != 1
            or b < 4
            or e < 2
            or b * e > 20
            or s.fields[n]["min"] < 1
            or s.fields[d]["type"] != "int"
            or mod <= 4096
        ):
            continue
        samples = [(3, 2), (4, 2), (3, 1)]
        if e >= 3:
            samples.append((3, 3))
        rows = []
        seen = []
        for size, w in samples:
            bits = probe({n: size, d: w})
            check(len(bits) == 1 << (size * w))
            seen.append((bits, size, w))
            for mask, y in enumerate(bits):
                if y != 49:
                    continue
                level = []
                for i in range(size):
                    # The endpoints are shared; internal sites have unit weight.
                    l = mask >> (i * w) & 1
                    r = mask >> ((i + 1) % size * w) & 1
                    t = (mask >> (i * w + 1) & ((1 << (w - 1)) - 1)).bit_count()
                    level.append((l, r, t))
                l, r, t = level[0]
                rows.extend((([u - l, v - r], t - z)) for u, v, z in level[1:])
        weights = fit_integer(rows, unique=True)
        if not weights or max(map(abs, weights)) > 64:
            continue
        model = CircularBlocks(n, d, mod, *weights)
        if all(
            model.accepts(mask, size, w) == (y == 49) for bits, size, w in seen for mask, y in enumerate(bits)
        ):
            log("cyclic-weights", weights=weights, observations=sum(len(v) for v, _, _ in seen))
            return [model]
    return []


def recursive_masks(schema, source):
    """Record the set of parent/child calls, including multiple parents of one mask."""
    from choice_source import declaration
    from recursive_ir import extract

    f = extract(schema, source)
    check(
        len(f.params) == 1
        and f.params[0][0] in ("int", "long long", "unsigned")
        and f.tail.strip() == f"return {f.name} ( {f.name} , 0 ) ;"
        and "<<" in f.body
        and "|" in f.body
        and "n2_" not in source
    )
    reader = Reader(schema, source)
    check(len(reader.body) >= 2)
    ty, name, lam = declaration(reader.body[-2])
    check(ty == "auto" and name == f.name and lam.type == "lambda_expression")
    start = """
    int n2_parent=-1;
    std::set<std::pair<int,int>> n2_edges;
    """
    enter = f"""
    if({f.params[0][1]}<0||{f.params[0][1]}>4095||n2_edges.size()>40000)
        throw std::runtime_error("mask trace overflow");
    struct N2Path{{int &parent,old; ~N2Path(){{parent=old;}}}} n2_path{{n2_parent,n2_parent}};
    n2_parent={f.params[0][1]};
    if(n2_path.old>=0)n2_edges.emplace(n2_path.old,n2_parent);
    """
    leave = f"""
    auto n2_answer={f.name}({f.name},0);
    for(auto [a,b]:n2_edges)std::cout<<a<<' '<<b<<' ';
    std::cout<<char(10);
    return n2_answer;
    """
    buf = source.encode()
    last = reader.body[-1]
    buf = buf[: last.start_byte] + leave.encode() + buf[last.end_byte :]
    for pos, t in ((part(lam, "body").start_byte + 1, enter), (reader.body[-2].start_byte, start)):
        buf = buf[:pos] + t.encode() + buf[pos:]
    return buf.decode()


@dataclass(frozen=True)
class CoverPlan(Plan):
    step: int = 0
    across: int = 0
    shifts: tuple = ()


@dataclass(frozen=True)
class DilatedCover:
    n: str
    factors: tuple
    unit: int

    def describe(self):
        return {"topology": "cover", "operator": "scaled-support", **asdict(self)}

    def masks(self, n):
        return {sum(1 << (i * j - 1) for j in self.factors if i * j <= n) for i in range(1, n + 1)}

    def evaluate(self, x):
        n = x[self.n]
        masks = self.masks(n)
        cost = [n + 1] * (1 << n)
        cost[0] = 0
        for u, y in enumerate(cost):
            if y <= n:
                for m in masks:
                    cost[u | m] = min(cost[u | m], y + 1)
        return cost[-1] * self.unit

    def bounded_evaluate(self, x):
        if x[self.n] <= 14:
            return self.evaluate(x)

    def plans(self, s):
        from math import gcd

        n = s.fields[self.n]["max"]
        if n > 10**12 or n * self.unit >= 1 << (30 if s.kind == "int" else 60):
            return
        # Embed actions on the multiplicative monoid into two adjacent
        # rows. Compare the two orders by their actual frontier widths.
        for p in self.factors[1:]:
            for q in self.factors[1:]:
                if gcd(p, q) != 1:
                    continue
                powers = [1]
                while powers[-1] * q <= n:
                    powers.append(powers[-1] * q)
                w = len(powers)
                if w > 22:
                    continue
                shifts = tuple(
                    tuple(i for i, v in enumerate(powers) if u * v in self.factors) for u in (1, p)
                )
                if sum(map(len, shifts)) != len(self.factors):
                    continue
                sizes = []
                a = 1
                while a <= n:
                    sizes.extend(a * b for b in powers if a * b <= n)
                    a *= p

                def cost(m, p=p, w=w, powers=powers):
                    z = 0
                    while m:
                        while powers[w - 1] > m:
                            w -= 1
                        z += (1 << w) * (w + 6 + len(self.factors))
                        m //= p
                    return z

                # For small cofactors charge by multiplicity, for the rest
                # by distinct shapes. Each bound is monotone in n.
                work = sum(cost(t) for t in sizes if t <= n // 65)
                work += sum(cost(n // i) for i in range(1, 65) if i % p and i % q)
                yield CoverPlan(
                    "dilated-cover",
                    "O(number of shapes × height × W 2^W)",
                    work,
                    2 << w,
                    s.input_bytes() + (8 << w) + 65536,
                    "int64",
                    ("pairwise coprime axes", "same translated support at each grid cell"),
                    p,
                    q,
                    shifts,
                )

    def cpp(self, plan):
        def stencil(shifts):
            return " | ".join(f"(mask<<{d})" for d in shifts)

        return f"""
        Answer solve(const Input& x){{
            long long n=x.{self.n};
            constexpr long long p={plan.step},q={plan.across};
            // p と q のどちらでも割れない部分が同じ整数を、指数の格子にまとめる。
            vector<long long> shape;
            for(long long a=1;a<=n;a*=p)for(long long b=a;b<=n;b*=q)shape.push_back(b);
            sort(shape.begin(),shape.end());
            auto bases=[](long long x){{return x-x/p-x/q+x/(p*q);}};
            auto cover=[](long long m){{
                constexpr int inf=1000000000;
                vector<int> dp;
                for(;m;m/=p){{
                    int w=0;
                    for(long long j=m;j;j/=q)++w;
                    int all=(1<<w)-1;
                    if(dp.empty())dp.assign(all+1,inf),dp[0]=0;
                    int project=0;
                    for(long long j=m/p;j;j/=q)project=project*2+1;
                    vector<int> next(project+1,inf);
                    // 必要な部分を含む全てのマスクのうち、最小の費用を求める。
                    for(int bit=1;bit<=all;bit*=2)
                        for(int i=0;i<=all;i+=2*bit)for(int j=i;j<i+bit;++j)
                            dp[j]=min(dp[j],dp[j+bit]);
                    for(int mask=0;mask<=all;++mask){{
                        int need=all&~({stencil(plan.shifts[0])});
                        int after=project&({stencil(plan.shifts[1])});
                        next[after]=min(next[after],dp[need]+popcount(unsigned(mask)));
                    }}
                    dp.swap(next);
                }}
                return *min_element(dp.begin(),dp.end());
            }};
            long long ans=0,last=0;
            for(auto it=shape.rbegin();it!=shape.rend();++it){{
                long long count=bases(n/ *it);
                if(count>last)ans+=(count-last)*cover(*it);
                last=count;
            }}
            return ans*{self.unit}LL;
        }}"""


def mask_calls(s, n, fragment, measure):
    code = recursive_masks(s, fragment)

    def decode(x, lines, y, query):
        check(len(lines) == 1)
        raw = list(map(int, lines[0].split()))
        check(len(raw) % 2 == 0 and raw)
        children = {}
        for u, v in zip(raw[::2], raw[1::2], strict=True):
            check(0 <= u < v < 1 << x[n] and u | v == v)
            children.setdefault(u, set()).add(v)
        query.update({"arcs": len(raw) // 2, "answer": y})
        return children

    return measure(code, decode)


def infer_cover(s, oracle, fragment, measure, log):
    (n,) = s.fields
    lo, hi = s.small_bounds(n)
    check(lo == 1 and 5 <= hi <= 12)
    probe = mask_calls(s, n, fragment, measure)
    unit = oracle.ask({n: 1})
    check(0 < unit <= 10**6)
    model = None
    for size in (hi, hi // 2, 1):
        x = {n: size}
        table = probe(x)
        if not model:
            (pattern,) = [v for v in table.get(0, ()) if v & 1]
            model = DilatedCover(n, tuple(i + 1 for i in range(size) if pattern >> i & 1), unit)
        masks = model.masks(size)
        check(
            table.get(0) == masks
            and all(leaf == (1 << size) - 1 or leaf in table for row in table.values() for leaf in row)
        )
        check(all(row == {u | v for v in masks if u | v != u} for u, row in table.items()))
        check(model.evaluate(x) == oracle.ask(x))
    check(any(model.plans(s)))
    log("mask-transitions", model=model.describe(), queries=len(probe.cache))
    return [model]


@dataclass(frozen=True)
class ExtremalDeletions:
    n: str
    a: str
    sign: int
    weights: tuple
    mod: int

    def describe(self):
        return {"topology": "Cartesian tree", "operator": "interleave", **asdict(self)}

    def evaluate(self, x):
        from functools import cache

        a = x[self.a]

        @cache
        def count(t):
            if len(t) == 1:
                return 1
            ans = 0
            for j in range(len(t)):
                k = neighbor_flags(a, t, j, self.sign)
                if self.weights[k]:
                    ans += self.weights[k] * count(t[:j] + t[j + 1 :])
            return ans % self.mod

        return count(tuple(range(len(a))))

    def plans(self, s):
        m = s.fields[self.n]["max"]
        if 0 < s.fields[self.n]["min"] and m < self.mod and prime(self.mod):
            yield Plan(
                "extremal-deletions",
                "O(N)",
                45 * m,
                5 * m,
                s.input_bytes() + 24 * m + 65536,
                "modint",
                (
                    "distinct keys",
                    "local weight depends only on directions of dominating neighbors",
                    "one survivor",
                ),
            )

    def cpp(self, plan):
        _, left, right, both = self.weights
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            int n=x.{self.n};
            const auto &a=x.{self.a};
            vector<Mint> inv(n+1);
            inv[1]=1;
            Mint ans=1;
            for(int i=2;i<n;++i){{
                inv[i]=-Mint({self.mod}/i)*inv[{self.mod}%i];
                ans*=i;
            }}
            // 各点の左右で初めて条件を満たす境界までの距離を調べる。
            vector<int> st,dist[2];
            for(int d=0;d<2;++d){{
                st.clear();
                dist[d].resize(n);
                for(int t=0;t<n;++t){{
                    int i=d?n-1-t:t;
                    while(!st.empty()&&a[st.back()]{"<" if self.sign > 0 else ">"}a[i])st.pop_back();
                    if(!st.empty())dist[d][i]=abs(st.back()-i);
                    st.push_back(i);
                }}
            }}
            // 部分木の根を消すには、その側の子を全て先に消す必要がある。
            // 両側が先に消える順序だけは、左右を合わせた重みで数える。
            for(int i=0;i<n;++i){{
                int l=dist[0][i],r=dist[1][i];
                if(!l&&!r)continue;
                Mint shared=l&&r?inv[l+r-1]:Mint(0);
                ans*=Mint({left})*(inv[l]-shared)+Mint({right})*(inv[r]-shared)+Mint({both})*shared;
            }}
            return ans.val();
        }}"""


def neighbor_flags(a, t, j, sign):
    return sum(
        bit for k, bit in ((j - 1, 1), (j + 1, 2)) if 0 <= k < len(t) and sign * (a[t[k]] - a[t[j]]) > 0
    )


def infer_deletions(s, oracle, fragment, measure, log):
    from itertools import permutations

    (n,) = s.lengths
    con = s.domain.constraints[0]
    a = con["array"]
    lo, hi = s.small_bounds(n)
    check(1 <= lo <= 4 and hi >= 5 and s.fields[a]["length"] == n)
    probe = mask_calls(s, n, fragment, measure)
    candidates = {1: {0: False}, -1: {0: False}}
    xs = []
    # The survivors determine both new neighbors. A missing outgoing edge is
    # negative evidence even if that state never made a recursive call.
    base = con["base"]
    for perm in [*permutations(range(4)), (3, 1, 2, 0, 4), (4, 2, 1, 3, 0)]:
        m = len(perm)
        values = [v + base for v in perm]
        x = {n: m, a: values}
        table = probe(x)
        xs.append(x)
        for mask in {0, *table, *(child for row in table.values() for child in row)}:
            t = tuple(i for i in range(m) if not mask >> i & 1)
            row = table.get(mask, ())
            check(t and all((mask ^ v).bit_count() == 1 for v in row))
            if len(t) == 1:
                continue
            for j, i in enumerate(t):
                allowed = mask | (1 << i) in row
                for sign, rules in list(candidates.items()):
                    key = neighbor_flags(values, t, j, sign)
                    if rules.setdefault(key, allowed) != allowed:
                        del candidates[sign]
                check(candidates)
    out = []
    for sign, rules in candidates.items():
        if len(rules) != 4 or not (rules[1] or rules[2]):
            continue
        for both in [1, 2] if rules[3] else [0]:
            model = ExtremalDeletions(
                n, a, sign, (0, int(rules[1]), int(rules[2]), both), s.output["modulus"]
            )
            if any(model.plans(s)) and all(model.evaluate(x) == oracle.ask(x) for x in xs):
                log("mask-transitions", model=model.describe(), queries=len(probe.cache))
                out.append(model)
    return out
