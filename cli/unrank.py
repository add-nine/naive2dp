"""Recover prefix counts and tie order for finite ranked families."""

from dataclasses import asdict, dataclass
from itertools import permutations, product
from math import comb

from identify import identify
from indexed import Plan


@dataclass(frozen=True)
class RankedFamily:
    fields: tuple
    rank: str
    order: tuple
    missing: object
    by_sum: bool = False
    reverse: bool = False

    def describe(self):
        return dict(topology="prefix counts", operator="ordered blocks", **asdict(self))

    def evaluate(self, x):
        k = x[self.rank]
        if len(self.fields) == 2:
            a, b = (x[f] for f in self.fields)
            if k > comb(a + b, a):
                return self.missing
            out = ""
            while a + b:
                count = comb(a + b - 1, b)
                if k <= count:
                    out += self.order[0]
                    a -= 1
                else:
                    k -= count
                    out += self.order[1]
                    b -= 1
            return out
        n = x[self.fields[0]]
        d = len(self.order)
        if k > n**d:
            return list(self.missing)
        if self.by_sum:
            # Direct multiplication of the small generating polynomials.
            ways = [[1]]
            for _ in range(d):
                row = [0] * (len(ways[-1]) + n)
                for j, c in enumerate(ways[-1]):
                    for v in range(1, n + 1):
                        row[j + v] += c
                ways.append(row)
            for total, c in enumerate(ways[-1]):
                if k <= c:
                    break
                k -= c
        ans = [0] * d
        for j, slot in enumerate(self.order):
            left = d - j - 1
            for v in range(1, n + 1):
                c = (
                    (ways[left][total - v] if 0 <= total - v < len(ways[left]) else 0)
                    if self.by_sum
                    else n**left
                )
                if k <= c:
                    ans[slot] = n + 1 - v if self.reverse else v
                    if self.by_sum:
                        total -= v
                    break
                k -= c
        return ans

    def bounded_evaluate(self, x):
        if len(self.fields) == 2 or x[self.fields[0]] <= 24:
            return self.evaluate(x)

    def plans(self, s):
        if len(self.fields) == 2:
            m = sum(s.fields[f]["max"] for f in self.fields)
            if m > 120:
                return
            ops = 8 * m * m
        else:
            n = s.fields[self.fields[0]]["max"]
            d = len(self.order)
            if d * n >= 2**31 or (n * d) ** d * 2**d >= 2**120 or any(abs(v) >= 2**62 for v in self.missing):
                return
            ops = 32 * (d + 1) ** 3 * n.bit_length()
        yield Plan(
            "ranked-blocks",
            "O(D³ log N)" if len(self.fields) == 1 else "O(N²)",
            ops,
            128,
            65536,
            "int128",
            ("exact counts of disjoint prefix intervals",),
        )

    def cpp(self, plan):
        import json

        from contract import cpp_char

        if len(self.fields) == 2:
            a, b = self.fields
            code = f"""
                int a=x.{a},b=x.{b};
                if(k>choose(a+b,a))return {json.dumps(self.missing)};
                string ans;
                while(a+b){{
                    int group=select(2,[&](int t)->Wide{{
                        if(!t)return 0;
                        return t==1?choose(a+b-1,b):choose(a+b,b);
                    }});
                    if(group==1){{ans+={cpp_char(self.order[0])};--a;}}
                    else{{ans+={cpp_char(self.order[1])};--b;}}
                }}
                return ans;"""
        else:
            d = len(self.order)
            code = f"""
                int n=x.{self.fields[0]};
                constexpr int d={d};
                int order[]={{{", ".join(map(str, self.order))}}};
                Wide count=1;
                for(int i=0;i<d;++i)count*=n;
                if(k>count)return {{{", ".join(str(v) + "LL" for v in self.missing)}}};
                Answer ans(d);
            """
            if self.by_sum:
                code += """
                // 正の整数を足して上限以下になる組から、n を超える成分を包除原理で除く。
                auto prefix=[&](int m,int sum){
                    Wide z=0;
                    for(int j=0;j<=m;++j)
                        z+=(j%2?-1:1)*choose(m,j)*choose(sum-j*n,m);
                    return z;
                };
                int rem=select(d*n,[&](int t){return prefix(d,t);});
                """
                action = """int v=select(n,[&](int t){
                    return prefix(d-i-1,rem-1)-prefix(d-i-1,rem-1-t);
                });rem-=v;"""
            else:
                action = "count/=n;int v=select(n,[&](int t){return count*t;});"
            code += f"""
                for(int i=0;i<d;++i){{
                    {action}
                    ans[order[i]]={"n+1-v" if self.reverse else "v"};
                }}
                return ans;"""
        return f"""Answer solve(const Input& x){{
            using Wide=__int128_t;
            Wide k=x.{self.rank};
            auto choose=[](int n,int r)->Wide{{
                if(r<0||n<r)return 0;
                Wide out=1;
                for(int i=1;i<=r;++i)out=out*(n-i+1)/i;
                return out;
            }};
            // 累積個数が指定順位に届く最初の組を選び、組の中での順位に直す。
            auto select=[&](int hi,auto count){{
                int lo=0;
                while(hi-lo>1){{
                    int mid=lo+(hi-lo)/2;
                    if(count(mid)>=k)hi=mid;
                    else lo=mid;
                }}
                k-=count(lo);
                return hi;
            }};
            {code}
        }}"""


def infer_ranking(s, oracle, log):
    if (
        s.kind not in ("vector", "string")
        or s.witness
        or s.domain.cases
        or s.domain.constraints
        or any(
            t["type"] not in ("int", "int64") or t["min"] != 1 or s.small_bounds(f)[0] != 1
            for f, t in s.fields.items()
        )
    ):
        return []
    if s.kind == "string" and len(s.fields) == 3:
        for a, b, k in permutations(s.fields):
            if (
                s.fields[a]["max"] + s.fields[b]["max"] > 120
                or min(s.small_bounds(p)[1] for p in (a, b)) < 3
                or s.small_bounds(k)[1] < 4
            ):
                continue
            first = oracle.ask({a: 1, b: 1, k: 1})
            if len(first) != 2 or not first.isascii() or first[0] == first[1]:
                return []
            if (
                oracle.ask({a: 1, b: 1, k: 2}) != first[::-1]
                or oracle.ask({a: 2, b: 1, k: 1}) != first[0] + first
            ):
                continue
            missing = oracle.ask({a: 1, b: 1, k: 3})
            if not missing.isascii() or len(missing) > 64:
                continue
            model = RankedFamily((a, b), k, tuple(first), missing)
            samples = (
                {a: i, b: j, k: r} for i, j in ((2, 1), (1, 2), (2, 2), (3, 2), (2, 3)) for r in range(1, 5)
            )
            if res := identify(s, oracle, [model], samples, log):
                return res
    elif s.kind == "vector" and len(s.fields) == 2 and not s.output.get("modulus"):
        d = s.output.get("length")
        if type(d) is not int or not 2 <= d <= 4:
            return []
        for n, k in permutations(s.fields):
            if not (
                3 <= s.small_bounds(n)[1] <= 16 and s.small_bounds(k)[1] >= 8 and s.fields[n]["max"] <= 10**8
            ):
                continue
            if oracle.ask({n: 1, k: 1}) != [1] * d:
                continue
            missing = tuple(oracle.ask({n: 1, k: 2}))
            models = [
                RankedFamily((n,), k, p, missing, sums, rev)
                for p in permutations(range(d))
                for sums in (False, True)
                for rev in (False, True)
            ]
            tests = ({n: i, k: j} for i in (2, 3) for j in range(1, min(s.small_bounds(k)[1], i**d + 1) + 1))
            if res := identify(s, oracle, models, tests, log):
                return res
    return []


@dataclass(frozen=True)
class DigitMultiple:
    divisor: str
    start: int
    transitions: tuple
    missing: str

    def describe(self):
        return {"topology": "language", "operator": "digit-residues", **asdict(self)}

    def evaluate(self, x):
        from collections import deque

        n = x[self.divisor]
        q = deque([(0, "", self.start)])
        seen = set()
        while q:
            r, w, allowed = q.popleft()
            for j in range(10):
                if allowed >> j & 1:
                    t = (10 * r + j) % n
                    if not t:
                        return w + str(j)
                    if (t, j) not in seen:
                        seen.add((t, j))
                        q.append((t, w + str(j), self.transitions[j]))
        return self.missing

    def bounded_evaluate(self, x):
        if x[self.divisor] <= 500:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.divisor]["max"]
        if n >= 2**31 // 10:
            return
        yield Plan(
            "digit-residues",
            "O(10 N)",
            120 * n,
            21 * n,
            116 * n + 65536,
            "int32",
            ("every allowed nonempty prefix can stop", "ordered breadth-first reconstruction"),
        )

    def cpp(self, plan):
        import json

        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.divisor};
            constexpr unsigned follow[]={{{", ".join(map(str, self.transitions))}}};
            // 余りと末尾の数字を状態とし、短い順、同じ長さでは辞書順に調べる。
            vector<int> parent(10*n,-2),q;
            q.reserve(10*n);
            vector<unsigned short> used(n);
            for(int head=-1;head<int(q.size());++head){{
                int from=head<0?-1:q[head],r=head<0?0:from/10;
                unsigned mask=head<0?{self.start}:follow[from%10];
                // 同じ余りから同じ数字を付ければ、付けた後の状態も等しい。
                mask&=~used[r];
                used[r]|=mask;
                for(;mask;mask&=mask-1){{
                    int digit=countr_zero(mask);
                    int state=((10*r+digit)%n)*10+digit;
                    if(parent[state]!=-2)continue;
                    parent[state]=from;
                    if(state<10){{
                        string ans;
                        for(int t=state;t!=-1;t=parent[t])ans.push_back('0'+t%10);
                        reverse(ans.begin(),ans.end());
                        return ans;
                    }}
                    q.push_back(state);
                }}
            }}
            return {json.dumps(self.missing)};
        }}"""


def infer_multiple(s, oracle, log):

    if (
        s.kind != "string"
        or s.witness
        or s.labels
        or s.domain.cases
        or s.domain.constraints
        or len(s.fields) != 1
    ):
        return []
    (key,) = s.fields
    spec = s.fields[key]
    if spec["type"] not in ("int", "int64") or spec["min"] != 1:
        return []
    lo, hi = s.small_bounds(key)
    if lo != 1 or not 103 <= hi <= 2000:
        return []
    missing = set()

    def accepted(i):
        y = oracle.ask({key: i})
        if y == str(i):
            return True
        if not y.isdecimal():
            missing.add(y)
        return False

    # The shortest decimal multiple of i is i exactly when i is in the language.
    start = sum(1 << d for d in range(1, 10) if accepted(d))
    if not start:
        return []
    transitions = [0] * 10
    for d in range(1, 10):
        if start >> d & 1:
            transitions[d] = sum(1 << j for j in range(10) if accepted(10 * d + j))
            if transitions[d] & ~(start | 1):
                return []
    if origin := next((j for j, mask in enumerate(transitions) if mask & 1), None):
        if 100 * origin + 9 > hi:
            return []
        transitions[0] = sum(1 << j for j in range(10) if accepted(100 * origin + j))
    if len(missing) > 1 or any(not w.isascii() or len(w) > 16 for w in missing):
        return []
    # A repeated nonzero digit reaches a multiple of the part coprime to
    # ten. Trailing zeroes then supply any remaining factors of two or five.
    if not missing and not (
        transitions[0] & 1
        and any(transitions[d] >> d & 1 and transitions[d] & 1 for d in range(1, 10) if start >> d & 1)
    ):
        return []
    model = DigitMultiple(key, start, tuple(transitions), next(iter(missing), "-1"))
    probes = [{key: i} for i in (1, 2, 3, 4, 10, 20, 40, 51, 99, 100, 101, 102)]
    return identify(s, oracle, [model], probes, log)


@dataclass(frozen=True)
class MergeOrder:
    n: str
    field: str
    reserve: int
    take: int
    descending: bool
    mirror: bool
    backward: bool

    def describe(self):
        return {"topology": "ordered merge", "operator": "insert and flush", **asdict(self)}

    def evaluate(self, x):
        n = x[self.n]
        a = x[self.field]
        if self.mirror:
            a = [n + 1 - t for t in reversed(a)]
        prefix = a[: len(a) - self.reserve] if len(a) >= self.reserve else []
        pool = set(range(1, n + 1)) - set(prefix)
        order = []
        for v in prefix:
            order.append(v)
            for t in sorted(pool)[: self.take]:
                if t < v:
                    order.append(t)
                    pool.remove(t)
        order += sorted(pool, reverse=self.descending)
        if self.mirror:
            order = [n + 1 - t for t in order]
        if self.backward:
            order.reverse()
        return order

    def bounded_evaluate(self, x):
        if x[self.n] <= 80:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.n]["max"]
        if n >= 1 << 29:
            return
        yield Plan(
            "order-completion",
            "O(N)",
            n * 16,
            3 * n,
            s.input_bytes() + 24 * n + 65536,
            "int64",
            ("distinct increasing anchors", "remaining values are taken in sorted order"),
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            int n=x.{self.n};
            auto a=x.{self.field};
            {"reverse(a.begin(),a.end());for(auto& v:a)v=n+1-v;" if self.mirror else ""}
            int m=max(0,int(a.size())-{self.reserve});
            vector<bool> used(n+1);
            for(int i=0;i<m;++i)used[a[i]]=true;
            Answer ans;
            // 指定された値の間に、まだ使っていない値を小さい順に挿入する。
            int t=1;
            for(int i=0;i<m;++i){{
                ans.push_back(a[i]);
                for(int j=0;j<{self.take};++j){{
                    while(t<=n&&used[t])++t;
                    if(t>=a[i])break;
                    used[t]=true;
                    ans.push_back(t++);
                }}
            }}
            // 残りをまとめて並べる。
            for(int i=1;i<=n;++i){{
                int v={"n+1-i" if self.descending else "i"};
                if(!used[v])ans.push_back(v);
            }}
            {"for(auto& v:ans)v=n+1-v;" if self.mirror else ""}
            {"reverse(ans.begin(),ans.end());" if self.backward else ""}
            return ans;
        }}"""


def infer_merge_order(s, oracle, seed, log):
    from random import Random

    n = s.output["length"]
    if (
        s.shifted
        or s.domain.cases
        or n not in s.fields
        or len(s.fields) != 3
        or len(s.lengths) != 1
        or s.output.get("modulus")
        or len(s.domain.constraints) != 3
    ):
        return []
    (k,) = s.lengths
    if n == k:
        return []
    (a,) = s.fields.keys() - {n, k}
    if (
        {"kind": "increasing", "array": a, "member": ""} not in s.domain.constraints
        or not all({"kind": "bound", "left": v, "right": n} in s.domain.constraints for v in (k, a + "[*]"))
        or s.fields[a]["element"]["min"] != 1
        or s.fields[a].get("offset")
        or s.small_bounds(a + "[$i]")[0] != 1
        or s.small_bounds(a + "[$i]")[1] < 6
        or not all(s.small_bounds(t)[0] == 1 and 6 <= s.small_bounds(t)[1] <= 10 for t in (n, k))
    ):
        return []
    models = [
        MergeOrder(n, a, *config)
        for config in product(range(3), range(3), (True, False), (True, False), (True, False))
    ]
    rng = Random(seed)
    tests = []
    for i in range(54):
        size = rng.randrange(3, 7)
        t = rng.randint(1, size)
        tests.append({n: size, k: t, a: sorted(rng.sample(range(1, size + 1), t))})
    return identify(s, oracle, models, tests, log)
