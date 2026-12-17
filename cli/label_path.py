"""Paths through labelled choices, with a score depending on the previous exit."""

from dataclasses import asdict, dataclass
from itertools import groupby, product

from indexed import Column, Plan
from linear_fit import linear_cpp


def scalar(coeff, x, params):
    return coeff[0] + sum(w * x[p] for w, p in zip(coeff[1:], params, strict=True))


@dataclass(frozen=True)
class Charge:
    # u * previous + v * next + c. Each coefficient is affine in input parameters.
    u: tuple
    v: tuple
    c: tuple

    def at(self, x, params):
        return tuple(scalar(k, x, params) for k in (self.u, self.v, self.c))


def size_ok(schema, length, reward):
    n = schema.fields[length]["max"]
    return n < 2**28 and n * reward.maximum < 2 ** (31 if schema.kind == "int" else 63)


@dataclass(frozen=True)
class LabelPath:
    length: str
    reward: Column
    keys: tuple[Column, ...]
    ports: tuple[tuple[int, int], ...]
    order: Column | None
    # Moves for previous exit <, =, > current entrance, respectively.
    edges: tuple[Charge | None, ...]
    start: Charge
    params: tuple = ()
    count: str = ""
    delete: bool = False
    missing: int = -1

    def describe(self):
        return {"topology": "path", "operator": "label-transitions", **asdict(self)}

    def evaluate(self, x):
        # Keep all possible endpoints. This interpreter does not use the
        # schedule's compression, top-two identity or range factorization.
        n = x[self.length]
        limit = (n - x[self.count] if self.delete else x[self.count]) if self.count else None
        if limit == 0:
            return 0
        edges = [e.at(x, self.params) if e else None for e in self.edges]
        _, v0, c0 = self.start.at(x, self.params)
        key = lambda i: self.order.value(x, i) if self.order else i
        best = self.missing if self.count else 0
        past = {}
        for _, group in groupby(sorted(range(n), key=key), key):
            new = {}
            for i in group:
                score = self.reward.value(x, i)
                for left, right in self.ports:
                    a = self.keys[left].value(x, i)
                    b = self.keys[right].value(x, i)

                    def offer(k, y, b=b, new=new):
                        new[b, k] = max(y, new.get((b, k), y))

                    offer(1, score - v0 * a - c0)
                    for (p, k), prev in past.items():
                        edge = edges[1 + (p > a) - (p < a)]
                        if edge is not None and (limit is None or k < limit):
                            u, v, c = edge
                            offer(k + 1 if limit else 1, prev + score - u * p - v * a - c)
            for state, y in new.items():
                past[state] = max(past.get(state, y), y)
                if limit is None or state[1] == limit:
                    best = max(best, y)
        return best

    def valid_prices(self, schema):
        # Extrema of each expression are attained at a corner of the
        # scalar box and a vertex of one of the two order triangles.
        col = self.keys[0]
        a, b = col.minimum, col.maximum
        for vals in product(*[(schema.fields[k]["min"], schema.fields[k]["max"]) for k in self.params]):
            x = dict(zip(self.params, vals, strict=True))
            for i, edge in enumerate((*self.edges, self.start)):
                if edge is None:
                    continue
                u, v, c = edge.at(x, self.params)
                corners = (
                    ((a, a + 1), (a, b), (b - 1, b)),
                    ((a, a), (b, b)),
                    ((a + 1, a), (b, a), (b, b - 1)),
                    ((0, a), (0, b)),
                )
                if any(u * p + v * q + c < 0 for p, q in corners[i]):
                    return False
        for edge in (*self.edges, self.start):
            if edge:
                for coeff in (edge.u, edge.v, edge.c):
                    if max(map(abs, coeff)) >= 2**62:
                        return False
                    top = abs(coeff[0]) + sum(
                        abs(w) * schema.fields[k]["max"] for w, k in zip(coeff[1:], self.params, strict=True)
                    )
                    if top * max(1, b) >= 2**118:
                        return False
        return True

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        if not size_ok(schema, self.length, self.reward):
            return
        base = schema.input_bytes() + 65536
        if self.count:
            k = min(n, schema.fields[self.count]["max"])
            yield Plan("distinct-ends", "O(N (K+1))", 4 * n * (k + 1), 4 * (k + 1), base + 32 * (k + 1))
        elif self.params or any(any(c) for e in (*self.edges, self.start) if e for c in (e.u, e.v, e.c)):
            if not self.valid_prices(schema):
                return
            yield Plan(
                "edge-prices",
                "O(N log N)",
                n * (18 + 10 * n.bit_length()),
                10 * n,
                base + 192 * n,
                "__int128",
            )
        elif self.edges[1] is None:
            yield Plan("distinct-ends", "O(N)", n * (6 + 3 * len(self.ports)), 4, base + 64)
        else:
            yield Plan(
                "matched-ends",
                "O(N log N)",
                n * (10 + 6 * len(self.ports) * n.bit_length()),
                n * (3 + len(self.keys)),
                base + 96 * n,
            )

    def cpp(self, plan):
        if plan.schedule == "edge-prices":
            return self.priced_cpp()
        if self.count:
            return self.count_cpp()
        return self.ports_cpp(plan.schedule == "matched-ends")

    def price_groups(self):
        # Equality can share either side when its restriction to a=b agrees.
        lo, eq, hi = self.edges

        def same(e):
            return e.c == eq.c and tuple(a + b for a, b in zip(e.u, e.v, strict=True)) == tuple(
                a + b for a, b in zip(eq.u, eq.v, strict=True)
            )

        groups = [
            ("0", "j+1" if same(lo) else "j", lo),
            ("j" if not same(lo) and same(hi) else "j+1", "m", hi),
        ]
        if not same(lo) and not same(hi):
            groups.append(("j", "j+1", eq))
        return groups

    def priced_cpp(self):
        key = self.keys[0].cpp()
        terms = ["1", *("Wide(x." + p + ")" for p in self.params)]

        def adjusted(base, rate, offset=()):
            coeff = tuple(-v for v in (*rate, *offset))
            products = ["p" if t == "1" else t + "*p" for t in terms]
            delta = linear_cpp(coeff, products + (terms if offset else []))
            if not base:
                return delta
            if delta == "0LL":
                return base
            return base + ("" if delta.startswith("-") else "+") + delta

        trees = {}
        reads = []
        for l, r, e in self.price_groups():
            name = trees.setdefault(e.u, "tree" + str(len(trees)))
            query = adjusted(f"{name}.prod({l},{r})", e.v, e.c)
            reads.append(f"best=max(best,{query});")
        initialize = "".join(f"Seg {v}(m);" for v in trees.values())
        updates = "".join(f"{v}.set(j,max({v}.get(j),{adjusted('cur', w)}));" for w, v in trees.items())
        return f"""
        #include <atcoder/segtree>
        Answer solve(const Input& x){{
            using Wide=__int128_t;
            constexpr auto op=[](Wide a,Wide b){{return max(a,b);}};
            constexpr auto empty=[](){{return -(Wide(1)<<125);}};
            using Seg=atcoder::segtree<Wide,op,empty>;
            int n=x.{self.length};
            vector<long long> keys;
            for(int i=0;i<n;++i)keys.push_back({key});
            sort(keys.begin(),keys.end());
            keys.erase(unique(keys.begin(),keys.end()),keys.end());
            int m=keys.size();
            {initialize}
            Wide ans=0;
            for(int i=0;i<n;++i){{
                Wide p={key};
                int j=lower_bound(keys.begin(),keys.end(),p)-keys.begin();
                // この位置から始める場合と、過去の位置を経由する場合を比較する。
                Wide best={adjusted("", self.start.v, self.start.c)};
                {chr(10).join(reads)}
                Wide cur=best+{self.reward.cpp()};
                ans=max(ans,cur);
                // 遷移元だけで決まる費用を引き、次の区間最大値に使う。
                {updates}
            }}
            return (long long)ans;
        }}"""

    def count_cpp(self):
        # The row for j skipped items is read before it is overwritten.
        init = "Top next=j?dp[j-1]:Top{};" if self.delete else "Top next=dp[j];"
        src = "dp[j]" if self.delete else "dp[j-1]"
        return f"""
        {TOP}
        Answer solve(const Input& x){{
            int n=x.{self.length};
            if(x.{self.count}>n)return {self.missing};
            int k=x.{self.count};
            // {"飛ばした" if self.delete else "選んだ"}個数ごとに、末尾の異なる上位 2 通りを残す。
            vector<Top> dp(k+1);
            dp[0].add(-1,0);
            for(int i=0;i<n;++i){{
                long long key={self.keys[0].cpp()};
                for(int j=min(k,i+1);j>={0 if self.delete else 1};--j){{
                    {init}
                    auto prev={src}.except(key);
                    if(prev>=0)next.add(key,prev+{self.reward.cpp()});
                    dp[j]=next;
                }}
            }}
            return dp[k].first.score<0?{self.missing}:dp[k].first.score;
        }}"""

    def ports_cpp(self, matched):
        keys = [c.cpp() for c in self.keys]
        if matched:
            init = f"""
                // 入口と出口に現れる値を同じ座標に圧縮する。
                vector<long long> keys;
                for(int i=0;i<n;++i){{{"".join("keys.push_back(" + k + ");" for k in keys)}}}
                sort(keys.begin(),keys.end());
                keys.erase(unique(keys.begin(),keys.end()),keys.end());
                auto id=[&](long long v){{return int(lower_bound(keys.begin(),keys.end(),v)-keys.begin());}};
                vector<long long> dp(keys.size());
            """
            read = lambda a: f"dp[id({a})]"
            update = "dp[id(key)]=max(dp[id(key)],value);"
        else:
            init = "Top dp; dp.add(-1,0);"
            read = lambda a: f"dp.except({a})"
            update = "dp.add(key,value);"
        pushes = "".join(
            f"pending.emplace_back({keys[b]}, {read(keys[a])}+1LL*{self.reward.cpp()});"
            for a, b in self.ports
        )
        if self.order:
            sweep = f"""
            vector<int> order(n);
            iota(order.begin(),order.end(),0);
            auto rank_of=[&](int i){{return {self.order.cpp()};}};
            sort(order.begin(),order.end(),[&](int a,int b){{return rank_of(a)<rank_of(b);}});
            // 同じ順位の要素から互いに遷移しないよう、更新をまとめて反映する。
            for(int l=0,r;l<n;l=r){{
                pending.clear();
                for(r=l;r<n&&rank_of(order[r])==rank_of(order[l]);++r){{
                    int i=order[r];
                    {pushes}
                }}
            """
        else:
            sweep = f"""for(int i=0;i<n;++i){{
                pending.clear();
                {pushes}
            """
        return f"""
        {"" if matched else TOP}
        Answer solve(const Input& x){{
            int n=x.{self.length};
            {init}
            vector<pair<long long,long long>> pending;
            long long ans=0;
            {sweep}
                // 全ての入口を調べてから、到着した出口の最大得点を更新する。
                for(auto [key,value]:pending){{
                    {update}
                    ans=max(ans,value);
                }}
            }}
            return ans;
        }}"""


TOP = """
struct Top{
    struct Entry{long long key=-1,score=-1;};
    Entry first,second;
    long long except(long long key)const{return (key==first.key?second:first).score;}
    void add(long long key,long long score){
        if(first.key==key)first.score=max(first.score,score);
        else if(second.score<score){
            second={key,score};
            if(first.score<second.score)swap(first,second);
        }
    }
};
"""
