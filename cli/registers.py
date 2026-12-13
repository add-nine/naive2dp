"""Learn a sufficient comparison register and a finite control on its observations."""

from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import permutations, product

from choices import columns, make_rows, ref
from history import matches_observations
from indexed import Column, Plan
from residual import Control, Unobservable, Unsupported, discover


def observe(memory, old, v):
    if memory == "used":
        return int(v in old), old | {v}
    symbol = 1 + (v > old) - (v < old)
    return symbol, {"last": v, "min": min(v, old), "max": max(v, old)}[memory]


def representative(memory, word, lo, hi):
    # Generate a realizable sequence of observations; no comparisons between
    # independently sampled rows are assumed to be freely assignable.
    values = [0]
    state = 0
    for symbol in word:
        if memory == "used":
            state += not symbol
            values.append(state)
        else:
            x = state + symbol - 1
            values.append(x)
            state = observe(memory, state, x)[1]
    if max(values) - min(values) > hi - lo:
        raise Unobservable("rank interval too small")
    offset = lo - min(values)
    return [x + offset for x in values]


@dataclass(frozen=True)
class RegisterScan:
    length: str
    key: Column
    weight: Column | None
    memory: str
    machine: Control
    modulus: int
    include_empty: int
    discovery: dict

    def describe(self):
        return {
            "topology": "scan",
            "learner": "register",
            "finite_states": len(self.machine.edges),
            "algebra": "count" if self.modulus else "max-plus",
            **asdict(self),
        }

    def evaluate(self, obj):
        def add(table, key, v):
            if self.modulus:
                table[key] = (table.get(key, 0) + v) % self.modulus
            else:
                table[key] = max(table.get(key, 0), v)

        dp = {}
        for i in range(obj[self.length]):
            v = self.key.value(obj, i)
            reward = self.weight.value(obj, i) if self.weight else 1
            after = dp.copy()
            add(after, (0, frozenset({v}) if self.memory == "used" else v), reward)
            for (state, r), value in dp.items():
                symbol, updated = observe(self.memory, r, v)
                edge = self.machine.edges[state][symbol]
                if edge is not None:
                    add(after, (edge[0], updated), value if self.modulus else value + reward)
            dp = after
        out = {0: self.include_empty}
        for (state, _), value in dp.items():
            if self.machine.final[state] is not None:
                add(out, 0, value)
        return out[0]

    def plans(self, schema):
        n = schema.fields[self.length]["max"]
        q = len(self.machine.edges)
        domain = self.key.maximum - self.key.minimum + 1
        if not self.modulus and n * (self.weight.maximum if self.weight else 1) >= 1 << (
            31 if schema.kind == "int" else 63
        ):
            return
        if n >= 2**31:
            return
        if self.memory == "last":
            depth = max(1, n.bit_length())
            yield Plan(
                "rank-fold",
                "O(N q log(N+1))",
                n * (5 * q + 2) * depth,
                (3 * n + 5) * q + n,
                8 * ((3 * n + 5) * q + n),
                "int64",
                ("the last chosen value suffices to classify the next one",),
            )
        elif self.memory == "used" and domain <= 20:
            cells = 2 * q * (1 << domain)
            yield Plan("subset-fold", "O(N q 2^D)", 2 * n * cells, cells, 8 * cells)
        elif self.memory in ("min", "max"):
            cells = 2 * q * domain
            yield Plan("extremum-fold", "O(N q D)", 2 * n * cells, cells, 8 * cells)

    def cpp(self, plan):
        m = self.machine
        q = len(m.edges)
        edges = ", ".join("{" + ", ".join(str(e[0]) if e else "-1" for e in row) + "}" for row in m.edges)
        accepting = ", ".join(str(int(v is not None)) for v in m.final)
        add = f"a=(a+b)%{self.modulus}LL;" if self.modulus else "a=max(a,b);"
        gain = self.weight.cpp() if self.weight else "1"
        code = f"""Answer solve(const Input& x){{
            constexpr int q={q}, to[q][{len(m.edges[0])}]={{{edges}}};
            constexpr bool accept[q]={{{accepting}}};
            using Row=array<long long,q>;
            auto add=[](long long& a,long long b){{{add}}};
            long long ans={self.include_empty};
            const int n=x.{self.length};
        """
        step = "v" if self.modulus else "v+gain"
        if plan.schedule == "rank-fold":
            code += f"""
            // 選んだ最後の値を座標圧縮し、大小と等値の三通りに分けて集計する。
            vector<long long> keys;
            keys.reserve(n);
            for(int i=0;i<n;++i)keys.push_back({self.key.cpp()});
            sort(keys.begin(),keys.end());
            keys.erase(unique(keys.begin(),keys.end()),keys.end());
            int d=keys.size();
            vector<Row> low(d+1), high(d+1), same(d);
            auto fold=[&](const auto& tree,int i){{
                Row result{{}};
                for(;i>0;i-=i&-i)for(int j=0;j<q;++j)add(result[j],tree[i][j]);
                return result;
            }};
            auto put=[&](auto& tree,long long i,const Row& row){{
                for(;i<=d;i+=i&-i)for(int j=0;j<q;++j)add(tree[i][j],row[j]);
            }};
            for(int i=0;i<n;++i){{
                int r=lower_bound(keys.begin(),keys.end(),{self.key.cpp()})-keys.begin();
                long long gain={gain};
                Row cur{{}};
                cur[0]=gain;
                Row prev[]={{fold(high,d-r-1),same[r],fold(low,r)}};
                for(int a=0;a<3;++a)for(int j=0;j<q;++j){{
                    int t=to[j][a];
                    long long v=prev[a][j];
                    if(t>=0 && v)add(cur[t],{step});
                }}
                // 同じ要素を二度使わないよう、集計が終わってから更新する。
                put(low,r+1,cur);
                put(high,d-r,cur);
                for(int j=0;j<q;++j){{
                    add(same[r][j],cur[j]);
                    if(accept[j])add(ans,cur[j]);
                }}
            }}
            """
        else:
            used = self.memory == "used"
            domain = self.key.maximum - self.key.minimum + 1
            size = 1 << domain if used else domain
            symbol = "int((s&bit)!=0)" if used else "1+(r>s)-(r<s)"
            new = "s|bit" if used else f"{self.memory}(s,r)"
            label = {"used": "使用済み集合", "min": "最小値", "max": "最大値"}[self.memory]
            code += f"""
            // 選択履歴の{label}と有限状態を組にして保持する。
            vector<Row> dp({size});
            for(int i=0;i<n;++i){{
                int r={self.key.cpp()}-({self.key.minimum}LL);
                {"int bit=1<<r;" if used else ""}
                long long gain={gain};
                auto next=dp;
                add(next[{"bit" if used else "r"}][0],gain);
                for(int s=0;s<{size};++s)for(int j=0;j<q;++j){{
                    long long v=dp[s][j];
                    int t=to[j][{symbol}];
                    if(t>=0 && v)add(next[{new}][t],{step});
                }}
                dp.swap(next);
            }}
            for(const Row& row:dp)for(int j=0;j<q;++j)if(accept[j])add(ans,row[j]);
            """
        return code + "return ans;}\n"


def infer_registers(schema, oracle, samples, seed, log):
    cols = columns(schema)
    if not 1 <= len(cols) <= 2 or schema.kind not in ("int", "int64", "modular"):
        return []
    n = next(iter(schema.lengths))
    if set(schema.fields) != {n} | {c.array for c in cols}:
        return []
    low, high = schema.small_bounds(n)
    if low > 1 or high < 3:
        return []
    mod = schema.output.get("modulus", 0)
    if mod and len(cols) > 1:
        return []
    for ordering in permutations(cols):
        key, *rest = ordering
        weight = rest[0] if rest else None
        gain = 1
        if weight:
            if weight.minimum < 1:
                continue
            gain = schema.small_bounds(ref(weight))[0]
        lo, hi = schema.small_bounds(ref(key))
        if lo >= hi:
            continue

        @cache
        def ask(values, ordering=ordering, gain=gain, weight=weight):
            return oracle.ask(
                {n: len(values), **make_rows(ordering, [(x, gain) if weight else (x,) for x in values])}
            )

        for empty in (0, 1) if mod else (0,):
            if not all(ask((x,)) == ((1 + empty) % mod if mod else gain) for x in (lo, hi)):
                continue
            for memory in ("last", "used", "min", "max"):
                arity = 2 if memory == "used" else 3

                def query(word, memory=memory, lo=lo, hi=hi, gain=gain, empty=empty):
                    if len(word) >= high:
                        raise Unobservable("register probe beyond training length")
                    seq = representative(memory, word, lo, hi)
                    if mod:
                        # Boolean lattice inversion isolates the full subsequence
                        # while retaining the multiplicities of equal elements.
                        if len(seq) > 7:
                            raise Unobservable("subsequence inversion budget")
                        total = 0
                        for mask in range(1 << len(seq)):
                            xs = tuple(v for i, v in enumerate(seq) if mask >> i & 1)
                            total += (-1) ** (len(seq) - len(xs)) * (ask(xs) if xs else empty)
                        y = total % mod
                        if y not in (0, 1):
                            raise Unsupported("non-indicator subsequence weight")
                        accepted = bool(y)
                    else:
                        accepted = ask(tuple(seq)) == gain * len(seq)
                    return 0 if accepted else None

                def candidate(m, key=key, weight=weight, memory=memory, empty=empty):
                    return RegisterScan(n, key, weight, memory, m, mod, empty, {})

                def check(m, probe, key=key, memory=memory):
                    for obj, y in samples:
                        if candidate(m).evaluate(obj) == y:
                            continue
                        # Extract a distinguishing continuation from the failed
                        # aggregate. Including duplicate positions is essential.
                        if obj[n] <= 10:
                            for mask in range(1, 1 << obj[n]):
                                xs = [key.value(obj, i) for i in range(obj[n]) if mask >> i & 1]
                                state = frozenset(xs[:1]) if memory == "used" else xs[0]
                                w = []
                                for v in xs[1:]:
                                    a, state = observe(memory, state, v)
                                    w.append(a)
                                try:
                                    if m.predict(w) != probe(tuple(w)):
                                        return tuple(w)
                                except Unobservable:
                                    pass
                        raise Unsupported("register loses a distinction")
                    return None

                try:
                    tests = [w for size in range(1, min(4, high)) for w in product(range(arity), repeat=size)]
                    machine, evidence = discover(query, tests, check, arity=arity)
                    model = candidate(machine)
                    if matches_observations(schema, model, oracle):
                        evidence.update(observation="subset inversion" if mod else "positive full selection")
                        log("register", memory=memory, states=len(machine.edges))
                        return [replace(model, discovery=evidence)]
                except Unsupported as err:
                    log("register", memory=memory, reason=str(err))
    return []
