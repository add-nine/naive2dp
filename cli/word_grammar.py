"""Probe small dictionaries by making one parse inevitable, then introducing ambiguity."""

import json
from dataclasses import asdict, dataclass
from itertools import product
from random import Random

from identify import identify
from indexed import Plan
from route_fold import valid


@dataclass(frozen=True)
class Groups:
    target: str
    array: str
    reverse: bool
    optional: bool
    maximize: bool
    start: int
    unit: int
    absent: int

    def describe(self):
        return {"topology": "word grammar", "operator": "layered dictionary", **asdict(self)}

    def evaluate(self, x):
        words = x[self.array][:: -1 if self.reverse else 1]
        target = x[self.target]
        dp = {0: 0}
        for group in words:
            nxt = dp.copy() if self.optional else {}
            for i, cost in dp.items():
                for w in group:
                    if target.startswith(w, i):
                        j = i + len(w)
                        v = cost + self.start + self.unit * len(w)
                        nxt[j] = (max if self.maximize else min)(nxt.get(j, v), v)
            dp = nxt
        return dp.get(len(target), self.absent)

    def plans(self, s):
        a = s.fields[self.array]
        e = a["element"]
        n = s.fields[a["length"]]["max"]
        m = s.fields[s.fields[self.target]["length"]]["max"]
        if self.start * n + self.unit * m >= 1 << 60:
            return
        yield Plan(
            "word-groups",
            "O(N M group_size word_length)",
            n * m * e["count"]["max_size"] * (e["max_size"] + 3),
            2 * m + 2,
            s.input_bytes() + 16 * m + 65536,
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            const auto& target=x.{self.target};
            const auto& groups=x.{self.array};
            constexpr long long inf={-1 if self.maximize else 1}LL*(1LL<<61);
            vector<long long> dp(target.size()+1,inf);
            dp[0]=0;
            // 一つの組から複数回選ばないように、更新先の表を分ける。
            for(size_t i=0;i<groups.size();++i){{
                vector<long long> next{"=dp" if self.optional else "(dp.size(),inf)"};
                for(const auto& word:groups[{"groups.size()-1-i" if self.reverse else "i"}]){{
                    for(size_t j=0;j+word.size()<=target.size();++j){{
                        if(dp[j]==inf||target.compare(j,word.size(),word))continue;
                        auto& v=next[j+word.size()];
                        v={"max" if self.maximize else "min"}(v,dp[j]+{self.start}LL+{self.unit}LL*(long long)word.size());
                    }}
                }}
                dp.swap(next);
            }}
            return dp.back()==inf?{self.absent}LL:dp.back();
        }}"""


def groups(s, oracle, seed, log, name, e, t, n):
    if s.domain.constraints or len(s.fields) != 4 or s.fields[t]["min"] != 1 or s.fields[n]["min"] != 1:
        return []
    if (
        s.small_bounds(t)[0] != 1
        or s.small_bounds(t)[1] < 3
        or s.small_bounds(n)[0] != 1
        or s.small_bounds(n)[1] < 3
        or s.word_bounds(e, False)[0] != 1
        or s.word_bounds(e, False)[1] < 2
        or s.word_bounds(e["count"], False)[0] != 1
    ):
        return []
    (target,) = s.fields.keys() - {name, t, n}
    letters = sorted(set(e["alphabet"]) & set(s.fields[target]["alphabet"]))
    if len(letters) < 2:
        return []
    a, b = letters[:2]

    def pack(w, rows):
        return {n: len(rows), t: len(w), target: w, name: rows}

    absent = oracle.ask(pack(a, [[b]]))
    unit = oracle.ask(pack(a, [[a]]))
    extra = oracle.ask(pack(a + b, [[a + b]])) - unit
    if not (-(10**9) <= absent < 0 and 0 <= extra < unit <= 10**9):
        return []
    models = [
        Groups(target, name, r, u, m, unit - extra, extra, absent)
        for r, u, m in product((False, True), repeat=3)
        if not (m and not u)
    ]

    def probes():
        for rows in ([[a], [b]], [[a + b], [a], [b]], [[a], [a + b], [b]], [[a], [b], [a]]):
            for w in (a, b, a + b, b + a, a + b + a, a + a):
                yield pack(w, rows)
        rng = Random(seed)
        for i in range(12):
            yield s.draw(rng, i)

    return identify(s, oracle, models, probes(), log)


@dataclass(frozen=True)
class Grammar:
    source: str
    target: str
    array: str
    atom: str
    word: str
    letters: str
    reverse: bool
    cost: int
    rate: int
    absent: int

    def describe(self):
        return {"topology": "word grammar", "operator": "positive rewriting", **asdict(self)}

    def evaluate(self, x):
        # Repeated relaxation with arbitrary (unbinarized) right hand sides.
        target = x[self.target]
        m = len(target)
        d = {(c, i, i + 1): 0 for i, c in enumerate(target)}

        def parse(word, i):
            layer = {i: 0}
            for c in word:
                nxt = {}
                for j, price in layer.items():
                    for k in range(j + 1, m + 1):
                        if (c, j, k) in d:
                            v = price + d[c, j, k]
                            if k not in nxt or v < nxt[k]:
                                nxt[k] = v
                layer = nxt
            return layer

        changed = True
        while changed:
            changed = False
            for rule in x[self.array]:
                a, w = rule[self.atom], rule[self.word]
                if self.reverse:
                    w = w[::-1]
                for i in range(m):
                    for j, value in parse(w, i).items():
                        v = value + self.cost + self.rate * (len(w) - 1)
                        if (a, i, j) not in d or v < d[a, i, j]:
                            d[a, i, j] = v
                            changed = True
        return parse(x[self.source], 0).get(m, self.absent)

    def bounded_evaluate(self, x):
        if len(x[self.target]) <= 12 and len(x[self.array]) <= 16:
            return self.evaluate(x)

    def plans(self, s):
        alphabet = len(self.letters) + 1
        array = s.fields[self.array]
        n = s.fields[array["length"]]["max"]
        m = s.fields[s.fields[self.target]["length"]]["max"]
        w = min(array["element"]["fields"][self.word]["max_size"], m)
        size = alphabet + (w - 1) * n + m
        if (self.cost + self.rate * m) * m * alphabet * 4 >= 1 << 60:
            return
        work = alphabet**3 + (n * w + m) * m * (m + 1) * (m - 1) // 2 + alphabet**2 * m * (m + 1)
        cells = size * (m + 1) ** 2
        yield Plan(
            "word-grammar",
            "O((K L + M) M^3 + alphabet^2 M^2)",
            work,
            cells,
            s.input_bytes() + 8 * cells + 128 * size + 65536,
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            const string& goal=x.{self.target};
            int m=goal.size();
            constexpr string_view alphabet={json.dumps(self.letters)};
            constexpr long long inf=1LL<<60;
            constexpr int root=alphabet.size(),base=root+1;
            vector unit(base,vector<long long>(base,inf));
            for(int i=0;i<base;++i)unit[i][i]=0;
            struct Rule{{int out,left,right;long long cost;}};
            vector<Rule> rules;
            int states=base;
            // 長い置換先は補助記号で二分し、元の費用は最初の規則だけに付ける。
            auto add=[&](int z,const string& w,long long cost){{
                if((int)w.size()>m)return;
                if(w.size()==1){{
                    auto& v=unit[z][alphabet.find(w[0])];
                    v=min(v,cost);
                    return;
                }}
                for(size_t i=0;i+1<w.size();++i){{
                    int u=alphabet.find(w[i]);
                    int v=i+2==w.size()?(int)alphabet.find(w.back()):states++;
                    rules.push_back({{z,u,v,cost}});
                    z=v;
                    cost=0;
                }}
            }};
            add(root,x.{self.source},0);
            for(const auto& item:x.{self.array}){{
                auto w=item.{self.word};
                {"reverse(w.begin(),w.end());" if self.reverse else ""}
                add(alphabet.find(item.{self.atom}),w,{self.cost}LL+{self.rate}LL*((long long)w.size()-1));
            }}
            // 1 文字から 1 文字への置換を先にまとめる。
            for(int k=0;k<base;++k)for(int i=0;i<base;++i)for(int j=0;j<base;++j)
                unit[i][j]=min(unit[i][j],unit[i][k]+unit[k][j]);
            vector dp(m+1,vector(m+1,vector<long long>(states,inf)));
            // 各記号から目標の部分文字列を作る最小費用を短い順に求める。
            for(int len=1;len<=m;++len)for(int l=0;l+len<=m;++l){{
                int r=l+len;
                auto& dest=dp[l][r];
                if(len==1)dest[alphabet.find(goal[l])]=0;
                for(int k=l+1;k<r;++k)for(auto [z,a,b,c]:rules)
                    dest[z]=min(dest[z],dp[l][k][a]+dp[k][r][b]+c);
                for(int i=0;i<base;++i)for(int j=0;j<base;++j)
                    dest[i]=min(dest[i],unit[i][j]+dest[j]);
            }}
            return dp[0][m][root]==inf?{self.absent}LL:dp[0][m][root];
        }}"""


def infer_grammar(s, oracle, seed, log):
    if s.kind not in ("int", "int64") or s.domain.cases or s.shifted:
        return []
    arrays = [k for k, f in s.fields.items() if f["type"] == "array"]
    texts = [k for k, f in s.fields.items() if f.get("implicit_length")]
    if len(arrays) != 1 or not texts:
        return []
    (name,) = arrays
    n = s.fields[name]["length"]
    e = s.fields[name]["element"]
    if e["type"] == "group" and len(texts) == 1:
        return groups(s, oracle, seed, log, name, e, s.fields[texts[0]]["length"], n)
    if e["type"] != "record" or len(texts) != 2 or len(s.fields) != 6 or len(e["fields"]) != 2:
        return []
    attrs = {v["type"]: k for k, v in e["fields"].items()}
    if set(attrs) != {"char", "word"}:
        return []
    ch, word = attrs["char"], attrs["word"]
    source, target = texts
    left, right = (s.fields[t]["length"] for t in texts)
    if s.domain.constraints and s.domain.constraints != [{"kind": "bound", "left": left, "right": right}]:
        return []
    specs = [s.fields[source], s.fields[target], e["fields"][ch], e["fields"][word]]
    letters = sorted(set.intersection(*(set(t["alphabet"]) for t in specs)))
    alphabet = "".join(sorted(set.union(*(set(t["alphabet"]) for t in specs))))
    if (
        len(letters) < 3
        or not alphabet.isascii()
        or any(s.small_bounds(k)[0] != 1 or not 3 <= s.small_bounds(k)[1] <= 12 for k in (left, right, n))
        or s.word_bounds(specs[-1], False)[0] != 1
        or s.word_bounds(specs[-1], False)[1] < 2
    ):
        return []
    a, b, c = letters[:3]

    def pack(u, v, rules):
        return {
            left: len(u),
            right: len(v),
            n: len(rules),
            name: [{ch: i, word: w} for i, w in rules],
            source: u,
            target: v,
        }

    absent = oracle.ask(pack(a, b, [(c, b)]))
    cost = oracle.ask(pack(a, b, [(a, b)]))
    rate = oracle.ask(pack(a, b + b, [(a, b + b)])) - cost
    if not (-(10**9) <= absent < 0 and 0 <= cost <= 10**9 and 0 <= rate <= 10**9):
        return []
    models = [Grammar(source, target, name, ch, word, alphabet, r, cost, rate, absent) for r in (True, False)]

    def probes():
        for v in (b + c, c + b):
            yield pack(a, v, [(a, b + c)])
        # Include chains and cycles of unit rules, and a nested expansion.
        for rules in (
            [(a, b), (b, c)],
            [(a, b), (b, a), (b, c)],
            [(a, b + b), (b, c)],
            [(a, b + c), (b, a + a)],
        ):
            for v in (a, b, c, c + c, a + a + c, c + a + a):
                yield pack(a, v, rules)
        rng = Random(seed)
        for i in range(20):
            yield s.draw(rng, i)

    return identify(s, oracle, models, (x for x in probes() if valid(s, x)), log)


@dataclass(frozen=True)
class Concatenation:
    words: str
    steps: str
    largest: bool
    reverse: bool

    def describe(self):
        return {"topology": "words", "operator": "lex-product", **asdict(self)}

    def evaluate(self, x):
        word = ""
        select = max if self.largest else min
        for _ in range(x[self.steps]):
            word = select((w[::-1] if self.reverse else w) + word for w in x[self.words])
        return word

    def bounded_evaluate(self, x):
        if len(x[self.words]) * x[self.steps] ** 2 < 100000:
            return self.evaluate(x)

    def plans(self, s):
        a = s.fields[self.words]
        n, k = (s.fields[t]["max"] for t in (a["length"], self.steps))
        u = a["element"]["max_size"]
        if u * k >= 2**30:
            return
        yield Plan(
            "lex-product",
            "O(N L + K L²)",
            3 * n * u + 5 * k * u * u,
            k * u + u * u,
            s.input_bytes() + 4 * k * u + 32 * n + 4 * u * u + 65536,
            "char",
        )

    def cpp(self, plan):
        compare = ">" if self.largest else "<"
        return f"""
        Answer solve(const Input& x){{
            vector<string> words=x.{self.words};
            {"for(auto& w:words)reverse(w.begin(),w.end());" if self.reverse else ""}
            // 末尾に何を付けても劣る語を除く。残る候補は一つの語の接頭辞になる。
            string key;
            for(const auto& w:words){{
                string a=w+char({0 if self.largest else 127});
                if(key.empty() || a{compare}key)key=a;
            }}
            key.pop_back();
            int l=key.size();
            vector<bool> take(l+1);
            for(const auto& w:words)if(key.starts_with(w))take[w.size()]=true;
            string rev;
            rev.reserve(l*x.{self.steps});
            vector<int> lcp(l+1);
            // 先頭に付ける接頭辞の長さを変え、残りの共通部分を一度に飛ばす。
            auto better=[&](int a,int b){{
                auto at=[&](int len,int pos)->int{{
                    if(pos<len)return key[pos];
                    pos-=len;
                    return pos<ssize(rev)?rev[rev.size()-1-pos]:-1;
                }};
                for(int i=0;i<max(a,b);++i){{
                    int u=at(a,i),v=at(b,i);
                    if(u!=v)return u{compare}v;
                }}
                int j=max(a,b)+lcp[abs(a-b)];
                return at(a,j){compare}at(b,j);
            }};
            for(int t=0;t<x.{self.steps};++t){{
                int best=l;
                for(int a=1;a<l;++a)if(take[a] && better(a,best))best=a;
                // 逆順に保持し、短いずれに対する最長共通接頭辞を一文字ずつ更新する。
                for(int i=best-1;i>=0;--i){{
                    for(int d=1;d<=l;++d)
                        lcp[d]=d<=ssize(rev) && rev[rev.size()-d]==key[i]?1+lcp[d]:0;
                    rev.push_back(key[i]);
                }}
            }}
            reverse(rev.begin(),rev.end());
            return rev;
        }}"""


def infer_concat(s, oracle, log):
    if (
        s.kind != "string"
        or s.labels
        or s.witness
        or s.domain.cases
        or s.domain.constraints
        or s.shifted
        or len(s.fields) != 3
        or len(s.lengths) != 1
    ):
        return []
    (n,) = s.lengths
    words = [k for k, f in s.fields.items() if f.get("element", {}).get("type") == "word"]
    if len(words) != 1:
        return []
    (name,) = words
    (k,) = s.fields.keys() - {n, name}
    e = s.fields[name]["element"]
    if (
        s.fields[k]["type"] != "int"
        or s.fields[k]["min"] != 1
        or s.fields[n]["min"] != 1
        or e["min_size"] != 1
        or e["max_size"] > 200
        or e.get("total")
        or len(e["alphabet"]) < 2
        or s.word_bounds(e, False)[0] != 1
        or s.word_bounds(e, False)[1] < 3
        or any(s.small_bounds(t)[0] != 1 or not 3 <= s.small_bounds(t)[1] <= 18 for t in (n, k))
    ):
        return []
    a, b = e["alphabet"][:2]
    probes = [
        {n: len(row), name: row, k: t}
        for row in ([a + b], [a, b], [b, b + a], [b, b + a, b + a + b], [a, a + b, a + a])
        for t in (1, 2, 3)
    ]
    return identify(
        s, oracle, [Concatenation(name, k, d, r) for d, r in product((False, True), repeat=2)], probes, log
    )
