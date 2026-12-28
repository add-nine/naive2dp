"""Learn a dictionary of admissible segments and the reduction over their endpoints."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from contract import cpp_char
from identify import identify
from indexed import Plan
from residual import Control


@dataclass(frozen=True)
class DictionaryFold:
    text: str
    patterns: str
    language: str
    pack: bool
    collection: bool
    alphabet: str
    mod: int = 0
    depth: int = 0

    def describe(self):
        return {"topology": "segments", "learner": "dictionary", **asdict(self)}

    def evaluate(self, x):
        # Try every cut. No failure links, greedy choices or dominance shortcuts.
        words = x[self.patterns] if self.collection else [x[self.patterns]]
        valid = set(words)
        if self.language != "exact":
            valid = {
                w[:i] if self.language == "prefix" else w[-i:] for w in words for i in range(1, len(w) + 1)
            }
        if self.mod:
            # Count distinct words, even when several cuts produce the same text.
            words = [set() for _ in range(x[self.text] + 1)]
            words[0].add("")
            for i in range(1, len(words)):
                for w in valid:
                    if len(w) <= i:
                        words[i].update(t + w for t in words[i - len(w)])
            return len(words[-1]) % self.mod
        s = x[self.text]
        dp = [0]
        for i in range(1, len(s) + 1):
            choices = [dp[j] + 1 for j in range(i) if dp[j] >= 0 and s[j:i] in valid]
            dp.append(max([dp[-1], *choices]) if self.pack else min(choices, default=-1))
        return dp[-1]

    def plans(self, schema):
        spec = schema.fields[self.patterns]
        n = schema.fields[self.text if self.mod else schema.fields[self.text]["length"]]["max"]
        k = schema.fields[spec["length"]]["max"]
        total = k
        if self.collection:
            word = spec["element"]
            total = min(k * word["max_size"], word.get("total", k * word["max_size"]))
        if max(n, total) >= 2**30:
            return
        if self.mod:
            a = len(self.alphabet)
            nodes = min(1 + total, sum(a**i for i in range(self.depth + 1)))
            states = nodes << self.depth
            yield Plan(
                "dictionary-language",
                "O(N × trie × alphabet × 2^D)",
                a * (total + n * states),
                2 * states,
                schema.input_bytes() + 16 * states + 16 * (a + 5) * nodes,
            )
            return
        # Only exact covers can need more than one predecessor per endpoint.
        visits = 1
        if self.collection and not self.pack and self.language == "exact":
            visits = min(k, word["max_size"], n)
        size = (len(self.alphabet) + 5) * (total + 1) + n + 1
        yield Plan(
            "dictionary-fold",
            "O(alphabet × total length + N × matches per end)",
            4 * size + n * (4 + visits),
            size,
            8 * size + schema.input_bytes() + (32 * k if self.collection else 0),
        )

    def cpp(self, plan):
        s = Path(__file__).with_name("dictionary.cpp.in").read_text()
        reverse = self.language == "suffix"
        # For prefix-closed covers, truncating a cover gives a cover of
        # every prefix. The earliest predecessor therefore dominates.
        if self.pack:
            step = """// 短い一致ほど、その左に置ける区間が多い。
            dp[i]=dp[i-1];
            if(auto u=out[v])dp[i]=max(dp[i],dp[i-depth[u]]+1);"""
        elif self.language == "exact":
            step = """// 末尾に一致した単語を一つずつ最後の区間にする。
            for(int u=out[v];u;u=out[fail[u]])dp[i]=min(dp[i],dp[i-depth[u]]+1);"""
        else:
            step = """// 使える語の接頭辞も使えるので、最も長い一致だけでよい。
            if(v)dp[i]=dp[i-depth[v]]+1;"""
        mark = "out[v]=v;"
        link = "if(out[f])out[v]=out[f];" if self.pack else "if(!out[v])out[v]=out[f];"
        prefix, suffix = s.split("@FOLD")
        if self.mod:
            mark = "out[v]|=1<<(depth[v]-1);"
            link = "out[v]|=out[f];"
            suffix = f"""
            // 直近の各位置で分割できたかをビットで持つ。分割の仕方が複数あっても一度だけ数える。
            constexpr int width=1<<{self.depth},mod={self.mod};
            vector<long long> dp(go.size()*width),next(dp);
            dp[1]=1;
            for(int i=0;i<x.{self.text};++i){{
                fill(next.begin(),next.end(),0);
                for(int v=0;v<int(go.size());++v)for(int mask=1;mask<width;++mask){{
                    auto ways=dp[v*width+mask];
                    if(!ways)continue;
                    for(int u:go[v]){{
                        int m=(mask*2)%width+bool(mask&out[u]);
                        auto& dest=next[u*width+m];
                        dest=(dest+ways)%mod;
                    }}
                }}
                dp.swap(next);
            }}
            long long ans=0;
            for(int i=1;i<int(dp.size());i+=2)ans=(ans+dp[i])%mod;
            return ans;
            }}"""
        s = prefix + suffix
        for key, value in {
            "SIGMA": str(len(self.alphabet)),
            "TERMINAL": mark if self.language == "exact" else "",
            "TEXT": self.text,
            "WORDS": f"for(const auto& word:x.{self.patterns})add(word);"
            if self.collection
            else f"add(x.{self.patterns});",
            "LETTER": "word[word.size()-1-i]" if reverse else "word[i]",
            "MARK": mark if self.language != "exact" else "",
            "READ": "n-i" if reverse else "i-1",
            "LINK": link,
            "STEP": step,
            "ALPHABET": json.dumps(self.alphabet),
        }.items():
            s = s.replace("@" + key, value)
        return s


def infer_dictionary(schema, oracle, seed, log):
    if schema.kind == "vector":
        return infer_trie(schema, oracle, seed, log)
    if schema.kind not in ("int", "int64", "modular") or schema.domain.constraints:
        return []
    if schema.kind == "modular" and len(schema.lengths) == 3:
        return infer_substitution(schema, oracle, seed, log)
    fields = schema.fields
    keys = [k for k in fields if k not in schema.lengths]
    if len(keys) != 2 or any(schema.small_bounds(k)[1] > 64 for k in schema.lengths):
        return []
    if schema.kind == "modular":
        from state_summary import samples

        if len(fields) != 3:
            return []
        for t, w in (keys, keys[::-1]):
            item = fields[w].get("element", {})
            if (
                item.get("type") != "word"
                or fields[t]["type"] not in ("int", "int64")
                or fields[t]["min"] < 0
            ):
                continue
            alphabet = "".join(sorted(set(item["alphabet"])))
            depth = item["max_size"]
            top = schema.small_bounds(t)[1]
            if not 1 <= depth <= 16 or top > 16 or len(alphabet) ** top > 32768:
                return []
            models = [
                DictionaryFold(t, w, lang, False, True, alphabet, schema.output["modulus"], depth)
                for lang in ("exact", "prefix", "suffix")
            ]
            return identify(schema, oracle, models, samples(schema, seed, 64), log)
        return []
    alphabets = []
    for key in keys:
        f = fields[key]
        if f["type"] == "array" and f["element"]["type"] == "word":
            f = f["element"]
            if schema.word_bounds(f, False)[1] > 64:
                return []
        elif f["type"] != "string" or f.get("offset"):
            return []
        alphabets.append(f["alphabet"])
    common = sorted(set.intersection(*map(set, alphabets)))
    if len(common) < 2:
        return []
    alphabet = "".join(sorted(set("".join(alphabets))))
    models = [
        DictionaryFold(t, w, lang, pack, fields[w]["type"] == "array", alphabet)
        for t, w in (keys, keys[::-1])
        if fields[t]["type"] == "string"
        for lang in ("exact", "prefix", "suffix")
        for pack in (True, False)
    ]

    models.extend(containment(schema, oracle, keys, common))

    def probes():
        # Random large alphabets almost never produce overlapping matches.
        rng = random.Random(seed ^ 0xCA73)
        for trial in range(80):
            x = schema.draw(rng, trial)

            def narrow(word, trial=trial):
                return "".join(rng.choices(common[:2], k=len(word))) if trial >= 2 else word

            for k in keys:
                x[k] = narrow(x[k]) if isinstance(x[k], str) else list(map(narrow, x[k]))
            yield x

    return identify(schema, oracle, models, probes(), log)


@dataclass(frozen=True)
class Containment:
    text: str
    pattern: str
    gaps: bool
    absent: int
    present: int

    def describe(self):
        return dict(topology="all intervals", operator="containment", **asdict(self))

    def evaluate(self, x):
        s, w = x[self.text], x[self.pattern]

        def hit(a):
            if not self.gaps:
                return w in a
            it = iter(a)
            return all(c in it for c in w)

        return sum(
            self.present if hit(s[i:j]) else self.absent
            for i in range(len(s))
            for j in range(i + 1, len(s) + 1)
        )

    def bounded_evaluate(self, x):
        if len(x[self.text]) <= 80 and len(x[self.pattern]) <= 256:
            return self.evaluate(x)

    def plans(self, s):
        n, m = (s.fields[s.fields[k]["length"]]["max"] for k in (self.text, self.pattern))
        if (
            max(abs(self.present), abs(self.absent)) * n * (n + 1) // 2
            >= 2 ** (31 if s.kind == "int" else 62)
            or n + m >= 1 << 29
        ):
            return
        cells = m + 1 if self.gaps else n + m + 1
        yield Plan(
            "substring-ends",
            "O(N M)" if self.gaps else "O(N + M)",
            3 * n * (m + 1) if self.gaps else 8 * (n + m),
            cells,
            65536 + s.input_bytes() + 8 * cells,
            "int64",
        )

    def cpp(self, plan):
        from linear_fit import linear_cpp

        if self.gaps:
            init = "vector<int> start(m+1);"
            move = """// 同じ位置を二度選ばないように、長い接頭辞から更新する。
            start[0]=i+1;
            for(int j=m;j>0;--j)if(s[i]==t[j-1])start[j]=start[j-1];
            last=start[m];"""
        else:
            init = "auto z=atcoder::z_algorithm(t+s);"
            move = "if(i+1>=m && z[i+1]>=m)last=i+2-m;"
        score = linear_cpp((self.present, self.absent), ("last", "(i+1-last)"))
        return f"""{"#include <atcoder/string>" if not self.gaps else ""}
        Answer solve(const Input& x){{
            const auto& s=x.{self.text};
            const auto& t=x.{self.pattern};
            int m=t.size();
            {init}
            long long ans=0,last=0;
            for(int i=0;i<ssize(s);++i){{
                {move}
                // 右端を固定すると、条件を満たす左端は先頭の last 個になる。
                ans+={score};
            }}
            return ans;
        }}"""


def containment(s, oracle, keys, common):
    from route_fold import valid

    if len(s.lengths) != 2 or not all(s.fields[t]["type"] == "string" for t in keys):
        return []
    if any(s.fields[k]["min"] != 1 for k in s.lengths):
        return []
    models = []
    for text, pattern in (keys, keys[::-1]):
        n, m = (s.fields[k]["length"] for k in (text, pattern))
        if not (
            s.small_bounds(n)[0] == s.small_bounds(m)[0] == 1
            and s.small_bounds(n)[1] >= 3
            and s.small_bounds(m)[1] >= 2
        ):
            continue

        def point(a, b, n=n, m=m, text=text, pattern=pattern):
            return {text: a, pattern: b, n: len(a), m: len(b)}

        a, b = common[:2]
        if any(not valid(s, point(u, v)) for u, v in ((a, b), (a, a), (a + b + a, a + a))):
            continue
        yes = oracle.ask(point(a, a))
        no = oracle.ask(point(a, b))
        if yes == no:
            continue

        # The mixed boundary difference cancels every proper subinterval.
        def weight(w, point=point, t=a + a):
            return oracle.ask(point(w, t))

        score = weight(a + b + a) - weight(a + b) - weight(b + a) + weight(b)
        if score in (no, yes):
            models.append(Containment(text, pattern, score == yes, no, yes))
    return models


@dataclass(frozen=True)
class Substitution:
    text: str
    tokens: tuple
    symbols: str
    wildcard: str
    machine: Control
    mod: int

    def describe(self):
        return dict(topology="substitution", operator="distinct words", **asdict(self))

    def evaluate(self, x):
        # Follow all possible tokenizations of one concrete prefix. A
        # continuation is a destination and the unread suffix of a token.
        from collections import Counter

        dp = {frozenset({(0, "")}): 1}
        for letter in x[self.text]:
            nxt = Counter()
            for state, w in dp.items():
                pending = set()
                for q, left in state:
                    if left:
                        pending.add((q, left))
                    else:
                        for t, e in zip(self.tokens, self.machine.edges[q], strict=True):
                            if e:
                                pending.add((e[0], x[t]))
                for c in self.symbols if letter == self.wildcard else letter:
                    dest = frozenset((q, r[1:]) for q, r in pending if r[0] in (self.wildcard, c))
                    if dest:
                        nxt[dest] = (nxt[dest] + w) % self.mod
            dp = nxt
        return (
            sum(
                v
                for state, v in dp.items()
                if any(not r and self.machine.final[q] is not None for q, r in state)
            )
            % self.mod
        )

    def bounded_evaluate(self, x):
        if len(x[self.text]) <= 28 and all(len(x[t]) <= 16 for t in self.tokens):
            return self.evaluate(x)

    def paths(self):
        # All sources with the same label and destination share the
        # internal nodes of a single path through the token.
        for j, t in enumerate(self.tokens):
            groups = {}
            for i, row in enumerate(self.machine.edges):
                if e := row[j]:
                    groups[e[0]] = groups.get(e[0], 0) | (1 << i)
            for dest, sources in groups.items():
                yield t, sources, dest

    def plans(self, s):
        def high(f):
            return s.fields[s.fields[f]["length"]]["max"]

        bits = len(self.machine.edges) + sum(high(t) - 1 for t, a, b in self.paths())
        n = high(self.text)
        if bits > 21 or n >= 1 << 28:
            return
        states = 1 << bits
        yield Plan(
            "substitution",
            "O((N+D) 2^D)",
            (3 * n + 3 * bits) * states,
            7 * states,
            65536 + s.input_bytes() + 40 * states,
            "modint",
            ("union of all segmentations of each concrete prefix",),
        )

    def cpp(self, plan):
        expand = "".join(f"expand(x.{t},{sources},{dest});" for t, sources, dest in self.paths())
        final = sum(1 << i for i, v in enumerate(self.machine.final) if v is not None)
        return f"""#include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            constexpr string_view letters={json.dumps(self.symbols)};
            constexpr char any={cpp_char(self.wildcard)};
            // 一つの記号を、対応する入力文字列を読む経路に置き換える。
            vector<array<int,2>> edge({len(self.machine.edges)});
            auto expand=[&](const string& word,unsigned sources,int dest){{
                for(int j=0;j<ssize(word);++j){{
                    int to=dest;
                    if(j+1<ssize(word)){{to=edge.size();edge.emplace_back();}}
                    for(unsigned m=sources;m;m&=m-1)for(int c=0;c<2;++c)
                        if(word[j]==any || word[j]==letters[c])edge[countr_zero(m)][c]|=1<<to;
                    sources=1U<<to;
                }}
            }};
            {expand}
            // 同じ文字列に複数の分割があっても、到達先の集合で一度だけ数える。
            vector<int> id(1<<edge.size(),-1),states={{1}};
            id[1]=0;
            vector<array<int,2>> go;
            for(int i=0;i<ssize(states);++i){{
                array<int,2> row={{-1,-1}};
                for(int c=0;c<2;++c){{
                    int next=0;
                    for(unsigned m=states[i];m;m&=m-1)next|=edge[countr_zero(m)][c];
                    if(!next)continue;
                    if(id[next]<0){{
                        id[next]=states.size();
                        states.push_back(next);
                    }}
                    row[c]=id[next];
                }}
                go.push_back(row);
            }}
            // 確定した文字はその文字だけ、未確定なら両方を試す。
            vector<Mint> dp(states.size()),next(dp);
            dp[0]=1;
            for(char ch:x.{self.text}){{
                ranges::fill(next,Mint(0));
                for(int i=0;i<ssize(states);++i)if(dp[i].val())
                    for(int c=0;c<2;++c)
                        if((ch==any || ch==letters[c]) && go[i][c]>=0)next[go[i][c]]+=dp[i];
                dp.swap(next);
            }}
            Mint ans=0;
            for(int i=0;i<ssize(states);++i)if(states[i]&{final})ans+=dp[i];
            return ans.val();
        }}"""


def infer_substitution(s, oracle, seed, log):
    from history import challenges
    from residual import Unsupported, membership

    tokens = [k for k, t in s.fields.items() if t["type"] == "string"]
    if (
        len(s.lengths) != 3
        or len(tokens) != 3
        or len(s.fields) != 6
        or s.shifted
        or s.exponential
        or s.domain.cases
        or s.output["modulus"] < 3
        or {s.fields[k]["length"] for k in tokens} != s.lengths
    ):
        return []
    alphabet = sorted(set(s.fields[tokens[0]]["alphabet"]))
    if (
        len(alphabet) != 3
        or not "".join(alphabet).isascii()
        or any(sorted(set(s.fields[k]["alphabet"])) != alphabet for k in tokens)
    ):
        return []
    if any(s.fields[k]["min"] != 1 or s.small_bounds(k)[0] != 1 for k in s.lengths):
        return []

    def limit(t):
        return s.small_bounds(s.fields[t]["length"])[1]

    def obj(a, words):
        result = dict(zip(a, words, strict=True))
        return {**result, **{s.fields[t]["length"]: len(result[t]) for t in a}}

    models = []
    experiments = []
    for f in tokens:
        hi = min(12, limit(f))
        rest = tuple(t for t in tokens if t != f)
        order = (f, *rest)
        if hi < 5 or min(map(limit, rest)) < 2:
            continue
        for wild in alphabet:
            chars = "".join(c for c in alphabet if c != wild)
            a, b = chars
            if oracle.ask(obj(order, (wild, a, b))) != 2:
                continue

            # Replacing each token by a different single letter makes
            # the factorization unique. Observe the outer language alone.
            def allowed(w, order=order, a=a, b=b, chars=chars):
                if not w:
                    return True
                y = oracle.ask(obj(order, ("".join(chars[int(c)] for c in w), a, b)))
                if y not in (0, 1):
                    raise Unsupported("non-Boolean concrete membership")
                return bool(y)

            try:
                machine, evidence = membership(allowed, hi, challenges(hi, seed))
            except Unsupported:
                continue
            model = Substitution(f, rest, chars, wild, machine, s.output["modulus"])
            log(
                "history",
                mode="substitution",
                histories=evidence["tested_histories"],
                states=len(machine.edges),
            )
            models.append(model)
            rng = random.Random(seed ^ 0x7C35)
            for w, u, v in [
                (wild * 3, a, a),
                (wild * 4, wild, wild),
                (a * 4, a, a * 2),
                (wild * 3, a + wild, wild + b),
                (b * 4, wild, b),
            ]:
                experiments.append(obj(order, (w, u, v)))
            for _ in range(18):
                experiments.append(
                    obj(
                        order,
                        ["".join(rng.choices(alphabet, k=rng.randint(1, min(limit(t), 7)))) for t in order],
                    )
                )
    return identify(s, oracle, models, experiments, log) if models else []


@dataclass(frozen=True)
class TrieSubsets:
    field: str
    alphabet: str
    reverse: bool
    table: tuple
    mod: int

    def describe(self):
        return {"topology": "binary trie", "operator": "subset fold", **asdict(self)}

    def evaluate(self, x):
        a, b = self.alphabet
        selected = set()

        def accept(p):
            if not any(w.startswith(p) for w in selected):
                return 0
            return self.table[3 * (p in selected) + accept(p + a) + accept(p + b)]

        words = [w[::-1] if self.reverse else w for w in x[self.field]]
        counts = [0] * len(words)
        for mask in range(1, 1 << len(words)):
            selected = {v for i, v in enumerate(words) if mask >> i & 1}
            counts[mask.bit_length() - 1] += accept("")
        for i in range(1, len(words)):
            counts[i] = (counts[i] + counts[i - 1]) % self.mod
        return [v % self.mod for v in counts]

    def bounded_evaluate(self, x):
        if len(x[self.field]) <= 12 and max(map(len, x[self.field]), default=0) <= 64:
            return self.evaluate(x)

    def plans(self, s):
        f = s.fields[self.field]
        n = s.fields[f["length"]]["max"]
        total = min(f["element"].get("total", 1 << 32), n * f["element"]["max_size"])
        if total < 1 << 29:
            yield Plan(
                "trie-subsets",
                "O(sum of word lengths)",
                66 * total,
                6 * total,
                64 * total + 12 * n + s.input_bytes() + 65536,
                "modint",
                ("one bit per child", "symmetric child rule", "empty subtree has state zero"),
            )

    def cpp(self, plan):
        return f"""
        #include <atcoder/modint>
        Answer solve(const Input& x){{
            using Mint=atcoder::static_modint<{self.mod}>;
            struct Node{{
                int next[2]={{0,0}};
                Mint ends=1,all=1,yes=0;
            }};
            constexpr int rule[]={{{", ".join(map(str, self.table))}}};
            vector<Node> nodes(2);
            Answer ans;
            for(auto word:x.{self.field}){{
                {"reverse(word.begin(),word.end());" if self.reverse else ""}
                vector<int> path{{1}};
                for(char c:word){{
                    int v=path.back(),d=c!={cpp_char(self.alphabet[0])};
                    if(!nodes[v].next[d]){{
                        nodes[v].next[d]=nodes.size();
                        nodes.emplace_back();
                    }}
                    path.push_back(nodes[v].next[d]);
                }}
                nodes[path.back()].ends*=2;
                // 追加した単語の祖先だけを更新する。現在の節点で選ぶ単語があるかで分ける。
                for(auto it=path.rbegin();it!=path.rend();++it){{
                    auto& node=nodes[*it];
                    node.all*=2;
                    auto& a=nodes[node.next[0]];
                    auto& b=nodes[node.next[1]];
                    Mint u=a.all-a.yes,v=b.all-b.yes;
                    Mint ways[]={{u*v,u*b.yes+v*a.yes,a.yes*b.yes}};
                    node.yes=0;
                    for(int k=0;k<=2;++k)node.yes+=ways[k]*(rule[k]+(node.ends-1)*rule[k+3]);
                }}
                ans.push_back(nodes[1].yes.val());
            }}
            return ans;
        }}"""


def infer_trie(s, oracle, seed, log):
    from itertools import product

    n = s.output["length"]
    mod = s.output.get("modulus")
    if (
        s.domain.constraints
        or s.domain.cases
        or s.shifted
        or not mod
        or len(s.fields) != 2
        or n not in s.lengths
    ):
        return []
    (name,) = s.fields.keys() - {n}
    f = s.fields[name]
    spec = f.get("element", {})
    if spec.get("type") != "word" or f.get("length") != n or len(spec["alphabet"]) != 2 or f.get("offset"):
        return []
    lo, hi = s.small_bounds(n)
    low, high = s.word_bounds(spec, False)
    if not (lo == 1 and 5 <= hi <= 12 and low == 1 and 3 <= high <= 64 and spec.get("total", 100) >= 16):
        return []
    a, b = spec["alphabet"]

    def point(words):
        return {n: len(words), name: words}

    # At an absent child the state is zero. Vary child states independently
    # by inserting descendants, then repeat with a terminal at their parent.
    models = [
        TrieSubsets(name, a + b, r, (0, *bits), mod)
        for r in (False, True)
        for bits in product(range(2), repeat=5)
    ]
    for words in (
        [a, b],
        [a + a, a + b, b],
        [b, a + a, a],
        [b, a + a, a + b, a],
        [a + b, b + b, a],
        [a, b, a],
        [a, a + b, b + a, b],
    ):
        x = point(words)
        y = oracle.ask(x)
        models = [m for m in models if m.evaluate(x) == y]
        if not models:
            return []
    rng = random.Random(seed)
    pool = [a, b, a + a, a + b, b + a, b + b, b + a + a, a + b + b]
    return identify(s, oracle, models, (point(rng.sample(pool, 5)) for _ in range(28)), log)
