"""Learn a dictionary of admissible segments and the reduction over their endpoints."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from identify import identify
from indexed import Plan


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
    if schema.kind not in ("int", "int64", "modular") or schema.domain.constraints:
        return []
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
