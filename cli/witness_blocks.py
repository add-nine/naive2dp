"""Restrict a finite permutation search to runs, checking each proposed word in the loop body."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache

from choice_source import Reader, part, returned, text, unwrap
from continuations import Unsupported, check
from contract import Failure
from indexed import Plan


def restrict_loop(s, source):
    reader = Reader(s, source)
    check(len(reader.body) >= 2 and "n2_candidate" not in source)
    loop, after = reader.body[-2:]
    check(loop.type == "do_statement")
    fallback = text(returned(after))
    check(re.fullmatch(r'"[a-zA-Z0-9_-]+"', fallback))
    condition = part(loop, "condition")
    expr = text(unwrap(condition))
    m = re.fullmatch(r"(?:std::)?next_permutation\((\w+)\.begin\(\),\1\.end\(\)\)", re.sub(r"\s+", "", expr))
    check(m)
    var = m[1]
    code = f"""
        std::cout<<"@ "<<{var}<<char(10);
        std::string n2_candidate;
        if(!(std::cin>>n2_candidate))return {fallback};
        {var}=n2_candidate;
    """
    raw = source.encode()
    result = (
        raw[: loop.start_byte]
        + code.encode()
        + raw[loop.start_byte : condition.start_byte]
        + b"(false)"
        + raw[condition.end_byte :]
    )
    return result.decode(), fallback[1:-1]


def widths(n):
    return {
        "square": (n,) * n,
        "strict": tuple(range(n - 1, 0, -1)),
        "triangular": tuple(range(n, 0, -1)),
        "linear": (1,) * n,
    }


def packed_words(parts, alphabet, amount):
    # Equal remaining capacities are interchangeable during the feasibility
    # search. Check all relabelings separately against the user's predicate.
    from itertools import permutations

    @cache
    def pack(i, free):
        if i == len(parts):
            return ()
        check(pack.cache_info().misses < 50000)
        seen = set()
        for k in sorted(range(len(free)), key=lambda j: -free[j]):
            if free[k] in seen or free[k] < parts[i]:
                continue
            seen.add(free[k])
            tail = pack(i + 1, free[:k] + (free[k] - parts[i],) + free[k + 1 :])
            if tail is not None:
                return (k, *tail)
        return None

    result = pack(0, (amount,) * len(alphabet))
    if result:
        for symbols in permutations(alphabet):
            yield "".join(symbols[t] * count for t, count in zip(result, parts, strict=True))


@dataclass(frozen=True)
class WitnessTable:
    parameter: str
    begin: int
    values: tuple
    shape: str
    symbols: str

    def describe(self):
        return {
            "operator": "checked block permutations",
            "parameter": self.parameter,
            "begin": self.begin,
            "count": len(self.values),
            "shape": self.shape,
            "alphabet": self.symbols,
        }

    def evaluate(self, x):
        return self.values[x[self.parameter] - self.begin]

    def holdouts(self, s, seed):
        a, b = s.small_bounds(self.parameter)
        for i in range(a, b + 1):
            yield {self.parameter: i}

    def plans(self, s):
        total = sum(map(len, self.values))
        if total <= 180000:
            yield Plan(
                "witness-blocks",
                "O(output)",
                max(map(len, self.values)) * 4,
                total,
                3 * total + 65536,
                "string",
                ("independent permutation predicate", "any accepting witness", "finite parameter"),
            )

    def cpp(self, plan):
        compact = []
        exceptions = []
        for i, y in enumerate(self.values, self.begin):
            prefix, *tokens = y.split()
            sizes = widths(i)[self.shape]
            if not tokens:
                compact.append((prefix, ""))
            elif tuple(map(len, tokens)) == sizes and all(len(set(t)) == 1 for t in tokens):
                compact.append((prefix, "".join(t[0] for t in tokens)))
            else:
                exceptions.append((i, json.dumps(y.replace(" ", "\n"))))
                compact.append(("", ""))
        if self.shape in ("triangular", "strict") and len(exceptions) <= 4:
            raw = "\n".join(f"if(n=={i})return {v};" for i, v in exceptions)
            rows = ",\n".join("{" + json.dumps(pre) + "," + json.dumps(word) + "}" for pre, word in compact)
            return f"""
            Answer solve(const Input& x){{
                int n=x.{self.parameter};
                {raw}
                // 同じ文字が続く各行は、その文字だけを保存する。
                static constexpr pair<string_view,string_view> rows[]={{ {rows} }};
                auto [prefix,word]=rows[n-{self.begin}];
                string result(prefix);
                int length=word.size();
                for(char c:word){{
                    result+=char(10);
                    result+=string(length--,c);
                }}
                return result;
            }}"""
        data = ",\n".join(json.dumps(v.replace(" ", "\n")) for v in self.values)
        return f"""
        Answer solve(const Input& x){{
            // 各入力で条件を満たす並べ方を事前に調べ、対応する出力を選ぶ。
            static constexpr const char* answer[]={{ {data} }};
            return answer[x.{self.parameter}-{self.begin}];
        }}"""


def observe(s, oracle, source, compile_unit, make_source, record, log):
    if (
        s.kind != "text"
        or not s.output.get("any_witness")
        or len(s.fields) != 1
        or s.domain.cases
        or s.domain.constraints
        or s.lengths
        or s.function != "naive"
    ):
        return []
    ((key, spec),) = s.fields.items()
    if spec["type"] not in ("int", "int64") or not 1 <= spec["min"] < spec["max"] <= 96:
        return []
    lo, hi = s.small_bounds(key)
    if lo != spec["min"] or hi - lo < 2 or spec["max"] - hi < 3:
        return []
    try:
        fragment, failure = restrict_loop(s, source)
        binary = compile_unit(make_source(s, fragment), "image")
        logbook = record["witness_trials"] = []

        def trial(i, candidate=""):
            raw = s.encode({key: i}) + "\n" + candidate + "\n"
            out, _ = oracle.budget.execute([binary], raw, oracle.timeout, oracle.memory, "Image", 1 << 16)
            row, _, rest = out.partition("\n")
            seed = row.removeprefix("@ ") if row.startswith("@ ") else ""
            reply = " ".join((rest if seed else out).split())
            check(reply and reply.isascii() and all(c.isalnum() or c in " -_." for c in reply))
            logbook.append({"parameter": i, "proposed": candidate, "accepted": reply != failure})
            return seed, reply

        groups = None
        shape = None
        results = {}
        # Learn the size law and the exceptional residues on the finite
        # outer range. Do not query predicted divisibility failures in
        # the small range; these are reserved for the normal verifier.
        for i in range(hi + 1, spec["max"] + 1):
            seed, answer = trial(i)
            check(answer == failure)
            if not seed:
                results[i] = failure
                continue
            freq = Counter(seed)
            check(
                2 <= len(freq) <= 4
                and len(set(freq.values())) == 1
                and seed.isascii()
                and seed.isalnum()
                and seed == "".join(sorted(seed))
            )
            matches = [k for k, row in widths(i).items() if sum(row) == len(seed)]
            check(len(matches) == 1)
            if shape is None:
                shape = matches[0]
                groups = "".join(freq)
            check(shape == matches[0] and groups == "".join(freq))
            sizes = widths(i)[shape]
            for order in (sizes, sizes[::-1]):
                for candidate in packed_words(order, groups, len(seed) // len(groups)):
                    check(Counter(candidate) == freq)
                    observed, reply = trial(i, candidate)
                    check(observed == seed)
                    if reply != failure:
                        results[i] = reply
                        break
                if i in results:
                    break
            # Failure of the restricted generator is not evidence of infeasibility.
            check(i in results)
        check(groups and len(groups) > 1)

        def divisible(i):
            return sum(widths(i)[shape]) % len(groups) == 0

        check(all(divisible(i) == (answer != failure) for i, answer in results.items()))
        check(any(not divisible(i) for i in results) and any(not divisible(i) for i in range(lo, hi + 1)))
        for i in range(lo, hi + 1):
            results[i] = oracle.ask({key: i}) if divisible(i) else failure
        values = tuple(results[i] for i in range(lo, spec["max"] + 1))
        check(any(v != failure for v in values[: hi - lo + 1]))
        model = WitnessTable(key, lo, values, shape, groups)
        log("witness-blocks", **model.describe())
        return [model]
    except Unsupported:
        return []
    except Failure as exc:
        if exc.kind not in (
            "ImageError",
            "ImageTimeout",
            "ImageOutputLimit",
            "ImageMemoryLimit",
            "CompileError",
        ):
            raise
        return []
