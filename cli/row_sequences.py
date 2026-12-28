"""Recover enumeration order or a partition scale from variable-height answers."""

from dataclasses import asdict, dataclass
from itertools import combinations, combinations_with_replacement, product
from math import comb
from random import Random

from identify import identify
from indexed import Plan
from route_fold import valid


@dataclass(frozen=True)
class Chains:
    width: str
    limit: str
    start: int
    strict: bool
    reverse: bool
    descending: bool

    def describe(self):
        return {"topology": "enumeration", "operator": "ordered tuples", **asdict(self)}

    def evaluate(self, x):
        alphabet = range(self.start, x[self.limit] + self.start)
        if self.descending:
            alphabet = alphabet[::-1]
        rows = list((combinations if self.strict else combinations_with_replacement)(alphabet, x[self.width]))
        if self.reverse:
            rows.reverse()
        return [c for row in rows for c in row]

    def bounded_evaluate(self, x):
        if x[self.limit] <= 10:
            return self.evaluate(x)

    def plans(self, s):
        m = s.fields[self.limit]["max"]
        k = s.fields[self.width]["max"]
        if m > 128:
            return
        count = max(comb(m if self.strict else m + n - 1, n) for n in range(1, k + 1))
        words = count * k
        yield Plan(
            "tuple-list",
            "O(number of rows * width)",
            words * 6,
            words,
            s.input_bytes() + count * (128 + 16 * k) + 65536,
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            Answer rows;
            int n=x.{self.width},m=x.{self.limit};
            vector<long long> row;
            // 残りの要素を選べる範囲で次の値を決め、指定の順に列挙する。
            auto visit=[&](auto&& self,int first)->void{{
                if((int)row.size()==n){{
                    rows.push_back(row);
                    return;
                }}
                int end={"m-n+int(row.size())+1" if self.strict else "m"};
                for(int j=first;j<end;++j){{
                    row.push_back({"m-1-j" if self.descending else "j"}+{self.start});
                    self(self,j+{int(self.strict)});
                    row.pop_back();
                }}
            }};
            visit(visit,0);
            {"reverse(rows.begin(),rows.end());" if self.reverse else ""}
            return rows;
        }}"""


@dataclass(frozen=True)
class Aligned:
    low: str
    high: str
    base: int

    def describe(self):
        return {"topology": "enumeration", "operator": "aligned decomposition", **asdict(self)}

    def evaluate(self, x):
        lo, hi = x[self.low], x[self.high]
        rows = []
        while lo < hi:
            length = 1
            while lo % (length * self.base) == 0 and lo + length * self.base <= hi:
                length *= self.base
            rows.extend((lo, lo + length))
            lo += length
        return rows

    def plans(self, s):
        # At most two incomplete parents contribute at each level.
        levels = s.fields[self.high]["max"].bit_length() + 1
        cap = 2 * self.base * levels
        yield Plan(
            "aligned-intervals",
            "O(base log^2 R)",
            6 * cap * levels,
            2 * cap,
            s.input_bytes() + 128 * cap + 65536,
        )

    def cpp(self, plan):
        return f"""
        Answer solve(const Input& x){{
            constexpr int base={self.base};
            long long l=x.{self.low},r=x.{self.high};
            Answer rows;
            // 左端が区切りに一致する最大の区間を一つずつ取り出す。
            while(l<r){{
                long long len=1;
                while(len<=(r-l)/base&&l%(len*base)==0)len*=base;
                rows.push_back({{l,l+len}});
                l+=len;
            }}
            return rows;
        }}"""


def infer_rows(s, oracle, seed, log):
    from substring_observations import infer_substring_rows

    if any(f["type"] == "string" for f in s.fields.values()):
        return infer_substring_rows(s, oracle, seed, log)
    if (
        len(s.fields) != 2
        or s.domain.cases
        or len(s.domain.constraints) != 1
        or any(a["type"] not in ("int", "int64") for a in s.fields.values())
    ):
        return []
    r = s.domain.constraints[0]
    if r["kind"] != "bound":
        return []
    a, b = r["left"], r["right"]
    hi = s.small_bounds(b)[1]
    if hi > 64 or s.fields[a]["min"] < 0:
        return []
    width = s.output["width"]
    rng = Random(seed)

    def probes():
        for i, j in (
            (1, 2),
            (2, 2),
            (2, 3),
            (0, 4),
            (1, 4),
            (3, 5),
            (3, 4),
            (2, 5),
            (0, 7),
            (1, 7),
            (3, 8),
            (1, 5),
        ):
            x = {a: i, b: j}
            if valid(s, x):
                yield x
        for t in range(25):
            yield s.draw(rng, t + 2)

    if width == a and "coeff" not in r and hi <= 12:
        models = [
            Chains(a, b, base, strict, rev, desc)
            for base, strict, rev, desc in product(range(2), (False, True), (False, True), (False, True))
            if strict or hi <= 10
        ]
    elif width == 2 and r.get("coeff") == [0, 1, -1, 1] and s.small_bounds(a)[0] == 0:
        models = []
        for v in range(2, min(hi, 16) + 1):
            x = {a: 0, b: v}
            if valid(s, x) and oracle.ask(x) == [0, v]:
                models = [Aligned(a, b, v)]
                break
    else:
        return []
    return identify(s, oracle, models, probes(), log)
