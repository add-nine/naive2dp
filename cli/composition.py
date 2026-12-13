"""Finite compositions of comparison, direction, subset and product indices."""

from dataclasses import asdict, dataclass
from itertools import permutations

from indexed import Plan


@dataclass(frozen=True)
class AdjacentChoices:
    field: str
    attributes: tuple
    comparisons: tuple
    mod: int

    def describe(self):
        return {"topology": "scan", "operator": "guard", "algebra": "count", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        q = len(self.attributes)
        yield Plan("comparison", "O(N q^2)", n * q * q, 2 * q, 16 * q)

    def evaluate(self, obj):
        prev = []
        for row in obj[self.field]:
            nxt = []
            for a in self.attributes:
                x = row[a]
                count = sum(y for v, y in prev if (x > v) - (x < v) in self.comparisons) if prev else 1
                nxt.append((x, count % self.mod))
            prev = nxt
        return sum(y for _, y in prev) % self.mod if prev else 1

    def cpp(self, plan):
        condition = " || ".join(
            "next_value " + {-1: "<", 0: "==", 1: ">"}[x] + " last[j]" for x in self.comparisons
        )
        return (
            """
Answer solve(const Input& x){
    // 直前の行で選んだ列ごとに数え、比較条件を満たす列へ配る。
    constexpr int q=SIZE;
    constexpr long long mod=MOD;
    array<long long,q> dp{},last{};
    bool first=true;
    for(const auto& row:x.FIELD){
        array<long long,q> current{COLUMNS},next{};
        for(int k=0;k<q;++k){
            auto next_value=current[k];
            if(first) next[k]=1;
            else for(int j=0;j<q;++j)if(GUARD)next[k]=(next[k]+dp[j])%mod;
        }
        first=false;
        last=current;
        dp=next;
    }
    return first?1:accumulate(dp.begin(),dp.end(),0LL)%mod;
}
""".replace("SIZE", str(len(self.attributes)))
            .replace("MOD", str(self.mod))
            .replace("FIELD", self.field)
            .replace("COLUMNS", ",".join("row." + k for k in self.attributes))
            .replace("GUARD", condition)
        )


@dataclass(frozen=True)
class Grid:
    field: str
    open_cell: str
    directions: int
    rays: bool
    mod: int

    def describe(self):
        return {
            "topology": "grid",
            "operator": "directional-prefix" if self.rays else "adjacent",
            **asdict(self),
        }

    def plans(self, schema):
        array = schema.fields[self.field]
        h = schema.fields[array["length"]]["max"]
        w = schema.fields[array["element"]["length"]]["max"]
        yield Plan("directional", "O(H W)", 6 * h * w, 2 * w + 4, 8 * (2 * w + 4))

    def evaluate(self, obj):
        cells = obj[self.field]
        values = {}
        for i, row in enumerate(cells):
            for j, cell in enumerate(row):
                if cell != self.open_cell:
                    continue
                value = int(i == 0 and j == 0)
                for bit, (di, dj) in enumerate(((0, 1), (1, 0), (1, 1))):
                    if (self.directions >> bit) & 1:
                        a, b = i - di, j - dj
                        while (a, b) in values:
                            value += values[a, b]
                            if not self.rays:
                                break
                            a, b = a - di, b - dj
                values[i, j] = value % self.mod
        return values.get((len(cells) - 1, len(cells[0]) - 1), 0)

    def cpp(self, plan):
        return (
            """
Answer solve(const Input& x){
    // 各方向の寄与を持ち、障害物に当たったらその方向の累積を切る。
    constexpr int dirs=DIRS;
    constexpr long long mod=MOD;
    constexpr bool extend=EXTEND;
    const auto& grid=x.FIELD;
    vector<long long> above(grid.front().size()),diagonal(above);
    long long value=0;
    for(size_t i=0;i<grid.size();++i){
        long long left=0,corner=0;
        for(size_t j=0;j<above.size();++j){
            auto previous=diagonal[j];
            if(grid[i][j]!=OPEN){
                value=left=above[j]=diagonal[j]=0;
            }else{
                value=((!i&&!j)+(dirs&1?left:0)+(dirs&2?above[j]:0)+(dirs&4?corner:0))%mod;
                left=(value+(extend?left:0))%mod;
                above[j]=(value+(extend?above[j]:0))%mod;
                diagonal[j]=(value+(extend?corner:0))%mod;
            }
            corner=previous;
        }
    }
    return value;
}
""".replace("FIELD", self.field)
            .replace("OPEN", str(ord(self.open_cell)))
            .replace("DIRS", str(self.directions))
            .replace("MOD", str(self.mod))
            .replace("EXTEND", str(int(self.rays)))
        )


@dataclass(frozen=True)
class Assignment:
    field: str
    symbol: str
    mod: int

    def describe(self):
        return {"topology": "subset", "operator": "add-unseen", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        if n < 31:
            yield Plan("subset", "O(N 2^N)", n * (1 << n), 1 << n, 8 << n)

    def evaluate(self, obj):
        a = obj[self.field]
        counts = {0: 1}
        for row in a:
            nxt = {}
            for bits, count in counts.items():
                for j, cell in enumerate(row):
                    if not (bits >> j) & 1 and cell == self.symbol:
                        key = bits | 1 << j
                        nxt[key] = (nxt.get(key, 0) + count) % self.mod
            counts = nxt
        return sum(counts.values()) % self.mod

    def cpp(self, plan):
        return (
            """
Answer solve(const Input& x){
    // 使用済みの列の集合から次の行を決める。
    const auto& a=x.FIELD;
    int n=a.size();
    vector<long long> ways(1u<<n);
    ways[0]=1;
    for(unsigned mask=0;mask+1<ways.size();++mask){
        int i=popcount(mask);
        for(int j=0;j<n;++j)if(!(mask>>j&1) && a[i][j]==SYMBOL){
            auto& dest=ways[mask|1u<<j];
            dest=(dest+ways[mask])%MOD;
        }
    }
    return ways.back();
}
""".replace("FIELD", self.field)
            .replace("SYMBOL", str(ord(self.symbol)))
            .replace("MOD", str(self.mod))
        )


@dataclass(frozen=True)
class SelectResidue:
    field: str
    count: str
    divisor: str

    def describe(self):
        return {"topology": "scan", "domain": ["range", "residue"], "algebra": "max-plus", **asdict(self)}

    def plans(self, schema):
        n = schema.fields[schema.fields[self.field]["length"]]["max"]
        k = schema.fields[self.count]["max"]
        d = schema.fields[self.divisor]["max"]
        if n * schema.fields[self.field]["element"]["max"] <= 2**63 - 1:
            yield Plan("count-residue", "O(N K D)", n * k * d, (k + 1) * d, (k + 1) * d * 8)

    def evaluate(self, obj):
        k, d = obj[self.count], obj[self.divisor]
        dp = {(0, 0): 0}
        for x in obj[self.field]:
            for (i, r), y in list(dp.items()):
                if i < k:
                    dest = i + 1, (r + x) % d
                    dp[dest] = max(dp.get(dest, -1), y + x)
        return dp.get((k, 0), -1)

    def cpp(self, plan):
        return (
            """
Answer solve(const Input& x){
    // 選んだ個数と和の余りごとに最大の和を保持する。
    int k=x.COUNT,d=x.DIVISOR;
    vector<long long> best((k+1LL)*d,-1);
    best[0]=0;
    for(long long v:x.FIELD)
        for(int i=k;i>0;--i)
            for(int r=0;r<d;++r){
                long long value=best[(i-1)*d+r];
                if(value<0)continue;
                auto& dest=best[i*d+(r+v%d)%d];
                dest=max(dest,value+v);
            }
    return best[k*d];
}
""".replace("FIELD", self.field)
            .replace("COUNT", self.count)
            .replace("DIVISOR", self.divisor)
        )


def compositions(schema):
    for key, spec in schema.fields.items():
        if spec["type"] != "array":
            continue
        item = spec["element"]
        if item["type"] in ("int", "int64") and item["min"] >= 0 and schema.kind == "int64":
            extra = [k for k, s in schema.fields.items() if s["type"] == "int" and k not in schema.lengths]
            for k, d in permutations(extra, 2):
                if schema.fields[k]["min"] >= 0 and schema.fields[d]["min"] > 0:
                    yield SelectResidue(key, k, d)
        if schema.kind != "modular":
            continue
        mod = schema.output["modulus"]
        if item["type"] == "record" and all(x["type"] in ("int", "int64") for x in item["fields"].values()):
            for guard in ((-1, 1), (0,), (-1,), (1,), (-1, 0), (0, 1)):
                yield AdjacentChoices(key, tuple(item["fields"]), guard, mod)
        if item["type"] == "string" and min(schema.fields[k]["min"] for k in schema.lengths) > 0:
            for cell in item["alphabet"]:
                if spec["length"] == item["length"]:
                    yield Assignment(key, cell, mod)
                for rays in (False, True):
                    for dirs in range(1, 8):
                        yield Grid(key, cell, dirs, rays, mod)
