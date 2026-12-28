"""Identify a finite algebra on even/odd sections of integer sets given by runs."""

from dataclasses import asdict, dataclass
from functools import cache

from history import matches_observations
from indexed import Plan


def append(runs, end, state):
    if runs and runs[-1][1] == state:
        runs.pop()
    runs.append((end, state))


def reduce_runs(runs, width, table):
    # Prefixing the next binary digit pairs the two halves. The only
    # possible breakpoints are projections of the previous breakpoints.
    while width > 1:
        width //= 2
        result = []
        i = j = pos = 0
        while pos < width:
            while runs[i][0] <= pos:
                i += 1
            while runs[j][0] <= pos + width:
                j += 1
            pos = min(runs[i][0], runs[j][0] - width)
            append(result, pos, table[runs[i][1]][runs[j][1]])
        runs = result
    return runs[0][1]


@dataclass(frozen=True)
class ResidueFold:
    length: str
    field: str
    left: str
    right: str
    depth: int
    states: tuple
    table: tuple

    def describe(self):
        return {
            "topology": "least significant digit fold",
            "operator": "merge constant ranges",
            **asdict(self),
        }

    def evaluate(self, x):
        runs = []
        pos = 0
        for item in x[self.field]:
            a, b = item[self.left], item[self.right] + 1
            if pos < a:
                append(runs, a, 0)
            append(runs, b, 1)
            pos = b
        if pos < 1 << self.depth:
            append(runs, 1 << self.depth, 0)
        return self.states[reduce_runs(runs, 1 << self.depth, self.table)]

    def bounded_evaluate(self, x):
        if x[self.length] <= 128:
            return self.evaluate(x)

    def plans(self, s):
        n = s.fields[self.length]["max"]
        total = s.domain.total.get(self.length, n * (s.domain.cases or {}).get("max", 1))
        cells = 2 * (2 * n + 1) + len(self.states) ** 2
        yield Plan(
            "residue-fold",
            "O(N log U)",
            36 * total * self.depth,
            cells,
            s.input_bytes() + cells * 32 + 65536,
            "int64",
            (
                "singletons share one value",
                "even and odd sections combine by the same finite table",
                "input intervals are sorted, closed and disjoint",
            ),
        )

    def cpp(self, plan):
        table = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in self.table)
        outputs = ", ".join(str(int(v or 0)) + "LL" for v in self.states)
        return f"""
        Answer solve(const Input& x){{
            static constexpr int merge_state[][{len(self.states)}]={{{table}}};
            static constexpr long long value[]={{{outputs}}};
            using Run=pair<long long,int>;
            vector<Run> runs,next;
            long long width=1LL<<{self.depth},pos=0;
            auto append=[](vector<Run>& a,long long end,int state){{
                if(!a.empty()&&a.back().second==state)a.back().first=end;
                else a.emplace_back(end,state);
            }};
            // 各区間の右端の次の位置と、区間内で共通の状態を保存する。
            for(auto& row:x.{self.field}){{
                if(pos<row.{self.left})append(runs,row.{self.left},0);
                pos=(long long)row.{self.right}+1;
                append(runs,pos,1);
            }}
            if(pos<width)append(runs,width,0);
            // 下位ビットが共通の二つの集合を合わせる。区間の境界だけを走査する。
            while(width>1){{
                width/=2;
                next.clear();
                int i=0,j=0;
                for(pos=0;pos<width;){{
                    while(runs[i].first<=pos)++i;
                    while(runs[j].first<=pos+width)++j;
                    pos=min(runs[i].first,runs[j].first-width);
                    append(next,pos,merge_state[runs[i].second][runs[j].second]);
                }}
                runs.swap(next);
            }}
            return value[runs[0].second];
        }}"""


def infer_residue_fold(s, oracle, log):
    if len(s.fields) != 2 or s.kind not in ("bool", "int", "int64", "modular") or s.missing is not None:
        return []
    rule = next(t for t in s.domain.constraints if t["kind"] == "intervals")
    key, a, b = rule["array"], rule["first"], rule["second"]
    n = s.fields[key]["length"]
    lo, hi = s.small_bounds(key + "[$i]." + a)
    top = s.fields[key]["element"]["fields"][a]["max"]
    small, large = s.small_bounds(n)
    if lo != 0 or hi < 7 or small != 1 or large < 3 or top >= 1 << 62:
        return []

    @cache
    def label(mask):
        if not mask:
            return None
        rows = []
        while mask:
            l = (mask & -mask).bit_length() - 1
            r = l
            while mask >> r & 1:
                mask ^= 1 << r
                r += 1
            rows.append({a: l, b: r - 1})
        return oracle.ask({n: len(rows), key: rows})

    # A section inherits half as many positions. Use its observed output
    # as state, keeping absence distinct even when the output can be zero.
    states = [None, label(1)]
    table = {(0, 0): 0}
    for mask in range(1, 64):
        children = [sum((mask >> (2 * i + j) & 1) << i for i in range(3)) for j in (0, 1)]
        for t in (*children, mask):
            v = label(t)
            if v not in states:
                if len(states) >= 9 or not -(1 << 62) < v < 1 << 62:
                    return []
                states.append(v)
        pair = tuple(states.index(label(t)) for t in children)
        out = states.index(label(mask))
        if table.setdefault(pair, out) != out:
            return []
    r = len(states)
    if r < 3 or len(table) != r * r or abs(states[1]) >= 1 << 62:
        return []
    model = ResidueFold(
        n,
        key,
        a,
        b,
        top.bit_length(),
        tuple(states),
        tuple(tuple(table[i, j] for j in range(r)) for i in range(r)),
    )
    if not matches_observations(s, model, oracle):
        return []
    log("residue-fold", states=r, queries=label.cache_info().currsize - 1)
    return [model]
