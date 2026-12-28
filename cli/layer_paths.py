"""Learn local adjacency and one reversible link from queries on isolated sites."""

from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from math import prod
from random import Random

from identify import identify, valid_probe
from indexed import Plan


def moves(mode):
    for i, j in product(range(-1, 2), repeat=2):
        if (i or j) and (mode & (4 if i and j else 2 if i else 1)):
            yield i, j


def longest(weight, dest):
    @cache
    def solve(i):
        return weight[i] + max((solve(j) for j in dest[i]), default=0)

    return [solve(i) for i in range(len(weight))]


def path_values(values, edges, reversible):
    """Independent small evaluator. Contract each candidate link in turn."""
    score = [0] * len(values)
    for pair in [None, *(edges if reversible else ())]:
        weight = values.copy()
        dest = [set() for _ in values]
        labels = list(range(len(weight)))
        if pair:
            a, b = pair
            labels[b] = a
            weight[a] += weight[b]
        for u, v in edges:
            if labels[u] != labels[v]:
                dest[labels[u]].add(labels[v])

        best = longest(weight, dest)
        for i, j in enumerate(labels):
            score[i] = max(score[i], best[j])
    return score


@dataclass(frozen=True)
class LayerPaths:
    grid: str
    shape: tuple
    query: str
    coords: tuple
    values: tuple
    neighbors: int
    direction: int
    reversible: bool

    def describe(self):
        return {"operator": "layered-components", **asdict(self)}

    def evaluate(self, x):
        f, h, _w = (x[k] for k in self.shape)
        weights = dict(self.values)
        points = {
            (z, i, j): weights[c]
            for z in range(f)
            for i in range(h)
            for j, c in enumerate(x[self.grid][z * h + i])
            if c in weights
        }
        ids = {}
        values = []
        for pos in points:
            if pos in ids:
                continue
            ids[pos] = len(values)
            values.append(0)
            stack = [pos]
            while stack:
                p = stack.pop()
                values[-1] += points[p]
                z, i, j = p
                for di, dj in moves(self.neighbors):
                    q = (z, i + di, j + dj)
                    if q in points and q not in ids:
                        ids[q] = ids[p]
                        stack.append(q)
        links = {(u, ids[q]) for (z, i, j), u in ids.items() if (q := (z + self.direction, i, j)) in ids}
        score = path_values(values, links, self.reversible)
        return [score[ids[tuple(row[c] - 1 for c in self.coords)]] for row in x[self.query]]

    def bounded_evaluate(self, x):
        if prod(x[k] for k in self.shape) <= 180:
            return self.evaluate(x)

    def plans(self, s):
        n = prod(s.fields[k]["max"] for k in self.shape)
        q = s.fields[s.fields[self.query]["length"]]["max"]
        if n * max(1, max(v for _, v in self.values)) >= 2**30:
            return
        yield Plan(
            "layered-components",
            "O(FHW+Q)",
            n * (58 + 9 * len(list(moves(self.neighbors)))) + 8 * q,
            16 * n + q,
            s.input_bytes() + 72 * n + 8 * q + 65536,
            "int32",
            ("nonnegative cell weights", "unit layer edges", "at most one reversible link"),
        )

    def cpp(self, plan):
        f, h, w = self.shape
        z, i, j = self.coords
        table = "".join(f"price[{ord(c)}]={v};" for c, v in self.values)
        shifts = "".join(f"{{{di},{dj}}}," for di, dj in moves(self.neighbors))
        visit = (
            ""
            if not shifts
            else f"""
            static constexpr pair<int,int> steps[]={{{shifts}}};
            for(auto [di,dj]: steps){{
                int y=v/w%h+di, x0=v%w+dj;
                if(y<0||y>=h||x0<0||x0>=w)continue;
                int to=v+di*w+dj;
                if(id[to]!=-1)continue;
                id[to]=r;
                todo.push_back(to);
            }}"""
        )
        extra = (
            ""
            if not self.reversible
            else """
            // 辺を双方向にした成分対からは、どちら側へも出られる。
            each([&](int a,int b){
                int rest=max(down[a].except_for(b),down[b].first);
                back[b].put(a,cost[a]+rest);
            });
            each([&](int a,int b){
                // 既に通った a に戻るときは、その得点を再度加算しない。
                int exit=max(down[a].except_for(b),back[b].except_for(a));
                int gain=max(best[b],cost[b]+exit);
                best[a]=max(best[a],cost[a]+gain);
            });
        """
        )
        return f"""
        // 行き先を一つ除いた最大値が求まるよう、異なる二つの行き先を記録する。
        struct Top {{
            int at=-1, first=0, second=0;
            void put(int v,int value){{
                if(at==v)return;
                if(value>first)second=first,first=value,at=v;
                else second=max(second,value);
            }}
            int except_for(int v) const{{return at==v?second:first;}}
        }};
        Answer solve(const Input& x){{
            int f=x.{f},h=x.{h},w=x.{w},size=h*w,n=f*size;
            array<int,256> price;price.fill(-1);
            {table}
            // 同じ層で自由に行き来できる領域をまとめ、各マスの得点を一度だけ数える。
            vector<int> id(n,-1),cost,todo;
            auto value=[&](int v){{return price[(unsigned char)x.{self.grid}[v/w][v%w]];}};
            for(int v=0;v<n;v++)if(value(v)<0)id[v]=-2;
            for(int start=0;start<n;++start){{
                if(id[start]!=-1)continue;
                int r=cost.size();
                cost.push_back(0);
                id[start]=r;todo.push_back(start);
                while(!todo.empty()){{
                    int v=todo.back();todo.pop_back();
                    cost[r]+=value(v);
                    {visit}
                }}
            }}
            int m=cost.size();
            vector<Top> down(m),back(m);
            vector<int> best=cost;
            constexpr int step={self.direction};
            for(int t=1;t<f;++t){{
                int start=(step==1?f-1-t:t)*size;
                auto each=[&](auto use){{
                    for(int v=start;v<start+size;++v){{
                        int a=id[v],b=id[v+step*size];
                        if(a>=0&&b>=0)use(a,b);
                    }}
                }};
                // まず一方向に進むときの最良の行き先を求める。
                each([&](int a,int b){{
                    down[a].put(b,cost[b]+down[b].first);
                    best[a]=cost[a]+down[a].first;
                }});
                {extra}
            }}
            Answer ans;
            for(const auto& r:x.{self.query}){{
                int v=id[((r.{z}-1)*h+r.{i}-1)*w+r.{j}-1];
                ans.push_back(max(best[v],cost[v]+back[v].first));
            }}
            return ans;
        }}"""


def infer_layer_paths(s, oracle, seed, log):
    if len(s.domain.structural) != 1 or s.domain.cases or s.kind != "vector" or s.missing is not None:
        return []
    rule = s.domain.structural[0]
    if rule["kind"] != "query_cells" or len(rule["coords"]) != 3:
        return []
    board, queries = rule["array"], rule["queries"]
    spec = s.fields[board]
    shape = (spec["layers"], spec["length"], spec["element"]["length"])
    coords = tuple(rule["coords"])
    q = s.fields[queries]["length"]
    alpha = spec["element"]["alphabet"].replace(rule["exclude"], "")
    sizes = tuple(s.small_bounds(k) for k in shape)
    if (
        len(s.fields) != 6
        or len({*shape, q}) != 4
        or s.output != {"type": "vector", "length": q}
        or len(s.fields[queries]["element"]["fields"]) != 3
        or s.small_bounds(q)[0] != 1
        or any(lo != 1 or hi < need for (lo, hi), need in zip(sizes, (3, 2, 2), strict=True))
        or prod(hi for lo, hi in sizes) > 180
        or not alpha.isascii()
        or len(alpha) > 32
    ):
        return []

    def sample(rows, height, width, starts):
        f, h, w = shape
        return {
            f: len(rows) // height,
            h: height,
            w: width,
            board: rows,
            q: len(starts),
            queries: [dict(zip(coords, p, strict=True)) for p in starts],
        }

    prices = []
    for c in alpha:
        x = sample([c], 1, 1, [(1, 1, 1)])
        if not valid_probe(s, x):
            return []
        value = oracle.ask(x)[0]
        if value < 0:
            return []
        prices.append((c, value))
    coin = max(prices, key=lambda x: x[1])[0]
    block = rule["exclude"]

    def probes():
        for i, j in ((1, 2), (2, 1), (2, 2)):
            rows = [coin + (block if j == 2 else "")] if i == 2 else []
            rows.append(block * (j - 1) + coin if i == 2 else coin * 2)
            yield sample(rows, i, j, [(1, 1, 1)])
        for pos in range(1, 4):
            yield sample([coin] * 3, 1, 1, [(pos, 1, 1)])
        for rows in ([coin * 2, coin + block, coin * 2], [coin + block, coin * 2, block + coin]):
            for pos in (1, 2):
                yield sample(rows, 1, 2, [(pos, 1, 1)])
        rng = Random(seed)
        for t in range(24):
            yield s.draw(rng, t)

    models = [
        LayerPaths(board, shape, queries, coords, tuple(prices), mask, d, rev)
        for mask, d, rev in product((0, 1, 2, 3, 7), (-1, 1), (False, True))
    ]
    return identify(s, oracle, models, (x for x in probes() if valid_probe(s, x)), log, audit=16)
