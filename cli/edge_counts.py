"""Learn directed edge histograms on full trees, eliminating dependent counters."""

from dataclasses import asdict, dataclass
from itertools import permutations
from random import Random

from domains import full_tree
from identify import identify, valid_probe
from indexed import Plan
from tree_series import Rooted


@dataclass(frozen=True)
class EdgeCounts:
    tree: Rooted
    arity: int
    # The three allowed edges are 00, 01, and 1 -> forced.
    fields: tuple
    forced: int

    def describe(self):
        return {"topology": "rooted tree", "operator": "binary edge histogram", **asdict(self)}

    def evaluate(self, x):
        n = x[self.tree.size]
        if all(self.fields) and sum(x[v] for v in self.fields) != n - 1:
            return False
        # Check the uncompressed support in Python. The submission uses
        # only one counter and the extremum over the other counter.
        children = self.tree.children(x)
        rows = []
        for kids in reversed(children):
            row = []
            for color in range(2):
                cells = {(0, 0, 0)}
                for u in kids:
                    next_cells = set()
                    for b in (self.forced,) if color else (0, 1):
                        for left in cells:
                            for right in rows[n - 1 - u][b]:
                                a = [i + j for i, j in zip(left, right)]
                                a[2 if color else b] += 1
                                next_cells.add(tuple(a))
                    cells = next_cells
                row.append(cells)
            rows.append(row)
        return any(
            all(not name or x[name] == count for name, count in zip(self.fields, t))
            for t in rows[-1][0] | rows[-1][1]
        )

    def bounded_evaluate(self, x):
        if x[self.tree.size] <= 22:
            return self.evaluate(x)

    def plans(self, s):
        k = self.tree.size
        n = s.fields[k]["max"]
        total = s.domain.total.get(k, n * (s.domain.cases or {}).get("max", 1))
        t = (n - 1) // self.arity
        # Only internal children participate in a product. Each pair
        # from distinct subtrees is charged to its lowest common ancestor.
        yield Plan(
            "edge-counts",
            "O(N + (N/d)^2)",
            total * (48 + 14 * t // self.arity),
            12 * n,
            s.input_bytes() + n * 224 + 65536,
            assumptions=(
                "every internal vertex has the declared number of children",
                "two vertex states with one forbidden directed edge",
            ),
        )

    def cpp(self, plan):
        t = self.tree

        def value(key):
            return "x." + key if key else "n-1LL" + "".join("-x." + k for k in self.fields if k)

        return f"""
        Answer solve(const Input& x){{
            constexpr int d={self.arity},forced={self.forced};
            int n=x.{t.size};
            long long a={value(self.fields[0])},b={value(self.fields[1])},c={value(self.fields[2])};
            if(min({{a,b,c}})<0 || a+b+c!=n-1 || c%d)return false;
            if(n==1)return true;
            // 1 から出る辺の本数で、1 にする内部頂点の個数が決まる。
            int target=c/d,leaves=n-(n-1)/d;
            vector<vector<int>> children(n);
            for(int i=1;i<n;++i)children[x.{t.field}[i-1]-{t.base}].push_back(i);
            // dp[v][k][s] は根 v を s、1 の内部頂点を k 個としたとき、
            // 親が 0 で色を自由に選べる葉の最大数。
            using Row=array<int,2>;
            constexpr Row invalid={{-1,-1}};
            vector<vector<Row>> dp(n);
            for(int v=n-1;v>=0;--v){{
                if(children[v].empty())continue;
                int free=0;
                for(int u:children[v])free+=children[u].empty();
                auto& p=dp[v];
                p.assign(1+min(target,1),invalid);
                p[0][0]=free;
                if(target)p[1][1]=0;
                for(int u:children[v])if(!children[u].empty()){{
                    auto q=move(dp[u]);
                    int len=min(target+1,int(p.size()+q.size())-1);
                    vector<Row> next(len,invalid);
                    for(int i=0;i<int(p.size());++i)for(int j=0;j<int(q.size())&&i+j<len;++j){{
                        auto& best=next[i+j];
                        int any=max(q[j][0],q[j][1]);
                        if(p[i][0]>=0 && any>=0)best[0]=max(best[0],p[i][0]+any);
                        if(p[i][1]>=0 && q[j][forced]>=0)best[1]=max(best[1],p[i][1]+q[j][forced]);
                    }}
                    p.swap(next);
                }}
            }}
            // 1 への辺と根の色から、1 であるべき葉の数を逆算する。
            for(int root=0;root<2;++root){{
                int need=b+forced*c+root-target;
                if(0<=need && need<=leaves && (forced?leaves-need:need)<=dp[0][target][root])return true;
            }}
            return false;
        }}"""


def infer_edge_counts(s, oracle, seed, log):
    if s.kind != "bool" or len(s.domain.arities) != 1:
        return []
    rule = next(r for r in s.domain.constraints if r.get("arity"))
    p, d = rule["array"], rule["arity"]
    n = s.fields[p]["length"]
    keys = sorted(s.fields.keys() - {n, p})
    lo, hi = s.small_bounds(n)
    hi = min(hi, 15)
    if not (2 <= len(keys) <= 3 and 2 <= d and 3 * d + 1 <= hi and lo <= d + 1):
        return []
    for k in keys:
        spec = s.fields[k]
        if spec["type"] not in ("int", "int64") or not 0 <= spec["min"] <= spec["max"] < 2**31:
            return []
    tree = Rooted(n, p, rule["base"], True)
    models = [
        EdgeCounts(tree, d, fields, t)
        for fields in permutations(keys + [""] * (3 - len(keys)))
        for t in (0, 1)
    ]
    rng = Random(seed)

    def probes():
        for r in range(1, (hi - 1) // d + 1):
            m = r * d
            for trial in (0, 1, 2, 3):
                x = tree.plant(full_tree(m + 1, d, rng, trial))
                # Uniform draws almost always have the wrong sum. Query
                # complete histograms first and check the exterior too.
                for a in range(m + 1):
                    for b in range(m + 1 - a):
                        y = {**x, **dict(zip(keys, (a, b, m - a - b)))}
                        if valid_probe(s, y):
                            yield y

    models = identify(s, oracle, models, probes(), log)
    if len(models) != 1:
        return []
    model = models[0]
    seen = set()
    for i in range(48):
        m = d * rng.randint(3, (hi - 1) // d)
        x = tree.plant(full_tree(m + 1, d, rng, 2))
        a = rng.randrange(m + 1)
        b = rng.randrange(m - a + 1)
        hist = [a, b, m - a - b]
        if i % 2:
            # Force positive observations on distinct tree shapes.
            labels = [rng.randrange(2)]
            hist = [0, 0, 0]
            for parent in x[p]:
                u = labels[parent - tree.base]
                v = model.forced if u else rng.randrange(2)
                labels.append(v)
                hist[2 if u else v] += 1
            x.update({k: v for k, v in zip(model.fields, hist) if k})
        else:
            x.update(zip(keys, hist))
        if not valid_probe(s, x):
            continue
        y = oracle.ask(x)
        seen.add(bool(y))
        if y != model.evaluate(x):
            return []
    return models if len(seen) == 2 else []
