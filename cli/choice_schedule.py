"""Schedule independent additive transitions without materializing the whole state product."""

from dataclasses import replace

from choice_ir import bounds, cpp, op, subst
from indexed import Plan


def alternatives(model, s):
    yield model
    if len(model.scans) != 1:
        return
    t = model.scans[0]
    ir = model.ir
    if (
        t.allowed
        or t.split
        or ir.decision.start
        or t.order
        or t.payload
        or len(t.axes) != 1
        or len(t.guards) != 1
    ):
        return
    a = t.axes[0]
    guard = t.guards[0]
    if (
        a.kind not in ("sum", "cardinality")
        or a.initial != 0
        or op(guard) not in ("==", "<=", "<", ">=", ">")
        or guard[1] != "s0"
    ):
        return
    if not (op(guard[2]) == "field" or isinstance(guard[2], int)):
        return
    n = s.fields[ir.decision.length]["max"]
    memory = s.input_bytes() + 65536
    if ir.reduction in ("min", "max") and t.contribution == "s0" and n <= 44:
        size = 1 << ((n + 1) // 2)
        ops = (n + 4) * size
        plan = Plan("choice-halves", "O(N 2^(N/2))", ops, size * 2, memory + size * 24)
        yield replace(model, schedule=plan, checks=(*model.checks, "disjoint additive halves"))
    if guard[0] != "==" or t.contribution != 1:
        return
    zero = subst(a.step, {"take": 0})
    if bounds(zero, s, n) != (0, 0) or a.low < 0:
        return
    if ir.reduction == "any" and a.high <= 8_000_000:
        width = (a.high + 64) // 64
        plan = Plan(
            "choice-bitset", "O(N S / 64 + N)", n * width * 2, 2 * width, memory + width * 16, "bitset"
        )
        yield replace(model, schedule=plan, checks=(*model.checks, "Boolean shift union"))
    if ir.reduction == "count" and model.mod == 998244353 and a.high < (1 << 23):
        ops = 4 * (a.high + n) * max(1, n.bit_length()) * max(1, a.high.bit_length())
        plan = Plan(
            "choice-convolution",
            "O((N + S) log(N+1) log(S+2))",
            ops,
            8 * (a.high + n),
            memory + 128 * (a.high + n),
            "modint",
        )
        yield replace(model, schedule=plan, checks=(*model.checks, "independent polynomial factors"))


def emit(model):
    ir = model.ir
    t = model.scans[0]
    a = t.axes[0]
    k = cpp(t.guards[0][2])
    n = f"x.{ir.decision.length}"
    yes = cpp(subst(a.step, {"take": 1}))
    if model.schedule.schedule == "choice-bitset":
        return f"""
        Answer solve(const Input& x){{
            // 到達できる合計をビットで持ち、選択による増分だけずらして併合する。
            bitset<{a.high + 1}> reachable;
            reachable.set(0);
            for(int i=0;i<{n};++i)reachable|=reachable<<({yes});
            long long k={k};
            return 0<=k && k<=(long long){a.high} && reachable[k];
        }}
        """
    if model.schedule.schedule == "choice-convolution":
        return f"""
        #include <atcoder/convolution>
        Answer solve(const Input& x){{
            // 位置ごとの二択を多項式に変換し、積の指定された次数を読む。
            using Mint=atcoder::modint998244353;
            auto product=[&](auto&& self,int l,int r)->vector<Mint>{{
                if(l==r)return {{1}};
                if(l+1==r){{
                    int i=l;
                    vector<Mint> f(({yes})+1);
                    f[0]++;
                    f.back()++;
                    return f;
                }}
                int m=(l+r)/2;
                return atcoder::convolution(self(self,l,m),self(self,m,r));
            }};
            auto ways=product(product,0,{n});
            long long k={k};
            return 0<=k && k<(long long)ways.size()?ways[k].val():0;
        }}
        """
    # Binary search the valid interval in the sorted second half.
    no = cpp(subst(a.step, {"take": 0}))
    high = ir.reduction == "max"
    constraint = t.guards[0][0]
    lo = "lower_bound" if constraint in (">=", "==") else "upper_bound" if constraint == ">" else ""
    hi = "upper_bound" if constraint in ("<=", "==") else "lower_bound" if constraint == "<" else ""

    def bound(fn, default):
        return fn + "(b.begin(),b.end(),target)" if fn else default

    return f"""
    Answer solve(const Input& x){{
        // 前半と後半の選択を別々に列挙し、条件を満たす範囲の端を二分探索する。
        auto sums=[&](int l,int r){{
            vector<long long> dp={{0}};
            dp.reserve(1<<(r-l));
            for(int i=l;i<r;++i){{
                int size=dp.size();
                for(int j=0;j<size;++j){{
                    dp.push_back(dp[j]+({yes}));
                    dp[j]+={no};
                }}
            }}
            return dp;
        }};
        int n={n};
        auto a=sums(0,n/2), b=sums(n/2,n);
        sort(b.begin(),b.end());
        long long ans={cpp(ir.initial)};
        for(auto v:a){{
            __int128 target=(__int128)({k})-v;
            auto l={bound(lo, "b.begin()")},r={bound(hi, "b.end()")};
            if(l!=r)ans={ir.reduction}(ans,v+*{"prev(r)" if high else "l"});
        }}
        return ans;
    }}
    """
