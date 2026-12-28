"""Strict prefix dominance of positive weights, in the domain and the execution plan."""

from dataclasses import dataclass

from contract import require


@dataclass(frozen=True)
class Dominance:
    key: str
    member: str
    ref: str
    length: str
    cap: str

    @staticmethod
    def read(s, rule, constraints):
        key = rule["array"]
        attr = rule["member"]
        spec = s.fields.get(key, {})
        ref = key + "[$i]" + ("." + attr if attr else "")
        col = s.columns.get(ref, {})
        require(
            spec.get("type") == "array"
            and not spec.get("offset")
            and not spec.get("power_of_two")
            and col.get("type") in ("int", "int64")
            and col["min"] >= 1,
            "superincreasing requires a positive integer column",
        )
        length = spec["length"]
        require(
            s.fields[length]["min"] >= 1 and s.fields[length]["max"] <= 63, "use 1 to 63 positive weights"
        )
        bounds = [t for t in constraints if t is not rule and t["kind"] != "sum"]
        cap = ""
        if bounds:
            require(
                len(bounds) == 1
                and bounds[0]["kind"] == "bound"
                and bounds[0]["left"] == ref.replace("$i", "*")
                and "coeff" not in bounds[0]
                and bounds[0]["right"] in s.fields
                and bounds[0]["right"] not in s.lengths,
                "expected an independent upper bound on the weight",
            )
            cap = bounds[0]["right"]
        result = Dominance(key, attr, ref, length, cap)
        for production in (True, False):
            result.sizes(s, lambda k, i, a, b: a, production)
        return result

    def sizes(self, s, pick, production):
        def limits(k):
            spec = s.columns[k]
            return (spec["min"], spec["max"]) if production else s.small_bounds(k)

        lo, hi = limits(self.ref)
        if self.cap:
            low, high = limits(self.cap)
            hi = min(hi, high)
        a, b = limits(self.length)

        def least(n):
            return lo if n == 1 else (lo + 1) << (n - 2)

        while b >= a and least(b) > hi:
            b -= 1
        require(a <= b, "weight limit too small for strict prefix dominance")
        n = pick(self.length, 0, a, b)
        sizes = {self.length: n}
        if self.cap:
            sizes[self.cap] = pick(self.cap, 0, max(low, least(n)), high)
        return sizes

    def legal(self, x):
        total = 0
        for row in x[self.key]:
            w = row[self.member] if self.member else row
            if w <= total:
                return False
            total += w
        return True

    def fill(self, x, limits, rng, trial):
        lo, hi = limits(self.key, self.member)
        total = 0
        for i, row in enumerate(x[self.key]):
            after = x[self.length] - 1 - i
            # A prefix of sum p needs a last entry >= (p+1)*2^(after-1).
            top = (hi >> (after - 1)) - total - 1 if after else hi
            low = max(lo, total + 1)
            weight = low if trial == 0 else top if trial == 1 else rng.randint(low, top)
            if self.member:
                row[self.member] = weight
            else:
                x[self.key][i] = weight
            total += weight


def render(scan):
    from indexed import Algebra

    opt = scan.algebra in (Algebra.MIN, Algebra.MAX)
    value = scan.reward
    point = scan.readout == "point"
    zero = -1 if opt else 0
    # The free branch optimizes each lesser weight independently for
    # nonnegative rewards. This removes even the comparison-state table.
    if value and not point and scan.algebra == Algebra.MAX:
        return f"""
        Answer solve(const Input& x){{
            long long left=x.{scan.bound},tail=0,best=0,fixed=0;
            for(int i=0;i<x.{scan.length};++i)tail+={value.cpp()};
            // ここで取れる品を見送れば、残りの軽い品をすべて取れる。
            for(int i=x.{scan.length}-1;i>=0;--i){{
                tail-={value.cpp()};
                if({scan.weight.cpp()}>left)continue;
                best=max(best,fixed+tail);
                fixed+={value.cpp()};
                left-={scan.weight.cpp()};
            }}
            return max(best,fixed);
        }}"""
    if value:
        gain = f"take*1LL*{value.cpp()}"
        table = ""
    else:
        gain = "fee[2*prev+take]"
        table = "constexpr int fee[]={" + ", ".join(map(str, scan.costs)) + "};" if opt else ""
    return f"""
    Answer solve(const Input& x){{
        int n=x.{scan.length};
        long long left=x.{scan.bound};
        unsigned long long limit=0;
        // 重い側から、上限を超えない最大のビット列を求める。
        for(int i=n-1;i>=0;--i)if({scan.weight.cpp()}<=left){{
            left-={scan.weight.cpp()};
            limit|=1ULL<<i;
        }}
        {"if(left)return " + str(zero) + ";" if point else ""}
        {table}
        using State=array<array<long long,2>,3>;
        State empty{{}};
        {"for(auto& row:empty)row.fill(-1);" if opt else ""}
        auto dp=empty;
        dp[1][1]={0 if opt else 1};
        // より重い位置で選択が異なれば、その位置で大小関係が決まる。
        for(int i=0;i<n;++i){{
            int bit=limit>>i&1;
            auto next=empty;
            for(int cmp=0;cmp<3;++cmp)for(int prev=0;prev<2;++prev){{
                long long v=dp[cmp][prev];
                if(v=={zero})continue;
                for(int take=0;take<2;++take){{
                    int j=take==bit?cmp:2*take;
                    long long z=v{"+" + gain if opt else ""};
                    {scan.merge_cpp("next[j][take]", "z")}
                }}
            }}
            dp=next;
        }}
        long long ans={zero};
        for(int i={1 if point else 0};i<=1;++i)
            for(long long v:dp[i])if(v!={zero}){{{scan.merge_cpp("ans", "v")}}}
        return ans;
    }}"""
