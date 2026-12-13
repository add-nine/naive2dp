"""Starter specifications; only init knows the example names."""


def integer(low, high, kind="int"):
    return {"type": kind, "min": low, "max": high}


def array(length, element):
    return {"type": "array", "length": length, "element": element}


def template(name):
    fields = {"N": integer(1, 100)}
    rows = [{"read": ["N"]}]
    small = {"N": [1, 12]}
    output = {"type": "int64", "compare": "exact"}
    function = "naive"
    if name == "records":
        fields["W"] = integer(1, 100000)
        fields["items"] = array(
            "N", {"type": "record", "fields": {"w": integer(1, 100000), "v": integer(0, 10**9, "int64")}}
        )
        rows = [{"read": ["N", "W"]}, {"repeat": "N", "read": ["items[$i].w", "items[$i].v"]}]
        small.update({"W": [1, 80], "items[*].w": [1, 40], "items[*].v": [0, 50]})
        body = """long long best = 0;
    for (int mask = 0; mask < (1 << x.N); ++mask) {
        long long weight = 0, value = 0;
        for (int i = 0; i < x.N; ++i) {
            if (mask >> i & 1) {
                weight += x.items[i].w;
                value += x.items[i].v;
            }
        }
        if (weight <= x.W) best = max(best, value);
    }
    return best;"""
    elif name == "word":
        fields["N"]["max"] = 200000
        fields["s"] = {"type": "string", "length": "N", "alphabet": "AB"}
        rows.append({"read": ["s"]})
        output = {"type": "modular", "modulus": 1000000007}
        body = """long long ans = 0;
    for (int i = 0; i < x.N; ++i)
        for (int j = i + 1; j < x.N; ++j)
            ans += x.s[i] == 'A' && x.s[j] == 'B';
    return ans % 1000000007;"""
    elif name in {"array", "indexed", "runs", "coins"}:
        element = integer(1, 100)
        if name in ("indexed", "runs"):
            fields["M"] = integer(1, 3000)
            fields["N"]["max"] = 3000
            small["M"] = [1, 32]
            small["a[*]"] = [1, 8]
            rows[0]["read"].append("M")
        if name == "coins":
            element = integer(0, 1, "real")
            fields["N"]["max"] = 2999
            output = {"type": "real", "compare": "tolerance", "absolute_tolerance": 1e-9}
        fields["a"] = array("N", element)
        rows.append({"repeat": "N", "read": ["a[$i]"]})
        if name == "array":
            body = """long long answer = 0;
    for (int i = 0; i < x.N; ++i)
        for (int j = i+1; j < x.N; ++j)
            answer += x.a[i] > x.a[j];
    return answer;"""
        elif name == "coins":
            body = """long double answer = 0;
    for (int mask = 0; mask < (1 << x.N); ++mask) {
        if (popcount(unsigned(mask)) * 2 <= x.N) continue;
        long double p = 1;
        for (int i = 0; i < x.N; ++i)
            p *= (mask >> i & 1) ? x.a[i] : 1 - x.a[i];
        answer += p;
    }
    return answer;"""
        elif name == "runs":
            output = {"type": "vector", "length": "M"}
            body = """Answer ans(x.M, -1);
    for (int mask = 0; mask < (1 << x.N); ++mask) {
        int sum = 0, blocks = 0;
        for (int i = 0; i < x.N; ++i) {
            if (mask >> i & 1) sum += x.a[i];
            else if (!i || (mask >> (i-1) & 1)) ++blocks;
        }
        if (sum && sum <= x.M && (ans[sum-1] < 0 || ans[sum-1] > blocks))
            ans[sum-1] = blocks;
    }
    return ans;"""
        else:
            output = {"type": "bool"}
            body = """for (int mask = 0; mask < (1 << x.N); ++mask) {
        int sum = 0;
        for (int i = 0; i < x.N; ++i)
            if (mask >> i & 1) sum += x.a[i];
        if (sum == x.M) return true;
    }
    return false;"""
    elif name == "grid":
        fields = {
            "H": integer(1, 2000),
            "W": integer(1, 2000),
            "g": array("H", {"type": "string", "length": "W", "alphabet": ".#"}),
        }
        rows = [{"read": ["H", "W"]}, {"repeat": "H", "read": ["g[$i]"]}]
        small = {"H": [1, 5], "W": [1, 5]}
        output = {"type": "modular", "modulus": 1000000007}
        body = """auto paths=[&](auto& self,int i,int j)->long long{
        if(x.g[i][j]=='#')return 0;
        if(i+1==x.H && j+1==x.W)return 1;
        long long ans=0;
        for(auto [di,dj]:vector<pair<int,int>>{{1,0},{0,1},{1,1}}){
            for(int a=i+di,b=j+dj;a<x.H && b<x.W && x.g[a][b]=='.';a+=di,b+=dj)
                ans+=self(self,a,b);
        }
        return ans%1000000007;
    };
    return paths(paths,0,0);"""
    elif name in ("tree", "dag"):
        fields["edges"] = {"type": name, "vertices": "N", "base": 1}
        rows.append({"read": ["edges"]})
        if name == "tree":
            fields["N"]["max"] = 5000
            output = {"type": "vector", "length": "N", "modulus": 998244353}
            body = """Answer ans(x.N);
    for(int mask=1; mask<(1<<x.N); ++mask) {
        int components=popcount(unsigned(mask));
        for(auto [u,v]:x.edges)
            if((mask>>(u-1)&1) && (mask>>(v-1)&1)) --components;
        ++ans[components-1];
    }
    return ans;"""
        else:
            fields["N"]["max"] = 100000
            fields["M"] = integer(0, 100000)
            fields["edges"]["edges"] = "M"
            rows[0]["read"].append("M")
            small["M"] = [0, 24]
            body = """auto depth=[&](auto& self, int v)->int{
        int best=0;
        for(auto [a,b]:x.edges)if(a==v)best=max(best,1+self(self,b));
        return best;
    };
    int best=0;
    for(int i=1;i<=x.N;++i)best=max(best,depth(depth,i));
    return best;"""
    elif name == "expectation":
        fields["N"]["max"] = 1000
        output = {"type": "real", "compare": "tolerance", "absolute_tolerance": 1e-9}
        function = "step"
        body = """using State = int;
State initial(const Input& x) { return x.N; }
vector<Action<State>> step(const Input&, State s) {
    if (!s) return {};
    return {{1, {{1, s}, {1, s-1}}}};
}"""
    elif name == "pairs":
        fields["M"] = integer(1, 3000)
        fields["N"]["max"] = 3000
        small["M"] = [1, 9]
        fields["a"] = {"type": "string", "length": "N", "alphabet": "abc"}
        fields["b"] = {"type": "string", "length": "M", "alphabet": "abc"}
        rows = [{"read": ["N", "M"]}, {"read": ["a", "b"]}]
        body = """int best = 0;
    for (int mask = 0; mask < (1 << x.N); ++mask) {
        int j = 0;
        for (char c : x.b) {
            while (j < x.N && !(mask >> j & 1)) ++j;
            if (j < x.N && x.a[j] == c) ++j;
        }
        if (!(mask >> j)) best = max(best, popcount(unsigned(mask)));
    }
    return best;"""
    else:
        raise ValueError("unknown template")
    schema = {
        "version": 1,
        "fields": fields,
        "input": rows,
        "output": output,
        "oracle": {"function": function, "small": small, "per_case_timeout_ms": 200},
    }
    source = body if function == "step" else "Answer naive(const Input& x) {\n    " + body + "\n}"
    return schema, source + "\n"
