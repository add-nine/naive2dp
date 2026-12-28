"""Lower checked finite choices to a table, a layered scan or a transition power."""

from choice_ir import cpp


def permutation(m):
    ir = m.ir
    base = ir.decision.alphabet[0]
    # Precompute the bitsets satisfying the row predicate, once per row.
    setup = []
    check = []
    for idx, (key, end, pred, bad) in enumerate(ir.prefixes):
        setup.append(f"""
        vector<vector<pair<int,int>>> at{idx}(n+1);
        for(int j=0;j<(int)x.{key}.size();++j){{
            const auto& row=x.{key}[j];
            int eligible=0;
            for(int i=0;i<n;++i){{
                long long item=i+{base}LL;
                if({cpp(pred)})eligible|=1<<i;
            }}
            at{idx}[{cpp(end)}].emplace_back(j,eligible);
        }}
        """)
        check.append(f"""
        for(auto [j,eligible]:at{idx}[len]){{
            const auto& row=x.{key}[j];
            int count=__builtin_popcount(mask&eligible);
            if({cpp(bad)}){{ok=false;break;}}
        }}
        """)
    if check:
        setup.insert(0, "// 判定できる長さごとに、条件に含まれる要素の集合を用意する。\n")
        check.insert(0, "int len=__builtin_popcount(mask);bool ok=true;")
        check.append("if(!ok){dp[mask]=0;continue;}")
    if ir.orderings:
        setup.append("vector<int> need(n);")
        for key, a, b, strict in ir.orderings:
            setup.append(f"""
            // 同じ値を二度使わないので、先に現れるべき要素を追加条件にできる。
            for(const auto& row:x.{key}){{
                long long a=(long long)row.{a}-({base}LL), b=(long long)row.{b}-({base}LL);
                if(a<0||a>=n)a=n;
                if(b<0||b>=n)b=n;
                if(a==b){{{"return 0;" if strict else "continue;"}}}
                if(a==n)return 0;
                if(b<n)need[b]|=1<<a;
            }}
            """)
    reduce = f"if(next>={m.mod})next-={m.mod};" if m.mod else ""
    return f"""
    Answer solve(const Input& x){{
        const int n=x.{ir.decision.length};
        {"".join(setup)}
        vector<long long> dp(1<<n);
        dp[0]=1;
        for(int mask=0;mask<(1<<n);++mask){{
            if(!dp[mask])continue;
            {"".join(check)}
            // 使った集合が等しい順列は、未使用の各要素を同じように追加できる。
            for(int i=0;i<n;++i)if(!(mask>>i&1)){{
                {"if(need[i] & ~mask)continue;" if ir.orderings else ""}
                auto& next=dp[mask|(1<<i)];
                next+=dp[mask];
                {reduce}
            }}
        }}
        return dp.back();
    }}
    """


def language(m):
    from walks import repeat_cpp

    d = m.ir.decision
    patterns = []
    for p in m.ir.patterns:
        word = "word" if p.many else f"x.{p.field}"
        loop = f"for(const auto& word:x.{p.field})" if p.many else ""
        flags = ", ".join(str(v).lower() for v in (p.required, p.subsequence))
        patterns.append(f"{loop}add({word},{flags});")
    return f"""
    #include <atcoder/modint>
    Answer solve(const Input& x){{
        using V=atcoder::static_modint<{m.mod}>;
        const string alphabet="{"".join(d.alphabet)}";
        const int kinds=alphabet.size();
        vector<vector<vector<int>>> go;
        vector<int> goal;
        auto add=[&](const string& word,bool required,bool subsequence){{
            int len=word.size();
            goal.push_back(required?len:-1);
            // 一致した長さごとに、次の一文字で進む先を求める。
            vector table(len+1,vector<int>(kinds,len));
            for(int j=0;j<len;++j)for(int c=0;c<kinds;++c){{
                int next=j+(word[j]==alphabet[c]);
                if(!subsequence && next==j){{
                    string s=word.substr(0,j)+alphabet[c];
                    while(next && !s.ends_with(word.substr(0,next)))--next;
                }}
                table[j][c]=(next==len&&!required)?-1:next;
            }}
            go.push_back(move(table));
        }};
        {chr(10).join(patterns)}
        // 到達できる状態だけを登録し、禁止条件を満たした遷移は捨てる。
        using State=vector<int>;
        vector<State> states(1,State(go.size()));
        map<State,int> id={{{{states[0],0}}}};
        vector<vector<int>> to;
        for(int i=0;i<ssize(states);++i){{
            to.emplace_back();
            for(int c=0;c<kinds;++c){{
                State next=states[i];
                bool valid=true;
                for(int j=0;j<ssize(next);++j){{
                    next[j]=go[j][next[j]][c];
                    if(next[j]<0){{valid=false;break;}}
                }}
                if(!valid)continue;
                auto [it,added]=id.emplace(next,states.size());
                if(added)states.push_back(move(next));
                to[i].push_back(it->second);
            }}
        }}
        int n=states.size();
        long long steps=x.{d.length};
        const V zero=0;
        auto combine=[](V a,V b){{return a+b;}};
        auto extend=[](V a,V b){{return a*b;}};
        auto edges=[&](auto add_edge){{
            for(int i=0;i<n;++i)for(int j:to[i])add_edge(i,j,1);
        }};
        vector<V> dp(n);
        dp[0]=1;
        {repeat_cpp(m.schedule.schedule == "choice-power")}
        // 全ての必須条件が成立している状態を集計する。
        V ans=0;
        for(int i=0;i<n;++i){{
            bool ok=true;
            for(int j=0;j<ssize(goal);++j)
                if(goal[j]>=0 && states[i][j]!=goal[j])ok=false;
            if(ok)ans+=dp[i];
        }}
        return ans.val();
    }}
    """


def reduce_to(dest, expr, ir, mod):
    if ir.reduction == "any":
        return f"{dest}=1;"
    if ir.reduction == "count":
        if mod:
            return f"{dest}=(long long)(((__int128){dest}+({expr}))%{mod}); if({dest}<0){dest}+={mod};"
        return f"{dest}+=({expr});"
    return f"{dest}={ir.reduction}<long long>({dest},{expr});"


def scan_body(scan, m):
    ir = m.ir
    d = ir.decision
    order = "int i=pos;"
    setup = ""
    if scan.order:
        key, reverse = scan.order
        sign = ">" if reverse else "<"
        setup = f"""
        // 比較の一方を走査順で満たし、もう一方の判定に必要な極値を保持する。
        vector<int> order(n);
        iota(order.begin(),order.end(),0);
        sort(order.begin(),order.end(),[&](int a,int b){{return x.{key}[a]{sign}x.{key}[b];}});
        """
        order = "int i=order[pos];"
    sizes = []
    first = []
    unpack = []
    updates = []

    def encode(items):
        code = "0"
        for i, (a, expr) in enumerate(zip(scan.axes, items, strict=True)):
            item = expr if not a.low else f"({expr}-({a.low}LL))"
            code = item if not i else f"({code}*width{i}+{item})"
        return code

    for i, a in enumerate(scan.axes):
        width = str(a.high - a.low + 1)
        if a.kind == "cardinality":
            width = "target+1"
        if a.modulus == "target":
            width = "target"
        sizes.append(f"const int width{i}={width};")
        init = cpp(a.initial)
        if a.modulus:
            init = f"({init})%({cpp(a.modulus)})"
        first.append(init)
        unpack.insert(0, f"long long s{i}=q%width{i}+({a.low}LL); q/=width{i};")
        delta = cpp(a.step)
        if a.kind == "previous":
            update = delta
        elif a.kind == "first":
            update = f"i==0 ? {delta} : s{i}"
        elif a.kind in ("minimum", "maximum"):
            update = f"{a.kind[:3]}<long long>(s{i},{delta})"
        else:
            update = f"s{i}+({delta})"
            if a.modulus:
                mod = cpp(a.modulus)
                update = f"(((__int128)s{i}+({delta}))%{mod}+{mod})%{mod}"
        updates.append(f"long long t{i}={update};")
        if a.kind == "cardinality":
            updates.append(f"if(t{i}>target)continue;")
    length = "*".join(f"width{i}" for i in range(len(scan.axes))) or "1"
    nxt = encode([f"t{i}" for i in range(len(scan.axes))])
    allowed = " && ".join(map(cpp, scan.allowed)) or "true"
    tests = " && ".join(map(cpp, scan.guards)) or "true"
    init = cpp(scan.payload[1]) if scan.payload else "1"
    benefit = "best" + ("+(" + cpp(scan.payload[2]) + ")" if scan.payload else "")
    score = cpp(scan.contribution)
    if ir.reduction == "count":
        score = f"{'(__int128)' if m.mod else ''}best*({score})"
    infinity = {"max": "LLONG_MIN", "min": "LLONG_MAX"}.get(ir.reduction, "0")
    combine = reduce_to("v", benefit, ir, m.mod)
    if ir.reduction in ("min", "max") and not scan.payload:
        # All histories in this cell have the same final score.
        combine = "v=1;"
    outer = "for(int target=1;target<=n;++target)" if scan.split else "const int target=n;"
    return f"""
        {setup}
        long long ans={cpp(ir.initial)};
        {"// 最後に選ぶ個数を固定し、同じ余りの状態をまとめる。" if scan.split else ""}
        {outer}{{
            {"".join(sizes)}
            int size={length};
            vector<long long> dp(size,{infinity}),next(size);
            dp[{encode(first)}]={init};
            // 同じ状態からは同じ続きを選べるため、現在と次の層だけを持つ。
            for(int pos={d.start};pos<n;++pos){{
                {order}
                fill(next.begin(),next.end(),{infinity});
                for(int id=0;id<size;++id){{
                    long long best=dp[id];
                    if(best=={infinity})continue;
                    int q=id;
                    {"".join(unpack)}
                    for(int take=0;take<2;++take){{
                        if(!({allowed}))continue;
                        {"".join(updates)}
                        auto& v=next[{nxt}];
                        {combine}
                    }}
                }}
                dp.swap(next);
            }}
            for(int id=0;id<size;++id){{
                long long best=dp[id];
                if(best=={infinity})continue;
                int q=id;
                {"".join(unpack)}
                if({tests}){{{reduce_to("ans", score, ir, m.mod)}}}
            }}
        }}
        return ans;
    """


def emit(model):
    if model.ir.decision.domain == "permutation":
        return permutation(model)
    if model.ir.decision.domain == "word":
        return language(model)
    code = [f"Answer solve(const Input& x){{const int n=x.{model.ir.decision.length};"]
    if len(model.scans) == 1:
        code.append(scan_body(model.scans[0], model))
    else:
        code.append("// 選択する位置が重ならない条件を別々に判定する。\n")
        for t in model.scans:
            code.append("if(![&](){" + scan_body(t, model) + "}())return false;")
        code.append("return true;")
    return "\n".join(code) + "\n}\n"
