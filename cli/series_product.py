"""Shared scheduling and lowering for products of univariate factors."""

from functools import cache, lru_cache
from math import isqrt

from indexed import Plan


@lru_cache(maxsize=32)
def prime(mod):
    return mod >= 2 and all(mod % d for d in range(2, isqrt(mod) + 1))


def convolution_plan(name, mod, count, degree, terms, extra=0, storage=0):
    # At each depth the sum of polynomial sizes is at most the size of
    # all leaves. Two truncated inputs need a transform of length >= 2D+1.
    width = 1 << (2 * degree).bit_length()
    if (mod - 1) % width or not prime(mod):
        return
    cells = 16 * (terms + width)
    yield Plan(
        name,
        "O(T log(B+1) log(D+2))",
        6 * terms * max(1, count.bit_length()) * max(1, degree.bit_length()) + extra,
        cells,
        4 * cells + storage,
        "modint",
        ("the modulus has a root of unity for the largest product",),
    )


def product_tree(leaf, cap=None):
    """The leaf constructs f at index l. The empty product is the unit."""
    trim = "" if not cap else f"if(ssize(f)>{cap}+1)f.resize({cap}+1);"
    return f"""
    auto product=[&](auto&& self,int l,int r)->vector<Mint>{{
        if(l==r)return {{1}};
        if(l+1==r){{
            {leaf}
            return f;
        }}
        int mid=(l+r)/2;
        auto f=atcoder::convolution(self(self,l,mid),self(self,mid,r));
        {trim}
        return f;
    }};"""


def weighted_fold():
    """A binary expression for ordered factors with variable positive sizes.

    A factor heavier than half can be isolated in at most two splits.
    Otherwise both sides of the nearest split weigh at most 3/4 of the
    parent. The depth charged to mass w is O(1 + log(total / w)).
    """
    return """
        auto fold=[](const vector<int>& ids,auto weight,auto leaf,auto join){
            vector<int> prefix{0};
            for(int v:ids)prefix.push_back(prefix.back()+weight(v));
            auto rec=[&](auto&& self,int l,int r)->decltype(leaf(0)){
                if(l+1==r)return leaf(ids[l]);
                int half=(prefix[l]+prefix[r])/2;
                int mid=lower_bound(prefix.begin()+l+1,prefix.begin()+r,half)-prefix.begin();
                if(mid==r || (mid>l+1 && prefix[mid]+prefix[mid-1]>prefix[l]+prefix[r]))--mid;
                return join(self(self,l,mid),self(self,mid,r));
            };
            return rec(rec,0,ids.size());
        };
    """


def inverse_series():
    """Newton doubling, retaining only the previously unknown high half."""
    return """
    // f * g が 1 と一致する次数を倍々に延ばす。
    auto reciprocal=[](const vector<Mint>& f,int size){
        vector<Mint> g{f[0].inv()};
        for(int k=1;k<size;k*=2){
            int end=min(size,2*k);
            vector<Mint> block(f.begin(),f.begin()+end);
            auto error=atcoder::convolution(move(block),vector<Mint>(g));
            // 低次の k 項はすでに確定している。
            vector<Mint> high(error.begin()+k,error.begin()+end);
            auto correction=atcoder::convolution(move(high),vector<Mint>(g));
            for(int i=0;i<end-k;++i)g.push_back(-correction[i]);
        }
        return g;
    };"""


def falling_product():
    """Multiply linear factors directly in the falling factorial basis.

    For f(x) = sum a_i x^(under i), the values f(j)/j! are a * (1/i!).
    Multiply the evaluations and invert by convolving with (-1)^i/i!.
    """
    return """
    vector<Mint> fact(n+1,1),invfact(n+1),sign(n+1);
    for(int i=1;i<=n;++i)fact[i]=fact[i-1]*i;
    invfact[n]=fact[n].inv();
    for(int i=n;i>0;--i)invfact[i-1]=invfact[i]*i;
    for(int i=0;i<=n;++i)sign[i]=i%2?-invfact[i]:invfact[i];
    auto product=[&](auto&& self,int l,int r)->vector<Mint>{
        int d=r-l;
        if(d<=64){
            // 下降階乗の第 j 項に (x+c) を掛けると、第 j+1 項と第 j 項だけが残る。
            vector<Mint> f(d+1);
            f[0]=1;
            for(int i=l;i<r;++i){
                for(int j=i-l+1;j>=1;--j)f[j]=f[j-1]+f[j]*(offset[i]+j);
                f[0]*=offset[i];
            }
            return f;
        }
        int mid=(l+r)/2;
        // 整数点 j での値を j! で割った形に変換して積を取る。
        auto values=[&](vector<Mint> f){
            return atcoder::convolution(move(f),vector<Mint>(invfact.begin(),invfact.begin()+d+1));
        };
        auto a=values(self(self,l,mid)), b=values(self(self,mid,r));
        a.resize(d+1);
        for(int j=0;j<=d;++j)a[j]*=b[j]*fact[j];
        // 有限差分で下降階乗の係数に戻す。
        auto c=atcoder::convolution(move(a),vector<Mint>(sign.begin(),sign.begin()+d+1));
        c.resize(d+1);
        return c;
    };
    """


def concave_product():
    """Matrix multiplication over max-plus polynomials with interval support.

    Callers must establish concavity *after* maximizing over the shared
    state too. Entrywise concavity of the two operands alone is insufficient
    for recursive use.
    """
    return """
        const long long absent=LLONG_MIN/2;
        struct Series{
            int lo=INT_MAX;
            vector<long long> val;
            void put(int k,long long v){
                lo=min(lo,k);
                if(k>=ssize(val))val.resize(k+1,LLONG_MIN/2);
                val[k]=max(val[k],v);
            }
        };
        using Matrix=vector<Series>;
        // 個数を一つ増やしたときの得点差は単調非増加になる。
        // 左右の差分を大きい順に併合すると、各個数での最大値が分かる。
        auto merge=[&](const Series& a,const Series& b,Series& c){
            if(a.val.empty()||b.val.empty())return;
            int i=a.lo,j=b.lo;
            int last=min(cap,int(a.val.size()+b.val.size())-2);
            if(i+j>last)return;
            if(last>=ssize(c.val))c.val.resize(last+1,absent);
            c.lo=min(c.lo,i+j);
            while(true){
                c.val[i+j]=max(c.val[i+j],a.val[i]+b.val[j]);
                if(i+j==last)break;
                if(j+1==ssize(b.val)||(i+1<ssize(a.val)&&a.val[i+1]-a.val[i]>=b.val[j+1]-b.val[j]))++i;
                else ++j;
            }
        };
        // 分割点での状態が一致する区間だけをつなぐ。
        auto fold=[&](auto&& self,int l,int r)->Matrix{
            Matrix c(width*width);
            if(r-l==1){leaf(c,l);return c;}
            int m=(l+r)/2;
            auto a=self(self,l,m),b=self(self,m,r);
            for(int i=0;i<width;++i)for(int j=0;j<width;++j)for(int t=0;t<width;++t)
                merge(a[i*width+t],b[t*width+j],c[i*width+j]);
            return c;
        };
        auto result=fold(fold,0,n);
    """


def cardinality_fold(leaf, read):
    # The leaf emitter uses auto to stay independent of the concrete
    # polynomial representation. Instantiate only inside the shared fold.
    return f"""auto leaf=[&](auto& c,int i){{
                {leaf}
            }};
            {concave_product()}
            {read}"""


def rational_halving(zero="0", *, submasks=False):
    """Extract [z^k] p/q, leaving the two constants p[0] and q[0]."""
    numerator = (
        """
            // 対象のビットが 1 なら、偶数次と奇数次の両方が寄与する。
            Poly both=atcoder::convolution(p,neg);
            p=parity(both,0);
            if(k&1)for(int j=1;j<(int)both.size();j+=2)p[j/2]+=both[j];
    """
        if submasks
        else "p=parity(atcoder::convolution(p,neg),k&1);"
    )
    return """
        // Q(-z) を掛けると分母は偶数次だけになる。必要な係数の偶奇を選んで次数を半分にする。
        auto parity=[](const Poly& src,int bit){
            Poly dst;
            for(int j=bit;j<(int)src.size();j+=2)dst.push_back(src[j]);
            return dst;
        };
        for(;k;k>>=1){
            auto neg=q;
            for(int j=1;j<(int)neg.size();j+=2)neg[j]=-neg[j];
            @NUMERATOR
            q=parity(atcoder::convolution(q,neg),0);
            if(p.empty())return @ZERO;
        }
""".replace("@ZERO", zero).replace("@NUMERATOR", numerator)


def uniform_product_plan(name, mod, count, degree, storage=0):
    """Cost a balanced tree with equally sized leaves, respecting the ACL schoolbook cutoff."""
    width = 1 << (max(1, count * degree)).bit_length()
    if not prime(mod) or (mod - 1) % width:
        return

    @cache
    def work(n):
        if n <= 1:
            return degree + 1
        a = n // 2
        b = n - a
        left, right = a * degree + 1, b * degree + 1
        size = 1 << (n * degree).bit_length()
        # One work unit for a modular multiply-add or a radix-two butterfly.
        ops = left * right if min(left, right) <= 60 else size * (3 * (size.bit_length() - 1) + 4) // 2
        return work(a) + work(b) + ops

    cells = 16 * (width + count * (degree + 1))
    yield Plan(name, "O(N D log(N+1) log(N D+2))", work(count), cells, 4 * cells + storage + 65536, "modint")


def moment_series():
    """Extract powers 1..m from a finite distribution of (value, multiplicity)."""
    return (
        inverse_series()
        + """
    auto moments=[&](const vector<pair<Mint,Mint>>& terms,int m){
        // 重み w と値 v の組を w/(1-vx) に変え、分母をそろえながら足す。
        using Poly=vector<Mint>;
        using Fraction=pair<Poly,Poly>;
        auto product=[&](const Poly& a,const Poly& b){
            auto c=atcoder::convolution(a,b);
            if(ssize(c)>m+1)c.resize(m+1);
            return c;
        };
        auto sum=[&](auto&& self,int l,int r)->Fraction{
            if(l==r)return {{0},{1}};
            if(l+1==r)return {{terms[l].second},{1,-terms[l].first}};
            int mid=(l+r)/2;
            auto [p,q]=self(self,l,mid);
            auto [u,v]=self(self,mid,r);
            auto a=product(p,v),b=product(q,u);
            for(int i=0;i<ssize(b);++i)a[i]+=b[i];
            return {move(a),product(q,v)};
        };
        auto [p,q]=sum(sum,0,terms.size());
        q.resize(m+1);
        auto f=product(p,reciprocal(q,m+1));
        f.resize(m+1);
        Answer out;
        for(int i=1;i<=m;++i)out.push_back(f[i].val());
        return out;
    };"""
    )


def matrix_product(leaf, dimension, size):
    """Multiply consecutive polynomial matrices, skipping structural zeros."""
    return f"""
        using Matrix=array<array<Poly,{dimension}>,{dimension}>;
        auto build=[&](auto&& self,int l,int r)->Matrix{{
            Matrix a;
            if(r-l==1){{
                {leaf}
                return a;
            }}
            // 区間の左半分と右半分の遷移を順に合成する。
            int mid=(l+r)/2;
            auto b=self(self,l,mid),c=self(self,mid,r);
            for(int i=0;i<{dimension};++i)for(int t=0;t<{dimension};++t)if(!b[i][t].empty()){{
                for(int j=0;j<{dimension};++j)if(!c[t][j].empty()){{
                    auto v=atcoder::convolution(b[i][t],c[t][j]);
                    auto& row=a[i][j];
                    if(row.size()<v.size())row.resize(v.size());
                    for(int u=0;u<(int)v.size();++u)row[u]+=v[u];
                }}
            }}
            return a;
        }};
        auto a=build(build,0,{size});"""
