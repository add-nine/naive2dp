/* n2dp
N Q
q[Q]: (l r a)
1 <= N,Q,l,r <= 100000
1 <= a <= 10^9
@output vector[Q] mod=998244353
*/
#include "input.hpp"
#include <atcoder/modint>
using Mint = atcoder::static_modint<998244353>;

Answer naive(const Input& x) {
    // 更新後の区間内で、異なる 2 要素の積を全て足す。
    vector<Mint> a(x.N);
    vector<long long> ans;
    for (auto [l, r, w] : x.q) {
        Mint s = 0;
        for (int i = l - 1; i < min(x.N, r); i++) {
            a[i] += w;
            for (int j = l - 1; j < i; j++) s += a[i] * a[j];
        }
        ans.push_back(s.val());
    }
    return ans;
}
