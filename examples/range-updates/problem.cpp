/* n2dp
N Q
q[Q]: (l r a)
1 <= N,Q <= 100000
1 <= l <= r <= N
1 <= a <= 10^9
@output vector[Q] mod=998244353
*/
#include "input.hpp"
#include <atcoder/modint>
using mint = atcoder::modint998244353;

vector<mint> naive(const Input& x) {
    // 更新後の区間内で、異なる 2 要素の積を全て足す。
    vector<mint> a(x.N);
    vector<mint> ans;
    for (auto [l, r, w] : x.q) {
        mint s = 0;
        for (int i = l - 1; i < r; i++) {
            a[i] += w;
            for (int j = l - 1; j < i; j++) s += a[i] * a[j];
        }
        ans.push_back(s);
    }
    return ans;
}
