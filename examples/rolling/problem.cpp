/* n2dp
N
A[N]
1 <= N <= 200000
-10^9 <= A <= 10^9
*/
#include "input.hpp"

// 隣り合う 2 個を同時に選ばず、選んだ数の和を最大にする。空集合も許す。
long long naive(const Input& x) {
    auto dfs = [&](auto&& self, int i, bool used) -> long long {
        if (i == x.N) return 0;
        long long skip = self(self, i + 1, false);
        if (used) return skip;
        return max(skip, x.A[i] + self(self, i + 1, true));
    };
    return dfs(dfs, 0, false);
}
