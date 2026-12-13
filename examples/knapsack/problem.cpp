/* n2dp
N W
items[N]: (w v:int64)

1 <= N <= 100
1 <= W,w <= 10^5
0 <= v <= 10^9
@output int64
*/
#include "input.hpp"

Answer naive(const Input& x) {
    auto dfs = [&](auto&& self, int i, long long weight, long long value) -> long long {
        if (i == x.N) return weight <= x.W ? value : 0;
        auto [w, v] = x.items[i];
        return max(self(self, i + 1, weight, value), self(self, i + 1, weight + w, value + v));
    };
    return dfs(dfs, 0, 0, 0);
}
