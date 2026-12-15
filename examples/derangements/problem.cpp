/* n2dp
N
1 <= N <= 20
@output int64
*/
#include "input.hpp"

// 元の位置に残る要素がない順列を数える。
Answer naive(const Input& x) {
    auto dfs = [&](auto&& self, vector<int> path) -> long long {
        if (path.size() == x.N) return 1;
        long long ways = 0;
        for (int i = 0; i < x.N; ++i) {
            if (ranges::contains(path, i)) continue;
            if (path.size() == i) continue;
            auto next = path;
            next.push_back(i);
            ways += self(self, next);
        }
        return ways;
    };
    return dfs(dfs, {});
}
