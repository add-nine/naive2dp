#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;
namespace dp = naive2dp;

using F = dp::ModInt<1000000007>;

F naive(string_view s) {
    F ans(0);
    for (size_t i = 0; i < s.size(); ++i)
        for (size_t j = i + 1; j < s.size(); ++j)
            if (s[i] == 'A' && s[j] == 'B') ans += F(1);
    return ans;
}

int main() {
    return dp::run(naive, dp::sized(dp::word("AB", 1, 200000)));
}
