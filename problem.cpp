/* n2dp
N
S: string[N]

1 <= N <= 200000
S in "AB"
@output mod 1000000007
*/
#include "input.hpp"

Answer naive(const Input& x) {
    long long ans = 0;
    for (int i = 0; i < x.N; ++i)
        for (int j = i + 1; j < x.N; ++j)
            if (x.S[i] == 'A' && x.S[j] == 'B') ++ans;
    return ans % 1000000007;
}
