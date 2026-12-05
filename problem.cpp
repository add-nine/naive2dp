#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;

using F = naive2dp::ModInt<1000000007>;

F naive(string_view s) {
    F answer(0);
    for (size_t i = 0; i < s.size(); ++i)
        for (size_t j = i + 1; j < s.size(); ++j)
            if (s[i] == 'A' && s[j] == 'B') answer += F(1);
    return answer;
}

int main() {
    naive2dp::WordProblem<F> problem;
    problem.alphabet = "AB";
    problem.oracle = naive;
    problem.oracle_max_length = 12;
    problem.max_length = 200000;

    return naive2dp::run(problem);
}
