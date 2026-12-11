#pragma once

#include "algebra/linear.hpp"
#include "segment.hpp"

namespace naive2dp::detail {

// Separate the optimal child costs from the cost incurred by their parent.
// The fitted local cost is independent of the split position.
struct SplitModel {
    bool minimum;
    std::array<Integer, 2> singleton;
    std::array<Integer, 3> parent;
    Integer empty;

    Integer evaluate(const NumericWord& a) const {
        if (a.empty()) return empty;
        std::size_t n = a.size();
        std::vector<Integer> sums(n + 1);
        std::vector<std::vector<Integer>> dp(n, std::vector<Integer>(n + 1));
        for (std::size_t i = 0; i < n; ++i) {
            sums[i + 1] = sums[i] + a[i];
            dp[i][i + 1] = singleton[0] + singleton[1] * a[i];
        }
        for (std::size_t width = 2; width <= n; ++width)
            for (std::size_t i = 0; i + width <= n; ++i) {
                auto j = i + width;
                Integer best = dp[i][i + 1] + dp[i + 1][j];
                for (auto k = i + 2; k < j; ++k) {
                    Integer value = dp[i][k] + dp[k][j];
                    if (minimum ? value < best : value > best) best = std::move(value);
                }
                dp[i][j] = best + parent[0] + parent[1] * width + parent[2] * (sums[j] - sums[i]);
            }
        return dp[0][n];
    }
};

template <std::size_t N>
std::optional<std::array<Integer, N>> fit_integral_form(const std::vector<std::array<Integer, N>>& rows, const std::vector<Integer>& ys) {
    Matrix<Rational> a(rows.size(), N);
    std::vector<Rational> b(ys.begin(), ys.end());
    for (std::size_t i = 0; i < rows.size(); ++i)
        for (std::size_t j = 0; j < N; ++j) a(i, j) = rows[i][j];
    auto sol = solve_linear(a, b);
    if (!sol.consistent) return {};
    std::array<Integer, N> result;
    for (std::size_t i = 0; i < N; ++i) {
        if (denominator(sol.particular[i]) != 1) return {};
        result[i] = numerator(sol.particular[i]);
    }
    return result;
}

inline std::string split_body(const SplitModel& m, const ArrayInput& s, bool& wide) {
    Integer bound = std::max(abs(Integer(s.elements.minimum)), abs(Integer(s.elements.maximum)));
    Integer n = s.maximum;
    Integer single = abs(m.singleton[0]) + bound * abs(m.singleton[1]);
    Integer local = abs(m.parent[0]) + n * (abs(m.parent[1]) + bound * abs(m.parent[2]));
    wide = std::max(Integer(n * (single + local) + n * bound), Integer(abs(m.empty))) >= std::numeric_limits<long long>::max();
    auto value = [&](const Integer& x) { return wide ? "V(\"" + x.str() + "\")" : x.str() + "LL"; };
    std::ostringstream out;
    out << "using V=" << (wide ? "boost::multiprecision::cpp_int" : "long long") << ";\n"
                                                                                    "V evaluate(const vector<long long>& a){size_t n=a.size();if(!n)return "
        << value(m.empty) << ";"
                             "vector<V>sums(n+1);vector<vector<V>> dp(n,vector<V>(n+1));"
                             "for(size_t i=0;i<n;++i){sums[i+1]=sums[i]+a[i];dp[i][i+1]="
        << value(m.singleton[0]) << "+" << value(m.singleton[1]) << "*a[i];}\n"
                                                                    "// 最後の分割位置を動かして、左右の費用を合成する\n"
                                                                    "for(int width=2;width<=int(n);++width)for(int i=0;i+width<=int(n);++i){int j=i+width;"
                                                                    "V best=dp[i][i+1]+dp[i+1][j];for(int k=i+2;k<j;++k)best="
        << (m.minimum ? "min" : "max") << "(best,V(dp[i][k]+dp[k][j]));"
                                          "dp[i][j]=best+"
        << value(m.parent[0]) << "+" << value(m.parent[1]) << "*width+" << value(m.parent[2]) << "*(sums[j]-sums[i]);}"
                                                                                                 "return dp[0][n];}\n";
    return out.str();
}

} // namespace naive2dp::detail
