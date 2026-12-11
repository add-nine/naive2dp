#pragma once

#include "../ordered.hpp"
#include "common.hpp"

namespace naive2dp::detail {

template <class F>
std::string emit_endpoints(const LearnResult<OrderedNumericModel<F>>& result, const OrderedNumericProblem<F>& p) {
    const auto& m = *result.model;
    std::ostringstream out;
    out << result_comment(result) << "#include <atcoder/lazysegtree>\n"
        << scalar_cpp<F>();
    out << R"cpp(
template <size_t D>
struct Gap {
    using S = array<V, D>;
    using M = array<S, D>;
    static S zero() { return {}; }
    static S add(S a, const S& b) {
        for (size_t i = 0; i < D; ++i) a[i] += b[i];
        return a;
    }
    static S apply(const M& a, const S& x) {
        S y{};
        for (size_t i = 0; i < D; ++i)
            for (size_t j = 0; j < D; ++j) y[i] += a[i][j] * x[j];
        return y;
    }
    static M compose(const M& a, const M& b) {
        M c{};
        for (size_t i = 0; i < D; ++i)
            for (size_t k = 0; k < D; ++k)
                for (size_t j = 0; j < D; ++j) c[i][j] += a[i][k] * b[k][j];
        return c;
    }
    static M identity() {
        M a{};
        for (size_t i = 0; i < D; ++i) a[i][i] = V(1);
        return a;
    }

    static V count(const vector<int>& ranks, int n, int mask, S init, const S& coef) {
        M step{};
        for (size_t i = 1; i < D; ++i) step[i - 1][i] = V(1);
        for (size_t i = 0; i < D; ++i) step[D - 1][D - i - 1] = coef[i];
        int size = static_cast<int>(bit_ceil(static_cast<unsigned>(n)));
        atcoder::lazy_segtree<S, add, zero, M, apply, compose, identity> seg(size);
        V ans(0);
        for (int i : ranks) {
            // 現在の値との比較条件を満たす、過去の位置の寄与を集計する
            if (mask & 1) ans += seg.prod(0, i + !!(mask & 2))[0];
            else if (mask & 2) ans += seg.get(i)[0];
            if (mask & 4) ans += seg.prod(i + 1, n)[0];
            // 全状態を漸化式で一つ進め、現在の位置を新しい先頭として追加する
            seg.apply(0, size, step);
            seg.set(i, add(seg.get(i), init));
        }
        return ans;
    }
};
)cpp";
    auto literal = [](const F& x) {
        if constexpr (prime_scalar<F>) return std::to_string(x.value());
        else return std::string("coef(") + cpp_string_view(show(x)) + ")";
    };
    out << "V evaluate(const vector<long long>& a) {\n"
        << "auto values = a; sort(values.begin(), values.end());"
        << "values.erase(unique(values.begin(), values.end()), values.end());\n"
        << "if(values.size()>=(size_t(1)<<29))throw length_error(\"too many distinct values\");\n"
        << "vector<int> ranks; ranks.reserve(a.size());"
        << "for (auto x : a) ranks.push_back(lower_bound(values.begin(), values.end(), x) - values.begin());\n"
        << "V ans = V(" << literal(m.empty_value) << ") + V(a.size()) * V(" << literal(m.singleton) << ");\n";
    int used = 0;
    for (int c = 0; c < 3; ++c) {
        if ((used >> c & 1) || m.gaps[c].initial.empty()) continue;
        int mask = 1 << c;
        for (int j = c + 1; j < 3; ++j)
            if (m.gaps[c] == m.gaps[j]) mask |= 1 << j;
        used |= mask;
        out << "ans += Gap<" << m.gaps[c].initial.size() << ">::count(ranks, values.size(), " << mask << ", ";
        std::vector<std::string> a, b;
        for (const auto& x : m.gaps[c].initial) a.push_back(literal(x));
        for (const auto& x : m.gaps[c].coefficients) b.push_back(literal(x));
        write_row(out, a);
        out << ", ";
        write_row(out, b);
        out << ");\n";
    }
    out << "return ans;\n}\n}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) out << p.custom_main;
    else out << "int main(){ios::sync_with_stdio(false);cin.tie(nullptr);size_t n;cin>>n;vector<long long>a(n);"
                "for(auto& x:a)cin>>x;"
             << print_answer<F>("evaluate(a)") << "}\n";
    return format_cpp(out.str(), p.custom_main, provenance_comment(result));
}

} // namespace naive2dp::detail
