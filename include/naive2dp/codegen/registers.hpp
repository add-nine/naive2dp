#pragma once

#include "../registers.hpp"
#include "common.hpp"
#include "runtime/matrix.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<RegisterModel<F>>& result, const NumericProblem<F>& p) {
    std::ostringstream out;
    out << detail::result_comment(result) << detail::scalar_cpp<F>(p.runtime_modulus, p.output_modulus);
    const auto& m = *result.model;
    auto g = m.initial.size(), h = m.idle.rows, d = g + h;
    bool idle = m.idle != Matrix<F>::identity(h);
    if (idle) out << detail::matrix_runtime();
    detail::EmbeddedScalars<F> pool;
    std::ostringstream update;
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j)
            if (m.step(i, j) != F(0)) {
                update << "next[" << j << "] += state[" << i << "] * V(" << detail::matrix_cell(m.step(i, j), pool) << ");\n";
            }
    std::vector<std::string> initial, final;
    for (const auto& x : m.initial) initial.push_back("V(" + detail::matrix_cell(x, pool) + ")");
    for (const auto& x : m.final) final.push_back("V(" + detail::matrix_cell(x, pool) + ")");
    std::ostringstream powers;
    if (idle) {
        powers << "Matrix<V> idle(H,H);\n";
        for (std::size_t i = 0; i < h; ++i)
            for (std::size_t j = 0; j < h; ++j)
                if (m.idle(i, j) != F(0)) {
                    powers << "idle(" << i << ',' << j << ")=V(" << detail::matrix_cell(m.idle(i, j), pool) << ");\n";
                }
        powers << R"cpp(
    // 他の値を読んだ回数の分だけ、値ごとの状態をまとめて進める
    vector<Matrix<V>> powers{idle};
    for (size_t i = 1; i < bit_width(a.size()); ++i) powers.push_back(powers.back() * powers.back());
    vector<size_t> last(values.size(), a.size());
)cpp";
    }
    if (!pool.values.empty()) pool.emit(out, p.runtime_modulus, p.output_modulus);
    out << "V evaluate(const vector<long long>& a) {\n";
    if (!pool.values.empty()) out << "const auto& C = embedded_values();\n";
    out << "constexpr size_t G = " << g << ", H = " << h << ";\n"
        << "using Global = array<V,G>; using Local = array<V,H>;\n"
        << "Global global";
    detail::write_row(out, initial);
    out << ";\nconst Global terminal";
    detail::write_row(out, final);
    out << ";\n";
    out << R"cpp(
    auto values = a;
    sort(values.begin(), values.end());
    values.erase(unique(values.begin(), values.end()), values.end());
    vector<Local> memory(values.size());
)cpp";
    out << powers.str();
    out << R"cpp(
    for (size_t i = 0; i < a.size(); ++i) {
        size_t k = lower_bound(values.begin(), values.end(), a[i]) - values.begin();
        auto& local = memory[k];
)cpp";
    if (idle) out << R"cpp(
        if (last[k] != a.size()) {
            size_t gap = i - last[k] - 1;
            for (size_t b = 0; gap; ++b, gap >>= 1) {
                if (gap & 1) {
                    auto advanced = apply_vector(local, powers[b]);
                    copy(advanced.begin(), advanced.end(), local.begin());
                }
            }
        }
        last[k] = i;
)cpp";
    out << R"cpp(
        // 列全体の状態と、現在値に紐づく状態を同時に更新する
        array<V,G+H> state{}, next{};
        copy(global.begin(), global.end(), state.begin());
        copy(local.begin(), local.end(), state.begin()+G);
)cpp" << update.str()
        << R"cpp(
        copy_n(next.begin(), G, global.begin());
        copy(next.begin()+G, next.end(), local.begin());
    }
    V ans(0);
    for (size_t i = 0; i < G; ++i) ans += global[i] * terminal[i];
    return ans;
}
}
using namespace naive2dp;
)cpp";
    if (!p.custom_main.empty()) {
        out << p.custom_main;
    } else {
        out << "int main(){ios::sync_with_stdio(false);cin.tie(nullptr);size_t n;if(!(cin>>n))return 1;";
        if (p.runtime_modulus) out << "uint64_t m;if(!(cin>>m)||!m)return 1;V::mod=m;";
        out << "vector<long long>a(n);for(auto& x:a)cin>>x;"
            << detail::print_answer<F>("evaluate(a)", p.runtime_modulus, p.output_modulus) << "}\n";
    }
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(result));
}

} // namespace naive2dp
