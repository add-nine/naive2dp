#pragma once

#include "../numeric.hpp"
#include "common.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<NumericModel<F>>& r, const NumericProblem<F>& p) {
    std::ostringstream out;
    out << detail::result_comment(r);
    if (r.model->binomial_basis) out << "#include <boost/multiprecision/cpp_int.hpp>\n";
    out << detail::scalar_cpp<F>(p.runtime_modulus, p.output_modulus);
    const auto& m = *r.model;
    detail::EmbeddedScalars<F> pool;
    std::ostringstream body;
    body << "V evaluate(const std::vector<long long>& word){\n// 初期状態と終端重みを読み込む\nconst auto& "
            "C=embedded_values();std::array<V,"
         << m.dimension() << "> state={";
    for (const auto& v : m.initial) {
        body << pool(v) << ',';
    }
    body << "};const std::array<V," << m.dimension() << "> final={";
    for (const auto& v : m.final) {
        body << pool(v) << ',';
    }
    body << "};\n// 入力値で遷移係数の多項式を評価し、状態を一段進める\nfor(auto x:word){std::array<V," << m.dimension() << "> next{};V weight(1);\n";
    if (m.binomial_basis) {
        body << "// 二項係数基底を使い、整数値多項式を正確に評価する\nboost::multiprecision::cpp_int choose=1;\n";
    }
    for (std::size_t k = 0; k < m.coefficients.size(); ++k) {
        if (m.binomial_basis) {
            if (k) {
                body << "choose=choose*(boost::multiprecision::cpp_int(x)-(" << m.base << ")-" << k - 1
                     << ")/" << k << ";\n";
            }
            if (p.runtime_modulus || p.output_modulus) {
                body << "weight=coef(choose.convert_to<std::string>());\n";
            } else {
                body << "weight=V(choose);\n";
            }
        }
        for (std::size_t i = 0; i < m.dimension(); ++i) {
            for (std::size_t j = 0; j < m.dimension(); ++j) {
                if (m.coefficients[k](i, j) != F(0)) {
                    body << "next[" << j << "]+=state[" << i << "]*weight*" << pool(m.coefficients[k](i, j))
                         << ";\n";
                }
            }
        }
        if (!m.binomial_basis) {
            body << "weight*=V(x);\n";
        }
    }
    body << "state=std::move(next);}\n// 最後の状態と終端重みの内積を答えにする\nV ans(0);for(std::size_t "
            "i=0;i<state.size();++i)ans+=state[i]*final[i];return ans;}\n}\nusing namespace "
            "naive2dp;\n";
    if (!p.custom_main.empty()) {
        body << p.custom_main;
    } else {
        body << "int main(){std::ios::sync_with_stdio(false);std::cin.tie(nullptr);"
                "std::size_t N;std::cin>>N;";
        if (p.runtime_modulus) body << "std::uint64_t M;std::cin>>M;V::mod=M;";
        body << "std::vector<long long>A(N);for(auto& x:A)std::cin>>x;"
             << detail::print_answer<F>("evaluate(A)", p.runtime_modulus, p.output_modulus) << "}\n";
    }
    pool.emit(out, p.runtime_modulus, p.output_modulus);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

} // namespace naive2dp
