#pragma once

#include "../parameter.hpp"
#include "word.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<ParametricWordModel<F>>& r, const ParametricWordProblem<F>& p) {
    const auto& m = *r.model;
    bool extras = !p.custom_main.empty();
    std::ostringstream out;
    out << detail::result_comment(r);
    if (!m.specializations.empty() && extras) out << "#include <atcoder/segtree>\n";
    out << detail::scalar_cpp<F>();
    if (!m.specializations.empty()) out << detail::linear_runtime(detail::constexpr_scalar<F>(), extras);
    if (!m.specializations.empty()) {
        std::size_t id = 0;
        for (const auto& [value, model] : m.specializations) {
            (void)value;
            out << "namespace parameter_" << id++ << "{\n";
            detail::emit_linear_model(out, model, false, {}, extras);
            out << "}\n";
        }
        out << (detail::constexpr_scalar<F>() ? "constexpr " : "")
            << "V evaluate(std::string_view word,long long p){\n// パラメータに対応する事前学習済みモデルを選ぶ\nswitch(p){";
        id = 0;
        for (const auto& [value, model] : m.specializations) {
            (void)model;
            out << "case " << value << ":return parameter_" << id++ << "::evaluate(word);";
        }
        out << "default:throw std::out_of_range(\"parameter domain\");}}\n";
    } else {
        const auto& a = m.linear;
        detail::EmbeddedScalars<F> pool;
        std::ostringstream body;
        std::string cx = detail::constexpr_scalar<F>() ? "constexpr " : "";
        body << cx << "V evaluate(std::string_view word,long long parameter){if(parameter<" << m.minimum
             << "LL||parameter>" << m.maximum
             << "LL)throw std::out_of_range(\"parameter domain\");const auto& "
                "C=embedded_values();V x(parameter);\n// 共通の座標系で求めた係数の多項式を評価する\nauto poly=[&](const auto&p){V "
                "v(0);for(std::size_t i=p.size();i-->0;)v=v*x+p[i];return "
                "v;};std::array<V,"
             << a.dimension() << "> state{};";
        auto polynomial = [&](const auto& values) { body << pool.span(values); };
        for (std::size_t i = 0; i < a.dimension(); ++i) {
            body << "state[" << i << "]=poly(";
            polynomial(a.initial[i].coefficients);
            body << ");";
        }
        body << "\n// 記号とパラメータから遷移を評価して状態を更新する\nfor(char c:word){std::array<V," << a.dimension()
             << "> next{};switch(static_cast<unsigned "
                "char>(c)){";
        for (std::size_t c = 0; c < a.alphabet.size(); ++c) {
            body << "case " << int(static_cast<unsigned char>(a.alphabet[c])) << ":";
            for (std::size_t i = 0; i < a.dimension(); ++i) {
                for (std::size_t j = 0; j < a.dimension(); ++j) {
                    if (!a.transitions[c](i, j).zero()) {
                        body << "next[" << j << "]+=state[" << i << "]*poly(";
                        polynomial(a.transitions[c](i, j).coefficients);
                        body << ");";
                    }
                }
            }
            body << "break;";
        }
        body
            << "default:throw std::invalid_argument(\"invalid symbol\");}state=std::move(next);}\n// パラメータに依存する終端重みで答えを求める\nV answer(0);";
        for (std::size_t i = 0; i < a.dimension(); ++i) {
            body << "answer+=state[" << i << "]*poly(";
            polynomial(a.final[i].coefficients);
            body << ");";
        }
        body << "return answer;}\n";
        pool.emit(out);
        out << body.str();
    }
    out << "}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) {
        out << p.custom_main;
    } else {
        out << "int main(){std::size_t N;long long P;std::string S;std::cin>>N>>P>>S;"
            << detail::print_answer<F>("evaluate(S,P)") << "}\n";
    }
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

} // namespace naive2dp
