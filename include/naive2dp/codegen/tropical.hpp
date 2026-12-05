#pragma once

#include "../tropical.hpp"
#include "common.hpp"

namespace naive2dp {

namespace detail {

inline std::string tropical_cpp_runtime() {
    return R"cpp(
// finite が false の状態は到達不能を表す
struct T {
    bool finite = false;
    V value = 0;
    T() = default;
    explicit T(V x) : finite(true), value(std::move(x)) {};
};

// 到達可能な状態と遷移の重みを足し、最も大きい候補を残す
void update(T& a, const T& b, const T& c) {
    if (b.finite && c.finite) {
        V value = b.value + c.value;
        if (!a.finite || a.value < value) {
            a.finite = true;
            a.value = std::move(value);
        }
    }
}
)cpp";
}

inline std::string tropical_value(const MaxPlus& v, EmbeddedScalars<Integer>& pool) {
    return v.finite ? "T(" + pool(v.value) + ")" : "T()";
}

inline void tropical_vector(std::ostream& out, const std::vector<MaxPlus>& v,
                            EmbeddedScalars<Integer>& pool) {
    out << '{';
    for (const auto& x : v) {
        out << tropical_value(x, pool) << ',';
    }
    out << '}';
}

inline void tropical_finish(std::ostream& out, const std::vector<MaxPlus>& final, bool minimize,
                            EmbeddedScalars<Integer>& pool) {
    out << "\n// 終端重みを加えて、到達可能な候補から答えを選ぶ\n";
    if (minimize) out << "// 最小化では学習時に反転した重みの符号を最後に戻す\n";
    out << "const std::array<T," << final.size() << "> final=";
    tropical_vector(out, final, pool);
    out << ";T answer;for(std::size_t "
           "i=0;i<state.size();++i)update(answer,state[i],final[i]);if(!answer.finite)return {};return "
        << (minimize ? "-answer.value" : "answer.value") << ";}\n}\nusing namespace naive2dp;\n";
}

} // namespace detail

inline std::string emit_cpp(const LearnResult<TropicalWordModel>& r, const TropicalWordProblem& p) {
    std::ostringstream out;
    out << detail::result_comment(r) << detail::scalar_cpp<Integer>() << detail::tropical_cpp_runtime();
    const auto& m = *r.model;
    detail::EmbeddedScalars<Integer> pool;
    std::ostringstream body;
    body << "std::optional<V> evaluate(std::string_view word){\n// 空入力に対応する状態と重みから計算を始める\nconst auto& "
            "C=embedded_values();std::array<T,"
         << m.dimension() << "> state=";
    detail::tropical_vector(body, m.initial, pool);
    body << ";\n// 記号ごとの遷移を使い、各状態の最適値を更新する\nfor(char c:word){std::array<T," << m.dimension()
         << "> next{};switch(static_cast<unsigned char>(c)){\n";
    for (std::size_t a = 0; a < m.alphabet.size(); ++a) {
        body << "case " << int(static_cast<unsigned char>(m.alphabet[a])) << ":\n";
        for (std::size_t i = 0; i < m.dimension(); ++i) {
            for (std::size_t j = 0; j < m.dimension(); ++j) {
                if (m.transitions[a](i, j).finite) {
                    body << "update(next[" << j << "],state[" << i << "],"
                         << detail::tropical_value(m.transitions[a](i, j), pool) << ");\n";
                }
            }
        }
        body << "break;\n";
    }
    body << "default:throw std::invalid_argument(\"unknown symbol\");}state=std::move(next);}";
    detail::tropical_finish(body, m.final, m.minimize, pool);
    if (p.io == WordIO::Custom) {
        body << p.custom_main;
    } else {
        body << "int main(){";
        if (p.io == WordIO::Word) {
            body << "std::string S;std::cin>>S;";
        } else {
            body << "std::size_t N;std::string S;std::cin>>N>>S;";
        }
        body << "auto answer=evaluate(S);if(answer)"
             << detail::print_answer<Integer>("answer.value()")
             << "else std::println(\"IMPOSSIBLE\");}\n";
    }
    pool.emit(out);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

inline std::string emit_cpp(const LearnResult<TropicalNumericModel>& r, const TropicalNumericProblem& p) {
    std::ostringstream out;
    out << detail::result_comment(r) << detail::scalar_cpp<Integer>() << detail::tropical_cpp_runtime();
    const auto& m = *r.model;
    detail::EmbeddedScalars<Integer> pool;
    std::ostringstream body;
    body << "std::optional<V> evaluate(const std::vector<long long>& word){\n// 空入力に対応する状態と重みから計算を始める\nconst auto& "
            "C=embedded_values();std::array<T,"
         << m.dimension() << "> state=";
    detail::tropical_vector(body, m.initial, pool);
    body << ";\n// 入力値が属する区間のアフィン重みで、各状態の最適値を更新する\nfor(auto x:word){std::array<T," << m.dimension() << "> next{};\n";
    auto n = m.dimension();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            for (const auto& piece : m.entries[i * n + j]) {
                if (piece.finite) {
                    body << "if(x>=" << piece.low << "LL && x<=" << piece.high << "LL)update(next[" << j
                         << "],state[" << i << "],T(" << pool(piece.slope) << "*V(x)+"
                         << pool(piece.intercept) << "));\n";
                }
            }
        }
    }
    body << "state=std::move(next);}";
    detail::tropical_finish(body, m.final, m.minimize, pool);
    if (!p.custom_main.empty()) {
        body << p.custom_main;
    } else {
        body << "int main(){std::size_t N;std::cin>>N;std::vector<long long>A(N);"
                "for(auto& x:A)std::cin>>x;auto answer=evaluate(A);if(answer)"
             << detail::print_answer<Integer>("answer.value()")
             << "else std::println(\"IMPOSSIBLE\");}\n";
    }
    pool.emit(out);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

} // namespace naive2dp
