#pragma once

#include "common.hpp"
#include "runtime.hpp"
#include <charconv>

namespace naive2dp {
namespace detail {

inline std::string linear_runtime(bool literal = false, bool extras = true) {
    return (extras ? matrix_runtime() : "") + word_runtime(literal, extras, extras);
}

inline std::pair<bool, bool> word_extras(WordIO io, WordExecution execution) {
    if (io != WordIO::Custom) return {false, false};
    return {execution == WordExecution::Full || execution == WordExecution::Repeat,
            execution == WordExecution::Full || execution == WordExecution::Range};
}

inline std::string linear_runtime(bool literal, bool repeats, bool ranges) {
    return (repeats || ranges ? matrix_runtime() : "") + word_runtime(literal, repeats, ranges);
}

template <class F>
void emit_linear_model(std::ostream& out, const LinearWordModel<F>& model, bool runtime_modulus = false,
                       std::optional<std::uint64_t> output_modulus = {}, bool extras = true) {
    const auto n = model.dimension(), k = model.alphabet.size();
    bool text = false;
    auto inspect = [&](const F& value) {
        auto s = scalar_text(value);
        long long x;
        auto [last, error] = std::from_chars(s.data(), s.data() + s.size(), x);
        text |= error != std::errc() || last != s.data() + s.size() || s == "-9223372036854775808";
    };
    for (const auto& value : model.initial) inspect(value);
    for (const auto& value : model.final) inspect(value);
    for (const auto& a : model.transitions)
        for (const auto& value : a.data) inspect(value);
    auto cell = [&](const F& value) {
        auto s = scalar_text(value);
        return text ? json_quote(s) : s;
    };
    auto row = [&](const auto& values) {
        std::vector<std::string> cells;
        for (const auto& value : values) cells.push_back(cell(value));
        write_row(out, cells);
    };
    bool dense = n <= 32 && (!n || k <= 16384 / (n * n));
    out << "// 初期状態 vecP、終端重み vecQ、記号ごとの遷移行列 matA を埋め込む\n";
    out << "inline constexpr std::size_t DIM=" << n << ",COL=" << k << ";\n"
        << "using Coef=" << (text ? "std::string_view" : "long long") << ";\n";
    bool c_array = n && k;
    if (dense && !c_array) out << "using Mat=std::array<std::array<Coef,DIM>,DIM>;\n";
    out << "// clang-format off\ninline constexpr " << (c_array ? "Coef vecP[DIM]=" : "std::array<Coef,DIM> vecP=");
    row(model.initial);
    out << ";\ninline constexpr " << (c_array ? "Coef vecQ[DIM]=" : "std::array<Coef,DIM> vecQ=");
    row(model.final);
    if (dense) {
        out << ";\ninline constexpr " << (c_array ? "Coef matA[COL][DIM][DIM]={\n" : "std::array<Mat,COL> matA={{\n");
        for (const auto& a : model.transitions) {
            out << "    ";
            if (!n) {
                out << "Mat{}";
            } else {
                out << (c_array ? "{" : "{{");
                for (std::size_t i = 0; i < n; ++i) {
                    if (i) out << ", ";
                    std::vector<F> values;
                    for (std::size_t j = 0; j < n; ++j) values.push_back(a(i, j));
                    row(values);
                }
                out << (c_array ? "}" : "}}");
            }
            out << ",\n";
        }
    } else {
        out << ";\ninline constexpr std::array<CoefEdge<Coef>," << model.nonzeros() << "> matA={{\n";
        for (const auto& a : model.transitions) {
            std::string line = "    ";
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) {
                    if (a(i, j) == F(0)) continue;
                    auto entry = "{" + std::to_string(i) + ", " + std::to_string(j) + ", " + cell(a(i, j)) + "}, ";
                    if (line.size() > 4 && line.size() + entry.size() > 160) {
                        out << line.substr(0, line.size() - 1) << '\n';
                        line = "    ";
                    }
                    line += entry;
                }
            if (line.size() > 4) out << line.substr(0, line.size() - 1) << '\n';
        }
    }
    out << (dense && c_array ? "};\n" : "}};\n") << "inline constexpr std::array<std::size_t,COL+1> edge_offsets={0";
    std::size_t count = 0;
    for (const auto& a : model.transitions) {
        for (const auto& value : a.data) count += value != F(0);
        out << ", " << count;
    }
    out << "};\n// clang-format on\n\nusing Model=WordModel<DIM,COL," << model.nonzeros() << ">;\n"
        << "inline constexpr auto model_alphabet=" << cpp_string_view(model.alphabet) << ";\n";
    std::string init = "model_alphabet,vecP,matA,vecQ" + std::string(dense ? "" : ",edge_offsets");
    bool literal = constexpr_scalar<F>(runtime_modulus, output_modulus);
    std::string cx = literal ? "constexpr " : "";
    if (runtime_modulus) {
        out << "// 現在の法で係数を構築する\n"
            << "auto make_model(){return Model{" << init << "};}\n";
    } else {
        out << "inline " << (literal ? "constexpr" : "const") << " Model embedded_model{" << init << "};\n"
            << cx << "const auto& make_model(){return embedded_model;}\n";
    }
    if (model.dfa) {
        out << "// DFA の状態遷移と受理状態を使って真偽値を求める\ninline constexpr auto dfa_alphabet=model_alphabet;\n// clang-format off\n"
            << "inline constexpr std::array<std::array<std::size_t,COL>," << model.dfa->transitions.size()
            << "> dfa_next={{";
        bool comma = false;
        for (const auto& next : model.dfa->transitions) {
            if (std::exchange(comma, true)) out << ", ";
            std::vector<std::string> cells;
            for (auto value : next) cells.push_back(std::to_string(value));
            write_row(out, cells);
        }
        out << "}};\ninline constexpr std::array<int," << model.dfa->accepting.size() << "> dfa_final={";
        comma = false;
        for (bool value : model.dfa->accepting) out << (std::exchange(comma, true) ? ", " : "") << (value ? 1 : 0);
        out << "};\n// clang-format on\n\n"
            << cx << "V evaluate(std::string_view s){std::size_t q="
            << model.dfa->start << ";for(char c:s){auto a=dfa_alphabet.find(c);"
                                   "if(a==std::string_view::npos)throw std::invalid_argument(\"invalid symbol\");"
                                   "q=dfa_next[q][a];}return V(dfa_final[q]);}\n";
    } else {
        out << cx << "V evaluate(std::string_view s){return make_model().evaluate(s);}\n";
    }
    if (extras) out << "V repeat(std::string_view s,std::uint64_t n){return make_model().repeat(s,n);}\n";
}

template <class F>
std::string word_main(WordIO io, const std::string& custom_main, bool runtime_modulus = false,
                      std::optional<std::uint64_t> output_modulus = {}) {
    if (io == WordIO::Custom) {
        if (custom_main.empty()) throw std::invalid_argument("custom IO requires custom_main");
        return custom_main;
    }
    if (runtime_modulus && io != WordIO::LengthModulusWord)
        throw std::invalid_argument("runtime modulus requires LengthModulusWord IO or a custom main");
    std::string body = "int main(){std::ios::sync_with_stdio(false);std::cin.tie(nullptr);";
    if (io != WordIO::Word) body += "std::size_t N;";
    if (runtime_modulus) body += "std::uint64_t M;";
    body += "std::string S;std::cin";
    if (io != WordIO::Word) body += ">>N";
    if (runtime_modulus) body += ">>M";
    body += ">>S;";
    if (runtime_modulus) body += "V::mod=M;";
    return body + print_answer<F>("evaluate(S)", runtime_modulus, output_modulus) + "}\n";
}

} // namespace detail

template <class F>
std::string emit_cpp(const LearnResult<LinearWordModel<F>>& result, const WordProblem<F>& problem) {
    if constexpr (detail::prime_scalar<F>) {
        if (problem.io == WordIO::LengthModulusWord) {
            throw std::invalid_argument("runtime modulus requires an integer model");
        }
    }
    auto [repeats, ranges] = detail::word_extras(problem.io, problem.execution);
    std::ostringstream out;
    out << detail::result_comment(result);
    if (ranges) out << "#include <atcoder/segtree>\n";
    out << detail::scalar_cpp<F>()
        << detail::linear_runtime(detail::constexpr_scalar<F>(), repeats, ranges);
    detail::emit_linear_model(out, *result.model, false, {}, repeats);
    out << "}\nusing namespace naive2dp;\n"
        << detail::word_main<F>(problem.io, problem.custom_main);
    return detail::format_cpp(out.str(), problem.custom_main, detail::provenance_comment(result));
}

inline std::string emit_cpp(const LearnResult<LinearWordModel<Integer>>& result,
                            const IntegerWordProblem& p) {
    auto [repeats, ranges] = detail::word_extras(p.io, p.execution);
    std::ostringstream out;
    out << detail::result_comment(result);
    if (ranges) out << "#include <atcoder/segtree>\n";
    out << detail::scalar_cpp<Integer>(p.runtime_modulus, p.output_modulus)
        << detail::linear_runtime(detail::constexpr_scalar<Integer>(p.runtime_modulus, p.output_modulus), repeats, ranges);
    detail::emit_linear_model(out, *result.model, p.runtime_modulus, p.output_modulus, repeats);
    out << "}\nusing namespace naive2dp;\n"
        << detail::word_main<Integer>(p.io, p.custom_main, p.runtime_modulus, p.output_modulus);
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(result));
}

} // namespace naive2dp
