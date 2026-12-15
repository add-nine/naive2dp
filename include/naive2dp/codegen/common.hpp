#pragma once

#include "../integral.hpp"
#include "format.hpp"
#include "scalar.hpp"

namespace naive2dp::detail {

inline std::string cpp_string_view(std::string_view text) {
    std::string out = "std::string_view(\"";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 32 || c >= 127) {
            out += '\\';
            out += char('0' + ((c >> 6) & 7));
            out += char('0' + ((c >> 3) & 7));
            out += char('0' + (c & 7));
        } else {
            out += static_cast<char>(c);
        }
    }
    return out + "\"," + std::to_string(text.size()) + ")";
}

// One immutable coefficient pool per generated namespace. Exact scalar literals remain constexpr
// even when their multiprecision values cannot be; runtime moduli are materialized on each call.
template <class F>
struct EmbeddedScalars {
    std::vector<F> values;
    std::map<std::string, std::size_t> indices;

    std::size_t index(const F& value) {
        auto [it, inserted] = indices.emplace(show(value), values.size());
        if (inserted) {
            values.push_back(value);
        }
        return it->second;
    }

    std::string operator()(const F& value) {
        return "C[" + std::to_string(index(value)) + "]";
    }

    std::string span(const std::vector<F>& data) {
        auto start = values.size();
        values.insert(values.end(), data.begin(), data.end());
        return "std::span<const V>(C).subspan(" + std::to_string(start) + "," +
               std::to_string(data.size()) + ")";
    }

    void emit(std::ostream& out, bool runtime_modulus = false,
              std::optional<std::uint64_t> output_modulus = {}) const {
        out << "// 遷移や初期値に使う係数をまとめる\n";
        bool literal = constexpr_scalar<F>(runtime_modulus, output_modulus);
        bool text = !literal && !prime_scalar<F>;
        if (text) {
            out << "inline constexpr std::array<std::string_view," << values.size()
                << "> C_text={";
            for (const auto& v : values) {
                out << cpp_string_view(show(v)) << ',';
            }
            out << "};\n";
        }
        if (runtime_modulus) {
            out << "auto embedded_values(){return ";
        } else {
            out << "inline " << (literal ? "constexpr" : "const") << " auto C=";
        }
        out << "std::array<V," << values.size() << ">{";
        for (std::size_t i = 0; i < values.size(); ++i) {
            out << (!text ? cpp_value(values[i])
                          : "coef(C_text[" + std::to_string(i) + "])")
                << ',';
        }
        out << "};";
        if (runtime_modulus) {
            out << "}\n";
        } else {
            out << '\n'
                << (literal ? "constexpr " : "") << "const auto& embedded_values(){return C;}\n";
        }
    }
};

// Keep small integers visible in matrix cells; pool fractions and large values under short names.
template <class F>
std::string matrix_cell(const F& value, EmbeddedScalars<F>& pool) {
    auto text = scalar_text(value);
    if (text.size() <= 6 && text.find_first_not_of("-0123456789") == std::string::npos) {
        return text;
    }
    return pool(value);
}

inline void write_row(std::ostream& out, const std::vector<std::string>& row) {
    out << '{';
    for (std::size_t j = 0; j < row.size(); ++j) {
        if (j) {
            out << ", ";
        }
        out << row[j];
    }
    out << '}';
}

template <class Model>
std::string result_comment(const LearnResult<Model>& r) {
    if (!r) {
        throw std::invalid_argument("code generation requires a Validated or Certified result");
    }
    auto comment = "// naive2dp: " + std::string(status_name(r.status)) + "\n";
    if (r.status == Status::Certified && !r.validation.certificate.empty())
        comment += "// " + r.validation.certificate + "\n";
    return comment;
}

template <class Model>
std::string provenance_comment(const LearnResult<Model>& r, bool infer = true) {
#ifdef NAIVE2DP_CLI_PROVENANCE
    // The CLI annotates the final translation unit with the original problem file.
    return {};
#else
    std::ostringstream out;
#ifdef NAIVE2DP_SOURCE_URL
    constexpr auto url = NAIVE2DP_SOURCE_URL;
#else
    constexpr auto url = "https://github.com/add-nine/naive2dp";
#endif
    out << "// 生成元 " << url << '\n';
#ifdef NAIVE2DP_SOURCE_REVISION
    out << "// 使用した版 " << url << "/tree/" NAIVE2DP_SOURCE_REVISION "\n";
#endif
    out << (infer ? "// naive2dp は、ルールベースのアルゴリズムを用いて DP を導出し、C++ のコードを出力します。\n"
                  : "// naive2dp は、指定された計算をルールベースのアルゴリズムで DP に変換します。\n");
    if (r.options.oracle_source.empty()) {
        out << "// 導出元のコードは未指定です。\n";
    } else {
        out << "// 導出に用いたコード\n";
        std::istringstream source(r.options.oracle_source);
        for (std::string line; std::getline(source, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            out << "//";
            if (!line.empty()) out << ' ' << line;
            out << '\n';
        }
        out << "//\n";
    }
    return out.str();
#endif
}

} // namespace naive2dp::detail
