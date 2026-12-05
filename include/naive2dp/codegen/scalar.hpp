#pragma once

#include "../algebra/modint.hpp"

namespace naive2dp::detail {

template <class F>
constexpr bool prime_scalar = requires { F::modulus; };

template <class F>
bool acl_scalar(bool runtime_modulus = false, std::optional<std::uint64_t> output_modulus = {}) {
    if constexpr (prime_scalar<F>) output_modulus = F::modulus;
    return !runtime_modulus && output_modulus && *output_modulus <= std::numeric_limits<int>::max();
}

template <class F>
bool constexpr_scalar(bool runtime_modulus = false, std::optional<std::uint64_t> output_modulus = {}) {
    return !runtime_modulus && !acl_scalar<F>(runtime_modulus, output_modulus) &&
           (prime_scalar<F> || output_modulus.has_value());
}

template <class F>
std::string scalar_cpp(bool runtime_modulus = false, std::optional<std::uint64_t> output_modulus = {}) {
    static_assert(
        prime_scalar<F> || std::is_same_v<F, Integer> || std::is_same_v<F, Rational>,
        "lower function-field models through an indexed or parametric problem before code generation");
    if constexpr (prime_scalar<F>) {
        if (runtime_modulus || (output_modulus && *output_modulus != F::modulus)) {
            throw std::invalid_argument("a prime-field model is tied to its learned modulus");
        }
        output_modulus = F::modulus;
    }
    if (output_modulus && *output_modulus == 0) {
        throw std::invalid_argument("output modulus must be positive");
    }
    std::ostringstream out;
    out << "#include <algorithm>\n#include <array>\n#include <cstdint>\n#include <functional>\n#include "
           "<iostream>\n#include <iterator>\n#include <limits>\n#include <optional>\n#include <print>\n#include <stdexcept>\n#include "
           "<span>\n#include <string>\n#include <string_view>\n#include <tuple>\n#include "
           "<utility>\n#include <vector>\n";
    bool acl = acl_scalar<F>(runtime_modulus, output_modulus);
    if (acl) {
        out << "#include <atcoder/modint>\nnamespace naive2dp {\n\nusing V=atcoder::static_modint<"
            << *output_modulus << ">;\n"
            << R"cpp(
// 埋め込んだ整数・有理数の係数を文字列から復元
V coef(std::string_view text) {
    auto slash = text.find('/');
    if (slash != std::string_view::npos) return coef(text.substr(0, slash)) / coef(text.substr(slash + 1));
    bool neg = !text.empty() && text.front() == '-';
    if (neg) text.remove_prefix(1);
    V value(0);
    for (char c : text) value = value * V(10) + V(c - '0');
    return neg ? -value : value;
}
std::ostream& operator<<(std::ostream& out, V value) { return out << value.val(); }
)cpp";
    } else if (runtime_modulus || output_modulus) {
        out << "namespace naive2dp {\n\n// 64 bit の法に対応する剰余演算。積は 128 bit で計算する\nstruct ModInt {\n"
            << (runtime_modulus ? "inline static std::uint64_t mod="
                                : "inline static constexpr std::uint64_t mod=")
            << output_modulus.value_or(1) << "ULL;\n"
            << R"cpp(
using U = unsigned __int128;
std::uint64_t value = 0;
CONSTEXPR ModInt() = default;

CONSTEXPR ModInt(long long x) {
    if (!mod) {
        throw std::invalid_argument("zero modulus");
    }
    if (x >= 0) {
        value = std::uint64_t(x) % mod;
    } else {
        auto a = std::uint64_t(-(x + 1)) + 1;
        auto r = a % mod;
        value = r ? mod - r : 0;
    }
}

CONSTEXPR ModInt(std::string_view text) {
    if (!mod) {
        throw std::invalid_argument("zero modulus");
    }
    bool neg = !text.empty() && text.front() == '-';
    if (neg) {
        text.remove_prefix(1);
    }
    for (char c : text) {
        value = (U(value) * 10 + (c - '0')) % mod;
    }
    if (neg && value) {
        value = mod - value;
    }
}

CONSTEXPR ModInt& operator+=(ModInt b) {
    value = (U(value) + b.value) % mod;
    return *this;
}

CONSTEXPR ModInt& operator-=(ModInt b) {
    value = (U(value) + mod - b.value) % mod;
    return *this;
}

CONSTEXPR ModInt& operator*=(ModInt b) {
    value = U(value) * b.value % mod;
    return *this;
}

// 二分累乗で剰余のべき乗を求める
CONSTEXPR ModInt pow(std::uint64_t n) const {
    ModInt a = *this, r(1);
    for (; n; n >>= 1, a *= a) {
        if (n & 1) {
            r *= a;
        }
    }
    return r;
}

CONSTEXPR ModInt& operator/=(ModInt b) {
    if (!b.value) {
        throw std::domain_error("zero divisor");
    }
    return *this *= b.pow(mod - 2);
}

friend CONSTEXPR ModInt operator+(ModInt a, ModInt b) { return a += b; }
friend CONSTEXPR ModInt operator-(ModInt a, ModInt b) { return a -= b; }
friend CONSTEXPR ModInt operator*(ModInt a, ModInt b) { return a *= b; }
friend CONSTEXPR ModInt operator/(ModInt a, ModInt b) { return a /= b; }
CONSTEXPR ModInt operator-() const { return ModInt(0) - *this; }

friend bool operator==(ModInt, ModInt) = default;

friend std::ostream& operator<<(std::ostream& o, ModInt x) { return o << x.value; }
}
;
)cpp" << "using V=ModInt;\nCONSTEXPR V coef(std::string_view text){return V(text);}\n";
    } else {
        out << "#include <boost/multiprecision/cpp_int.hpp>\nnamespace naive2dp {\n\n";
        if constexpr (std::is_same_v<F, Rational>) {
            out << "// 有理数の係数と答えを正確に計算する\nusing V=boost::multiprecision::cpp_rational;\n";
        } else {
            out << "// 整数の係数と答えを多倍長で正確に計算する\nusing V=boost::multiprecision::cpp_int;\n";
        }
        out << "V coef(std::string_view text){return V(std::string(text));}\n";
    }
    out << (constexpr_scalar<F>(runtime_modulus, output_modulus) ? "constexpr " : "")
        << "V to_value(long long x){return V(x);}\n"
        << (constexpr_scalar<F>(runtime_modulus, output_modulus) ? "constexpr " : "")
        << "V to_value(std::string_view text){return coef(text);}\n";
    auto code = out.str();
    for (std::size_t pos = 0; (pos = code.find("CONSTEXPR ", pos)) != std::string::npos;) {
        code.replace(pos, 10, runtime_modulus ? "" : "constexpr ");
    }
    return code;
}

template <class F>
std::string scalar_text(const F& v) {
    if constexpr (prime_scalar<F>) {
        auto value = std::stoull(show(v));
        return value > F::modulus / 2 ? "-" + std::to_string(F::modulus - value) : std::to_string(value);
    } else {
        return show(v);
    }
}

template <class F>
std::string cpp_value(const F& v) {
    if constexpr (prime_scalar<F>) {
        return "V(" + scalar_text(v) + ")";
    } else {
        return "coef(" + json_quote(show(v)) + ")";
    }
}

template <class F>
std::string print_answer(std::string_view expression, bool runtime_modulus = false,
                         std::optional<std::uint64_t> output_modulus = {}) {
    std::string value(expression);
    if (acl_scalar<F>(runtime_modulus, output_modulus)) {
        value += ".val()";
    } else if (prime_scalar<F> || runtime_modulus || output_modulus) {
        value += ".value";
    } else {
        value += ".str()";
    }
    return "std::println(\"{}\", " + value + ");";
}

} // namespace naive2dp::detail
