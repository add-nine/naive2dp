#pragma once

#include "../common.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <ostream>

namespace naive2dp {

using Integer = boost::multiprecision::cpp_int;
using Rational = boost::multiprecision::cpp_rational;
template <class T>
inline constexpr bool is_field = false;
template <>
inline constexpr bool is_field<Rational> = true;

constexpr bool is_prime(std::uint32_t p) {
    if (p < 2) {
        return false;
    }
    for (std::uint32_t d = 2; std::uint64_t(d) * d <= p; ++d) {
        if (p % d == 0) {
            return false;
        }
    }
    return true;
}

template <std::uint32_t P>
class ModInt {
    static_assert(is_prime(P), "ModInt requires a prime modulus");
    std::uint32_t val = 0;

  public:
    static constexpr std::uint32_t modulus = P;
    ModInt() = default;

    ModInt(long long value) {
        auto r = value % static_cast<long long>(P);
        val = static_cast<std::uint32_t>(r < 0 ? r + P : r);
    }

    explicit ModInt(const Integer& value)
        : ModInt((value % P).template convert_to<long long>()) {
    }

    std::uint32_t value() const {
        return val;
    }

    ModInt& operator+=(ModInt b) {
        val = static_cast<std::uint32_t>((std::uint64_t(val) + b.val) % P);
        return *this;
    }

    ModInt& operator-=(ModInt b) {
        val = static_cast<std::uint32_t>((std::uint64_t(val) + P - b.val) % P);
        return *this;
    }

    ModInt& operator*=(ModInt b) {
        val = static_cast<std::uint32_t>(std::uint64_t(val) * b.val % P);
        return *this;
    }

    ModInt pow(std::uint64_t n) const {
        ModInt a = *this, r = 1;
        for (; n; n >>= 1, a *= a) {
            if (n & 1) {
                r *= a;
            }
        }
        return r;
    }

    ModInt inverse() const {
        if (!val) {
            throw std::domain_error("division by zero in prime field");
        }
        return pow(P - 2);
    }

    ModInt& operator/=(ModInt b) {
        return *this *= b.inverse();
    }

    friend ModInt operator+(ModInt a, ModInt b) {
        return a += b;
    }

    friend ModInt operator-(ModInt a, ModInt b) {
        return a -= b;
    }

    friend ModInt operator*(ModInt a, ModInt b) {
        return a *= b;
    }

    friend ModInt operator/(ModInt a, ModInt b) {
        return a /= b;
    }

    ModInt operator-() const {
        return ModInt(0) - *this;
    }

    friend bool operator==(ModInt, ModInt) = default;

    friend std::ostream& operator<<(std::ostream& out, ModInt a) {
        return out << a.val;
    }
};

template <std::uint32_t P>
inline constexpr bool is_field<ModInt<P>> = true;

} // namespace naive2dp
