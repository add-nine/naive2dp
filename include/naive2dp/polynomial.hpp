#pragma once

#include "algebra.hpp"

namespace naive2dp {

template <class F>
struct Polynomial {
    std::vector<F> coefficients;
    Polynomial() = default;

    Polynomial(long long x) {
        if (F(x) != F(0)) {
            coefficients.push_back(F(x));
        }
    }

    explicit Polynomial(F x)
        requires(!std::is_same_v<F, long long>)
    {
        if (x != F(0)) {
            coefficients.push_back(std::move(x));
        }
    }

    explicit Polynomial(std::vector<F> c)
        : coefficients(std::move(c)) {
        trim();
    }

    void trim() {
        while (!coefficients.empty() && coefficients.back() == F(0)) {
            coefficients.pop_back();
        }
    }

    bool zero() const {
        return coefficients.empty();
    }

    std::size_t size() const {
        return coefficients.size();
    }

    F operator[](std::size_t i) const {
        return i < size() ? coefficients[i] : F(0);
    }

    F evaluate(F x) const {
        F y(0);
        for (std::size_t i = size(); i-- > 0;) {
            y = y * x + coefficients[i];
        }
        return y;
    }

    Polynomial& operator+=(const Polynomial& b) {
        coefficients.resize(std::max(size(), b.size()), F(0));
        for (std::size_t i = 0; i < b.size(); ++i) {
            coefficients[i] += b.coefficients[i];
        }
        trim();
        return *this;
    }

    Polynomial& operator-=(const Polynomial& b) {
        coefficients.resize(std::max(size(), b.size()), F(0));
        for (std::size_t i = 0; i < b.size(); ++i) {
            coefficients[i] -= b.coefficients[i];
        }
        trim();
        return *this;
    }

    Polynomial& operator*=(const Polynomial& b) {
        if (zero() || b.zero()) {
            coefficients.clear();
            return *this;
        }
        std::vector<F> c(size() + b.size() - 1, F(0));
        for (std::size_t i = 0; i < size(); ++i) {
            for (std::size_t j = 0; j < b.size(); ++j) {
                c[i + j] += coefficients[i] * b.coefficients[j];
            }
        }
        coefficients = std::move(c);
        trim();
        return *this;
    }

    friend Polynomial operator+(Polynomial a, const Polynomial& b) {
        return a += b;
    }

    friend Polynomial operator-(Polynomial a, const Polynomial& b) {
        return a -= b;
    }

    friend Polynomial operator*(Polynomial a, const Polynomial& b) {
        return a *= b;
    }

    Polynomial operator-() const {
        auto r = *this;
        for (auto& x : r.coefficients) {
            x = -x;
        }
        return r;
    }

    friend bool operator==(const Polynomial&, const Polynomial&) = default;

    friend std::ostream& operator<<(std::ostream& out, const Polynomial& p) {
        out << '[';
        for (std::size_t i = 0; i < p.size(); ++i) {
            if (i) {
                out << ',';
            }
            out << p.coefficients[i];
        }
        return out << ']';
    }

    std::pair<Polynomial, Polynomial> divide(const Polynomial& b) const {
        static_assert(is_field<F>, "polynomial division requires field coefficients");
        if (b.zero()) {
            throw std::domain_error("polynomial division by zero");
        }
        auto rem = *this;
        Polynomial q;
        if (size() >= b.size()) {
            q.coefficients.resize(size() - b.size() + 1, F(0));
        }
        while (!rem.zero() && rem.size() >= b.size()) {
            auto shift = rem.size() - b.size();
            auto value = rem.coefficients.back() / b.coefficients.back();
            q.coefficients[shift] += value;
            for (std::size_t i = 0; i < b.size(); ++i) {
                rem.coefficients[shift + i] -= value * b.coefficients[i];
            }
            rem.trim();
        }
        q.trim();
        return {q, rem};
    }

    friend Polynomial operator/(const Polynomial& a, const Polynomial& b) {
        return a.divide(b).first;
    }

    friend Polynomial operator%(const Polynomial& a, const Polynomial& b) {
        return a.divide(b).second;
    }
};

template <class F>
Polynomial<F> polynomial_gcd(Polynomial<F> a, Polynomial<F> b) {
    while (!b.zero()) {
        auto r = a % b;
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.zero()) {
        auto lead = a.coefficients.back();
        for (auto& x : a.coefficients) {
            x /= lead;
        }
    }
    return a;
}

template <class F>
struct RationalFunction {
    Polynomial<F> numerator, denominator{1};
    RationalFunction() = default;

    RationalFunction(long long x)
        : numerator(x) {
    }

    explicit RationalFunction(Polynomial<F> n)
        : numerator(std::move(n)) {
    }

    RationalFunction(Polynomial<F> n, Polynomial<F> d)
        : numerator(std::move(n))
        , denominator(std::move(d)) {
        normalize();
    }

    void normalize() {
        if (denominator.zero()) {
            throw std::domain_error("rational function division by zero");
        }
        auto g = polynomial_gcd(numerator, denominator);
        numerator = numerator / g;
        denominator = denominator / g;
        auto lead = denominator.coefficients.back();
        for (auto& x : numerator.coefficients) {
            x /= lead;
        }
        for (auto& x : denominator.coefficients) {
            x /= lead;
        }
    }

    RationalFunction& operator+=(const RationalFunction& b) {
        numerator = numerator * b.denominator + b.numerator * denominator;
        denominator *= b.denominator;
        normalize();
        return *this;
    }

    RationalFunction& operator-=(const RationalFunction& b) {
        return *this += -b;
    }

    RationalFunction& operator*=(const RationalFunction& b) {
        numerator *= b.numerator;
        denominator *= b.denominator;
        normalize();
        return *this;
    }

    RationalFunction& operator/=(const RationalFunction& b) {
        auto next_numerator = numerator * b.denominator;
        auto next_denominator = denominator * b.numerator;
        numerator = std::move(next_numerator);
        denominator = std::move(next_denominator);
        normalize();
        return *this;
    }

    RationalFunction operator-() const {
        return RationalFunction(-numerator, denominator);
    }

    friend RationalFunction operator+(RationalFunction a, const RationalFunction& b) {
        return a += b;
    }

    friend RationalFunction operator-(RationalFunction a, const RationalFunction& b) {
        return a -= b;
    }

    friend RationalFunction operator*(RationalFunction a, const RationalFunction& b) {
        return a *= b;
    }

    friend RationalFunction operator/(RationalFunction a, const RationalFunction& b) {
        return a /= b;
    }

    friend bool operator==(const RationalFunction&, const RationalFunction&) = default;

    friend std::ostream& operator<<(std::ostream& out, const RationalFunction& f) {
        return out << f.numerator << '/' << f.denominator;
    }
};
template <class F>
inline constexpr bool is_field<RationalFunction<F>> = is_field<F>;

template <class F>
std::vector<F> convolution(std::vector<F> a, std::vector<F> b) {
    if (a.empty() || b.empty()) {
        return {};
    }
    if constexpr (requires { F::modulus; }) {
        if constexpr (F::modulus == 998244353) {
            if (std::min(a.size(), b.size()) >= 32) {
                auto result_size = a.size() + b.size() - 1;
                std::size_t n = 1;
                while (n < result_size) {
                    n *= 2;
                }
                if (n > (1U << 23)) {
                    throw std::length_error("NTT length exceeds the field root order");
                }
                a.resize(n, F(0));
                b.resize(n, F(0));
                auto transform = [&](std::vector<F>& values, bool invert) {
                    for (std::size_t i = 1, j = 0; i < n; ++i) {
                        auto bit = n >> 1;
                        for (; j & bit; bit >>= 1) {
                            j ^= bit;
                        }
                        j ^= bit;
                        if (i < j) {
                            std::swap(values[i], values[j]);
                        }
                    }
                    for (std::size_t width = 2; width <= n; width *= 2) {
                        F root = F(3).pow((F::modulus - 1) / width);
                        if (invert) {
                            root = root.inverse();
                        }
                        for (std::size_t i = 0; i < n; i += width) {
                            F power(1);
                            for (std::size_t j = 0; j < width / 2; ++j) {
                                F x = values[i + j], y = values[i + j + width / 2] * power;
                                values[i + j] = x + y;
                                values[i + j + width / 2] = x - y;
                                power *= root;
                            }
                        }
                    }
                    if (invert) {
                        auto scale = F(static_cast<long long>(n)).inverse();
                        for (auto& x : values) {
                            x *= scale;
                        }
                    }
                };
                transform(a, false);
                transform(b, false);
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] *= b[i];
                }
                transform(a, true);
                a.resize(result_size);
                return a;
            }
        }
    }
    std::vector<F> c(a.size() + b.size() - 1, F(0));
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < b.size(); ++j) {
            c[i + j] += a[i] * b[j];
        }
    }
    return c;
}

template <class F>
Polynomial<F> multiply_truncated(const Polynomial<F>& a, const Polynomial<F>& b, std::size_t k) {
    if (a.zero() || b.zero()) {
        return {};
    }
    if constexpr (requires { F::modulus; }) {
        if constexpr (F::modulus == 998244353) {
            if (std::min(a.size(), b.size()) >= 32) {
                auto left = a.coefficients, right = b.coefficients;
                left.resize(std::min(left.size(), k + 1));
                right.resize(std::min(right.size(), k + 1));
                auto c = convolution(std::move(left), std::move(right));
                c.resize(std::min(c.size(), k + 1));
                return Polynomial<F>(std::move(c));
            }
        }
    }
    std::vector<F> c(std::min(k + 1, a.size() + b.size() - 1), F(0));
    for (std::size_t i = 0; i < a.size() && i < c.size(); ++i) {
        for (std::size_t j = 0; j < b.size() && i + j < c.size(); ++j) {
            c[i + j] += a.coefficients[i] * b.coefficients[j];
        }
    }
    return Polynomial<F>(std::move(c));
}

template <class F>
Polynomial<F> product_truncated(const std::vector<Polynomial<F>>& factors, std::size_t k) {
    std::function<Polynomial<F>(std::size_t, std::size_t)> product = [&](std::size_t l,
                                                                         std::size_t r) -> Polynomial<F> {
        if (l == r) {
            return Polynomial<F>(1);
        }
        if (r - l == 1) {
            auto p = factors[l];
            p.coefficients.resize(std::min(p.size(), k + 1));
            p.trim();
            return p;
        }
        auto mid = l + (r - l) / 2;
        return multiply_truncated(product(l, mid), product(mid, r), k);
    };
    return product(0, factors.size());
}

} // namespace naive2dp
