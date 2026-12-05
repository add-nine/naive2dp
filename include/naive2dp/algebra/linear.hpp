#pragma once

#include "matrix.hpp"

namespace naive2dp {

// Exact elimination over a field; free variables are zero in a particular solution.
template <class T>
struct LinearSolution {
    bool consistent = true;
    std::size_t rank = 0;
    std::vector<T> particular;
    std::vector<std::vector<T>> nullspace;
};

template <class T>
LinearSolution<T> solve_linear(Matrix<T> a, std::vector<T> b) {
    static_assert(is_field<T>, "linear elimination requires a field");
    if (a.rows != b.size()) {
        throw std::invalid_argument("linear system shape mismatch");
    }
    std::vector<std::size_t> pivots;
    for (std::size_t j = 0; j < a.cols && pivots.size() < a.rows; ++j) {
        std::size_t k = pivots.size(), p = k;
        while (p < a.rows && a(p, j) == T(0)) {
            ++p;
        }
        if (p == a.rows) {
            continue;
        }
        for (std::size_t t = 0; t < a.cols; ++t) {
            std::swap(a(k, t), a(p, t));
        }
        std::swap(b[k], b[p]);
        T inv = T(1) / a(k, j);
        for (std::size_t t = 0; t < a.cols; ++t) {
            a(k, t) *= inv;
        }
        b[k] *= inv;
        for (std::size_t i = 0; i < a.rows; ++i) {
            if (i != k && a(i, j) != T(0)) {
                T x = a(i, j);
                for (std::size_t t = 0; t < a.cols; ++t) {
                    a(i, t) -= x * a(k, t);
                }
                b[i] -= x * b[k];
            }
        }
        pivots.push_back(j);
    }
    LinearSolution<T> result;
    result.rank = pivots.size();
    result.particular.assign(a.cols, T(0));
    for (std::size_t i = pivots.size(); i < a.rows; ++i) {
        if (b[i] != T(0)) {
            result.consistent = false;
            return result;
        }
    }
    for (std::size_t i = 0; i < pivots.size(); ++i) {
        result.particular[pivots[i]] = b[i];
    }
    for (std::size_t j = 0; j < a.cols; ++j) {
        if (std::find(pivots.begin(), pivots.end(), j) == pivots.end()) {
            std::vector<T> x(a.cols, T(0));
            x[j] = T(1);
            for (std::size_t i = 0; i < pivots.size(); ++i) {
                x[pivots[i]] = -a(i, j);
            }
            result.nullspace.push_back(std::move(x));
        }
    }
    return result;
}

template <class T>
Matrix<T> inverse(const Matrix<T>& a) {
    static_assert(is_field<T>, "matrix inversion requires a field");
    if (a.rows != a.cols) {
        throw std::invalid_argument("inverse requires a square matrix");
    }
    const auto n = a.rows;
    Matrix<T> aug(n, 2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            aug(i, j) = a(i, j);
            aug(i, j + n) = T(i == j);
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
        std::size_t p = j;
        while (p < n && aug(p, j) == T(0)) {
            ++p;
        }
        if (p == n) {
            throw std::domain_error("singular matrix");
        }
        for (std::size_t k = 0; k < 2 * n; ++k) {
            std::swap(aug(j, k), aug(p, k));
        }
        T v = T(1) / aug(j, j);
        for (std::size_t k = 0; k < 2 * n; ++k) {
            aug(j, k) *= v;
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (i != j) {
                T c = aug(i, j);
                for (std::size_t k = 0; k < 2 * n; ++k) {
                    aug(i, k) -= c * aug(j, k);
                }
            }
        }
    }
    Matrix<T> r(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            r(i, j) = aug(i, j + n);
        }
    }
    return r;
}

// Rank-one bordered inverse update: the only basis expansion used by field learners.
template <class T>
Matrix<T> extend_inverse(const Matrix<T>& inv, const std::vector<T>& column, const std::vector<T>& row,
                         const T& corner) {
    auto n = inv.rows;
    auto v = row * inv;
    auto u = column * transpose(inv);
    T delta = corner - dot(v, column);
    if (delta == T(0)) {
        throw std::logic_error("refinement did not increase Hankel rank");
    }
    T d = T(1) / delta;
    Matrix<T> out(n + 1, n + 1);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out(i, j) = inv(i, j) + u[i] * d * v[j];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        out(i, n) = -u[i] * d;
        out(n, i) = -d * v[i];
    }
    out(n, n) = d;
    return out;
}

template <class T>
class VectorBasis {
    static_assert(is_field<T>, "VectorBasis requires a field; integer modules use module_basis");
    std::vector<std::pair<std::size_t, std::vector<T>>> basis_;

  public:
    bool add(std::vector<T> v) {
        for (const auto& [p, b] : basis_) {
            T c = v[p];
            for (std::size_t j = p; j < v.size(); ++j) {
                v[j] -= c * b[j];
            }
        }
        auto it = std::find_if(v.begin(), v.end(), [](const T& x) { return x != T(0); });
        if (it == v.end()) {
            return false;
        }
        auto p = static_cast<std::size_t>(it - v.begin());
        T c = T(1) / v[p];
        for (auto& x : v) {
            x *= c;
        }
        basis_.push_back({p, std::move(v)});
        return true;
    }

    std::size_t size() const {
        return basis_.size();
    }
};

} // namespace naive2dp
