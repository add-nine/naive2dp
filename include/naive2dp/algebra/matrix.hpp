#pragma once

#include "modint.hpp"

namespace naive2dp {

template <class T>
struct Matrix {
    std::size_t rows = 0, cols = 0;
    std::vector<T> data;
    Matrix() = default;

    Matrix(std::size_t r, std::size_t c)
        : rows(r)
        , cols(c)
        , data(detail::checked_product(r, c), T(0)) {
    }

    T& operator()(std::size_t i, std::size_t j) {
        return data.at(i * cols + j);
    }

    const T& operator()(std::size_t i, std::size_t j) const {
        return data.at(i * cols + j);
    }

    static Matrix identity(std::size_t n) {
        Matrix a(n, n);
        for (std::size_t i = 0; i < n; ++i) {
            a(i, i) = T(1);
        }
        return a;
    }

    friend bool operator==(const Matrix&, const Matrix&) = default;
};

template <class T>
Matrix<T> operator*(const Matrix<T>& a, const Matrix<T>& b) {
    if (a.cols != b.rows) {
        throw std::invalid_argument("matrix shape mismatch");
    }
    Matrix<T> c(a.rows, b.cols);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            if (a(i, k) != T(0)) {
                for (std::size_t j = 0; j < b.cols; ++j) {
                    c(i, j) += a(i, k) * b(k, j);
                }
            }
        }
    }
    return c;
}

template <class T>
std::vector<T> operator*(const std::vector<T>& a, const Matrix<T>& b) {
    if (a.size() != b.rows) {
        throw std::invalid_argument("vector shape mismatch");
    }
    std::vector<T> c(b.cols, T(0));
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != T(0)) {
            for (std::size_t j = 0; j < b.cols; ++j) {
                if (b(i, j) != T(0)) {
                    c[j] += a[i] * b(i, j);
                }
            }
        }
    }
    return c;
}

template <class T>
T dot(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot shape mismatch");
    }
    T r(0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        r += a[i] * b[i];
    }
    return r;
}

template <class T>
Matrix<T> transpose(const Matrix<T>& a) {
    Matrix<T> b(a.cols, a.rows);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t j = 0; j < a.cols; ++j) {
            b(j, i) = a(i, j);
        }
    }
    return b;
}

} // namespace naive2dp
