#pragma once

#include <string>

namespace naive2dp::detail {

inline std::string matrix_runtime() {
    return R"cpp(
template <class T>
class Matrix {
    std::size_t n = 0, m = 0;
    std::vector<T> data;

  public:
    Matrix() = default;

    Matrix(std::size_t n, std::size_t m) : n(n), m(m) {
        if (n && m > std::numeric_limits<std::size_t>::max() / n) {
            throw std::length_error("matrix is too large");
        }
        data.assign(n * m, T(0));
    }

    std::size_t rows() const {
        return n;
    }

    std::size_t cols() const {
        return m;
    }

    T& operator()(std::size_t i, std::size_t j) { return data[i * m + j]; }
    const T& operator()(std::size_t i, std::size_t j) const { return data[i * m + j]; }

    static Matrix identity(std::size_t n) {
        // 状態を変えない単位行列を作る
        Matrix a(n, n);
        for (std::size_t i = 0; i < n; ++i) {
            a(i, i) = T(1);
        }
        return a;
    }

    friend Matrix operator*(const Matrix& a, const Matrix& b) {
        // 零係数を飛ばしながら、二つの区間の遷移を順に合成する
        if (a.m != b.n) {
            throw std::invalid_argument("matrix shape mismatch");
        }
        Matrix c(a.n, b.m);
        for (std::size_t i = 0; i < a.n; ++i) {
            for (std::size_t k = 0; k < a.m; ++k) {
                if (a(i, k) == T(0)) {
                    continue;
                }
                for (std::size_t j = 0; j < b.m; ++j) {
                    if (b(k, j) != T(0)) {
                        c(i, j) += a(i, k) * b(k, j);
                    }
                }
            }
        }
        return c;
    }

    Matrix& operator*=(const Matrix& b) { return *this = *this * b; }
};

template <class R, class T>
std::vector<T> apply_vector(const R& v, const Matrix<T>& a) {
    // 状態ベクトルに区間全体の遷移を適用する
    if (v.size() != a.rows()) {
        throw std::invalid_argument("vector shape mismatch");
    }
    std::vector<T> result(a.cols(), T(0));
    for (std::size_t i = 0; i < a.rows(); ++i) {
        if (v[i] == T(0)) {
            continue;
        }
        for (std::size_t j = 0; j < a.cols(); ++j) {
            if (a(i, j) != T(0)) {
                result[j] += v[i] * a(i, j);
            }
        }
    }
    return result;
}
)cpp";
}

} // namespace naive2dp::detail
