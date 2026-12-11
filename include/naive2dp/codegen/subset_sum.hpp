#pragma once

#include "common.hpp"

namespace naive2dp::detail {

template <class F>
constexpr bool subset_ntt = [] {
    if constexpr (prime_scalar<F>) return F::modulus == 998244353;
    return false;
}();

template <class F>
std::string subset_sum_runtime() {
    std::string code;
    if constexpr (subset_ntt<F>) {
        code += R"cpp(
using Poly = vector<V>;

// 各要素の (1 + z^w) を分割統治と畳み込みで掛ける
Poly subset_product(span<const size_t> w, size_t k) {
    if (w.empty()) return {V(1)};
    if (w.size() == 1) {
        Poly f(w.front() + 1);
        f.front() = f.back() = V(1);
        return f;
    }
    size_t m = w.size() / 2;
    auto a = subset_product(w.first(m), k);
    auto b = subset_product(w.subspan(m), k);
    auto f = atcoder::convolution(move(a), move(b));
    if (f.size() > k + 1) f.resize(k + 1);
    return f;
}
)cpp";
    }
    code += R"cpp(
V evaluate(const vector<long long>& a, size_t k) {
    vector<size_t> w;
    V scale(1);
    size_t g = 0, reachable = 0;
    for (auto x : a) {
        if (x < 0) throw invalid_argument("negative shift");
        if (!x) {
            scale += scale;
        } else if (static_cast<unsigned long long>(x) <= k) {
            w.push_back(x);
            g = gcd(g, w.back());
            reachable += min(k - reachable, w.back());
        }
    }
    if (!k) return scale;
    if (reachable < k || k % g) return V(0);

    // 到達できる添字を最大公約数で圧縮する
    k /= g;
    for (auto& x : w) x /= g;
)cpp";
    if constexpr (subset_ntt<F>) {
        code += R"cpp(
    // 総次数が小さく、逐次更新の回数が多い場合は畳み込みを使う
    constexpr size_t cap = 1 << 18;
    size_t degree = 0;
    for (auto x : w) degree += min(cap + 1 - degree, x);
    if (degree <= cap && k > 8'000'000 / w.size()) {
        auto f = subset_product(w, k);
        return scale * f[k];
    }
)cpp";
    }
    code += R"cpp(
    map<size_t, V> sparse{{0, V(1)}};
    vector<V> dense;
    size_t last = 0;
    for (auto x : w) {
        if (dense.empty()) {
            // 到達した添字だけを保持し、密になったら配列に切り替える
            auto next = sparse;
            for (const auto& [i, v] : sparse)
                if (i <= k - x) next[i + x] += v;
            sparse = move(next);
            last += min(k - last, x);
            if (k <= (1 << 20) && sparse.size() > k / 8) {
                dense.resize(k + 1);
                for (const auto& [i, v] : sparse) dense[i] = v;
                sparse.clear();
            }
        } else {
            last += min(k - last, x);
            for (size_t i = last + 1; i-- > x;) dense[i] += dense[i - x];
        }
    }
    return scale * (dense.empty() ? sparse[k] : dense[k]);
}
)cpp";
    return code;
}

} // namespace naive2dp::detail
