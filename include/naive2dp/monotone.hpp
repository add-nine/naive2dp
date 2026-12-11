#pragma once

#include "codegen/common.hpp"
#include "numeric.hpp"

namespace naive2dp {

enum class SubsequenceOrder { Increasing,
                              Nondecreasing,
                              Decreasing,
                              Nonincreasing };

struct MonotoneSubsequences {
    SubsequenceOrder order;
};

inline MonotoneSubsequences increasing_subsequences() {
    return {SubsequenceOrder::Increasing};
}

inline MonotoneSubsequences monotone_subsequences(SubsequenceOrder order) {
    return {order};
}

struct AffineWeight {
    Integer slope, intercept;
};

inline AffineWeight weight(long long slope = 0, long long intercept = 1) {
    return {slope, intercept};
}

struct MaximumSubsequenceScore {
    using Value = Integer;
    SubsequenceOrder order;
    AffineWeight weight;
    bool minimize = false;
    Integer base = 0;

    bool accepts(long long last, long long current) const {
        switch (order) {
        case SubsequenceOrder::Increasing: return last < current;
        case SubsequenceOrder::Nondecreasing: return last <= current;
        case SubsequenceOrder::Decreasing: return last > current;
        case SubsequenceOrder::Nonincreasing: return last >= current;
        }
        return false;
    }

    Integer evaluate(const NumericWord& a) const {
        Integer best = 0;
        auto visit = [&](auto&& self, std::size_t i, std::optional<long long> last, const Integer& value) -> void {
            best = std::max(best, value);
            for (std::size_t j = i; j < a.size(); ++j)
                if (!last || accepts(*last, a[j]))
                    self(self, j + 1, a[j], Integer(value + weight.slope * a[j] + weight.intercept));
        };
        visit(visit, 0, {}, Integer(0));
        return base + (minimize ? -best : best);
    }
};

// The empty subsequence is an option. The transformation preserves the exact score.
inline MaximumSubsequenceScore max_score(MonotoneSubsequences space, AffineWeight w = weight()) {
    return {space.order, std::move(w)};
}

inline MaximumSubsequenceScore min_score(MonotoneSubsequences space, AffineWeight w = weight()) {
    return {space.order, {-w.slope, -w.intercept}, true};
}

namespace detail {

inline std::string monotone_body(const MaximumSubsequenceScore& model) {
    std::ostringstream body;
    body << R"cpp(
V best(V a, V b) { return max(a, b); }
V zero() { return V(0); }

V evaluate(const vector<long long>& a) {
    auto values = a;
    sort(values.begin(), values.end());
    values.erase(unique(values.begin(), values.end()), values.end());
    atcoder::segtree<V, best, zero> seg(values.size());
)cpp";
    body << "    const V slope = coef(" << json_quote(show(model.weight.slope))
         << "), intercept = coef(" << json_quote(show(model.weight.intercept)) << ");\n"
         << R"cpp(
    for (auto x : a) {
        int i = lower_bound(values.begin(), values.end(), x) - values.begin();
        // 条件を満たす末尾の最良値に、現在の要素の重みを加える
        V prev = seg.prod()cpp";
    switch (model.order) {
    case SubsequenceOrder::Increasing: body << "0, i"; break;
    case SubsequenceOrder::Nondecreasing: body << "0, i + 1"; break;
    case SubsequenceOrder::Decreasing: body << "i + 1, values.size()"; break;
    case SubsequenceOrder::Nonincreasing: body << "i, values.size()"; break;
    }
    body << R"cpp();
        V next = prev + slope * x + intercept;
        seg.set(i, max(seg.get(i), next));
    }
    return )cpp"
         << (model.minimize ? "-" : "") << "seg.all_prod()";
    if (model.base != 0) body << " + coef(" << json_quote(show(model.base)) << ")";
    body << ";\n}\n";
    return body.str();
}

} // namespace detail
} // namespace naive2dp
