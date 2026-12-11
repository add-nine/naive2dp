#pragma once

#include "autolearn.hpp"

namespace naive2dp {

struct IndexedArrayInput {
    ArrayInput array;
    IntegerInput index;
};

inline IndexedArrayInput indexed(ArrayInput input, IntegerInput index) {
    return {input, index};
}

struct Subsets {};

struct SumEquals {};

inline Subsets subsets() {
    return {};
}

inline SumEquals sum_equals() {
    return {};
}

template <class F>
struct SubsetSumCount {
    using Value = F;

    F evaluate(const NumericWord& a, std::size_t k) const {
        auto visit = [&](auto&& self, std::size_t i, std::size_t remaining) -> F {
            if (i == a.size()) return F(remaining == 0);
            F ans = self(self, i + 1, remaining);
            if (static_cast<unsigned long long>(a[i]) <= remaining)
                ans += self(self, i + 1, remaining - a[i]);
            return ans;
        };
        return visit(visit, 0, k);
    }
};

template <class F>
SubsetSumCount<F> count(Subsets, SumEquals) {
    static_assert(detail::prime_scalar<F> || std::is_same_v<F, Integer>);
    return {};
}

struct Subsequences {};

struct Intervals {};

struct BinarySplits {};

struct IntervalSum {};

inline Subsequences subsequences() {
    return {};
}

inline Intervals intervals() {
    return {};
}

inline BinarySplits binary_splits() {
    return {};
}

inline IntervalSum interval_sum() {
    return {};
}

template <class F>
struct UniqueSubsequenceCount {
    using Value = F;

    F evaluate(const NumericWord& a) const {
        std::map<NumericWord, bool> unique;
        NumericWord word;
        auto visit = [&](auto&& self, std::size_t i) -> void {
            if (!word.empty()) {
                auto [it, inserted] = unique.try_emplace(word, true);
                if (!inserted) it->second = false;
            }
            for (std::size_t j = i; j < a.size(); ++j) {
                word.push_back(a[j]);
                self(self, j + 1);
                word.pop_back();
            }
        };
        visit(visit, 0);
        F ans(0);
        for (const auto& [key, one] : unique) ans += F(one);
        return ans;
    }
};

template <class F>
UniqueSubsequenceCount<F> count_unique(Subsequences) {
    static_assert(detail::prime_scalar<F> || std::is_same_v<F, Integer>);
    return {};
}

struct IntervalScores {
    std::vector<long long> before, after;
};

inline IntervalScores scores(std::vector<long long> before, std::vector<long long> after) {
    return {std::move(before), std::move(after)};
}

struct DistinctIntervalCount {
    using Value = Integer;
    IntervalScores score;

    Integer evaluate(const NumericWord& a, long long lo) const {
        std::vector<Integer> delta;
        Integer baseline = 0;
        for (auto x : a) {
            auto i = static_cast<std::uint64_t>(x) - static_cast<std::uint64_t>(lo);
            baseline += score.before[i];
            delta.emplace_back(Integer(score.after[i]) - score.before[i]);
        }
        std::set<Integer> distinct{baseline};
        for (std::size_t i = 0; i < a.size(); ++i) {
            Integer value = baseline;
            for (std::size_t j = i; j < a.size(); ++j) distinct.insert(value += delta[j]);
        }
        return distinct.size();
    }
};

inline DistinctIntervalCount distinct_count(Intervals, IntervalScores score) {
    return {std::move(score)};
}

struct MinimumMergeCost {
    using Value = Integer;

    Integer evaluate(const NumericWord& a) const {
        auto solve = [&](auto&& self, std::size_t l, std::size_t r) -> Integer {
            if (r - l < 2) return 0;
            std::optional<Integer> best;
            for (std::size_t k = l + 1; k < r; ++k) {
                Integer x = self(self, l, k) + self(self, k, r);
                if (!best || *best > x) best = std::move(x);
            }
            for (std::size_t i = l; i < r; ++i) *best += a[i];
            return *best;
        };
        return solve(solve, 0, a.size());
    }
};

inline MinimumMergeCost min_cost(BinarySplits, IntervalSum) {
    return {};
}

namespace detail {

inline void structured_bounds(const ArrayInput& s, bool needs_segtree = false) {
    check_input(s);
    if (s.runtime_modulus) throw OracleFailure("この集計は実行時の法に対応していません");
    if (needs_segtree && s.maximum >= (std::size_t(1) << 29))
        throw OracleFailure("セグ木で扱える数列の長さを超えています");
}

template <class P>
LearnResult<P> transformation(const P& p, const Options& options, std::string proof) {
    LearnResult<P> r;
    r.status = Status::Certified;
    r.model = p;
    r.options = options;
    r.seed = options.seed;
    r.validation.passed = true;
    r.validation.certificate = std::move(proof);
    r.message = r.validation.certificate;
    return r;
}

template <class F, class R>
std::string structured_cpp(const R& r, const ArrayInput& s, std::string_view body, std::string_view extra = {}) {
    std::string main = auto_main<F>(s);
    std::ostringstream out;
    out << result_comment(r)
        << extra << scalar_cpp<F>();
    out << body << "\n}\nusing namespace naive2dp;\n"
        << main;
    return format_cpp(out.str(), main, provenance_comment(r, r.status != Status::Certified));
}

template <class F>
std::string structured_cpp(const LearnResult<UniqueSubsequenceCount<F>>& r, const ArrayInput& s) {
    return structured_cpp<F>(r, s, R"cpp(
V add(V x, V y) { return x + y; }
V zero() { return V(0); }

V evaluate(const vector<long long>& a) {
    auto values = a;
    sort(values.begin(), values.end());
    values.erase(unique(values.begin(), values.end()), values.end());
    vector<int> last(values.size());
    atcoder::segtree<V, add, zero> seg(a.size() + 1);
    seg.set(0, V(1));
    for (int i = 1; i <= int(a.size()); ++i) {
        int k = lower_bound(values.begin(), values.end(), a[i - 1]) - values.begin();
        int p = last[k];
        // 前の同値要素より手前からは、今の位置を一意に選べない
        V dp = seg.prod(p, i);
        if (p) seg.set(p, V(0));
        last[k] = i;
        seg.set(i, dp);
    }
    // 後ろに同値要素のない末尾だけを集計し、空の部分列を除く
    return seg.all_prod() - V(1);
}
)cpp",
                             "#include <atcoder/segtree>\n");
}

inline std::string structured_cpp(const LearnResult<DistinctIntervalCount>& r, const ArrayInput& s) {
    std::vector<std::string> delta;
    for (std::size_t i = 0; i < r.model->score.before.size(); ++i)
        delta.push_back(show(Integer(r.model->score.after[i]) - r.model->score.before[i]));
    std::ostringstream body;
    body << "V evaluate(const vector<long long>& a) {\n"
         << "constexpr int delta[] = ";
    write_row(body, delta);
    body << ";\nconstexpr long long lo = ";
    if (s.elements.minimum == std::numeric_limits<long long>::min()) body << "numeric_limits<long long>::min()";
    else body << s.elements.minimum;
    body << R"cpp(;
    long long low = 0, high = 0, mn = 0, mx = 0;
    // 区間を伸ばしたときの差分は -1, 0, 1。最小値から最大値までの全値を取れる
    for (auto x : a) {
        int d = delta[static_cast<unsigned long long>(x) - static_cast<unsigned long long>(lo)];
        low = min(0LL, low + d);
        high = max(0LL, high + d);
        mn = min(mn, low);
        mx = max(mx, high);
    }
    return V(mx) - V(mn) + 1;
}
)cpp";
    return structured_cpp<Integer>(r, s, body.str());
}

inline std::string structured_cpp(const LearnResult<MinimumMergeCost>& r, const ArrayInput& s) {
    auto abs = [](long long x) -> Integer { return x < 0 ? -Integer(x) : Integer(x); };
    Integer magnitude = s.permutation ? Integer(s.maximum) : std::max(abs(s.elements.minimum), abs(s.elements.maximum));
    bool fits = magnitude * s.maximum * (Integer(s.maximum) + 2) <= std::numeric_limits<long long>::max();
    std::string body = fits ? "\nusing Cost = long long;\n" : "\nusing Cost = V;\n";
    body += R"cpp(
V evaluate(const vector<long long>& a) {
    size_t n = a.size();
    vector<Cost> sum(n + 1);
    for (size_t i = 0; i < n; ++i) sum[i + 1] = sum[i] + a[i];
    // 最後に結合する位置で区間を分け、両側の最小費用を再利用する
    vector dp(n + 1, vector<Cost>(n + 1));
    for (size_t len = 2; len <= n; ++len) {
        for (size_t l = 0; l + len <= n; ++l) {
            size_t r = l + len;
            Cost best = dp[l][l + 1] + dp[l + 1][r];
            for (size_t k = l + 2; k < r; ++k) {
                Cost cost = dp[l][k] + dp[k][r];
                if (cost < best) best = cost;
            }
            dp[l][r] = best + sum[r] - sum[l];
        }
    }
    return dp[0][n];
}
)cpp";
    return structured_cpp<Integer>(r, s, body);
}

inline std::string structured_cpp(const LearnResult<MaximumSubsequenceScore>& r, const ArrayInput& s) {
    return structured_cpp<Integer>(r, s, monotone_body(*r.model), "#include <atcoder/segtree>\n");
}

template <class F>
std::string proof(const UniqueSubsequenceCount<F>&, const ArrayInput& s) {
    structured_bounds(s, true);
    return "同値要素への置換ができない取り出し方だけを数える";
}

inline std::string proof(const DistinctIntervalCount& p, const ArrayInput& s) {
    structured_bounds(s);
    Integer n = Integer(s.elements.maximum) - s.elements.minimum + 1;
    if (s.permutation || Integer(p.score.before.size()) != n || Integer(p.score.after.size()) != n)
        throw OracleFailure("値域の各値に対応する置換前と置換後の得点が必要です");
    if (s.maximum > static_cast<std::size_t>(std::numeric_limits<long long>::max()))
        throw Limit("区間の差分を保持する型の範囲を超えています");
    for (std::size_t i = 0; i < p.score.before.size(); ++i) {
        Integer delta = Integer(p.score.after[i]) - p.score.before[i];
        if (delta < -1 || delta > 1)
            throw Limit("区間を一要素伸ばしたときに飛び越える得点があり、異なる値の個数を変換できません");
    }
    return "空区間から各区間への得点は整数を飛び越えない";
}

inline std::string proof(const MinimumMergeCost&, const ArrayInput& s) {
    structured_bounds(s);
    return "区間の合計値は結合順に依らず、最後の分割の左右は独立";
}

inline std::string proof(const MaximumSubsequenceScore&, const ArrayInput& s) {
    structured_bounds(s, true);
    return "末尾が同じ部分列は同じ選択肢を持つため、最良値だけを保持する";
}

template <class P>
auto evaluate_structured(const P& p, const NumericWord& a, const ArrayInput&) {
    return p.evaluate(a);
}

inline Integer evaluate_structured(const DistinctIntervalCount& p, const NumericWord& a, const ArrayInput& s) {
    return p.evaluate(a, s.elements.minimum);
}

} // namespace detail

template <class P>
    requires requires(const P& p, const ArrayInput& s) { detail::proof(p, s); }
int run(const P& program, const ArrayInput& input, const Options& options = detail::contest_options()) {
    try {
        auto proof = detail::proof(program, input);
#ifdef NAIVE2DP_NAIVE
        return detail::naive_auto<typename P::Value>(input, [&](const NumericWord& a) {
            return detail::evaluate_structured(program, a, input);
        });
#else
        if (detail::replay_requested()) {
            auto sample = detail::array_samples(input);
            std::mt19937_64 rng(options.seed);
            auto n = std::min(input.maximum, std::size_t(7));
            if (n >= input.minimum) {
                for (std::size_t i = 0; i < 12; ++i) {
                    auto a = sample(n - i % (n - input.minimum + 1), i, rng);
                    detail::save_replay(i, *detail::replay_input(input, a), detail::evaluate_structured(program, a, input));
                }
            }
        }
        auto result = detail::transformation(program, options, std::move(proof));
        detail::explain_result(result);
        std::cout << detail::structured_cpp(result, input);
        return 0;
#endif
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

template <class F>
int run(const SubsetSumCount<F>& program, const IndexedArrayInput& input, const Options& options = detail::contest_options()) {
    const auto& [s, k] = input;
    try {
        detail::structured_bounds(s);
        if ((!s.permutation && s.elements.minimum < 0) || k.minimum < 0 || k.minimum > k.maximum)
            throw detail::OracleFailure("部分集合和の要素と目標は非負にしてください");
#ifdef NAIVE2DP_NAIVE
        std::size_t cases = 1;
        if (s.multiple && !(std::cin >> cases)) return 1;
        while (cases--) {
            std::size_t n;
            long long target;
            if (!(std::cin >> n >> target) || n < s.minimum || n > s.maximum || target < k.minimum || target > k.maximum) return 1;
            NumericWord a(n);
            for (auto& x : a)
                if (!(std::cin >> x)) return 1;
            if (!detail::valid_array(a, s)) return 1;
            detail::print_naive_answer(std::cout, program.evaluate(a, target));
        }
#else
        if (detail::replay_requested() && s.minimum <= std::min<std::size_t>(s.maximum, 7)) {
            auto sample = detail::array_samples(s);
            std::mt19937_64 rng(options.seed);
            for (std::size_t i = 0; i < 12; ++i) {
                auto a = sample(std::min<std::size_t>(s.maximum, s.minimum + i % 7), i, rng);
                auto target = k.minimum + std::min<long long>(k.maximum - k.minimum, i);
                auto test = *detail::replay_input(s, a);
                auto at = test.text.find('\n', s.multiple ? 2 : 0);
                test.text.insert(at, " " + std::to_string(target));
                detail::save_replay(i, test, program.evaluate(a, target));
            }
        }
        auto r = detail::transformation(program, options, "各要素を選ぶかどうかに対応する多項式の積を取る");
        detail::explain_result(r);
        std::string main = "int main(){ios::sync_with_stdio(false);cin.tie(nullptr);";
        if (s.multiple) main += "size_t cases;if(!(cin>>cases))return 1;while(cases--){";
        main += "size_t n,k;if(!(cin>>n>>k))return 1;vector<long long>a(n);for(auto& x:a)if(!(cin>>x))return 1;";
        main += detail::print_answer<F>("evaluate(a,k)");
        main += s.multiple ? "}}\n" : "}\n";
        auto source = detail::result_comment(r);
        if constexpr (detail::subset_ntt<F>) source += "#include <atcoder/convolution>\n";
        source += detail::scalar_cpp<F>() + detail::subset_sum_runtime<F>() + "}\nusing namespace naive2dp;\n" + main;
        std::cout << detail::format_cpp(source, main, detail::provenance_comment(r, false));
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

} // namespace naive2dp
