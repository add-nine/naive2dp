#pragma once

#include "domains.hpp"

namespace naive2dp::detail {

inline RootedTree orient(const NumericWord& labels, const std::vector<std::vector<int>>& g, int root) {
    RootedTree t{labels, std::vector<int>(labels.size(), -2)};
    std::vector<int> order{root};
    t.parent[root] = -1;
    for (std::size_t i = 0; i < order.size(); ++i)
        for (int u : g[order[i]])
            if (t.parent[u] == -2) {
                t.parent[u] = order[i];
                order.push_back(u);
            }
    if (order.size() != labels.size()) throw OracleFailure("木が連結ではありません");
    return t;
}

template <class Fn>
int run_tree(Fn fn, const TreeInput& s, const Options& o) {
    check_tree(s);
    using Raw = std::remove_cvref_t<std::invoke_result_t<Fn&, const RootedTree&>>;
    constexpr bool all = requires(Raw x) {x.begin();x.end();x.size(); };
    auto values = [&](const RootedTree& t) {
        auto y = invoke_naive(fn, t);
        if constexpr (all) {
            if (y.size() != t.labels.size()) throw OracleFailure("頂点ごとの出力数が頂点数と異なります");
            using T = typename Raw::value_type;
            std::vector<AutoField<T>> row;
            for (const auto& v : y) row.emplace_back(normalized_answer(T(v)));
            return row;
        } else return std::vector<AutoField<Raw>>{normalized_answer(y)};
    };
    using F = typename decltype(values(std::declval<RootedTree>()))::value_type;
    if (s.runtime_modulus && !std::is_same_v<F, Rational>) throw OracleFailure("実行時の法には正確な整数の愚直解が必要です");
#ifdef NAIVE2DP_NAIVE
    std::size_t cases = 1;
    if (s.multiple && !(std::cin >> cases)) return 1;
    while (cases--) {
        std::size_t n;
        std::uint64_t mod = 1;
        if (!(std::cin >> n) || n < s.minimum || n > s.maximum) return 1;
        if (s.runtime_modulus && (!(std::cin >> mod) || !mod)) return 1;
        NumericWord a(n);
        if (s.labels)
            for (auto& x : a)
                if (!(std::cin >> x) || x < s.labels->minimum || x > s.labels->maximum) return 1;
        std::vector<std::vector<int>> g(n);
        for (std::size_t i = 1; i < n; ++i) {
            int u, v;
            if (!(std::cin >> u >> v) || u < 1 || v < 1 || std::size_t(u) > n || std::size_t(v) > n) return 1;
            g[u - 1].push_back(v - 1);
            g[v - 1].push_back(u - 1);
        }
        for (const auto& y : values(orient(a, g, 0))) print_naive_answer(std::cout, y, s.runtime_modulus ? std::optional(mod) : std::nullopt);
    }
#else
    Budget budget(o);
    TreeProblem<F> p;
    p.max_nodes = s.maximum;
    p.oracle_max_nodes = std::min<std::size_t>(10, s.maximum);
    if (s.minimum > p.oracle_max_nodes) throw Limit("有効な小さい木がありません");
    p.read_labels = s.labels.has_value();
    bool weighted = false;
    if (s.labels) {
        auto [lo, hi] = *s.labels;
        if (Integer(hi) - lo < 8) {
            p.labels.clear();
            for (auto v = lo;; ++v) {
                p.labels.push_back(v);
                if (v == hi) break;
            }
        } else {
            weighted = true;
            p.weight_range = {{lo, hi}};
        }
    }
    p.oracle = [&](const RootedTree& t) -> F {
        if (t.labels.size() < s.minimum) return F(0); // zero extension of the internal tree series
        return values(t).front();
    };
    auto r = learn(p, remaining(budget));
    // Finite labels can also support a more economical interpolated leaf.
    if (!r && !weighted && s.labels && r.status == Status::NotFound) {
        p.weight_range = {{s.labels->minimum, s.labels->maximum}};
        r = learn(p, remaining(budget));
    }
    if (!r) {
        explain_result(r);
        std::cerr << r.message << '\n';
        return 1;
    }
    std::mt19937_64 rng(o.seed ^ 0xa54ff53aULL);
    for (std::size_t t = 0; t < 96; ++t) {
        budget.check();
        auto n = s.minimum + rng() % (p.oracle_max_nodes - s.minimum + 1);
        std::vector<int> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin() + 1, ids.end(), rng);
        NumericWord a(n);
        if (s.labels)
            for (auto& x : a) x = std::uniform_int_distribution<long long>(s.labels->minimum, s.labels->maximum)(rng);
        std::vector<std::vector<int>> g(n);
        std::ostringstream input;
        if (s.multiple) input << "1\n";
        input << n;
        auto modulus = t % 2 ? std::uint64_t(1) : std::uint64_t(1000000000);
        if (s.runtime_modulus) input << ' ' << modulus;
        input << '\n';
        if (s.labels) {
            for (auto x : a) input << x << ' ';
            input << '\n';
        }
        for (std::size_t i = 1; i < n; ++i) {
            int u = ids[t % 3 == 0 ? 0 : t % 3 == 1 ? i - 1
                                                    : rng() % i],
                v = ids[i];
            g[u].push_back(v);
            g[v].push_back(u);
            input << u + 1 << ' ' << v + 1 << '\n';
        }
        auto ys = values(orient(a, g, 0));
        for (std::size_t v = 0; v < ys.size(); ++v) {
            if (r.model->evaluate(orient(a, g, v)) != ys[v]) throw Limit("木の根または頂点番号を変えた検証で不一致");
        }
        if (replay_requested() && t < 12) {
            auto dir = std::filesystem::path(std::getenv("NAIVE2DP_REPLAY_DIR"));
            std::ofstream in(dir / (std::to_string(t) + ".in")), out(dir / (std::to_string(t) + ".out"));
            in << input.str();
            for (auto& y : ys) print_naive_answer(out, y, s.runtime_modulus ? std::optional(modulus) : std::nullopt);
            if (!in || !out) throw std::runtime_error("木の検証入力を書き出せません");
        }
    }
    r.statistics.oracle_calls += 96;
    r.statistics.elapsed_seconds = budget.elapsed();
    explain_result(r);
    std::cout << emit_cpp(r, p, TreeExecution{all, s.runtime_modulus, s.multiple});
#endif
    return 0;
}

} // namespace naive2dp::detail

namespace naive2dp {

template <class Fn>
    requires std::is_invocable_v<Fn&, const RootedTree&>
int run(Fn naive, const TreeInput& s, const Options& o = detail::contest_options()) {
    return detail::run_domain([&] { return detail::run_tree(naive, s, o); });
}

} // namespace naive2dp
