#pragma once

#include "structured.hpp"

namespace naive2dp {

struct TreeInput {
    std::size_t minimum, maximum;
    std::optional<IntegerInput> labels;
    bool multiple = false, runtime_modulus = false;
};

inline TreeInput tree(std::size_t minimum, std::size_t maximum) {
    return {minimum, maximum, {}};
}

inline TreeInput labeled(TreeInput input, IntegerInput labels) {
    input.labels = labels;
    return input;
}

inline TreeInput cases(TreeInput input) {
    input.multiple = true;
    return input;
}

inline TreeInput runtime_modulus(TreeInput input) {
    input.runtime_modulus = true;
    return input;
}

template <class F>
struct ConnectedSubtreeCount {
    AffineWeight weight;

    std::vector<F> evaluate(const std::vector<NumericWord>& g, const NumericWord& a) const {
        const auto n = a.size();
        std::vector<F> answers(n, F(0));
        std::vector<bool> used(n);
        auto visit = [&](auto&& self, std::size_t i, F product, std::size_t count, std::size_t root) -> void {
            if (i < n) {
                self(self, i + 1, product, count, root);
                used[i] = true;
                self(self, i + 1, product * F(Integer(weight.slope * a[i] + weight.intercept)), count + 1, i);
                used[i] = false;
                return;
            }
            if (!count) return;
            NumericWord queue{static_cast<long long>(root)};
            std::vector<bool> seen(n);
            seen[root] = true;
            for (std::size_t j = 0; j < queue.size(); ++j)
                for (auto u : g[queue[j]])
                    if (used[u] && !seen[u]) {
                        seen[u] = true;
                        queue.push_back(u);
                    }
            if (queue.size() == count)
                for (auto j : queue) answers[j] += product;
        };
        visit(visit, 0, F(1), 0, 0);
        return answers;
    }
};

// Each answer sums the products of vertex weights over connected subsets containing that vertex.
template <class F = Integer>
ConnectedSubtreeCount<F> connected_subtrees(AffineWeight w = weight()) {
    static_assert(detail::prime_scalar<F> || std::is_same_v<F, Integer>);
    return {std::move(w)};
}

namespace detail {

inline void check_tree(const TreeInput& s) {
    if (!s.minimum || s.minimum > s.maximum || s.maximum > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw OracleFailure("木の頂点数の範囲を確認してください");
    if (s.labels && s.labels->minimum > s.labels->maximum)
        throw OracleFailure("ラベルの範囲を確認してください");
}

template <class F>
int naive_subtrees(const ConnectedSubtreeCount<F>& program, const TreeInput& s) {
    std::size_t count = 1;
    if (s.multiple && !(std::cin >> count)) return 1;
    while (count--) {
        std::size_t n;
        std::uint64_t m = 1;
        if (!(std::cin >> n) || n < s.minimum || n > s.maximum) return 1;
        if (s.runtime_modulus && (!(std::cin >> m) || !m)) return 1;
        NumericWord a(n);
        if (s.labels)
            for (auto& x : a)
                if (!(std::cin >> x) || x < s.labels->minimum || x > s.labels->maximum) return 1;
        std::vector<NumericWord> g(n);
        RootedTree t{a, std::vector<int>(n, -2)};
        for (std::size_t i = 1; i < n; ++i) {
            std::size_t u, v;
            if (!(std::cin >> u >> v) || !u || !v || u > n || v > n) return 1;
            g[u - 1].push_back(v - 1);
            g[v - 1].push_back(u - 1);
        }
        NumericWord order{0};
        t.parent[0] = -1;
        for (std::size_t i = 0; i < order.size(); ++i)
            for (auto v : g[order[i]])
                if (t.parent[v] == -2) {
                    t.parent[v] = order[i];
                    order.push_back(v);
                }
        if (order.size() != n) return 1;
        for (const auto& ans : program.evaluate(g, a)) print_auto<F>(ans, s, m);
    }
    return 0;
}

template <class F>
std::string emit_subtrees(const LearnResult<ConnectedSubtreeCount<F>>& r, const TreeInput& s) {
    std::ostringstream out;
    out << result_comment(r)
        << scalar_cpp<F>(s.runtime_modulus);
    out << R"cpp(
vector<V> evaluate(const vector<vector<int>>& g, const vector<long long>& a) {
    int n = g.size();
    vector<int> parent(n, -2), order{0};
    parent[0] = -1;
    for (size_t i = 0; i < order.size(); ++i) {
        int v = order[i];
        for (int u : g[v]) {
            if (parent[u] == -2) {
                parent[u] = v;
                order.push_back(u);
            }
        }
    }
    const V slope = coef()cpp"
        << json_quote(show(r.model->weight.slope)) << "), intercept = coef("
        << json_quote(show(r.model->weight.intercept))
        << R"cpp();
    auto weight = [&](int v) -> V { return slope * V(a[v]) + intercept; };
    vector<V> down(n), up(n), ans(n);
    // 子を含めない場合も数え、子側の寄与を掛け合わせる
    for (int i = n; i-- > 0;) {
        int v = order[i];
        down[v] = weight(v);
        for (int u : g[v])
            if (u != parent[v]) down[v] *= V(1) + down[u];
    }

    // 各枝を除いた積は、左右の累積積で求める
    vector<V> pref;
    for (int v : order) {
        pref.resize(g[v].size() + 1);
        pref[0] = weight(v);
        for (size_t i = 0; i < g[v].size(); ++i) {
            int u = g[v][i];
            pref[i + 1] = pref[i] * (V(1) + (u == parent[v] ? up[v] : down[u]));
        }
        ans[v] = pref.back();
        V suf(1);
        for (size_t i = g[v].size(); i-- > 0;) {
            int u = g[v][i];
            if (u != parent[v]) up[u] = pref[i] * suf;
            suf *= V(1) + (u == parent[v] ? up[v] : down[u]);
        }
    }
    return ans;
}
}
using namespace naive2dp;
)cpp";
    std::string main = "int main(){ios::sync_with_stdio(false);cin.tie(nullptr);";
    if (s.multiple) main += "size_t cases;if(!(cin>>cases))return 1;while(cases--){";
    main += "int n; if(!(cin>>n))return 1;";
    if (s.runtime_modulus) main += "uint64_t m;if(!(cin>>m)||!m)return 1;V::mod=m;";
    main += "vector<long long>a(n);";
    if (s.labels) main += "for(auto& x:a)if(!(cin>>x))return 1;";
    main += "vector<vector<int>>g(n);for(int i=1;i<n;++i){int u,v;if(!(cin>>u>>v))return 1;--u;--v;"
            "g[u].push_back(v);g[v].push_back(u);}for(const auto& ans:evaluate(g,a)){";
    main += print_answer<F>("ans", s.runtime_modulus);
    main += s.multiple ? "}}}\n" : "}}\n";
    out << main;
    return format_cpp(out.str(), main, provenance_comment(r, false));
}

template <class F>
void replay_subtrees(const ConnectedSubtreeCount<F>& program, const TreeInput& s, const Options& options) {
    if (!replay_requested()) return;
    std::mt19937_64 rng(options.seed);
    auto hi = std::min(s.maximum, std::size_t(9));
    if (hi < s.minimum) return;
    for (std::size_t i = 0; i < 12; ++i) {
        auto n = s.minimum + rng() % (hi - s.minimum + 1);
        ReplayInput test;
        std::ostringstream input;
        if (s.multiple) input << "1\n";
        input << n;
        if (s.runtime_modulus) {
            test.modulus = i % 2 ? 1 : 1'000'000'000;
            input << ' ' << *test.modulus;
        }
        input << '\n';
        NumericWord labels(n);
        if (s.labels) {
            std::uniform_int_distribution<long long> sample(s.labels->minimum, s.labels->maximum);
            for (auto& label : labels) {
                label = sample(rng);
                input << label << ' ';
            }
            input << '\n';
        }
        std::vector<NumericWord> g(n);
        for (std::size_t v = 1; v < n; ++v) {
            auto u = rng() % v;
            g[u].push_back(v);
            g[v].push_back(u);
            input << u + 1 << ' ' << v + 1 << '\n';
        }
        test.text = input.str();
        auto dir = std::filesystem::path(std::getenv("NAIVE2DP_REPLAY_DIR"));
        std::ofstream in(dir / (std::to_string(i) + ".in")), out(dir / (std::to_string(i) + ".out"));
        in << test.text;
        for (const auto& ans : program.evaluate(g, labels)) print_naive_answer(out, ans, test.modulus);
        if (!in || !out) throw std::runtime_error("検証用の入出力を書き出せませんでした");
    }
}

} // namespace detail

template <class F>
int run(const ConnectedSubtreeCount<F>& program, const TreeInput& input, const Options& options = detail::contest_options()) {
    try {
        detail::check_tree(input);
        if (input.runtime_modulus && !std::is_same_v<F, Integer>)
            throw detail::OracleFailure("実行時の法を使う場合は正確な整数で数えてください");
#ifdef NAIVE2DP_NAIVE
        return detail::naive_subtrees(program, input);
#else
        detail::replay_subtrees(program, input, options);
        auto r = detail::transformation(program, options, "各枝を含めるかどうかは独立で、積は結合的");
        detail::explain_result(r);
        std::cout << detail::emit_subtrees(r, input);
        return 0;
#endif
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

} // namespace naive2dp
