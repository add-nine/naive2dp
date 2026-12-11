#pragma once

#include "domains.hpp"

namespace naive2dp {

struct GridInput {
    std::string alphabet;
    IntegerInput height, width;
    std::optional<char> first, last;
};

inline GridInput grid(std::string alphabet, IntegerInput height, IntegerInput width) {
    return {std::move(alphabet), height, width};
}

template <class F>
struct GridModel {
    using Row = std::array<F, 4>;
    std::map<char, F> initial;
    std::map<char, Row> transfer;

    F evaluate(const std::vector<std::string>& grid) const {
        std::vector<F> dp(grid.front().size() + 1);
        for (std::size_t i = 0; i < grid.size(); ++i) {
            F diagonal(0);
            for (std::size_t j = 1; j < dp.size(); ++j) {
                char c = grid[i][j - 1];
                const auto& a = transfer.at(c);
                auto top = dp[j];
                dp[j] = i == 0 && j == 1 ? initial.at(c) : a[0] + a[1] * top + a[2] * dp[j - 1] + a[3] * diagonal;
                diagonal = top;
            }
        }
        return dp.back();
    }
};

namespace detail {

template <class F>
std::string emit_grid(const LearnResult<GridModel<F>>& r) {
    auto& m = *r.model;
    EmbeddedScalars<F> pool;
    std::ostringstream body;
    body << "V start(char c){const auto& C=embedded_values();switch((unsigned char)c){";
    for (auto& [c, v] : m.initial) body << "case " << int(static_cast<unsigned char>(c)) << ":return " << pool(v) << ";";
    body << "default:throw invalid_argument(\"unknown label\");}}\n// 上・左・左上の長方形から、このマスまでの答えを計算する\n"
            "V advance_cell(char c,V top,V left,V diagonal){const auto& C=embedded_values();switch((unsigned char)c){";
    for (auto& [c, row] : m.transfer) {
        body << "case " << int(static_cast<unsigned char>(c)) << ":return ";
        bool first = true;
        const char *factors[] = {"", "top", "left", "diagonal"};
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (row[i] == F(0)) continue;
            if (!first) body << "+";
            first = false;
            if (i && row[i] == F(1)) body << factors[i];
            else {
                body << pool(row[i]);
                if (i) body << "*" << factors[i];
            }
        }
        if (first) body << "V(0)";
        body << ";";
    }
    body << "default:throw invalid_argument(\"unknown label\");}}\n}\nusing namespace naive2dp;\n";
    std::string main = "int main(){ios::sync_with_stdio(false);cin.tie(nullptr);size_t h,w;cin>>h>>w;vector<V>dp(w+1);"
                       "for(size_t i=0;i<h;++i){string row;cin>>row;V diagonal(0);for(size_t j=1;j<=w;++j){auto top=dp[j];"
                       "dp[j]=i==0 && j==1?start(row[j-1]):advance_cell(row[j-1],top,dp[j-1],diagonal);diagonal=top;}}" +
                       print_answer<F>("dp.back()") + "}\n";
    std::ostringstream out;
    out << result_comment(r) << scalar_cpp<F>();
    pool.emit(out);
    out << body.str() << main;
    return format_cpp(out.str(), main, provenance_comment(r));
}

template <class Fn>
int run_grid(Fn& fn, const GridInput& s, const Options& o) {
    using Grid = std::vector<std::string>;
    using F = AutoField<std::invoke_result_t<Fn&, const Grid&>>;
    for (auto c : {s.first, s.last})
        if (c && s.alphabet.find(*c) == std::string::npos) throw OracleFailure("端点の文字を文字集合に含めてください");
    if (s.alphabet.empty() || s.alphabet.size() != std::set<char>(s.alphabet.begin(), s.alphabet.end()).size() ||
        s.height.minimum < 1 || s.width.minimum < 1 || s.height.minimum > s.height.maximum || s.width.minimum > s.width.maximum)
        throw OracleFailure("格子の範囲を確認してください");
#ifdef NAIVE2DP_NAIVE
    long long h, w;
    if (!(std::cin >> h >> w) || h < s.height.minimum || h > s.height.maximum || w < s.width.minimum || w > s.width.maximum) return 1;
    Grid a(h);
    for (auto& row : a)
        if (!(std::cin >> row) || row.size() != std::size_t(w) || row.find_first_not_of(s.alphabet) != std::string::npos) return 1;
    if ((s.first && a.front().front() != *s.first) || (s.last && a.back().back() != *s.last)) return 1;
    print_naive_answer(std::cout, normalized_answer(invoke_naive(fn, a)));
#else
    if (s.height.minimum != 1 || s.width.minimum != 1) throw Limit("この格子の部分長方形を愚直解で観測できません");
    if (s.last && (!s.first || *s.first != *s.last)) throw Limit("始点と終点の両方で観測できる文字が必要です");
    Budget budget(o);
    std::map<Grid, F> cache;
    auto query = [&](const Grid& a) -> F {
        budget.check();
        if (auto it = cache.find(a); it != cache.end()) return it->second;
        F value(normalized_answer(invoke_naive(fn, a)));
        budget.retain(sizeof(Grid) + a.size() * (sizeof(std::string) + a.front().size()) + show(value).size() + 96);
        ++budget.stats.oracle_calls;
        budget.check();
        return cache.emplace(a, value).first->second;
    };
    auto draw = [&](std::mt19937_64& rng, int limit) {
        auto h = 1 + rng() % std::min<long long>(limit, s.height.maximum);
        auto w = 1 + rng() % std::min<long long>(limit, s.width.maximum);
        Grid a(h, std::string(w, s.alphabet[0]));
        for (auto& row : a)
            for (char& c : row) c = s.alphabet[rng() % s.alphabet.size()];
        if (s.first) a.front().front() = *s.first;
        if (s.last) a.back().back() = *s.last;
        return a;
    };
    std::mt19937_64 rng(o.seed);
    GridModel<F> m;
    for (char c : s.alphabet) m.initial[c] = s.first && c != *s.first ? F(0) : query(Grid{std::string(1, c)});
    // For a label forbidden at the terminal, try an annihilating transfer.
    // Only the completed legal grids are queried and independently validated.
    auto predecessor = [&](const Grid& a) { return s.last && a.back().back() != *s.last ? F(0) : query(a); };
    std::map<char, std::vector<std::array<F, 4>>> rows;
    std::map<char, std::vector<F>> values;
    for (std::size_t i = 0; i < 96; ++i) {
        auto a = draw(rng, 4);
        if (a.size() * a.front().size() == 1) continue;
        auto up = a;
        up.pop_back();
        auto left = a;
        for (auto& row : left) row.pop_back();
        auto corner = left;
        corner.pop_back();
        auto h = a.size(), w = a.front().size();
        std::array<F, 4> observed{F(1), h > 1 ? predecessor(up) : F(0), w > 1 ? predecessor(left) : F(0), h > 1 && w > 1 ? predecessor(corner) : F(0)};
        for (char c : s.alphabet) {
            if (s.last && c != *s.last) continue;
            a.back().back() = c;
            rows[c].push_back(observed);
            values[c].push_back(query(a));
        }
    }
    for (char c : s.alphabet) {
        auto& obs = rows[c];
        Matrix<F> a(obs.size(), 4);
        for (std::size_t i = 0; i < obs.size(); ++i)
            for (int j = 0; j < 4; ++j) a(i, j) = obs[i][j];
        auto fitted = solve_linear(a, values[c]);
        if (!fitted.consistent) throw Limit("隣接する部分長方形の間にアフィンな遷移が見つかりません");
        std::copy_n(fitted.particular.begin(), 4, m.transfer[c].begin());
    }
    for (const auto& [a, y] : cache)
        if (m.evaluate(a) != y) throw Limit("観測した格子の答えと候補が不一致");
    LearnResult<GridModel<F>> r;
    std::mt19937_64 test(o.seed ^ 0x5be0cd19ULL);
    for (std::size_t i = 0; i < 128; ++i) {
        auto a = draw(test, 6);
        bool fresh = !cache.contains(a);
        F y = query(a);
        if (m.evaluate(a) != y) throw Limit("独立した格子で不一致");
        if (fresh && r.validation.heldout_cases++ < 12) {
            std::ostringstream text;
            text << a.size() << ' ' << a.front().size() << '\n';
            for (auto& row : a) text << row << '\n';
            replay_scalar(i, text.str(), y);
        }
    }
    if (!r.validation.heldout_cases) throw Limit("独立した格子の検証入力が不足しています");
    r.status = Status::Validated;
    r.options = o;
    r.seed = o.seed;
    r.validation.passed = true;
    r.model = std::move(m);
    r.message = "部分長方形から学習したマスごとの遷移";
    r.statistics = budget.stats;
    r.statistics.states = 1;
    r.statistics.elapsed_seconds = budget.elapsed();
    explain_result(r);
    std::cout << emit_grid(r);
#endif
    return 0;
}

} // namespace detail

template <class Fn>
    requires std::is_invocable_v<Fn&, const std::vector<std::string>&>
int run(Fn naive, const GridInput& s, const Options& o = detail::contest_options()) {
    return detail::run_domain([&] { return detail::run_grid(naive, s, o); });
}

} // namespace naive2dp
