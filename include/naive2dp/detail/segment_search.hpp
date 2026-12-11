#pragma once

#include "../codegen/segment.hpp"

namespace naive2dp::detail {

struct SegmentDiscovery {
    SegmentModel model;
    std::vector<std::string> counterexamples;
};

template <class Draw, class Query, class Valid>
std::optional<SegmentDiscovery> discover_segment(const std::vector<SegmentWeight>& weights, Budget& budget,
                                                 Draw draw, Query query, Valid valid) {
    SegmentExamples train;
    std::mt19937_64 learning(budget.options.seed), testing(budget.options.seed ^ 0x17ceba9);
    for (std::size_t i = 0; i < 64; ++i) {
        auto w = draw(i, learning);
        if (!train.contains(w)) train[w] = query(w);
    }
    std::vector<std::string> failures;
    for (int round = 0; round < 12; ++round) {
        auto m = fit_segment(train, weights, budget);
        if (!m) return {};
        for (const auto& [w, y] : train)
            if (m->evaluate(w) != y) throw std::logic_error("inconsistent interval derivation");
        std::set<NumericWord> heldout;
        bool rejected = false;
        auto check = [&](const NumericWord& w) {
            if (train.contains(w) || !heldout.insert(w).second) return true;
            auto y = query(w);
            if (m->evaluate(w) == y) return true;
            train.emplace(w, y);
            failures.push_back(encode_numbers(w));
            return false;
        };
        // Probe whether equal candidate states stay indistinguishable after insertion
        // in the same left or right context. A failed substitution refines the fit.
        std::map<SegmentModel::State, NumericWord> representatives;
        std::vector<std::pair<NumericWord, NumericWord>> collisions;
        for (const auto& [w, y] : train) {
            auto state = m->initial();
            for (auto x : w) state = m->merge(state, m->initial(x));
            auto [it, inserted] = representatives.emplace(state, w);
            if (!inserted) collisions.emplace_back(it->second, w);
        }
        std::shuffle(collisions.begin(), collisions.end(), testing);
        for (std::size_t i = 0; i < std::min<std::size_t>(24, collisions.size()) && !rejected; ++i) {
            auto ctx = draw(i, testing);
            if (ctx.size() > 2) ctx.resize(2);
            for (auto w : {collisions[i].first, collisions[i].second}) {
                w.insert(i % 2 ? w.begin() : w.end(), ctx.begin(), ctx.end());
                if (valid(w) && !check(w)) {
                    rejected = true;
                    break;
                }
            }
        }
        for (std::size_t i = 0; i < 128 && !rejected; ++i) {
            auto w = draw(i + 64, testing);
            rejected = !check(w);
        }
        if (!rejected && !heldout.empty()) return SegmentDiscovery{std::move(*m), std::move(failures)};
        if (!rejected) return {};
    }
    return {};
}

inline std::string segment_description(const SegmentModel& m) {
    std::string s = "区間の結合状態";
    for (auto t : m.terms) s += " " + term_name(t);
    std::set<int> described;
    for (auto t : m.terms)
        if (described.insert(t.weight).second)
            s += " [w" + std::to_string(t.weight) + " = " + segment_weight_cpp(m.weights[t.weight]) + "]";
    return s;
}

} // namespace naive2dp::detail
