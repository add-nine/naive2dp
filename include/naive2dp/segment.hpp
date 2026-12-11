#pragma once

#include "input.hpp"
#include <array>
#include <compare>

namespace naive2dp::detail {

// The learner only evaluates short observations. Submission arithmetic is selected
// separately from the declared bounds.
using SegmentValue = __int128_t;
inline constexpr SegmentValue missing_score = -(SegmentValue(1) << 120);

enum class WeightRule { Element,
                        Unit,
                        Indicator,
                        Signed,
                        Filter };
enum class Comparison { Equal,
                        Less,
                        Greater };

struct SegmentWeight {
    WeightRule rule = WeightRule::Unit;
    Comparison comparison = Comparison::Equal;
    long long pivot = 0;
    std::map<long long, SegmentValue> table;
    auto operator<=>(const SegmentWeight&) const = default;

    SegmentValue operator()(long long x) const {
        if (!table.empty()) return table.at(x);
        bool match = comparison == Comparison::Equal ? x == pivot : comparison == Comparison::Less ? x < pivot
                                                                                                   : x > pivot;
        switch (rule) {
        case WeightRule::Element: return x;
        case WeightRule::Unit: return 1;
        case WeightRule::Indicator: return match;
        case WeightRule::Signed: return match ? 1 : -1;
        case WeightRule::Filter: return match ? 1 : missing_score;
        }
        throw std::logic_error("unknown weight");
    }
};

inline auto segment_weights(std::string_view alphabet, std::vector<long long> pivots = {}) {
    std::vector<SegmentWeight> weights;
    auto add = [&](SegmentWeight w) {
        if (!alphabet.empty()) {
            SegmentWeight finite;
            for (unsigned char x : alphabet) finite.table[x] = w(x);
            w = std::move(finite);
        }
        if (std::find(weights.begin(), weights.end(), w) == weights.end()) weights.push_back(std::move(w));
    };
    add({WeightRule::Unit});
    if (alphabet.empty()) {
        add({WeightRule::Element});
        pivots.push_back(0);
    } else {
        pivots.clear();
        for (unsigned char x : alphabet) pivots.push_back(x);
    }
    for (auto x : pivots) {
        for (auto cmp : {Comparison::Equal, Comparison::Less, Comparison::Greater}) {
            if (!alphabet.empty() && cmp != Comparison::Equal) continue;
            for (auto rule : {WeightRule::Indicator, WeightRule::Signed, WeightRule::Filter}) add({rule, cmp, x});
        }
    }
    return weights;
}

enum class Span { Whole,
                  Prefix,
                  Suffix,
                  Inside };

struct SegmentTerm {
    int weight;
    Span span = Span::Whole;
    bool minimum = false, empty = false;
    auto operator<=>(const SegmentTerm&) const = default;

    SegmentTerm restrict_to(Span part) const {
        if (part == Span::Whole) return {weight};
        return {weight, part, minimum, empty};
    }
};

inline SegmentValue best_score(SegmentValue a, SegmentValue b, bool minimum) {
    if (a == missing_score) return b;
    if (b == missing_score) return a;
    return minimum ? std::min(a, b) : std::max(a, b);
}

// An interval meeting both children consists of a suffix and a prefix.
// Endpoints fixed by the parent remain fixed in the corresponding child.
struct SegmentSplit {
    bool left, right;
    SegmentTerm tail, head;
};

inline SegmentSplit split(SegmentTerm t) {
    bool starts = t.span == Span::Whole || t.span == Span::Prefix;
    bool ends = t.span == Span::Whole || t.span == Span::Suffix;
    return {!ends, !starts, t.restrict_to(starts ? Span::Whole : Span::Suffix),
            t.restrict_to(ends ? Span::Whole : Span::Prefix)};
}

enum class SegmentTest { Value,
                         Zero,
                         Nonnegative,
                         Nonpositive };

struct SegmentOutput {
    SegmentTerm first, second;
    SegmentTest lhs = SegmentTest::Value, rhs = SegmentTest::Value;
    int a = 1, b = 0;
    bool conjunction = false;
    long long offset = 0;
};

inline SegmentValue test_score(SegmentValue x, SegmentTest op) {
    if (x == missing_score) x = 0;
    switch (op) {
    case SegmentTest::Zero: return x == 0;
    case SegmentTest::Nonnegative: return x >= 0;
    case SegmentTest::Nonpositive: return x <= 0;
    case SegmentTest::Value: return x;
    }
    throw std::logic_error("unknown predicate");
}

struct SegmentModel {
    std::vector<SegmentWeight> weights;
    std::vector<SegmentTerm> terms;
    SegmentOutput output;

    std::size_t index(SegmentTerm t) const {
        return static_cast<std::size_t>(std::find(terms.begin(), terms.end(), t) - terms.begin());
    }

    void require(SegmentTerm t) {
        if (index(t) < terms.size()) return;
        terms.push_back(t);
        auto s = split(t);
        require(s.head);
        require(s.tail);
    }

    using State = std::vector<SegmentValue>;

    State initial(std::optional<long long> x = {}) const {
        State state;
        for (auto t : terms) {
            auto v = x ? weights[t.weight](*x) : t.span == Span::Whole ? 0
                                                                       : missing_score;
            if (t.empty) v = best_score(v, 0, t.minimum);
            state.push_back(v);
        }
        return state;
    }

    State merge(const State& l, const State& r) const {
        State out;
        for (auto t : terms) {
            auto s = split(t);
            auto a = l[index(s.tail)], b = r[index(s.head)];
            auto v = a == missing_score || b == missing_score ? missing_score : a + b;
            if (s.left) v = best_score(v, l[out.size()], t.minimum);
            if (s.right) v = best_score(v, r[out.size()], t.minimum);
            out.push_back(v);
        }
        return out;
    }

    SegmentValue read(const State& s) const {
        auto x = test_score(s[index(output.first)], output.lhs);
        if (!output.b) return output.a * x + output.offset;
        auto y = test_score(s[index(output.second)], output.rhs);
        return output.conjunction ? x && y : output.a * x + output.b * y + output.offset;
    }

    SegmentValue evaluate(const NumericWord& word) const {
        auto s = initial();
        for (auto x : word) s = merge(s, initial(x));
        return read(s);
    }
};

using SegmentExamples = std::map<NumericWord, SegmentValue>;

struct ObservationColumn {
    SegmentTerm term;
    SegmentTest test;
    std::vector<SegmentValue> values;
};

// Enumerate intervals directly in training. This is independent of the split
// algebra used by the generated evaluator.
inline SegmentValue observe(const NumericWord& word, const SegmentWeight& weight, SegmentTerm t) {
    SegmentValue best = t.empty ? 0 : missing_score;
    if (t.span == Span::Whole && word.empty()) return 0;
    for (std::size_t i = 0; i < word.size(); ++i) {
        if (i && (t.span == Span::Prefix || t.span == Span::Whole)) break;
        SegmentValue sum = 0;
        for (std::size_t j = i; j < word.size(); ++j) {
            auto v = weight(word[j]);
            if (v == missing_score) break;
            sum += v;
            if (j + 1 == word.size() || t.span == Span::Inside || t.span == Span::Prefix)
                best = best_score(best, sum, t.minimum);
        }
    }
    return best;
}

inline std::optional<SegmentModel> fit_segment(const SegmentExamples& samples, const std::vector<SegmentWeight>& weights,
                                               Budget& budget) {
    if (samples.empty()) return {};
    std::vector<SegmentValue> expected;
    for (const auto& [w, y] : samples) expected.push_back(y);
    bool boolean = std::all_of(expected.begin(), expected.end(), [](auto x) { return x == 0 || x == 1; });
    std::vector<ObservationColumn> columns;
    std::set<std::vector<SegmentValue>> seen;
    auto model = [&](const ObservationColumn& x, int a, const ObservationColumn& y, int b, bool both = false) {
        SegmentModel m{weights, {}, {x.term, y.term, x.test, y.test, a, b, both}};
        m.require(x.term);
        if (b) m.require(y.term);
        return m;
    };
    for (int id = 0; id < static_cast<int>(weights.size()); ++id) {
        for (auto span : {Span::Whole, Span::Prefix, Span::Suffix, Span::Inside})
            for (bool minimum : {false, true})
                for (bool empty : {false, true}) {
                    if (span == Span::Whole && (minimum || empty)) continue;
                    budget.check();
                    SegmentTerm t{id, span, minimum, empty};
                    std::vector<SegmentValue> raw;
                    for (const auto& [w, y] : samples) raw.push_back(observe(w, weights[id], t));
                    for (auto pred : {SegmentTest::Value, SegmentTest::Zero, SegmentTest::Nonnegative, SegmentTest::Nonpositive}) {
                        if (!boolean && pred != SegmentTest::Value) break;
                        ObservationColumn col{t, pred, raw};
                        for (auto& v : col.values) v = test_score(v, pred);
                        if (col.values == expected) return model(col, 1, col, 0);
                        if (seen.insert(col.values).second) columns.push_back(std::move(col));
                    }
                }
    }
    for (const auto& x : columns) {
        budget.check();
        for (const auto& y : columns) {
            if (boolean) {
                bool ok = true;
                for (std::size_t i = 0; ok && i < expected.size(); ++i) ok = (x.values[i] && y.values[i]) == expected[i];
                if (ok) return model(x, 1, y, 1, true);
            }
            if (x.test != SegmentTest::Value || y.test != SegmentTest::Value) continue;
            for (int b : {-1, 1, -2, 2}) {
                auto offset = expected.front() - x.values.front() - b * y.values.front();
                if (offset < -64 || offset > 64) continue;
                bool ok = true;
                for (std::size_t i = 0; ok && i < expected.size(); ++i) ok = x.values[i] + b * y.values[i] + offset == expected[i];
                if (ok) {
                    auto m = model(x, 1, y, b);
                    m.output.offset = static_cast<long long>(offset);
                    return m;
                }
            }
        }
    }
    return {};
}

inline NumericWord segment_word(std::string_view s) {
    NumericWord a;
    for (unsigned char c : s) a.push_back(c);
    return a;
}

inline const NumericWord& segment_word(const NumericWord& a) {
    return a;
}

} // namespace naive2dp::detail
