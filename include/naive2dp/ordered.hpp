#pragma once

#include "numeric.hpp"
#include <bit>

namespace naive2dp {

template <class F>
struct OrderedNumericProblem {
    std::string name = "ordered numeric sequence";
    long long minimum = 0, maximum = 1000000000;
    std::size_t oracle_max_length = 8;
    std::optional<std::size_t> max_length;
    std::function<F(const NumericWord&)> oracle;
    std::string custom_main;
    bool permutation_input = false;
};

enum class OrderMode { Adjacent,
                       Subsequence,
                       Endpoints };

namespace detail {

inline char order_symbol(long long a, long long b) {
    return a < b ? '<' : a == b ? '='
                                : '>';
}

inline std::string order_word(const NumericWord& a) {
    std::string word;
    for (std::size_t i = 1; i < a.size(); ++i) word += order_symbol(a[i - 1], a[i]);
    return word;
}

inline NumericWord standardize_permutation(const NumericWord& word) {
    auto values = word;
    std::sort(values.begin(), values.end());
    if (std::adjacent_find(values.begin(), values.end()) != values.end())
        throw OracleFailure("permutation query contains repeated values");
    NumericWord out;
    for (auto x : word) out.push_back(std::lower_bound(values.begin(), values.end(), x) - values.begin() + 1);
    return out;
}

// Realize a chain of comparisons, including equalities, without overflowing the value domain.
inline std::optional<NumericWord> order_representative(std::string_view word, long long lo, long long hi) {
    std::vector<std::size_t> group{0};
    std::string edges;
    for (char c : word) {
        if (c != '=') edges += c;
        group.push_back(edges.size());
    }
    std::vector<std::size_t> height(edges.size() + 1);
    for (std::size_t i = 0; i < edges.size(); ++i)
        if (edges[i] == '<') height[i + 1] = height[i] + 1;
    for (std::size_t i = edges.size(); i-- > 0;)
        if (edges[i] == '>') height[i] = std::max(height[i], height[i + 1] + 1);
    if (Integer(*std::max_element(height.begin(), height.end())) > Integer(hi) - lo) return {};
    NumericWord out;
    for (auto i : group) out.push_back((Integer(lo) + height[i]).convert_to<long long>());
    return out;
}

inline std::optional<NumericWord> permutation_representative(std::string_view word) {
    if (word.find('=') != std::string_view::npos) return {};
    if (word.size() >= static_cast<std::size_t>(std::numeric_limits<long long>::max()))
        throw Limit("permutation representative is too long");
    auto ranks = *order_representative(word, 0, static_cast<long long>(word.size()));
    std::vector<std::size_t> indices(ranks.size());
    for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
    std::stable_sort(indices.begin(), indices.end(), [&](auto i, auto j) { return ranks[i] < ranks[j]; });
    NumericWord out(ranks.size());
    for (std::size_t i = 0; i < indices.size(); ++i) out[indices[i]] = i + 1;
    return out;
}

} // namespace detail

template <class F>
struct GapRecurrence {
    std::vector<F> initial, coefficients;

    std::vector<F> terms(std::size_t n) const {
        std::vector<F> a(n, F(0));
        for (std::size_t i = 0; i < n; ++i) {
            if (i < initial.size()) a[i] = initial[i];
            else
                for (std::size_t j = 0; j < coefficients.size(); ++j) a[i] += coefficients[j] * a[i - j - 1];
        }
        return a;
    }

    bool operator==(const GapRecurrence&) const = default;
};

template <class F>
struct OrderedNumericModel {
    using Scalar = F;
    OrderMode mode = OrderMode::Adjacent;
    F empty_value = F(0);
    LinearWordModel<F> automaton;
    F singleton = F(0);
    std::array<GapRecurrence<F>, 3> gaps;

    std::size_t dimension() const {
        if (mode != OrderMode::Endpoints) return automaton.dimension();
        return gaps[0].initial.size() + gaps[1].initial.size() + gaps[2].initial.size();
    }

    std::size_t nonzeros() const {
        if (mode != OrderMode::Endpoints) return automaton.nonzeros();
        return 2 * dimension();
    }

    F evaluate(const NumericWord& word) const {
        if (word.empty()) return empty_value;
        if (mode == OrderMode::Adjacent) return automaton.evaluate(detail::order_word(word));
        if (mode == OrderMode::Endpoints) {
            std::array terms{gaps[0].terms(word.size()), gaps[1].terms(word.size()), gaps[2].terms(word.size())};
            F answer = empty_value + F(Integer(word.size())) * singleton;
            for (std::size_t j = 0; j < word.size(); ++j)
                for (std::size_t i = 0; i < j; ++i) {
                    int c = word[i] < word[j] ? 0 : word[i] == word[j] ? 1
                                                                       : 2;
                    answer += terms[c][j - i - 1];
                }
            return answer;
        }
        auto values = word;
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        auto d = dimension();
        std::vector<F> tree(detail::checked_product(values.size() + 1, d), F(0)), total(d, F(0));
        auto prefix = [&](std::size_t k) {
            std::vector<F> sum(d, F(0));
            for (; k; k -= k & -k)
                for (std::size_t j = 0; j < d; ++j) sum[j] += tree[k * d + j];
            return sum;
        };
        for (auto x : word) {
            auto k = std::lower_bound(values.begin(), values.end(), x) - values.begin();
            auto less = prefix(k), leq = prefix(k + 1);
            std::array<std::vector<F>, 3> sums{less, leq, total};
            for (std::size_t i = 0; i < d; ++i) {
                sums[1][i] -= less[i];
                sums[2][i] -= leq[i];
            }
            auto next = automaton.initial;
            for (std::size_t c = 0; c < 3; ++c) {
                auto part = sums[c] * automaton.transitions[c];
                for (std::size_t i = 0; i < d; ++i) next[i] += part[i];
            }
            for (std::size_t i = 0; i < d; ++i) total[i] += next[i];
            for (std::size_t at = k + 1; at <= values.size(); at += at & -at)
                for (std::size_t i = 0; i < d; ++i) tree[at * d + i] += next[i];
        }
        return empty_value + dot(total, automaton.final);
    }
};

namespace detail {

template <class F>
NumericProblem<F> order_numeric_problem(const OrderedNumericProblem<F>& p) {
    NumericProblem<F> q;
    q.name = p.name;
    q.minimum = p.minimum;
    q.maximum = p.maximum;
    if (p.permutation_input) {
        if (p.oracle_max_length > static_cast<std::size_t>(std::numeric_limits<long long>::max()))
            throw OracleFailure("permutation query length exceeds the integer domain");
        q.minimum = 1;
        q.maximum = std::max<long long>(1, p.oracle_max_length);
    }
    q.oracle_max_length = p.oracle_max_length;
    q.max_length = p.max_length;
    q.oracle = p.oracle;
    return q;
}

template <class F>
struct OrderedSession : NumericSession<F> {
    bool permutation_input;

    OrderedSession(const NumericProblem<F>& p, Budget& b, bool permutation)
        : NumericSession<F>(p, b)
        , permutation_input(permutation) {
    }

    F query(const NumericWord& word, bool validation = false) {
        // Normalize before caching so saved queries can be replayed directly by the oracle.
        if (permutation_input) return NumericSession<F>::query(standardize_permutation(word), validation);
        return NumericSession<F>::query(word, validation);
    }
};

// Subsequence Mobius inversion isolates the contribution of selecting every position.
template <class F>
F order_contribution(OrderedSession<F>& s, const NumericWord& word) {
    if (word.size() >= std::numeric_limits<std::size_t>::digits)
        throw Limit("ordered subsequence query exceeds the subset enumeration limit");
    F answer(0);
    bool validation = s.budget.validation_phase;
    for (std::size_t mask = 0; mask < (std::size_t(1) << word.size()); ++mask) {
        s.budget.check();
        NumericWord a;
        for (std::size_t i = 0; i < word.size(); ++i)
            if ((mask >> i) & 1) a.push_back(word[i]);
        auto value = s.query(a, validation);
        if ((word.size() - std::popcount(mask)) & 1) answer -= value;
        else answer += value;
    }
    return answer;
}

// If a selected subsequence contributes by length and endpoint relation, then all
// selections between a fixed pair are a binomial transform of that length sequence.
template <class F>
OrderedNumericModel<F> endpoint_candidate(OrderedSession<F>& s, std::size_t horizon) {
    OrderedNumericModel<F> model;
    model.mode = OrderMode::Endpoints;
    model.empty_value = s.query({});
    model.singleton = s.query({s.problem.minimum}) - model.empty_value;
    for (int c = 0; c < 3; ++c) {
        if ((s.permutation_input && c == 1) || (c != 1 && s.problem.minimum == s.problem.maximum)) continue;
        std::vector<F> own, pair, choose{F(1)};
        for (std::size_t n = 2; n <= horizon; ++n) {
            NumericWord a(n, s.problem.minimum);
            if (s.permutation_input) {
                for (std::size_t i = 0; i < n; ++i) a[i] = static_cast<long long>(i + 1);
                if (c == 2) std::swap(a.front(), a.back());
            } else if (c != 1) {
                (c == 0 ? a.back() : a.front()) = s.problem.maximum;
            }
            own.push_back(order_contribution(s, a));
            F value(0);
            for (std::size_t j = 0; j < own.size(); ++j) value += choose[j] * own[j];
            pair.push_back(value);
            choose.push_back(F(0));
            for (std::size_t j = choose.size() - 1; j > 0; --j) choose[j] += choose[j - 1];
        }
        auto coef = berlekamp_massey(pair);
        if (coef.size() * 2 >= pair.size() || coef.size() > s.budget.options.max_recurrence_order)
            throw Limit("insufficient observations for the endpoint recurrence");
        pair.resize(coef.size());
        model.gaps[c] = {std::move(pair), std::move(coef)};
    }
    return model;
}

template <class F, class Eval>
ValidationReport validate_permutations(OrderedSession<F>& s, Eval eval) {
    ValidationReport report;
    s.oracle.for_each([&](const std::string& key, const F& expected) {
        if (!report.counterexample && eval(decode_numbers(key)) != expected) report.counterexample = key;
    });
    if (report.counterexample) return report;
    auto horizon = std::min(s.problem.oracle_max_length, s.problem.max_length.value_or(s.problem.oracle_max_length));
    auto test = [&](const NumericWord& word, bool random) {
        s.budget.check();
        auto key = encode_numbers(word);
        report.heldout_cases += s.oracle.heldout(key);
        auto expected = s.query(word, true);
        if (random) ++report.random_cases;
        else ++report.exhaustive_cases;
        if (eval(word) == expected) return true;
        report.counterexample = key;
        report.reason = "permutation validation found a counterexample";
        return false;
    };
    bool complete = true;
    for (std::size_t n = 0; n <= horizon; ++n) {
        NumericWord word(n);
        for (std::size_t i = 0; i < n; ++i) word[i] = i + 1;
        do {
            if (report.exhaustive_cases >= s.budget.options.exhaustive_cases) {
                complete = false;
                break;
            }
            if (!test(word, false)) return report;
        } while (std::next_permutation(word.begin(), word.end()));
        if (!complete) break;
        report.checked_length = n;
    }
    report.complete_domain = complete && s.problem.max_length && *s.problem.max_length <= horizon;
    if (report.complete_domain) report.certificate = "exhaustive declared permutation input domain";
    std::mt19937_64 rng(s.budget.options.seed ^ 0x7065726dULL);
    for (std::size_t trial = 0; trial < s.budget.options.random_cases; ++trial) {
        auto n = trial % 3 ? rng() % (horizon + 1) : horizon;
        NumericWord word(n);
        for (std::size_t i = 0; i < n; ++i) word[i] = i + 1;
        if (trial % 8 == 1) std::reverse(word.begin(), word.end());
        else if (trial % 8 != 0) std::shuffle(word.begin(), word.end(), rng);
        if (!test(word, true)) return report;
    }
    report.passed = report.exhaustive_cases + report.random_cases > 0;
    return report;
}

template <class F, class Eval>
ValidationReport validate_ordered(OrderedSession<F>& s, Eval eval) {
    if (s.permutation_input) return validate_permutations(s, eval);
    auto report = validate_numeric(s, eval);
    if (!report.passed || report.complete_domain) return report;
    auto horizon = std::min(s.problem.oracle_max_length, s.problem.max_length.value_or(s.problem.oracle_max_length));
    std::mt19937_64 rng(s.budget.options.seed ^ 0x6f72646572ULL);
    // Ties and order-preserving changes of scale are rare in uniform full-range sampling.
    for (std::size_t trial = 0; trial < std::min<std::size_t>(64, s.budget.options.random_cases); ++trial) {
        auto n = trial % 3 ? rng() % (horizon + 1) : horizon;
        NumericWord ranks(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (trial % 8 == 0) ranks[i] = i;
            else if (trial % 8 == 1) ranks[i] = n - i - 1;
            else ranks[i] = rng() % (1 + trial % 4);
        }
        auto distinct = ranks;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        if (Integer(distinct.size()) > Integer(s.problem.maximum) - s.problem.minimum + 1) continue;
        for (int scale = 0; scale < 3; ++scale) {
            s.budget.check();
            NumericWord word;
            for (auto rank : ranks) {
                auto k = std::lower_bound(distinct.begin(), distinct.end(), rank) - distinct.begin();
                Integer value;
                if (scale == 0) value = Integer(s.problem.minimum) + k;
                else if (scale == 1) value = Integer(s.problem.maximum) - (distinct.size() - 1 - k);
                else value = Integer(s.problem.minimum) + (Integer(s.problem.maximum) - s.problem.minimum) * k / std::max<std::size_t>(1, distinct.size() - 1);
                word.push_back(value.convert_to<long long>());
            }
            auto key = encode_numbers(word);
            report.heldout_cases += s.oracle.heldout(key);
            auto expected = s.query(word, true);
            ++report.random_cases;
            if (eval(word) != expected) {
                report.passed = false;
                report.counterexample = key;
                report.reason = "order comparison validation found a counterexample";
                return report;
            }
        }
    }
    return report;
}

struct OrderMismatch : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace detail

template <class F>
LearnResult<OrderedNumericModel<F>> learn(const OrderedNumericProblem<F>& p, const Options& options = {}) {
    static_assert(is_field<F>, "Use a field scalar or OrderedNumericProblem<Integer>");
    LearnResult<OrderedNumericModel<F>> result;
    detail::Budget budget(options);
    try {
        auto numeric = detail::order_numeric_problem(p);
        detail::OrderedSession<F> session(numeric, budget, p.permutation_input);
        auto horizon = std::min(p.oracle_max_length, p.max_length.value_or(p.oracle_max_length));
        if (!horizon) throw detail::Limit("ordered learning requires an oracle for nonempty inputs");
        auto empty = session.query({});
        std::string reason;
        for (auto mode : {OrderMode::Adjacent, OrderMode::Subsequence}) {
            try {
                WordProblem<F> symbols;
                symbols.alphabet = "<=>";
                symbols.oracle_max_length = horizon - 1;
                if (p.max_length) symbols.max_length = *p.max_length - 1;
                symbols.derived_oracle = true;
                symbols.oracle = [&](std::string_view word) {
                    auto a = p.permutation_input ? detail::permutation_representative(word)
                                                 : detail::order_representative(word, p.minimum, p.maximum);
                    if (!a) return F(0);
                    return mode == OrderMode::Adjacent ? session.query(*a, budget.validation_phase)
                                                       : detail::order_contribution(session, *a);
                };
                detail::WordSession<F> observations(symbols, budget);
                detail::FieldWordLearner<F> learner(observations);
                auto finite = detail::finite_domain_model(observations);
                for (;;) {
                    OrderedNumericModel<F> model{mode, empty, finite ? *finite : learner.candidate()};
                    auto report = detail::validate_ordered(session, [&](const NumericWord& w) { return model.evaluate(w); });
                    result.validation = report;
                    if (report.passed) {
                        result.status = report.complete_domain ? Status::Certified : Status::Validated;
                        result.model = std::move(model);
                        result.message = mode == OrderMode::Adjacent ? "learned transitions on adjacent comparisons"
                                                                     : "learned subsequence comparison transitions with range aggregation";
                        budget.stats.states = result.model->dimension();
                        budget.stats.nonzeros = result.model->nonzeros();
                        detail::finish(result, budget);
                        return result;
                    }
                    if (!report.counterexample) throw detail::Limit("no ordered validation cases");
                    result.counterexamples.push_back(*report.counterexample);
                    auto word = detail::decode_numbers(*report.counterexample);
                    if (mode == OrderMode::Adjacent) {
                        auto relations = detail::order_word(word);
                        if (session.query(word) != observations.oracle(relations))
                            throw detail::OrderMismatch("adjacent comparisons do not determine the answer");
                        learner.refine(relations, model.automaton);
                    } else {
                        if (word.size() >= std::numeric_limits<std::size_t>::digits)
                            throw detail::Limit("ordered counterexample exceeds the subset enumeration limit");
                        bool refined = false;
                        for (std::size_t mask = 1; mask < (std::size_t(1) << word.size()); ++mask) {
                            NumericWord part;
                            for (std::size_t i = 0; i < word.size(); ++i)
                                if ((mask >> i) & 1) part.push_back(word[i]);
                            auto relations = detail::order_word(part);
                            auto contribution = detail::order_contribution(session, part);
                            if (model.automaton.evaluate(relations) == contribution) continue;
                            if (contribution != observations.oracle(relations))
                                throw detail::OrderMismatch("subsequence contributions need more than adjacent comparisons");
                            learner.refine(relations, model.automaton);
                            refined = true;
                            break;
                        }
                        if (!refined) throw std::logic_error("ordered counterexample has no inconsistent contribution");
                    }
                }
            } catch (const detail::OrderMismatch& e) {
                reason = e.what();
            } catch (const detail::Limit& e) {
                budget.check();
                reason = e.what();
            }
        }
        // A second fit can reveal a longer recurrence after an earlier candidate fails.
        const auto last = p.max_length && *p.max_length >= (std::size_t(1) << 29)
                              ? 0
                              : std::min<std::size_t>(horizon, 10);
        for (std::size_t depth = 5; depth <= last; depth += depth + 2 <= last ? 2 : 1) {
            try {
                auto model = detail::endpoint_candidate(session, depth);
                auto report = detail::validate_ordered(session, [&](const NumericWord& w) { return model.evaluate(w); });
                result.validation = report;
                if (report.passed) {
                    result.status = report.complete_domain ? Status::Certified : Status::Validated;
                    result.model = std::move(model);
                    result.message = "learned endpoint comparison recurrences";
                    budget.stats.states = result.model->dimension();
                    budget.stats.nonzeros = result.model->nonzeros();
                    detail::finish(result, budget);
                    return result;
                }
                if (report.counterexample) result.counterexamples.push_back(*report.counterexample);
                reason = "endpoint comparison failed validation";
            } catch (const detail::Limit&) {
                budget.check();
            }
        }
        throw detail::Limit(reason);
    } catch (const detail::Limit& e) {
        result.status = Status::NotFound;
        result.message = e.what();
    } catch (const std::exception& e) {
        result.status = Status::OracleError;
        result.message = e.what();
    }
    detail::finish(result, budget);
    return result;
}

template <class F>
ValidationReport verify(const OrderedNumericModel<F>& model, const OrderedNumericProblem<F>& p, const Options& options = {}) {
    detail::Budget budget(options);
    try {
        auto numeric = detail::order_numeric_problem(p);
        detail::OrderedSession<F> session(numeric, budget, p.permutation_input);
        return detail::validate_ordered(session, [&](const NumericWord& w) { return model.evaluate(w); });
    } catch (const std::exception& e) {
        ValidationReport report;
        report.reason = e.what();
        return report;
    }
}

inline LearnResult<OrderedNumericModel<Integer>> learn(const OrderedNumericProblem<Integer>& p, const Options& options = {}) {
    OrderedNumericProblem<Rational> q;
    q.name = p.name;
    q.minimum = p.minimum;
    q.maximum = p.maximum;
    q.oracle_max_length = p.oracle_max_length;
    q.max_length = p.max_length;
    q.permutation_input = p.permutation_input;
    q.oracle = [&](const NumericWord& w) { return Rational(p.oracle(w)); };
    auto rational = learn(q, options);
    LearnResult<OrderedNumericModel<Integer>> result;
    result.status = rational.status;
    result.validation = rational.validation;
    result.statistics = rational.statistics;
    result.seed = rational.seed;
    result.options = options;
    result.queries = std::move(rational.queries);
    result.counterexamples = std::move(rational.counterexamples);
    result.assumptions = std::move(rational.assumptions);
    result.message = rational.message;
    if (!rational) return result;
    Options remaining = options;
    remaining.time_limit -= std::chrono::milliseconds(static_cast<long long>(1000 * result.statistics.elapsed_seconds));
    detail::Budget budget(remaining);
    try {
        budget.check();
        OrderedNumericModel<Integer> model;
        model.mode = rational.model->mode;
        model.empty_value = *detail::to_integer(rational.model->empty_value);
        if (model.mode == OrderMode::Endpoints) {
            model.singleton = *detail::to_integer(rational.model->singleton);
            for (std::size_t c = 0; c < model.gaps.size(); ++c) {
                auto convert = [](const auto& a) {
                    std::vector<Integer> out;
                    for (const auto& x : a) {
                        auto value = detail::to_integer(x);
                        if (!value) throw detail::Limit("endpoint recurrence has a nonintegral coefficient");
                        out.push_back(std::move(*value));
                    }
                    return out;
                };
                model.gaps[c] = {convert(rational.model->gaps[c].initial), convert(rational.model->gaps[c].coefficients)};
            }
        } else {
            auto converted = detail::integral_realization<Rational, Integer>(rational.model->automaton, budget, detail::to_integer);
            if (!converted.model) throw detail::Limit("ordered model has no integral realization within the observed basis");
            model.automaton = std::move(*converted.model);
        }
        result.model = std::move(model);
        result.statistics.states = result.model->dimension();
        result.statistics.nonzeros = result.model->nonzeros();
        result.message += "; exact integer realization";
    } catch (const detail::Limit& e) {
        result.status = Status::NotFound;
        result.message = e.what();
    } catch (const std::exception& e) {
        result.status = Status::OracleError;
        result.message = e.what();
    }
    result.statistics.elapsed_seconds += budget.elapsed();
    result.statistics.accounted_bytes += budget.stats.accounted_bytes;
    return result;
}

} // namespace naive2dp
