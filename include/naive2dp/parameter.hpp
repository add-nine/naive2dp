#pragma once

#include "integral.hpp"

namespace naive2dp {

template <class F>
struct ParametricWordProblem {
    std::string name = "parametric word", alphabet;
    long long minimum = 0, maximum = 1000000000;
    std::function<F(std::string_view, long long)> oracle;
    std::size_t oracle_max_length = 8;
    std::optional<std::size_t> max_length;
    std::string custom_main;
};

template <class F>
struct ParametricWordModel {
    using Scalar = F;
    static constexpr bool parameter_marker = true;
    long long minimum = 0, maximum = 0;
    LinearWordModel<Polynomial<F>> linear;
    std::map<long long, LinearWordModel<F>> specializations;

    std::size_t dimension() const {
        if (specializations.empty()) {
            return linear.dimension();
        }
        std::size_t n = 0;
        for (const auto& [x, m] : specializations) {
            (void)x;
            n += m.dimension();
        }
        return n;
    }

    std::size_t nonzeros() const {
        if (specializations.empty()) {
            std::size_t n = 0;
            for (const auto& a : linear.transitions) {
                for (const auto& p : a.data) {
                    n += p.size();
                }
            }
            return n;
        }
        std::size_t n = 0;
        for (const auto& [x, m] : specializations) {
            (void)x;
            n += m.nonzeros();
        }
        return n;
    }

    F evaluate(std::string_view word, long long parameter) const {
        if (parameter < minimum || parameter > maximum) {
            throw std::out_of_range("parameter outside declared domain");
        }
        if (!specializations.empty()) {
            return specializations.at(parameter).evaluate(word);
        }
        F x(parameter);
        std::vector<F> state;
        for (const auto& p : linear.initial) {
            state.push_back(p.evaluate(x));
        }
        for (char c : word) {
            const auto& a = linear.transitions[linear.symbol(c)];
            Matrix<F> evaluated(a.rows, a.cols);
            for (std::size_t i = 0; i < a.data.size(); ++i) {
                evaluated.data[i] = a.data[i].evaluate(x);
            }
            state = state * evaluated;
        }
        std::vector<F> final;
        for (const auto& p : linear.final) {
            final.push_back(p.evaluate(x));
        }
        return dot(state, final);
    }
};

namespace detail {

template <class F>
Polynomial<F> interpolate_consecutive(const std::vector<F>& values, long long base) {
    auto differences = values;
    Polynomial<F> result, basis(1);
    for (std::size_t k = 0; k < values.size(); ++k) {
        result += basis * Polynomial<F>(differences[0]);
        for (std::size_t i = 0; i + 1 < differences.size(); ++i) {
            differences[i] = differences[i + 1] - differences[i];
        }
        differences.pop_back();
        if (k + 1 < values.size()) {
            basis *= Polynomial<F>(std::vector<F>{-F(base + static_cast<long long>(k)), F(1)});
            for (auto& x : basis.coefficients) {
                x /= F(static_cast<long long>(k + 1));
            }
        }
    }
    return result;
}

} // namespace detail

template <class F>
LearnResult<ParametricWordModel<F>> learn(const ParametricWordProblem<F>& p, const Options& options = {}) {
    static_assert(is_field<F>,
                  "parametric learning requires a field; integer oracles are promoted by the umbrella API");
    LearnResult<ParametricWordModel<F>> result;
    detail::Budget budget(options);
    try {
        if (!p.oracle || p.alphabet.empty() || p.minimum > p.maximum) {
            throw detail::OracleFailure("invalid parameter specification");
        }
        ParametricWordModel<F> model;
        model.minimum = p.minimum;
        model.maximum = p.maximum;
        if (Integer(p.maximum) - p.minimum < 32) {
            bool certified = true;
            for (long long value = p.minimum;; ++value) {
                budget.check();
                WordProblem<F> word;
                word.alphabet = p.alphabet;
                word.oracle_max_length = p.oracle_max_length;
                word.max_length = p.max_length;
                word.oracle = [&](std::string_view w) { return p.oracle(w, value); };
                auto remaining = options;
                remaining.time_limit -=
                    std::chrono::milliseconds(static_cast<long long>(budget.elapsed() * 1000));
                remaining.memory_limit -= std::min(remaining.memory_limit, budget.stats.accounted_bytes);
                auto r = learn(word, remaining);
                budget.stats.oracle_calls += r.statistics.oracle_calls;
                budget.stats.cache_hits += r.statistics.cache_hits;
                budget.stats.oracle_seconds += r.statistics.oracle_seconds;
                budget.retain(r.statistics.accounted_bytes);
                for (auto& q : r.queries) {
                    q.input = std::to_string(value) + "|" + q.input;
                    budget.queries.push_back(std::move(q));
                }
                if (!r) {
                    result.status = r.status;
                    result.message = "parameter " + std::to_string(value) + ": " + r.message;
                    detail::finish(result, budget);
                    return result;
                }
                certified &= r.status == Status::Certified;
                result.validation.exhaustive_cases += r.validation.exhaustive_cases;
                result.validation.random_cases += r.validation.random_cases;
                result.validation.heldout_cases += r.validation.heldout_cases;
                model.specializations.emplace(value, std::move(*r.model));
                if (value == p.maximum) {
                    break;
                }
            }
            result.model = std::move(model);
            result.status = certified ? Status::Certified : Status::Validated;
            result.validation.passed = true;
            result.validation.complete_domain = certified;
            if (certified) {
                result.validation.certificate = "every declared parameter and word exhausted";
            }
        } else {
            detail::Oracle<F> raw(budget, [&](std::string_view key) {
                auto split = key.find('|');
                auto value = std::stoll(std::string(key.substr(0, split)));
                return p.oracle(key.substr(split + 1), value);
            });
            auto query = [&](std::string_view w, long long value, bool validation = false) {
                return raw(std::to_string(value) + "|" + std::string(w), validation);
            };
            for (std::size_t guess = 0; guess <= options.max_degree; ++guess) {
                budget.check();
                using Q = RationalFunction<F>;
                WordProblem<Q> word;
                word.alphabet = p.alphabet;
                word.oracle_max_length = p.oracle_max_length;
                word.max_length = p.max_length;
                word.derived_oracle = true;
                word.oracle = [&](std::string_view w) {
                    auto degree = detail::checked_product(guess, w.size() + 2);
                    if (Integer(p.minimum) + degree > p.maximum) {
                        throw detail::Limit("parameter interpolation grid exceeds the declared domain");
                    }
                    if constexpr (requires { F::modulus; }) {
                        if (degree >= F::modulus) {
                            throw detail::Limit("parameter interpolation grid aliases in the field");
                        }
                    }
                    std::vector<F> samples;
                    for (std::size_t i = 0; i <= degree; ++i) {
                        samples.push_back(
                            query(w, p.minimum + static_cast<long long>(i), budget.validation_phase));
                    }
                    return Q(detail::interpolate_consecutive(samples, p.minimum));
                };
                detail::WordSession<Q> session(word, budget);
                detail::FieldWordLearner<Q> learner(session);
                std::optional<LinearWordModel<Polynomial<F>>> polynomial;
                // A wrong degree guess gets a bounded share of the remaining budget.
                auto start = budget.elapsed(),
                     share = std::max(0.02, (options.time_limit.count() / 1000.0 - start) /
                                                (options.max_degree - guess + 1));
                for (;;) {
                    if (budget.elapsed() - start > share) {
                        break;
                    }
                    auto candidate = learner.candidate();
                    auto report = detail::validate_words(
                        session, [&](std::string_view w) { return candidate.evaluate(w); },
                        candidate.dimension());
                    if (report.passed) {
                        auto converted = detail::integral_realization<Q, Polynomial<F>>(
                            candidate, budget, [](const Q& value) { return detail::to_polynomial(value); });
                        if (converted.model) {
                            polynomial = std::move(converted.model);
                            break;
                        }
                        report.counterexample = converted.counterexample;
                        session.oracle(*report.counterexample);
                    }
                    if (!report.counterexample) {
                        break;
                    }
                    learner.refine(*report.counterexample, candidate);
                }
                if (!polynomial) {
                    continue;
                }
                model.linear = std::move(*polynomial);
                ValidationReport validation;
                bool okay = true;
                std::mt19937_64 rng(options.seed ^ 0x9a4aULL);
                std::uniform_int_distribution<long long> parameter(p.minimum, p.maximum);
                std::vector<long long> probes{p.minimum, p.maximum, parameter(rng), parameter(rng)};
                for (auto value : probes) {
                    WordProblem<F> actual;
                    actual.alphabet = p.alphabet;
                    actual.oracle_max_length = p.oracle_max_length;
                    actual.max_length = p.max_length;
                    actual.derived_oracle = true;
                    actual.oracle = [&](std::string_view w) {
                        return query(w, value, budget.validation_phase);
                    };
                    detail::WordSession<F> validation_session(actual, budget);
                    auto report = detail::validate_words(
                        validation_session, [&](std::string_view w) { return model.evaluate(w, value); },
                        model.linear.dimension());
                    validation.exhaustive_cases += report.exhaustive_cases;
                    validation.random_cases += report.random_cases;
                    validation.heldout_cases += report.heldout_cases;
                    if (!report.passed) {
                        okay = false;
                        if (report.counterexample) {
                            result.counterexamples.push_back(std::to_string(value) + "|" +
                                                             *report.counterexample);
                        }
                        break;
                    }
                }
                if (okay) {
                    raw.for_each([&](const std::string& key, const F& answer) {
                        auto split = key.find('|');
                        auto parameter = std::stoll(key.substr(0, split));
                        if (model.evaluate(std::string_view(key).substr(split + 1), parameter) != answer) {
                            okay = false;
                            result.counterexamples.push_back(key);
                        }
                    });
                }
                if (okay) {
                    validation.passed = true;
                    result.validation = std::move(validation);
                    result.model = std::move(model);
                    result.status = Status::Validated;
                    result.assumptions.push_back(
                        "parameter dependence was searched as polynomial transition rules, degree guess " +
                        std::to_string(guess));
                    break;
                }
            }
        }
        if (result) {
            result.message = "full parameter domain emitted without runtime learning";
            budget.stats.states = result.model->dimension();
            budget.stats.nonzeros = result.model->nonzeros();
        } else {
            result.message = "no parameter rule passed independent validation";
        }
    } catch (const detail::Limit& e) {
        result.status = Status::NotFound;
        result.message = e.what();
        result.model.reset();
    } catch (const std::exception& e) {
        result.status = Status::OracleError;
        result.message = e.what();
        result.model.reset();
    }
    detail::finish(result, budget);
    return result;
}

template <class F>
ValidationReport verify(const ParametricWordModel<F>& m, const ParametricWordProblem<F>& p,
                        const Options& options = {}) {
    detail::Budget budget(options);
    ValidationReport total;
    try {
        std::mt19937_64 rng(options.seed);
        std::vector<long long> probes{p.minimum, p.maximum};
        for (std::size_t i = 0; i < 8; ++i) {
            probes.push_back(std::uniform_int_distribution<long long>(p.minimum, p.maximum)(rng));
        }
        for (auto value : probes) {
            WordProblem<F> word;
            word.alphabet = p.alphabet;
            word.oracle_max_length = p.oracle_max_length;
            word.max_length = p.max_length;
            word.oracle = [&](std::string_view w) { return p.oracle(w, value); };
            detail::WordSession<F> session(word, budget);
            auto report = detail::validate_words(
                session, [&](std::string_view w) { return m.evaluate(w, value); },
                m.specializations.empty() ? m.linear.dimension() : m.specializations.at(value).dimension());
            total.exhaustive_cases += report.exhaustive_cases;
            total.random_cases += report.random_cases;
            total.heldout_cases += report.heldout_cases;
            if (!report.passed) {
                return report;
            }
        }
        total.passed = true;
    } catch (const std::exception& e) {
        total.reason = e.what();
    }
    return total;
}

} // namespace naive2dp
