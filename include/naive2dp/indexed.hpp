#pragma once

#include "numeric.hpp"

namespace naive2dp {

template <class F>
struct IndexedWordProblem {
    std::string name = "indexed word", alphabet;
    std::function<F(std::string_view, std::size_t)> oracle;
    std::function<std::size_t(std::string_view)> support_bound;
    std::size_t oracle_max_length = 8, max_support = 4096;
    std::optional<std::size_t> max_length, dimension_bound;
    std::string custom_main;
};

template <class F>
struct IndexedWordModel {
    using Scalar = F;
    LinearWordModel<Polynomial<F>> linear;

    std::size_t dimension() const {
        return linear.dimension();
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& a : linear.transitions) {
            for (const auto& p : a.data) {
                n += p.size();
            }
        }
        return n;
    }

    F evaluate(std::string_view word, std::size_t k) const {
        auto state = linear.initial;
        for (char c : word) {
            std::vector<Polynomial<F>> next(state.size());
            const auto& a = linear.transitions[linear.symbol(c)];
            for (std::size_t i = 0; i < state.size(); ++i) {
                for (std::size_t j = 0; j < state.size(); ++j) {
                    next[j] += multiply_truncated(state[i], a(i, j), k);
                }
            }
            state = std::move(next);
        }
        Polynomial<F> result;
        for (std::size_t i = 0; i < state.size(); ++i) {
            result += multiply_truncated(state[i], linear.final[i], k);
        }
        return result[k];
    }
};

template <class F>
LearnResult<IndexedWordModel<F>> learn(const IndexedWordProblem<F>& p, const Options& options = {}) {
    static_assert(is_field<F>,
                  "indexed inference requires a field; integer oracles are promoted by the umbrella API");
    using Q = RationalFunction<F>;
    using R = Polynomial<F>;
    LearnResult<IndexedWordModel<F>> result;
    detail::Budget budget(options);
    try {
        if (!p.oracle || !p.support_bound) {
            throw detail::OracleFailure("indexed oracle requires a support bound");
        }
        detail::Oracle<F> scalar_oracle(budget, [&](std::string_view key) {
            auto split = key.find('|');
            auto index = static_cast<std::size_t>(std::stoull(std::string(key.substr(0, split))));
            return p.oracle(key.substr(split + 1), index);
        });
        WordProblem<Q> word;
        word.alphabet = p.alphabet;
        word.oracle_max_length = p.oracle_max_length;
        word.max_length = p.max_length;
        word.dimension_bound = p.dimension_bound;
        word.derived_oracle = true;
        word.oracle = [&](std::string_view w) {
            auto bound = p.support_bound(w);
            if (bound > p.max_support) {
                throw detail::Limit("generating-function support budget exhausted");
            }
            budget.memory(detail::checked_product(bound + 1, sizeof(F) * 4));
            std::vector<F> coefficients(bound + 1);
            for (std::size_t i = 0; i <= bound; ++i) {
                budget.check();
                coefficients[i] =
                    scalar_oracle(std::to_string(i) + "|" + std::string(w), budget.validation_phase);
            }
            return Q(R(std::move(coefficients)));
        };
        detail::WordSession<Q> session(word, budget);
        detail::FieldWordLearner<Q> learner(session);
        for (;;) {
            auto candidate = learner.candidate();
            auto report = detail::validate_words(
                session, [&](std::string_view w) { return candidate.evaluate(w); }, candidate.dimension());
            if (report.passed) {
                auto integral = detail::integral_realization<Q, R>(
                    candidate, budget, [](const Q& q) { return detail::to_polynomial(q); });
                if (integral.model) {
                    result.model = IndexedWordModel<F>{std::move(*integral.model)};
                    result.validation = std::move(report);
                    result.status =
                        result.validation.certificate.empty() ? Status::Validated : Status::Certified;
                    break;
                }
                report.counterexample = integral.counterexample;
                session.oracle(*report.counterexample);
            }
            result.validation = report;
            if (!report.counterexample) {
                throw detail::Limit("no indexed validation cases");
            }
            result.counterexamples.push_back(*report.counterexample);
            learner.refine(*report.counterexample, candidate);
        }
        result.assumptions.push_back("support_bound bounds the entire output polynomial for every input");
        if (p.dimension_bound) {
            result.assumptions.push_back("generating-function Hankel dimension <= " +
                                         std::to_string(*p.dimension_bound));
        }
        result.message = "polynomial realization over the generating-function variable";
        budget.stats.states = result.model->dimension();
        budget.stats.nonzeros = result.model->nonzeros();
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
ValidationReport verify(const IndexedWordModel<F>& m, const IndexedWordProblem<F>& p,
                        const Options& options = {}) {
    detail::Budget budget(options);
    ValidationReport report;
    try {
        WordProblem<RationalFunction<F>> word;
        word.alphabet = p.alphabet;
        word.max_length = p.max_length;
        word.oracle_max_length = p.oracle_max_length;
        word.oracle = [&](std::string_view w) {
            auto bound = p.support_bound(w);
            if (bound > p.max_support) {
                throw detail::Limit("support budget exhausted");
            }
            std::vector<F> c(bound + 1);
            for (std::size_t i = 0; i <= bound; ++i) {
                c[i] = p.oracle(w, i);
            }
            return RationalFunction<F>(Polynomial<F>(std::move(c)));
        };
        detail::WordSession<RationalFunction<F>> session(word, budget);
        return detail::validate_words(
            session, [&](std::string_view w) { return RationalFunction<F>(m.linear.evaluate(w)); },
            m.dimension());
    } catch (const std::exception& e) {
        report.reason = e.what();
        return report;
    }
}

enum class IndexedKernel { Shift,
                           OnePlusShift,
                           Geometric,
                           WeightedChoice };

template <class F>
struct IndexedNumericProblem {
    std::string name = "indexed numeric sequence";
    std::function<F(const NumericWord&, std::size_t)> oracle;
    long long minimum = 0, maximum = 1000000000, oracle_max_value = 8;
    std::size_t oracle_max_length = 6, oracle_max_index = 32;
    std::string custom_main;
    std::size_t min_length = 0, min_index = 0;
    // 長さごとに、愚直解に渡せる要素の上限と添字の上限を指定する。
    std::vector<std::pair<long long, std::size_t>> oracle_limits;
};

template <class F>
struct IndexedNumericModel {
    using Scalar = F;
    IndexedKernel kernel = IndexedKernel::OnePlusShift;

    std::size_t dimension() const {
        return 1;
    }

    std::size_t nonzeros() const {
        return 2;
    }

    F evaluate(const NumericWord& word, std::size_t k) const {
        if (kernel == IndexedKernel::Shift) {
            std::size_t sum = 0;
            for (auto x : word) {
                if (x < 0) {
                    throw std::invalid_argument("negative generating-function shift");
                }
                if (static_cast<unsigned long long>(x) > k - sum) {
                    return F(0);
                }
                sum += static_cast<std::size_t>(x);
            }
            return F(sum == k ? 1 : 0);
        }
        if (kernel == IndexedKernel::WeightedChoice && k > word.size()) {
            return F(0);
        }
        if (kernel == IndexedKernel::OnePlusShift || kernel == IndexedKernel::Geometric) {
            std::size_t degree = 0;
            for (auto x : word) {
                if (x < 0) {
                    throw std::invalid_argument("negative generating-function shift");
                }
                if (static_cast<unsigned long long>(x) > k - degree) {
                    degree = k;
                    break;
                }
                degree += static_cast<std::size_t>(x);
            }
            if (k > degree) {
                return F(0);
            }
        }
        if constexpr (requires { F::modulus; }) {
            if constexpr (F::modulus == 998244353) {
                if (kernel == IndexedKernel::WeightedChoice && word.size() > 128 && k > 64) {
                    std::vector<Polynomial<F>> factors;
                    factors.reserve(word.size());
                    for (auto x : word) {
                        factors.emplace_back(std::vector<F>{F(1), F(x)});
                    }
                    return product_truncated(factors, k)[k];
                }
            }
        }
        std::vector<F> dp(k + 1, F(0));
        dp[0] = F(1);
        for (auto x : word) {
            if (x < 0) {
                throw std::invalid_argument("negative generating-function shift");
            }
            std::vector<F> next(k + 1, F(0));
            if (kernel == IndexedKernel::Geometric) {
                F sum(0);
                for (std::size_t i = 0; i <= k; ++i) {
                    sum += dp[i];
                    if (static_cast<unsigned long long>(x) < i) {
                        sum -= dp[i - static_cast<std::size_t>(x) - 1];
                    }
                    next[i] = sum;
                }
            } else {
                for (std::size_t i = 0; i <= k; ++i) {
                    if (kernel == IndexedKernel::WeightedChoice) {
                        next[i] += dp[i];
                        if (i < k) {
                            next[i + 1] += dp[i] * F(x);
                        }
                    } else {
                        if (kernel == IndexedKernel::OnePlusShift) {
                            next[i] += dp[i];
                        }
                        if (static_cast<unsigned long long>(x) <= k - i) {
                            next[i + static_cast<std::size_t>(x)] += dp[i];
                        }
                    }
                }
            }
            dp = std::move(next);
        }
        return dp[k];
    }
};

template <class F>
LearnResult<IndexedNumericModel<F>> learn(const IndexedNumericProblem<F>& p, const Options& options = {}) {
    LearnResult<IndexedNumericModel<F>> result;
    detail::Budget budget(options);
    try {
        if (!p.oracle || p.minimum < 0 || p.minimum > p.maximum || p.oracle_max_value < p.minimum || p.min_length > p.oracle_max_length || p.min_index > p.oracle_max_index) {
            throw detail::OracleFailure("invalid indexed numeric specification");
        }
        if (!p.oracle_limits.empty() && p.oracle_limits.size() != p.oracle_max_length + 1) {
            throw detail::OracleFailure("missing indexed limits");
        }
        auto limits = [&](std::size_t n) {
            auto value = std::min(p.maximum, p.oracle_max_value);
            auto index = p.oracle_max_index;
            if (!p.oracle_limits.empty()) {
                value = std::min(value, p.oracle_limits[n].first);
                index = std::min(index, p.oracle_limits[n].second);
            }
            if ((n && value < p.minimum) || index < p.min_index) {
                throw detail::OracleFailure("empty indexed range");
            }
            return std::pair{value, index};
        };
        detail::Oracle<F> oracle(budget, [&](std::string_view key) {
            std::istringstream in{std::string(key)};
            std::size_t k;
            in >> k;
            NumericWord w;
            long long x;
            while (in >> x) {
                w.push_back(x);
            }
            return p.oracle(w, k);
        });
        for (auto kernel : {IndexedKernel::Shift, IndexedKernel::OnePlusShift, IndexedKernel::Geometric,
                            IndexedKernel::WeightedChoice}) {
            IndexedNumericModel<F> model{kernel};
            ValidationReport report;
            bool okay = true;
            auto test = [&](const NumericWord& w, bool random) {
                auto end = limits(w.size()).second;
                for (std::size_t k = p.min_index; k <= end; ++k) {
                    auto key = std::to_string(k) + " " + detail::encode_numbers(w);
                    bool fresh = oracle.heldout(key);
                    auto expected = oracle(key, true);
                    report.heldout_cases += fresh;
                    if (random) {
                        ++report.random_cases;
                    } else {
                        ++report.exhaustive_cases;
                    }
                    if (model.evaluate(w, k) != expected) {
                        report.counterexample = key;
                        okay = false;
                        break;
                    }
                }
            };
            if (!p.min_length) test({}, false);
            if (p.min_length <= 1 && p.oracle_max_length >= 1) {
                auto upper = limits(1).first;
                std::vector<long long> probes{p.minimum, upper};
                for (long long x : {0LL, 1LL, 2LL}) {
                    if (p.minimum <= x && x <= upper) {
                        probes.push_back(x);
                    }
                }
                for (auto x : probes) {
                    if (!okay) {
                        break;
                    }
                    test({x}, false);
                }
            }
            std::mt19937_64 rng(options.seed ^ 0x91d3eULL);
            for (std::size_t t = 0; t < options.random_cases && okay; ++t) {
                NumericWord w(t % 3 == 0 ? p.oracle_max_length : p.min_length + rng() % (p.oracle_max_length - p.min_length + 1));
                std::uniform_int_distribution<long long> weight(p.minimum, w.empty() ? p.minimum : limits(w.size()).first);
                for (auto& x : w) {
                    x = weight(rng);
                }
                test(w, true);
            }
            if (okay && report.exhaustive_cases + report.random_cases > 0) {
                report.passed = true;
                result.status = Status::Validated;
                result.model = model;
                result.validation = std::move(report);
                break;
            }
            if (report.counterexample) {
                result.counterexamples.push_back(*report.counterexample);
            }
            result.validation = report;
        }
        if (result) {
            result.message =
                "validated generating-function kernel; index and weight extrapolation are empirical";
            budget.stats.states = 1;
            budget.stats.nonzeros = result.model->nonzeros();
        } else {
            result.message = "no shift, choice, or interval-sum kernel matched within the declared family";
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
ValidationReport verify(const IndexedNumericModel<F>& m, const IndexedNumericProblem<F>& p,
                        const Options& options = {}) {
    auto copy = p;
    auto r = learn(copy, options);
    if (r && r.model->kernel == m.kernel) {
        return r.validation;
    }
    ValidationReport v;
    v.reason = "independent indexed kernel validation did not reproduce the model";
    return v;
}

} // namespace naive2dp
