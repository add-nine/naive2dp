#pragma once

#include "integral.hpp"

namespace naive2dp {

using NumericWord = std::vector<long long>;

template <class F>
struct NumericProblem {
    std::string name = "numeric sequence";
    long long minimum = 0, maximum = 1000000000;
    std::size_t oracle_max_length = 8;
    std::optional<std::size_t> max_length;
    std::function<F(const NumericWord&)> oracle;
    std::string custom_main;
    std::optional<std::uint64_t> output_modulus;
    bool runtime_modulus = false;
};

template <class F>
struct NumericModel {
    using Scalar = F;
    std::vector<F> initial, final;
    std::vector<Matrix<F>> coefficients;
    bool binomial_basis = false;
    long long base = 0;

    std::size_t dimension() const {
        return initial.size();
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& a : coefficients) {
            for (const auto& x : a.data) {
                n += x != F(0);
            }
        }
        return n;
    }

    Matrix<F> transition(long long x) const {
        auto r = dimension();
        Matrix<F> out(r, r);
        F weight(1);
        Integer choose = 1;
        for (std::size_t k = 0; k < coefficients.size(); ++k) {
            if (binomial_basis) {
                if (k) {
                    choose = choose * (Integer(x) - base - static_cast<long long>(k) + 1) / k;
                }
                if constexpr (std::is_same_v<F, Integer> || std::is_same_v<F, Rational>) {
                    weight = F(choose);
                } else {
                    weight = F(choose);
                }
            }
            for (std::size_t i = 0; i < out.data.size(); ++i) {
                out.data[i] += weight * coefficients[k].data[i];
            }
            if (!binomial_basis) {
                weight *= F(x);
            }
        }
        return out;
    }

    F evaluate(const NumericWord& word) const {
        auto state = initial;
        for (auto x : word) {
            state = state * transition(x);
        }
        return dot(state, final);
    }
};

namespace detail {

inline std::string encode_numbers(const NumericWord& w) {
    std::ostringstream o;
    for (auto x : w) {
        o << x << ' ';
    }
    return o.str();
}

inline NumericWord decode_numbers(std::string_view text) {
    std::istringstream in{std::string(text)};
    NumericWord w;
    long long x;
    while (in >> x) {
        w.push_back(x);
    }
    return w;
}

inline NumericWord concat(const NumericWord& a, const NumericWord& b) {
    auto c = a;
    c.insert(c.end(), b.begin(), b.end());
    return c;
}

inline NumericWord append(const NumericWord& a, long long x, const NumericWord& b = {}) {
    auto c = a;
    c.push_back(x);
    c.insert(c.end(), b.begin(), b.end());
    return c;
}

template <class F>
struct NumericSession {
    const NumericProblem<F>& problem;
    Budget& budget;
    Oracle<F> oracle;

    NumericSession(const NumericProblem<F>& p, Budget& b)
        : problem(p)
        , budget(b)
        , oracle(b, [&p](std::string_view text) {
            auto w = decode_numbers(text);
            if (w.size() > p.oracle_max_length || (p.max_length && w.size() > *p.max_length)) {
                throw Limit("numeric query exceeds oracle size limit");
            }
            for (auto x : w) {
                if (x < p.minimum || x > p.maximum) {
                    throw OracleFailure("numeric query outside declared range");
                }
            }
            return p.oracle(w);
        }) {
        if (!p.oracle || p.minimum > p.maximum) {
            throw OracleFailure("invalid numeric problem specification");
        }
    }

    F query(const NumericWord& w, bool validation = false) {
        return oracle(encode_numbers(w), validation);
    }
};

template <class F, class Eval>
ValidationReport validate_numeric(NumericSession<F>& s, Eval eval) {
    ValidationReport report;
    auto& p = s.problem;
    auto& b = s.budget;
    s.oracle.for_each([&](const std::string& key, const F& value) {
        if (!report.counterexample && eval(decode_numbers(key)) != value) {
            report.counterexample = key;
        }
    });
    if (report.counterexample) {
        return report;
    }
    auto test = [&](const NumericWord& w, bool random) {
        auto key = encode_numbers(w);
        bool h = s.oracle.heldout(key);
        auto value = s.query(w, true);
        report.heldout_cases += h;
        if (random) {
            ++report.random_cases;
        } else {
            ++report.exhaustive_cases;
        }
        if (eval(w) != value) {
            report.counterexample = key;
            return false;
        }
        return true;
    };
    std::vector<long long> alphabet{p.minimum, p.maximum};
    for (long long x : {0LL, 1LL, -1LL, 2LL}) {
        if (p.minimum <= x && x <= p.maximum) {
            alphabet.push_back(x);
        }
    }
    bool full_alphabet = Integer(p.maximum) - p.minimum < 16;
    if (full_alphabet) {
        alphabet.clear();
        for (long long x = p.minimum;; ++x) {
            alphabet.push_back(x);
            if (x == p.maximum) {
                break;
            }
        }
    }
    std::sort(alphabet.begin(), alphabet.end());
    alphabet.erase(std::unique(alphabet.begin(), alphabet.end()), alphabet.end());
    auto horizon = std::min(p.oracle_max_length, p.max_length.value_or(p.oracle_max_length));
    bool complete = true;
    for (std::size_t n = 0; n <= horizon; ++n) {
        NumericWord w(n);
        bool depth_complete = true;
        std::function<void(std::size_t)> visit = [&](std::size_t i) {
            if (!depth_complete || report.counterexample) {
                return;
            }
            if (i == n) {
                if (report.exhaustive_cases >= b.options.exhaustive_cases) {
                    depth_complete = false;
                    return;
                }
                test(w, false);
                return;
            }
            for (auto x : alphabet) {
                w[i] = x;
                visit(i + 1);
                if (!depth_complete || report.counterexample) {
                    break;
                }
            }
        };
        visit(0);
        if (report.counterexample) {
            return report;
        }
        if (!depth_complete) {
            complete = false;
            break;
        }
        report.checked_length = n;
    }
    report.complete_domain = complete && full_alphabet && p.max_length && *p.max_length <= horizon;
    if (report.complete_domain) {
        report.certificate = "exhaustive declared numeric input domain";
    }
    std::mt19937_64 rng(b.options.seed ^ 0xbadc0ffeeULL);
    std::uniform_int_distribution<long long> weight(p.minimum, p.maximum);
    for (std::size_t t = 0; t < b.options.random_cases; ++t) {
        NumericWord w(t % 3 == 0 ? horizon : rng() % (horizon + 1));
        for (auto& x : w) {
            x = weight(rng);
        }
        if (!test(w, true)) {
            return report;
        }
    }
    report.passed = report.exhaustive_cases + report.random_cases > 0;
    return report;
}

template <class F>
class NumericLearner {
    NumericSession<F>& ctx;
    std::vector<NumericWord> prefixes, suffixes;
    Matrix<F> basis_inv;
    std::size_t degree = 0;

  public:
    explicit NumericLearner(NumericSession<F>& s)
        : ctx(s) {
    }

    NumericModel<F> candidate() {
        auto r = prefixes.size();
        NumericModel<F> m;
        ctx.budget.memory(checked_product(r * r, sizeof(F) * (degree + 10)));
        NumericWord empty;
        std::vector<F> first;
        for (const auto& e : suffixes) {
            first.push_back(ctx.query(e));
        }
        m.initial = first * basis_inv;
        for (const auto& p : prefixes) {
            m.final.push_back(ctx.query(p));
        }
        long long base = (ctx.problem.minimum <= 0 && ctx.problem.maximum >= static_cast<long long>(degree))
                             ? 0
                             : ctx.problem.minimum;
        if (Integer(base) + degree > ctx.problem.maximum) {
            throw Limit("polynomial degree exceeds the finite numeric domain");
        }
        Matrix<F> vandermonde(degree + 1, degree + 1);
        std::vector<Matrix<F>> samples;
        for (std::size_t t = 0; t <= degree; ++t) {
            long long x = base + static_cast<long long>(t);
            F power(1);
            for (std::size_t d = 0; d <= degree; ++d) {
                vandermonde(t, d) = power;
                power *= F(x);
            }
            Matrix<F> shifted(r, r);
            for (std::size_t i = 0; i < r; ++i) {
                for (std::size_t j = 0; j < r; ++j) {
                    shifted(i, j) = ctx.query(append(prefixes[i], x, suffixes[j]));
                }
            }
            samples.push_back(shifted * basis_inv);
        }
        auto weights = inverse(vandermonde);
        m.coefficients.assign(degree + 1, Matrix<F>(r, r));
        for (std::size_t d = 0; d <= degree; ++d) {
            for (std::size_t t = 0; t <= degree; ++t) {
                for (std::size_t i = 0; i < r * r; ++i) {
                    m.coefficients[d].data[i] += weights(d, t) * samples[t].data[i];
                }
            }
        }
        return m;
    }

    void add(const NumericWord& p, const NumericWord& e) {
        auto r = prefixes.size();
        if (r >= ctx.budget.options.max_states) {
            throw Limit("numeric state budget exhausted");
        }
        std::vector<F> column, row;
        for (const auto& q : prefixes) {
            column.push_back(ctx.query(concat(q, e)));
        }
        for (const auto& q : suffixes) {
            row.push_back(ctx.query(concat(p, q)));
        }
        basis_inv = extend_inverse(basis_inv, column, row, ctx.query(concat(p, e)));
        prefixes.push_back(p);
        suffixes.push_back(e);
        ctx.budget.retain((2 * r + 1) * sizeof(F) + (p.size() + e.size()) * sizeof(long long) + 64);
        ++ctx.budget.stats.refinements;
    }

    void refine(const NumericWord& w, const NumericModel<F>& m) {
        if (prefixes.empty()) {
            auto k = w.size() / 2;
            add(NumericWord(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(k)),
                NumericWord(w.begin() + static_cast<std::ptrdiff_t>(k), w.end()));
            return;
        }
        NumericWord prefix;
        auto state = m.initial;
        for (auto x : w) {
            auto next = state * m.transition(x);
            for (const auto& suffix : suffixes) {
                std::vector<F> column;
                for (const auto& p : prefixes) {
                    column.push_back(ctx.query(concat(p, suffix)));
                }
                auto target = ctx.query(append(prefix, x, suffix));
                if (dot(next, column) != target) {
                    auto new_suffix = append(NumericWord{}, x, suffix);
                    std::vector<F> truth, extended;
                    for (const auto& e : suffixes) {
                        truth.push_back(ctx.query(concat(prefix, e)));
                    }
                    for (const auto& p : prefixes) {
                        extended.push_back(ctx.query(concat(p, new_suffix)));
                    }
                    if (target != dot(truth * basis_inv, extended)) {
                        add(prefix, new_suffix);
                        return;
                    }
                    if (degree >= ctx.budget.options.max_degree) {
                        throw Limit("numeric transition degree budget exhausted");
                    }
                    ++degree;
                    ++ctx.budget.stats.refinements;
                    return;
                }
            }
            prefix.push_back(x);
            state = std::move(next);
        }
        add(w, {});
    }
};

} // namespace detail

template <class F>
LearnResult<NumericModel<F>> learn(const NumericProblem<F>& p, const Options& options = {}) {
    static_assert(is_field<F>, "Use the non-template integer overload or a field scalar");
    LearnResult<NumericModel<F>> result;
    detail::Budget budget(options);
    try {
        detail::NumericSession<F> s(p, budget);
        detail::NumericLearner<F> learner(s);
        for (;;) {
            auto model = learner.candidate();
            auto report =
                detail::validate_numeric(s, [&](const NumericWord& w) { return model.evaluate(w); });
            if (report.passed) {
                result.status = report.certificate.empty() ? Status::Validated : Status::Certified;
                result.model = std::move(model);
                result.validation = std::move(report);
                break;
            }
            result.validation = report;
            if (!report.counterexample) {
                throw detail::Limit("no numeric validation cases");
            }
            result.counterexamples.push_back(*report.counterexample);
            learner.refine(detail::decode_numbers(*report.counterexample), model);
        }
        budget.stats.states = result.model->dimension();
        budget.stats.nonzeros = result.model->nonzeros();
        result.message = "shared-basis polynomial transitions; empirical unless the domain was exhausted";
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
ValidationReport verify(const NumericModel<F>& m, const NumericProblem<F>& p, const Options& options = {}) {
    detail::Budget budget(options);
    try {
        detail::NumericSession<F> s(p, budget);
        return detail::validate_numeric(s, [&](const NumericWord& w) { return m.evaluate(w); });
    } catch (const std::exception& e) {
        ValidationReport r;
        r.reason = e.what();
        return r;
    }
}

inline LearnResult<NumericModel<Integer>> learn(const NumericProblem<Integer>& p,
                                                const Options& options = {}) {
    NumericProblem<Rational> q;
    q.name = p.name;
    q.minimum = p.minimum;
    q.maximum = p.maximum;
    q.max_length = p.max_length;
    q.oracle_max_length = p.oracle_max_length;
    q.oracle = [&](const NumericWord& w) { return Rational(p.oracle(w)); };
    auto rational = learn(q, options);
    LearnResult<NumericModel<Integer>> result;
    result.status = rational.status;
    result.statistics = rational.statistics;
    result.validation = rational.validation;
    result.seed = rational.seed;
    result.queries = std::move(rational.queries);
    result.counterexamples = std::move(rational.counterexamples);
    result.message = rational.message;
    result.options = options;
    if (!rational) {
        return result;
    }
    Options remaining = options;
    remaining.time_limit -=
        std::chrono::milliseconds(static_cast<long long>(1000 * result.statistics.elapsed_seconds));
    detail::Budget budget(remaining);
    try {
        const auto& m = *rational.model;
        auto degree = m.coefficients.size() - 1;
        long long base = (p.minimum <= 0 && p.maximum >= static_cast<long long>(degree)) ? 0 : p.minimum;
        LinearWordModel<Rational> family;
        family.initial = m.initial;
        family.final = m.final;
        std::vector<Matrix<Rational>> differences;
        for (std::size_t i = 0; i <= degree; ++i) {
            differences.push_back(m.transition(base + static_cast<long long>(i)));
        }
        for (std::size_t k = 0; k <= degree; ++k) {
            family.alphabet.push_back(static_cast<char>(k + 1));
            family.transitions.push_back(differences.front());
            for (std::size_t i = 0; i + 1 < differences.size(); ++i) {
                for (std::size_t j = 0; j < differences[i].data.size(); ++j) {
                    differences[i].data[j] = differences[i + 1].data[j] - differences[i].data[j];
                }
            }
            differences.pop_back();
        }
        auto integral = detail::integral_realization<Rational, Integer>(family, budget, detail::to_integer);
        if (!integral.model) {
            throw detail::Limit(
                "interpolated numeric model has no integral realization within the observed function family");
        }
        NumericModel<Integer> out;
        out.initial = integral.model->initial;
        out.final = integral.model->final;
        out.coefficients = integral.model->transitions;
        out.binomial_basis = true;
        out.base = base;
        result.model = std::move(out);
        result.statistics.states = result.model->dimension();
        result.statistics.nonzeros = result.model->nonzeros();
        result.message = "exact integral realization in a binomial polynomial basis";
    } catch (const detail::Limit& e) {
        result.status = Status::NotFound;
        result.message = e.what();
    } catch (const std::exception& e) {
        result.status = Status::OracleError;
        result.message = e.what();
    }
    result.statistics.elapsed_seconds += budget.elapsed();
    return result;
}

} // namespace naive2dp
