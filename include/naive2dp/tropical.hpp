#pragma once

#include "numeric.hpp"

namespace naive2dp {

struct MaxPlus {
    bool finite = false;
    Integer value = 0;
    MaxPlus() = default;

    MaxPlus(long long x)
        : finite(true)
        , value(x) {
    }

    explicit MaxPlus(Integer x)
        : finite(true)
        , value(std::move(x)) {
    }

    MaxPlus& operator+=(const MaxPlus& b) {
        if (b.finite && (!finite || value < b.value)) {
            *this = b;
        }
        return *this;
    }

    MaxPlus& operator*=(const MaxPlus& b) {
        if (!finite || !b.finite) {
            finite = false;
            value = 0;
        } else {
            value += b.value;
        }
        return *this;
    }

    friend MaxPlus operator+(MaxPlus a, const MaxPlus& b) {
        return a += b;
    }

    friend MaxPlus operator*(MaxPlus a, const MaxPlus& b) {
        return a *= b;
    }

    friend bool operator==(const MaxPlus&, const MaxPlus&) = default;

    friend std::ostream& operator<<(std::ostream& o, const MaxPlus& v) {
        if (v.finite) {
            return o << v.value;
        }
        return o << "-infinity";
    }
};

namespace detail {

inline std::vector<MaxPlus> tropical_apply(const std::vector<MaxPlus>& v, const Matrix<MaxPlus>& a) {
    std::vector<MaxPlus> out(a.cols);
    for (std::size_t i = 0; i < v.size(); ++i) {
        for (std::size_t j = 0; j < a.cols; ++j) {
            out[j] += v[i] * a(i, j);
        }
    }
    return out;
}

inline MaxPlus tropical_dot(const std::vector<MaxPlus>& a, const std::vector<MaxPlus>& b) {
    MaxPlus v;
    for (std::size_t i = 0; i < a.size(); ++i) {
        v += a[i] * b[i];
    }
    return v;
}

// Principal solution of x A = b. Unconstrained all-infinite rows are discarded.
inline std::optional<std::vector<MaxPlus>> principal_solution(const Matrix<MaxPlus>& a,
                                                              const std::vector<MaxPlus>& target) {
    std::vector<MaxPlus> x(a.rows);
    for (std::size_t i = 0; i < a.rows; ++i) {
        bool constrained = false, forbidden = false;
        Integer bound = 0;
        for (std::size_t j = 0; j < a.cols; ++j) {
            if (a(i, j).finite) {
                if (!target[j].finite) {
                    forbidden = true;
                    break;
                }
                Integer d = target[j].value - a(i, j).value;
                if (!constrained || d < bound) {
                    bound = d;
                    constrained = true;
                }
            }
        }
        if (constrained && !forbidden) {
            x[i] = MaxPlus(bound);
        }
    }
    if (tropical_apply(x, a) != target) {
        return std::nullopt;
    }
    return x;
}

struct NeedAnchor {
    long long value;
};

class TropicalTable {
    NumericSession<MaxPlus>& ctx;

    Matrix<MaxPlus> hankel() {
        Matrix<MaxPlus> h(p.size(), e.size());
        for (std::size_t i = 0; i < p.size(); ++i) {
            for (std::size_t j = 0; j < e.size(); ++j) {
                h(i, j) = ctx.query(concat(p[i], e[j]));
            }
        }
        return h;
    }

  public:
    std::vector<NumericWord> p{{}}, e{{}};
    std::vector<long long> alphabet;

    explicit TropicalTable(NumericSession<MaxPlus>& s, std::vector<long long> a)
        : ctx(s)
        , alphabet(std::move(a)) {
    }

    void anchor(long long x) {
        if (std::find(alphabet.begin(), alphabet.end(), x) == alphabet.end()) {
            alphabet.push_back(x);
        }
    }

    void close() {
        for (;;) {
            ctx.budget.check();
            if (p.size() > ctx.budget.options.max_states || e.size() > ctx.budget.options.max_states) {
                throw Limit("tropical observation table budget exhausted");
            }
            ctx.budget.memory(checked_product(p.size() * e.size(), sizeof(MaxPlus) * 5));
            auto h = hankel();
            bool changed = false;
            for (const auto& prefix : p) {
                for (auto x : alphabet) {
                    std::vector<MaxPlus> row;
                    for (const auto& suffix : e) {
                        row.push_back(ctx.query(append(prefix, x, suffix)));
                    }
                    if (!principal_solution(h, row)) {
                        p.push_back(append(prefix, x));
                        changed = true;
                        break;
                    }
                }
                if (changed) {
                    break;
                }
            }
            if (changed) {
                continue;
            }
            auto ht = transpose(h);
            for (const auto& suffix : e) {
                for (auto x : alphabet) {
                    std::vector<MaxPlus> column;
                    for (const auto& prefix : p) {
                        column.push_back(ctx.query(append(prefix, x, suffix)));
                    }
                    if (!principal_solution(ht, column)) {
                        e.push_back(append({}, x, suffix));
                        changed = true;
                        break;
                    }
                }
                if (changed) {
                    break;
                }
            }
            if (!changed) {
                break;
            }
        }
    }

    Matrix<MaxPlus> transition(long long x) {
        auto h = hankel(), ht = transpose(h);
        Matrix<MaxPlus> out(p.size(), p.size());
        for (std::size_t i = 0; i < p.size(); ++i) {
            std::vector<MaxPlus> row;
            for (const auto& suffix : e) {
                row.push_back(ctx.query(append(p[i], x, suffix)));
            }
            auto solution = principal_solution(h, row);
            if (!solution) {
                throw NeedAnchor{x};
            }
            for (std::size_t j = 0; j < p.size(); ++j) {
                out(i, j) = (*solution)[j];
            }
        }
        for (const auto& suffix : e) {
            std::vector<MaxPlus> column;
            for (const auto& prefix : p) {
                column.push_back(ctx.query(append(prefix, x, suffix)));
            }
            if (!principal_solution(ht, column)) {
                throw NeedAnchor{x};
            }
        }
        return out;
    }

    std::vector<MaxPlus> initial() const {
        std::vector<MaxPlus> v(p.size());
        v[0] = MaxPlus(0);
        return v;
    }

    std::vector<MaxPlus> final() {
        std::vector<MaxPlus> v;
        for (const auto& prefix : p) {
            v.push_back(ctx.query(prefix));
        }
        return v;
    }

    void refine(const NumericWord& w) {
        for (std::size_t i = 0; i <= w.size(); ++i) {
            NumericWord a(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(i)),
                b(w.begin() + static_cast<std::ptrdiff_t>(i), w.end());
            if (std::find(p.begin(), p.end(), a) == p.end()) {
                p.push_back(std::move(a));
            }
            if (std::find(e.begin(), e.end(), b) == e.end()) {
                e.push_back(std::move(b));
            }
        }
        for (auto x : w) {
            anchor(x);
        }
        ++ctx.budget.stats.refinements;
    }
};

template <class Eval>
NumericWord shrink_tropical(NumericWord word, NumericSession<MaxPlus>& session, Eval eval) {
    for (std::size_t i = 0; i < word.size();) {
        auto shorter = word;
        shorter.erase(shorter.begin() + static_cast<std::ptrdiff_t>(i));
        if (eval(shorter) != session.query(shorter)) {
            word = std::move(shorter);
            i = 0;
        } else {
            ++i;
        }
    }
    return word;
}

} // namespace detail

struct TropicalWordProblem {
    std::string name = "tropical word", alphabet;
    std::function<std::optional<Integer>(std::string_view)> oracle;
    bool minimize = false;
    std::size_t oracle_max_length = 10;
    std::optional<std::size_t> max_length;
    WordIO io = WordIO::LengthWord;
    std::string custom_main;
};

struct TropicalWordModel {
    std::string alphabet;
    bool minimize = false;
    std::vector<MaxPlus> initial, final;
    std::vector<Matrix<MaxPlus>> transitions;

    std::size_t dimension() const {
        return initial.size();
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& a : transitions) {
            for (const auto& v : a.data) {
                n += v.finite;
            }
        }
        return n;
    }

    MaxPlus max_evaluate(const NumericWord& w) const {
        auto v = initial;
        for (auto a : w) {
            v = detail::tropical_apply(v, transitions.at(static_cast<std::size_t>(a)));
        }
        return detail::tropical_dot(v, final);
    }

    std::optional<Integer> evaluate(std::string_view w) const {
        NumericWord key;
        for (char c : w) {
            auto a = alphabet.find(c);
            if (a == std::string::npos) {
                throw std::invalid_argument("invalid tropical symbol");
            }
            key.push_back(static_cast<long long>(a));
        }
        auto result = max_evaluate(key);
        if (!result.finite) {
            return std::nullopt;
        }
        return minimize ? -result.value : result.value;
    }
};

inline LearnResult<TropicalWordModel> learn(const TropicalWordProblem& p, const Options& options = {}) {
    LearnResult<TropicalWordModel> result;
    detail::Budget budget(options);
    try {
        if (p.alphabet.empty() || !p.oracle) {
            throw detail::OracleFailure("tropical alphabet and oracle are required");
        }
        if (std::set<char>(p.alphabet.begin(), p.alphabet.end()).size() != p.alphabet.size()) {
            throw detail::OracleFailure("duplicate tropical symbols");
        }
        NumericProblem<MaxPlus> np;
        np.minimum = 0;
        np.maximum = static_cast<long long>(p.alphabet.size() - 1);
        np.oracle_max_length = p.oracle_max_length;
        np.max_length = p.max_length;
        np.oracle = [&](const NumericWord& w) {
            std::string word;
            for (auto a : w) {
                word += p.alphabet.at(static_cast<std::size_t>(a));
            }
            auto value = p.oracle(word);
            return value ? MaxPlus(p.minimize ? -*value : *value) : MaxPlus();
        };
        detail::NumericSession<MaxPlus> session(np, budget);
        std::vector<long long> alphabet;
        for (std::size_t i = 0; i < p.alphabet.size(); ++i) {
            alphabet.push_back(static_cast<long long>(i));
        }
        detail::TropicalTable learner(session, alphabet);
        for (;;) {
            learner.close();
            TropicalWordModel m;
            m.alphabet = p.alphabet;
            m.minimize = p.minimize;
            m.initial = learner.initial();
            m.final = learner.final();
            for (auto a : alphabet) {
                m.transitions.push_back(learner.transition(a));
            }
            auto report =
                detail::validate_numeric(session, [&](const NumericWord& w) { return m.max_evaluate(w); });
            if (report.passed) {
                result.status = report.complete_domain ? Status::Certified : Status::Validated;
                result.model = std::move(m);
                result.validation = std::move(report);
                break;
            }
            result.validation = report;
            if (!report.counterexample) {
                throw detail::Limit("no tropical validation cases");
            }
            result.counterexamples.push_back(*report.counterexample);
            learner.refine(detail::shrink_tropical(detail::decode_numbers(*report.counterexample), session,
                                                   [&](const NumericWord& w) { return m.max_evaluate(w); }));
        }
        result.message =
            "row- and column-closed tropical table; general convergence/minimality is not assumed";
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

struct AffinePiece {
    long long low = 0, high = 0;
    bool finite = false;
    Integer slope = 0, intercept = 0;
};

struct TropicalNumericProblem {
    std::string name = "tropical numeric sequence";
    std::function<std::optional<Integer>(const NumericWord&)> oracle;
    long long minimum = 0, maximum = 1000000000;
    std::size_t oracle_max_length = 6;
    bool minimize = false;
    std::string custom_main;
};

struct TropicalNumericModel {
    bool minimize = false;
    std::vector<MaxPlus> initial, final;
    std::vector<std::vector<AffinePiece>> entries;

    std::size_t dimension() const {
        return initial.size();
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& e : entries) {
            for (const auto& p : e) {
                n += p.finite;
            }
        }
        return n;
    }

    MaxPlus max_evaluate(const NumericWord& w) const {
        auto state = initial;
        auto r = dimension();
        for (auto x : w) {
            Matrix<MaxPlus> a(r, r);
            a.data.assign(r * r, MaxPlus());
            for (std::size_t i = 0; i < r * r; ++i) {
                bool found = false;
                for (const auto& piece : entries[i]) {
                    if (piece.low <= x && x <= piece.high) {
                        if (piece.finite) {
                            a.data[i] = MaxPlus(piece.slope * x + piece.intercept);
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    throw std::invalid_argument("weight outside the specified domain");
                }
            }
            state = detail::tropical_apply(state, a);
        }
        return detail::tropical_dot(state, final);
    }

    std::optional<Integer> evaluate(const NumericWord& w) const {
        auto value = max_evaluate(w);
        if (!value.finite) {
            return {};
        }
        return minimize ? -value.value : value.value;
    }
};

namespace detail {

// Bounded synthesis complements residual-table learning: sparse max-plus
// automata need not have a finitely generated table of observable residuals.
// No state hints are supplied by the problem. Every candidate is checked by
// the same independent oracle validator, and carries no convergence claim.
inline std::optional<std::pair<TropicalNumericModel, ValidationReport>>
synthesize_affine(NumericSession<MaxPlus>& session, bool minimize,
                  std::vector<std::string>& counterexamples) {
    auto& p = session.problem;
    auto& budget = session.budget;

    struct Sample {
        NumericWord word;
        MaxPlus value;
    };

    std::vector<Sample> samples;
    auto observe = [&](NumericWord w) {
        auto value = session.query(w);
        samples.push_back({std::move(w), std::move(value)});
    };
    observe({});
    observe({p.minimum});
    observe({p.maximum});
    std::mt19937_64 rng(budget.options.seed ^ 0xa7711eULL);
    std::uniform_int_distribution<long long> weight(p.minimum, p.maximum);
    for (std::size_t i = 0; i < 20; ++i) {
        NumericWord w(std::min<std::size_t>(p.oracle_max_length, 1 + i % 4));
        for (auto& x : w) {
            x = weight(rng);
        }
        observe(std::move(w));
    }
    std::vector<AffinePiece> features{{p.minimum, p.maximum, false, 0, 0}};
    for (long long slope = -2; slope <= 2; ++slope) {
        features.push_back({p.minimum, p.maximum, true, Integer(slope), 0});
    }
    for (long long offset : {-1LL, 1LL}) {
        features.push_back({p.minimum, p.maximum, true, 0, Integer(offset)});
    }
    for (std::size_t states = 1; states <= 2 && states <= budget.options.max_states; ++states) {
        TropicalNumericModel m;
        m.minimize = minimize;
        m.initial.assign(states, MaxPlus());
        m.initial[0] = MaxPlus(0);
        m.final.assign(states, MaxPlus());
        m.final[0] = samples[0].value;
        m.entries.resize(states * states);
        auto end_choices = states == 1 ? 1 : 3;
        for (int end = 0; end < end_choices; ++end) {
            if (states == 2) {
                m.final[1] = end == 0 ? MaxPlus(0) : end == 1 ? samples[0].value
                                                              : MaxPlus();
            }
            std::optional<ValidationReport> accepted;
            std::function<bool(std::size_t)> enumerate = [&](std::size_t entry) {
                budget.check();
                if (entry < m.entries.size()) {
                    for (const auto& f : features) {
                        m.entries[entry] = {f};
                        if (enumerate(entry + 1)) {
                            return true;
                        }
                    }
                    return false;
                }
                for (const auto& sample : samples) {
                    if (m.max_evaluate(sample.word) != sample.value) {
                        return false;
                    }
                }
                auto report =
                    validate_numeric(session, [&](const NumericWord& w) { return m.max_evaluate(w); });
                if (report.passed) {
                    accepted = std::move(report);
                    return true;
                }
                if (report.counterexample) {
                    counterexamples.push_back(*report.counterexample);
                    observe(decode_numbers(*report.counterexample));
                }
                return false;
            };
            if (enumerate(0)) {
                return std::make_pair(std::move(m), std::move(*accepted));
            }
        }
    }
    return std::nullopt;
}

} // namespace detail

inline LearnResult<TropicalNumericModel> learn(const TropicalNumericProblem& p, const Options& options = {}) {
    LearnResult<TropicalNumericModel> result;
    detail::Budget budget(options);
    try {
        NumericProblem<MaxPlus> np;
        np.minimum = p.minimum;
        np.maximum = p.maximum;
        np.oracle_max_length = p.oracle_max_length;
        np.oracle = [&](const NumericWord& w) {
            auto v = p.oracle(w);
            return v ? MaxPlus(p.minimize ? -*v : *v) : MaxPlus();
        };
        detail::NumericSession<MaxPlus> session(np, budget);
        if (auto fitted = detail::synthesize_affine(session, p.minimize, result.counterexamples)) {
            result.model = std::move(fitted->first);
            result.validation = std::move(fitted->second);
            result.status = Status::Validated;
            result.message = "bounded affine max-plus synthesis; independent oracle validation passed";
            budget.stats.states = result.model->dimension();
            budget.stats.nonzeros = result.model->nonzeros();
            detail::finish(result, budget);
            return result;
        }
        std::vector<long long> anchors{p.minimum, p.maximum};
        if (p.minimum < p.maximum) {
            anchors.push_back(p.minimum + 1);
        }
        detail::TropicalTable learner(session, anchors);
        for (;;) {
            learner.close();
            TropicalNumericModel m;
            m.minimize = p.minimize;
            m.initial = learner.initial();
            m.final = learner.final();
            m.entries.resize(m.dimension() * m.dimension());
            std::map<long long, Matrix<MaxPlus>> samples;
            auto sample = [&](long long x) -> const Matrix<MaxPlus>& {
                auto it = samples.find(x);
                if (it != samples.end()) {
                    return it->second;
                }
                return samples.emplace(x, learner.transition(x)).first->second;
            };
            try {
                for (std::size_t entry = 0; entry < m.entries.size(); ++entry) {
                    std::function<void(long long, long long)> fit = [&](long long low, long long high) {
                        budget.check();
                        if (m.entries[entry].size() > 128) {
                            throw detail::Limit("piecewise affine guard budget exhausted");
                        }
                        auto left = sample(low).data[entry], right = sample(high).data[entry];
                        long long mid = (Integer(low) + (Integer(high) - low) / 2).convert_to<long long>();
                        auto center = sample(mid).data[entry];
                        bool affine = left.finite == right.finite && left.finite == center.finite;
                        Integer slope = 0, intercept = 0;
                        if (affine && left.finite) {
                            Integer distance = Integer(high) - low, difference = right.value - left.value;
                            if (distance != 0 && difference % distance != 0) {
                                affine = false;
                            } else {
                                slope = distance == 0 ? Integer(0) : Integer(difference / distance);
                                intercept = left.value - slope * low;
                                if (slope * mid + intercept != center.value) {
                                    affine = false;
                                }
                            }
                        }
                        if (affine) {
                            m.entries[entry].push_back({low, high, left.finite, slope, intercept});
                            return;
                        }
                        if (low == high) {
                            throw std::logic_error("inconsistent tropical sample");
                        }
                        fit(low, mid);
                        fit(mid + 1, high);
                    };
                    fit(p.minimum, p.maximum);
                }
            } catch (const detail::NeedAnchor& anchor) {
                learner.anchor(anchor.value);
                continue;
            }
            auto report =
                detail::validate_numeric(session, [&](const NumericWord& w) { return m.max_evaluate(w); });
            if (report.passed) {
                result.status = Status::Validated;
                result.model = std::move(m);
                result.validation = std::move(report);
                break;
            }
            result.validation = report;
            if (!report.counterexample) {
                throw detail::Limit("no tropical numeric validation cases");
            }
            result.counterexamples.push_back(*report.counterexample);
            learner.refine(detail::shrink_tropical(detail::decode_numbers(*report.counterexample), session,
                                                   [&](const NumericWord& w) { return m.max_evaluate(w); }));
        }
        result.message = "shared tropical states and piecewise affine weight guards; empirical verification";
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

inline ValidationReport verify(const TropicalWordModel& m, const TropicalWordProblem& p,
                               const Options& o = {}) {
    NumericProblem<MaxPlus> n;
    n.minimum = 0;
    n.maximum = static_cast<long long>(p.alphabet.size() - 1);
    n.oracle_max_length = p.oracle_max_length;
    n.max_length = p.max_length;
    n.oracle = [&](const NumericWord& w) {
        std::string s;
        for (auto x : w) {
            s += p.alphabet.at(static_cast<std::size_t>(x));
        }
        auto v = p.oracle(s);
        return v ? MaxPlus(p.minimize ? -*v : *v) : MaxPlus();
    };
    detail::Budget budget(o);
    try {
        detail::NumericSession<MaxPlus> session(n, budget);
        return detail::validate_numeric(session, [&](const NumericWord& w) { return m.max_evaluate(w); });
    } catch (const std::exception& e) {
        ValidationReport r;
        r.reason = e.what();
        return r;
    }
}

inline ValidationReport verify(const TropicalNumericModel& m, const TropicalNumericProblem& p,
                               const Options& o = {}) {
    NumericProblem<MaxPlus> n;
    n.minimum = p.minimum;
    n.maximum = p.maximum;
    n.oracle_max_length = p.oracle_max_length;
    n.oracle = [&](const NumericWord& w) {
        auto v = p.oracle(w);
        return v ? MaxPlus(p.minimize ? -*v : *v) : MaxPlus();
    };
    detail::Budget budget(o);
    try {
        detail::NumericSession<MaxPlus> session(n, budget);
        return detail::validate_numeric(session, [&](const NumericWord& w) { return m.max_evaluate(w); });
    } catch (const std::exception& e) {
        ValidationReport r;
        r.reason = e.what();
        return r;
    }
}

} // namespace naive2dp
