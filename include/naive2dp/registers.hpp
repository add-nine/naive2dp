#pragma once

#include "numeric.hpp"
#include <bit>

namespace naive2dp {

template <class F>
struct RegisterModel {
    using Scalar = F;

    std::vector<F> initial, final;
    Matrix<F> step, idle;

    std::size_t dimension() const {
        return initial.size() + idle.rows;
    }

    std::size_t nonzeros() const {
        auto count = [](const auto& a) {
            return std::count_if(a.data.begin(), a.data.end(), [](const F& x) { return x != F(0); });
        };
        return count(step) + count(idle);
    }

    F evaluate(const NumericWord& word) const {
        std::vector<Matrix<F>> powers;
        bool identity = idle == Matrix<F>::identity(idle.rows);
        if (!identity && word.size() > 1) {
            powers.push_back(idle);
            for (std::size_t i = 1; i < std::bit_width(word.size() - 1); ++i)
                powers.push_back(powers.back() * powers.back());
        }
        auto global = initial;
        std::map<long long, std::pair<std::size_t, std::vector<F>>> states;
        for (std::size_t i = 0; i < word.size(); ++i) {
            auto [it, inserted] = states.try_emplace(word[i]);
            auto& [last, local] = it->second;
            if (inserted) local.resize(idle.rows, F(0));
            else if (!identity) {
                auto gap = i - last - 1;
                for (std::size_t b = 0; gap; ++b, gap >>= 1)
                    if (gap & 1) local = local * powers[b];
            }
            auto state = global;
            state.insert(state.end(), local.begin(), local.end());
            auto next = state * step;
            std::copy_n(next.begin(), global.size(), global.begin());
            std::copy(next.begin() + global.size(), next.end(), local.begin());
            last = i;
        }
        return dot(global, final);
    }
};

namespace detail {

// Restricted growth strings enumerate equality patterns without a fixed alphabet.
inline std::vector<NumericWord> equality_patterns(std::size_t length) {
    std::vector<NumericWord> words{{}};
    NumericWord w;
    auto visit = [&](auto&& self, long long next) -> void {
        if (w.size() == length) return;
        for (long long x = 0; x <= next; ++x) {
            w.push_back(x);
            words.push_back(w);
            self(self, next + (x == next));
            w.pop_back();
        }
    };
    visit(visit, 0);
    std::sort(words.begin(), words.end(), [](const auto& a, const auto& b) {
        if (a.size() != b.size()) return a.size() < b.size();
        return a < b;
    });
    return words;
}

inline NumericWord equality_pattern(const NumericWord& a) {
    NumericWord w;
    std::map<long long, long long> ids;
    for (auto x : a) w.push_back(ids.try_emplace(x, ids.size()).first->second);
    return w;
}

inline long long next_register_key(const NumericWord& w) {
    return w.empty() ? 0 : *std::max_element(w.begin(), w.end()) + 1;
}

template <class F>
class RegisterLearner {
    struct Anchor {
        std::size_t prefix;
        long long key;
    };

    NumericSession<F>& session;
    const std::vector<NumericWord>& prefixes;
    std::vector<NumericWord> global_probes;
    std::vector<std::pair<NumericWord, long long>> local_probes;

    F observe(const NumericWord& prefix, const NumericWord& suffix, long long mark = -1, long long key = -1) {
        NumericWord input(prefix);
        auto fresh = next_register_key(prefix);
        for (auto x : suffix) input.push_back(x == mark ? key : fresh + x);
        for (auto& x : input) x += session.problem.minimum;
        return session.query(input);
    }

    std::vector<F> global(const NumericWord& p) {
        std::vector<F> state;
        for (const auto& s : global_probes) state.push_back(observe(p, s));
        return state;
    }

    std::vector<F> local(const NumericWord& p, long long x) {
        std::vector<F> state(local_probes.size(), F(0));
        if (x == next_register_key(p)) return state;
        for (std::size_t i = 0; i < local_probes.size(); ++i) {
            const auto& [s, mark] = local_probes[i];
            state[i] = observe(p, s, mark, x) - observe(p, s);
        }
        return state;
    }

    static Matrix<F> matrix(const std::vector<std::vector<F>>& rows, std::size_t width) {
        Matrix<F> out(rows.size(), width);
        for (std::size_t i = 0; i < rows.size(); ++i)
            std::copy(rows[i].begin(), rows[i].end(), out.data.begin() + i * width);
        return out;
    }

  public:
    RegisterLearner(NumericSession<F>& s, const std::vector<NumericWord>& p)
        : session(s)
        , prefixes(p) {
    }

    RegisterModel<F> fit(const std::vector<NumericWord>& suffixes) {
        std::vector<Anchor> anchors;
        for (std::size_t i = 0; i < prefixes.size(); ++i)
            for (long long x = 0; x < next_register_key(prefixes[i]); ++x) anchors.push_back({i, x});

        // Select column bases separately for the global and the per-value observations.
        VectorBasis<F> g, h;
        for (const auto& s : suffixes) {
            std::vector<F> base;
            for (const auto& p : prefixes) base.push_back(observe(p, s));
            if (g.add(base)) global_probes.push_back(s);
            for (long long x = 0; x < next_register_key(s); ++x) {
                std::vector<F> col;
                for (auto [i, key] : anchors) col.push_back(observe(prefixes[i], s, x, key) - base[i]);
                if (h.add(std::move(col))) local_probes.emplace_back(s, x);
            }
            if (g.size() + h.size() > session.budget.options.max_states) throw Limit("register state budget exhausted");
        }
        auto d = g.size() + h.size();
        session.budget.memory(checked_product(checked_product(d, d), 8 * sizeof(F)));

        // The fresh input samples the global part alone. The matched input adds one local state.
        VectorBasis<F> step_basis, idle_basis;
        std::vector<std::vector<F>> step_in, step_out, idle_in, idle_out;
        for (const auto& p : prefixes) {
            if (step_in.size() == d && idle_in.size() == h.size()) break;
            auto state = global(p);
            auto fresh = next_register_key(p);
            for (long long x = 0; x <= fresh; ++x) {
                auto match = local(p, x);
                auto row = state;
                row.insert(row.end(), match.begin(), match.end());
                if (step_basis.add(row)) {
                    auto q = append(p, x);
                    auto next = global(q);
                    auto value = local(q, x);
                    next.insert(next.end(), value.begin(), value.end());
                    step_in.push_back(std::move(row));
                    step_out.push_back(std::move(next));
                }
                if (idle_basis.add(match)) {
                    idle_in.push_back(std::move(match));
                    idle_out.push_back(local(append(p, fresh), x));
                }
            }
        }
        if (step_basis.size() != d || idle_basis.size() != h.size()) throw Limit("register observations have insufficient rank");

        RegisterModel<F> m;
        m.initial = global({});
        m.final.resize(g.size(), F(0));
        if (g.size() && global_probes.front().empty()) m.final.front() = F(1);
        m.step = inverse(matrix(step_in, d)) * matrix(step_out, d);
        m.idle = inverse(matrix(idle_in, h.size())) * matrix(idle_out, h.size());
        return m;
    }
};

template <class F>
std::pair<std::vector<F>, std::vector<F>>
register_pullback(const RegisterModel<F>& a, const RegisterModel<F>& b, const std::vector<F>& col, bool local) {
    std::vector<F> g, h;
    auto at = col.begin();
    for (auto m : {&a, &b}) {
        auto count = local ? m->idle.rows : m->initial.size();
        std::vector<F> x(m->dimension(), F(0));
        auto offset = local ? m->initial.size() : 0;
        std::copy_n(at, count, x.begin() + offset);
        at += count;
        auto prev = x * transpose(m->step);
        g.insert(g.end(), prev.begin(), prev.begin() + m->initial.size());
        h.insert(h.end(), prev.begin() + m->initial.size(), prev.end());
    }
    return {std::move(g), std::move(h)};
}

} // namespace detail

// Exact equivalence between representations over an unbounded equality alphabet.
// Pulling back a suffix by a fresh value gives the global-to-global and global-to-local
// blocks independently. Comparing reuse with freshness gives the two remaining
// blocks, and reading a different value gives the idle block. Thus these closures
// span exactly the coefficients of all suffixes, by induction on suffix length.
template <class F>
bool equivalent_registers(const RegisterModel<F>& a, const RegisterModel<F>& b) {
    static_assert(is_field<F>, "register equivalence requires a field");
    VectorBasis<F> global_basis, local_basis;
    std::vector<std::vector<F>> global, local;
    auto add_global = [&](std::vector<F> x) {
        if (global_basis.add(x)) global.push_back(std::move(x));
    };
    auto add_local = [&](std::vector<F> x) {
        if (local_basis.add(x)) local.push_back(std::move(x));
    };
    auto final = a.final;
    for (const auto& x : b.final) final.push_back(-x);
    add_global(std::move(final));
    auto initial = a.initial;
    initial.insert(initial.end(), b.initial.begin(), b.initial.end());
    std::size_t g = 0, h = 0;
    while (g < global.size() || h < local.size()) {
        if (g < global.size()) {
            auto col = global[g++];
            if (dot(col, initial) != F(0)) return false;
            auto [next_g, next_h] = detail::register_pullback(a, b, col, false);
            add_global(std::move(next_g));
            add_local(std::move(next_h));
        } else {
            auto col = local[h++];
            auto [next_g, next_h] = detail::register_pullback(a, b, col, true);
            add_global(std::move(next_g));
            add_local(std::move(next_h));
            std::vector<F> x(col.begin(), col.begin() + a.idle.rows);
            std::vector<F> y(col.begin() + a.idle.rows, col.end());
            x = x * transpose(a.idle);
            y = y * transpose(b.idle);
            x.insert(x.end(), y.begin(), y.end());
            add_local(std::move(x));
        }
    }
    return true;
}

template <class F>
LearnResult<RegisterModel<F>> learn_registers(const NumericProblem<F>& p, const Options& options = {}) {
    static_assert(is_field<F>, "register inference requires a field");
    LearnResult<RegisterModel<F>> result;
    detail::Budget budget(options);
    try {
        detail::NumericSession<F> session(p, budget);
        auto horizon = std::min(p.oracle_max_length, p.max_length.value_or(p.oracle_max_length));
        if (horizon < 4 || Integer(p.maximum) - p.minimum + 1 < horizon)
            throw detail::Limit("register inference needs room for fresh values");
        auto query = [&](NumericWord w, bool reversed = false) {
            for (auto& x : w) x = reversed ? p.maximum - x : p.minimum + x;
            return session.query(w);
        };
        for (const auto& w : {NumericWord{0}, {0, 1}, {0, 1, 0}, {0, 1, 1, 0}}) {
            if (query(w) != query(w, true))
                throw detail::Limit("renaming the values changes the answer");
        }
        F mixed = query({0, 1, 0, 1}) - query({0, 1, 2, 1}) - query({0, 1, 0, 3}) + query({0, 1, 2, 3});
        if (mixed != F(0)) {
            result.counterexamples.push_back(detail::encode_numbers({p.minimum, p.minimum + 1, p.minimum, p.minimum + 1}));
            throw detail::Limit("a joint change of two remembered values has a nonzero mixed difference");
        }
        auto patterns = detail::equality_patterns(std::min<std::size_t>(6, horizon));
        std::string reason = "register observations did not close";
        std::set<NumericWord> counterexample_prefixes;
        for (auto [left, right] : {std::pair{2, 1}, {3, 2}, {4, 3}, {5, 4}}) {
            if (static_cast<std::size_t>(left + right + 1) > horizon) break;
            std::vector<NumericWord> prefixes, suffixes;
            for (const auto& w : patterns) {
                if (w.size() <= static_cast<std::size_t>(left) ||
                    (counterexample_prefixes.contains(w) && w.size() + right + 1 <= horizon)) prefixes.push_back(w);
                if (w.size() <= static_cast<std::size_t>(right)) suffixes.push_back(w);
            }
            detail::RegisterLearner<F> learner(session, prefixes);
            auto model = learner.fit(suffixes);
            auto eval = [&](const NumericWord& w) { return model.evaluate(w); };
            auto report = detail::validate_numeric(session, eval);
            if (report.passed) {
                std::mt19937_64 rng(options.seed ^ 0x7265676973746572ULL);
                // Uniform numeric sampling rarely tests distant coincidences in a large value domain.
                auto test = [&](NumericWord w, bool random) {
                    for (auto& x : w) x = (Integer(p.maximum) - x).template convert_to<long long>();
                    auto key = detail::encode_numbers(w);
                    report.heldout_cases += session.oracle.heldout(key);
                    auto expected = session.query(w, true);
                    if (random) ++report.random_cases;
                    else ++report.exhaustive_cases;
                    if (model.evaluate(w) != expected) report.counterexample = key;
                };
                for (const auto& w : patterns) {
                    if (report.counterexample) break;
                    test(w, false);
                }
                for (std::size_t i = 0; i < options.random_cases && !report.counterexample; ++i) {
                    NumericWord w(horizon);
                    for (auto& x : w) x = rng() % (1 + i % horizon);
                    test(std::move(w), true);
                }
                report.passed = !report.counterexample;
            }
            result.validation = report;
            if (report.passed) {
                result.status = report.complete_domain ? Status::Certified : Status::Validated;
                result.model = std::move(model);
                result.assumptions.push_back("only equality of input values determines the result");
                result.message = "derived global and per-value register states";
                budget.stats.states = result.model->dimension();
                budget.stats.nonzeros = result.model->nonzeros();
                detail::finish(result, budget);
                return result;
            }
            if (!report.counterexample) break;
            result.counterexamples.push_back(*report.counterexample);
            reason = "register candidate disagrees at " + *report.counterexample;
            auto w = detail::equality_pattern(detail::decode_numbers(*report.counterexample));
            for (std::size_t i = 0; i <= w.size(); ++i)
                counterexample_prefixes.emplace(w.begin(), w.begin() + i);
            ++budget.stats.refinements;
        }
        throw detail::Limit(reason);
    } catch (const detail::Limit& e) {
        result.message = e.what();
    } catch (const std::exception& e) {
        result.status = Status::OracleError;
        result.message = e.what();
    }
    detail::finish(result, budget);
    return result;
}

inline LearnResult<RegisterModel<Integer>> learn_registers(const NumericProblem<Integer>& p, const Options& options = {}) {
    NumericProblem<Rational> q;
    q.minimum = p.minimum;
    q.maximum = p.maximum;
    q.max_length = p.max_length;
    q.oracle_max_length = p.oracle_max_length;
    q.oracle = [&](const NumericWord& a) { return Rational(p.oracle(a)); };
    auto result = learn_registers(q, options);
    LearnResult<RegisterModel<Integer>> out;
    out.status = result.status;
    out.statistics = result.statistics;
    out.validation = std::move(result.validation);
    out.counterexamples = std::move(result.counterexamples);
    out.assumptions = std::move(result.assumptions);
    out.options = options;
    out.seed = options.seed;
    out.queries = std::move(result.queries);
    out.message = std::move(result.message);
    if (result) {
        auto cast = [](const std::vector<Rational>& x) {
            std::vector<Integer> y;
            for (const auto& v : x) {
                auto a = detail::to_integer(v);
                if (!a) throw detail::Limit("the computed register basis has fractional coefficients");
                y.push_back(std::move(*a));
            }
            return y;
        };
        auto matrix = [&](const Matrix<Rational>& a) {
            Matrix<Integer> b(a.rows, a.cols);
            b.data = cast(a.data);
            return b;
        };
        try {
            const auto& m = *result.model;
            out.model = RegisterModel<Integer>{cast(m.initial), cast(m.final), matrix(m.step), matrix(m.idle)};
        } catch (const detail::Limit& e) {
            out.status = Status::NotFound;
            out.message = e.what();
        }
    }
    return out;
}

} // namespace naive2dp
