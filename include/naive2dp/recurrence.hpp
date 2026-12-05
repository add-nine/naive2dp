#pragma once

#include "polynomial.hpp"

namespace naive2dp {

template <class F>
struct SequenceProblem {
    std::string name = "sequence";
    std::function<F(std::size_t)> oracle;
    std::size_t oracle_max_index = 64, max_index = 1000000;
    std::string custom_main;
};

template <class F>
F recurrence_nth(const std::vector<F>& initial, const std::vector<F>& relation, std::uint64_t n) {
    auto r = relation.size();
    if (!r) {
        return F(0);
    }
    if (n < initial.size()) {
        return initial[static_cast<std::size_t>(n)];
    }
    auto multiply = [&](const std::vector<F>& a, const std::vector<F>& b) {
        std::vector<F> c(2 * r - 1, F(0));
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < r; ++j) {
                c[i + j] += a[i] * b[j];
            }
        }
        for (std::size_t k = 2 * r - 1; k-- > r;) {
            for (std::size_t j = 0; j < r; ++j) {
                c[k - r + j] += c[k] * relation[j];
            }
        }
        c.resize(r);
        return c;
    };
    std::vector<F> result(r, F(0)), power(r, F(0));
    result[0] = F(1);
    if (r == 1) {
        power[0] = relation[0];
    } else {
        power[1] = F(1);
    }
    for (; n; n >>= 1, power = multiply(power, power)) {
        if (n & 1) {
            result = multiply(result, power);
        }
    }
    return dot(result, initial);
}

template <class F>
struct RecurrenceModel {
    using Scalar = F;
    std::vector<Polynomial<F>> coefficients; // sum_j P_j(n) a[n+j] = 0.
    std::vector<F> initial;
    std::map<std::size_t, F> singular_values;
    std::size_t max_index = 0;

    std::size_t dimension() const {
        return initial.size();
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& p : coefficients) {
            for (const auto& x : p.coefficients) {
                n += x != F(0);
            }
        }
        return n;
    }

    bool constant() const {
        return std::all_of(coefficients.begin(), coefficients.end(),
                           [](const auto& p) { return p.size() <= 1; });
    }

    F evaluate(std::size_t index) const {
        if (index > max_index) {
            throw std::out_of_range("sequence index outside declared domain");
        }
        auto r = initial.size();
        if (!r) {
            return F(0);
        }
        if (index < r) {
            return initial[index];
        }
        if (constant()) {
            std::vector<F> relation;
            for (std::size_t j = 0; j < r; ++j) {
                relation.push_back(-coefficients[j][0] / coefficients[r][0]);
            }
            return recurrence_nth(initial, relation, index);
        }
        auto values = initial;
        for (std::size_t n = 0; n <= index - r; ++n) {
            F x(static_cast<long long>(n)), lead = coefficients[r].evaluate(x), value(0);
            if (lead == F(0)) {
                auto it = singular_values.find(n + r);
                if (it == singular_values.end()) {
                    throw std::domain_error("unresolved recurrence singularity");
                }
                value = it->second;
            } else {
                for (std::size_t j = 0; j < r; ++j) {
                    value -= coefficients[j].evaluate(x) * values[j];
                }
                value /= lead;
            }
            std::move(values.begin() + 1, values.end(), values.begin());
            values.back() = value;
        }
        return values.back();
    }
};

namespace detail {

template <class F>
bool prepare_singularities(RecurrenceModel<F>& model, const SequenceProblem<F>& problem, Oracle<F>& oracle,
                           Budget& budget) {
    auto r = model.initial.size();
    if (!r || problem.max_index < r || model.constant()) {
        return true;
    }
    if (problem.max_index > budget.options.max_recurrence_steps) {
        return false;
    }
    const auto& leading = model.coefficients.back();
    if (leading.size() == 1) {
        return leading[0] != F(0);
    }
    for (std::size_t n = 0; n <= problem.max_index - r; ++n) {
        if (n % 256 == 0) {
            budget.check();
        }
        if (leading.evaluate(F(static_cast<long long>(n))) == F(0)) {
            if (n + r > problem.oracle_max_index) {
                return false;
            }
            model.singular_values[n + r] = oracle(std::to_string(n + r));
        }
    }
    return true;
}

} // namespace detail

template <class F>
LearnResult<RecurrenceModel<F>> learn(const SequenceProblem<F>& p, const Options& options = {}) {
    static_assert(is_field<F>,
                  "Recurrence fitting requires a field; integer oracles are promoted by the umbrella API");
    LearnResult<RecurrenceModel<F>> result;
    detail::Budget budget(options);
    try {
        if (!p.oracle) {
            throw detail::OracleFailure("sequence oracle is required");
        }
        auto horizon = std::min(p.oracle_max_index, p.max_index);
        detail::Oracle<F> oracle(budget, [&](std::string_view key) {
            return p.oracle(static_cast<std::size_t>(std::stoull(std::string(key))));
        });
        auto count = horizon + 1;
        budget.memory(detail::checked_product(count, sizeof(F) * 4));
        std::vector<F> samples;
        auto train = std::max<std::size_t>(1, count * 2 / 3);
        for (std::size_t i = 0; i < train; ++i) {
            samples.push_back(oracle(std::to_string(i)));
        }
        std::vector<std::pair<std::size_t, std::size_t>> families;
        for (std::size_t r = 1; r <= options.max_recurrence_order && r <= train; ++r) {
            for (std::size_t d = 0; d <= options.max_degree; ++d) {
                if ((r + 1) * (d + 1) <= train - r + 1) {
                    families.emplace_back(r, d);
                }
            }
        }
        std::stable_sort(families.begin(), families.end(), [](auto a, auto b) {
            return (a.first + 1) * (a.second + 1) < (b.first + 1) * (b.second + 1);
        });
        if (std::all_of(samples.begin(), samples.end(), [](const F& v) { return v == F(0); })) {
            families.insert(families.begin(), {0, 0});
        }
        for (auto [order, degree] : families) {
            budget.check();
            std::vector<std::vector<F>> solutions;
            if (order == 0) {
                solutions.push_back({});
            } else {
                auto cols = (order + 1) * (degree + 1);
                budget.memory(detail::checked_product((train - order) * cols, sizeof(F) * 3));
                Matrix<F> a(train - order, cols);
                for (std::size_t n = 0; n < a.rows; ++n) {
                    for (std::size_t j = 0; j <= order; ++j) {
                        F power(1);
                        for (std::size_t d = 0; d <= degree; ++d) {
                            a(n, j * (degree + 1) + d) = samples[n + j] * power;
                            power *= F(static_cast<long long>(n));
                        }
                    }
                }
                solutions = solve_linear(a, std::vector<F>(a.rows, F(0))).nullspace;
            }
            for (const auto& solution : solutions) {
                RecurrenceModel<F> m;
                m.max_index = p.max_index;
                m.initial.assign(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(order));
                if (order) {
                    for (std::size_t j = 0; j <= order; ++j) {
                        m.coefficients.emplace_back(std::vector<F>(
                            solution.begin() + static_cast<std::ptrdiff_t>(j * (degree + 1)),
                            solution.begin() + static_cast<std::ptrdiff_t>((j + 1) * (degree + 1))));
                    }
                    if (m.coefficients.back().zero()) {
                        continue;
                    }
                }
                if (!detail::prepare_singularities(m, p, oracle, budget)) {
                    continue;
                }
                ValidationReport report;
                bool passed = true;
                for (std::size_t n = 0; n <= horizon; ++n) {
                    budget.check();
                    auto key = std::to_string(n);
                    bool held = oracle.heldout(key);
                    auto value = oracle(key, true);
                    ++report.exhaustive_cases;
                    report.heldout_cases += held;
                    if (m.evaluate(n) != value) {
                        report.counterexample = key;
                        passed = false;
                        break;
                    }
                }
                if (passed) {
                    report.passed = true;
                    report.checked_length = horizon;
                    report.complete_domain = p.max_index <= horizon;
                    if (report.complete_domain) {
                        report.certificate = "exhaustive declared sequence domain";
                    }
                    result.status = report.complete_domain ? Status::Certified : Status::Validated;
                    result.model = std::move(m);
                    result.validation = std::move(report);
                    break;
                }
                result.validation = report;
                if (report.counterexample) {
                    result.counterexamples.push_back(*report.counterexample);
                }
            }
            if (result) {
                break;
            }
        }
        if (result) {
            result.message = "polynomial-coefficient recurrence with explicit singularity coverage";
            budget.stats.states = result.model->dimension();
            budget.stats.nonzeros = result.model->nonzeros();
        } else {
            result.message = "no recurrence passed validation and whole-domain singularity checks";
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
ValidationReport verify(const RecurrenceModel<F>& m, const SequenceProblem<F>& p,
                        const Options& options = {}) {
    detail::Budget b(options);
    ValidationReport r;
    try {
        for (std::size_t n = 0; n <= std::min(p.oracle_max_index, p.max_index); ++n) {
            b.check();
            ++r.exhaustive_cases;
            if (m.evaluate(n) != p.oracle(n)) {
                r.counterexample = std::to_string(n);
                return r;
            }
        }
        r.passed = true;
        r.complete_domain = p.max_index <= p.oracle_max_index;
        if (r.complete_domain) {
            r.certificate = "exhaustive declared sequence domain";
        }
    } catch (const std::exception& e) {
        r.reason = e.what();
    }
    return r;
}

template <class F>
struct MultiSequenceProblem {
    std::string name = "multi-index sequence";
    std::function<F(const std::vector<std::size_t>&)> oracle;
    std::vector<std::size_t> oracle_max_indices, max_indices;
    std::string custom_main;
};

namespace detail {

inline std::vector<std::vector<std::size_t>> monomials(std::size_t dimensions, std::size_t degree) {
    std::vector<std::vector<std::size_t>> result;
    std::vector<std::size_t> power(dimensions);
    std::function<void(std::size_t, std::size_t)> add = [&](std::size_t axis, std::size_t left) {
        if (axis == dimensions) {
            result.push_back(power);
            return;
        }
        for (std::size_t i = 0; i <= left; ++i) {
            power[axis] = i;
            add(axis + 1, left - i);
        }
    };
    add(0, degree);
    return result;
}

template <class F>
F monomial_value(const std::vector<std::size_t>& point, const std::vector<std::size_t>& powers) {
    F value(1);
    for (std::size_t i = 0; i < point.size(); ++i) {
        for (std::size_t j = 0; j < powers[i]; ++j) {
            value *= F(static_cast<long long>(point[i]));
        }
    }
    return value;
}

inline std::string encode_indices(const std::vector<std::size_t>& p) {
    std::ostringstream o;
    for (auto x : p) {
        o << x << ' ';
    }
    return o.str();
}

inline std::vector<std::size_t> decode_indices(std::string_view text) {
    std::istringstream in{std::string(text)};
    std::vector<std::size_t> p;
    std::size_t x;
    while (in >> x) {
        p.push_back(x);
    }
    return p;
}

template <class Callback>
void grid(const std::vector<std::size_t>& sizes, Callback callback) {
    std::vector<std::size_t> point(sizes.size());
    std::function<void(std::size_t)> visit = [&](std::size_t i) {
        if (i == sizes.size()) {
            callback(point);
            return;
        }
        for (point[i] = 0; point[i] < sizes[i]; ++point[i]) {
            visit(i + 1);
        }
    };
    visit(0);
}

} // namespace detail

template <class F>
struct AxisRecurrence {
    std::size_t order = 0;
    std::vector<std::vector<std::size_t>> powers;
    std::vector<std::vector<F>> coefficients;

    F coefficient(std::size_t j, const std::vector<std::size_t>& point) const {
        F value(0);
        for (std::size_t k = 0; k < powers.size(); ++k) {
            value += coefficients[j][k] * detail::monomial_value<F>(point, powers[k]);
        }
        return value;
    }
};

template <class F>
struct MultiRecurrenceModel {
    using Scalar = F;
    std::vector<AxisRecurrence<F>> axes;
    std::vector<std::size_t> max_indices;
    std::map<std::vector<std::size_t>, F> initial;
    std::map<std::vector<std::size_t>, F> singular_values;

    std::size_t dimension() const {
        std::size_t n = 0;
        for (const auto& a : axes) {
            n += a.order;
        }
        return n;
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& a : axes) {
            for (const auto& c : a.coefficients) {
                for (const auto& x : c) {
                    n += x != F(0);
                }
            }
        }
        return n;
    }

    F evaluate(std::vector<std::size_t> point) const {
        if (point.size() != axes.size()) {
            throw std::invalid_argument("multi-index arity mismatch");
        }
        for (std::size_t i = 0; i < point.size(); ++i) {
            if (point[i] > max_indices[i]) {
                throw std::out_of_range("multi-index outside declared domain");
            }
        }
        std::function<F(int)> extend = [&](int index) -> F {
            if (index < 0) {
                return initial.at(point);
            }
            const auto& a = axes[static_cast<std::size_t>(index)];
            auto target = point[static_cast<std::size_t>(index)];
            if (target < a.order) {
                return extend(index - 1);
            }
            std::vector<F> values;
            for (std::size_t j = 0; j < a.order; ++j) {
                point[static_cast<std::size_t>(index)] = j;
                values.push_back(extend(index - 1));
            }
            for (std::size_t n = 0; n <= target - a.order; ++n) {
                point[static_cast<std::size_t>(index)] = n;
                auto lead = a.coefficient(a.order, point);
                F value(0);
                if (lead == F(0)) {
                    auto key = point;
                    key[static_cast<std::size_t>(index)] += a.order;
                    auto it = singular_values.find(key);
                    if (it == singular_values.end()) {
                        throw std::domain_error("multi-index recurrence singularity");
                    }
                    value = it->second;
                } else {
                    for (std::size_t j = 0; j < a.order; ++j) {
                        value -= a.coefficient(j, point) * values[j];
                    }
                    value /= lead;
                }
                std::move(values.begin() + 1, values.end(), values.begin());
                values.back() = value;
            }
            point[static_cast<std::size_t>(index)] = target;
            return values.back();
        };
        return extend(static_cast<int>(axes.size()) - 1);
    }
};

template <class F>
LearnResult<MultiRecurrenceModel<F>> learn(const MultiSequenceProblem<F>& p, const Options& options = {}) {
    static_assert(is_field<F>,
                  "Recurrence fitting requires a field; integer oracles are promoted by the umbrella API");
    LearnResult<MultiRecurrenceModel<F>> result;
    detail::Budget budget(options);
    try {
        auto dimensions = p.max_indices.size();
        if (!dimensions || p.oracle_max_indices.size() != dimensions || !p.oracle) {
            throw detail::OracleFailure("invalid multi-index specification");
        }
        std::vector<std::size_t> sizes(dimensions), training(dimensions);
        std::size_t points = 1;
        for (std::size_t i = 0; i < dimensions; ++i) {
            sizes[i] = std::min(p.max_indices[i], p.oracle_max_indices[i]) + 1;
            training[i] = std::max<std::size_t>(2, sizes[i] * 2 / 3);
            training[i] = std::min(training[i], sizes[i]);
            points = detail::checked_product(points, sizes[i]);
            if (p.max_indices[i] > options.max_recurrence_steps) {
                throw detail::Limit("multi-index extension step budget exceeded");
            }
        }
        if (points > std::max<std::size_t>(options.exhaustive_cases, 4096)) {
            throw detail::Limit("multi-index oracle grid budget exceeded");
        }
        detail::Oracle<F> oracle(budget,
                                 [&](std::string_view key) { return p.oracle(detail::decode_indices(key)); });
        std::map<std::vector<std::size_t>, F> samples;
        detail::grid(training,
                     [&](const auto& point) { samples[point] = oracle(detail::encode_indices(point)); });
        MultiRecurrenceModel<F> model;
        model.max_indices = p.max_indices;
        for (std::size_t axis = 0; axis < dimensions; ++axis) {
            bool found = false;
            for (std::size_t degree = 0; degree <= options.max_degree && !found; ++degree) {
                auto powers = detail::monomials(dimensions, degree);
                if (powers.size() > samples.size()) {
                    break;
                }
                for (std::size_t order = 1;
                     order < training[axis] && order <= options.max_recurrence_order && !found; ++order) {
                    std::vector<std::vector<std::size_t>> rows;
                    for (const auto& [point, value] : samples) {
                        (void)value;
                        if (point[axis] + order < training[axis]) {
                            rows.push_back(point);
                        }
                    }
                    auto width = (order + 1) * powers.size();
                    if (width > rows.size() + 1) {
                        continue;
                    }
                    budget.memory(detail::checked_product(rows.size() * width, sizeof(F) * 3));
                    Matrix<F> matrix(rows.size(), width);
                    for (std::size_t i = 0; i < rows.size(); ++i) {
                        for (std::size_t j = 0; j <= order; ++j) {
                            auto shifted = rows[i];
                            shifted[axis] += j;
                            for (std::size_t k = 0; k < powers.size(); ++k) {
                                matrix(i, j * powers.size() + k) =
                                    samples.at(shifted) * detail::monomial_value<F>(rows[i], powers[k]);
                            }
                        }
                    }
                    auto nullspace = solve_linear(matrix, std::vector<F>(matrix.rows, F(0))).nullspace;
                    for (const auto& v : nullspace) {
                        AxisRecurrence<F> a;
                        a.order = order;
                        a.powers = powers;
                        for (std::size_t j = 0; j <= order; ++j) {
                            a.coefficients.emplace_back(
                                v.begin() + static_cast<std::ptrdiff_t>(j * powers.size()),
                                v.begin() + static_cast<std::ptrdiff_t>((j + 1) * powers.size()));
                        }
                        bool safe = false, own_axis_only = true;
                        for (std::size_t k = 0; k < powers.size(); ++k) {
                            if (a.coefficients[order][k] != F(0)) {
                                safe = true;
                                for (std::size_t j = 0; j < axis; ++j) {
                                    if (powers[k][j]) {
                                        own_axis_only = false;
                                    }
                                }
                            }
                        }
                        if (!safe || !own_axis_only) {
                            continue;
                        }
                        std::vector<std::size_t> point(dimensions);
                        for (std::size_t n = 0; n <= p.max_indices[axis]; ++n) {
                            if (n % 256 == 0) {
                                budget.check();
                            }
                            point[axis] = n;
                            if (a.coefficient(order, point) == F(0)) {
                                safe = false;
                                break;
                            }
                        }
                        if (safe) {
                            model.axes.push_back(std::move(a));
                            found = true;
                            break;
                        }
                    }
                }
            }
            if (!found) {
                throw detail::Limit("no nonsingular axis recurrence in the declared function family");
            }
        }
        std::vector<std::size_t> initial_sizes;
        for (const auto& a : model.axes) {
            initial_sizes.push_back(a.order);
        }
        detail::grid(initial_sizes, [&](const auto& point) {
            model.initial[point] = oracle(detail::encode_indices(point));
        });
        for (std::size_t axis = 0; axis < dimensions; ++axis) {
            auto boundary = initial_sizes;
            for (std::size_t j = 0; j <= axis; ++j) {
                boundary[j] = 1;
            }
            detail::grid(boundary, [&](auto point) {
                const auto& a = model.axes[axis];
                if (p.max_indices[axis] < a.order) {
                    return;
                }
                for (std::size_t n = 0; n <= p.max_indices[axis] - a.order; ++n) {
                    if (n % 256 == 0) {
                        budget.check();
                    }
                    point[axis] = n;
                    if (a.coefficient(a.order, point) != F(0)) {
                        continue;
                    }
                    if (axis != 0) {
                        throw detail::Limit(
                            "multi-index singular boundary needs an unavailable lower-axis function");
                    }
                    auto key = point;
                    key[axis] += a.order;
                    for (std::size_t j = 0; j < dimensions; ++j) {
                        if (key[j] > p.oracle_max_indices[j]) {
                            throw detail::Limit("multi-index singular boundary exceeds oracle domain");
                        }
                    }
                    model.singular_values[key] = oracle(detail::encode_indices(key));
                }
            });
        }
        ValidationReport report;
        bool passed = true;
        detail::grid(sizes, [&](const auto& point) {
            if (!passed) {
                return;
            }
            budget.check();
            auto key = detail::encode_indices(point);
            bool held = oracle.heldout(key);
            auto value = oracle(key, true);
            ++report.exhaustive_cases;
            report.heldout_cases += held;
            if (model.evaluate(point) != value) {
                report.counterexample = key;
                passed = false;
            }
        });
        result.validation = report;
        if (!passed) {
            throw detail::Limit("multi-index recurrence failed held-out grid validation");
        }
        result.validation.passed = true;
        result.validation.complete_domain = true;
        for (std::size_t i = 0; i < dimensions; ++i) {
            result.validation.complete_domain &= p.max_indices[i] <= p.oracle_max_indices[i];
        }
        result.status = result.validation.complete_domain ? Status::Certified : Status::Validated;
        if (result.validation.complete_domain) {
            result.validation.certificate = "exhaustive declared multi-index domain";
        }
        result.model = std::move(model);
        result.message = "axis-ordered extension with nonsingular leading coefficients";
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
ValidationReport verify(const MultiRecurrenceModel<F>& m, const MultiSequenceProblem<F>& p,
                        const Options& options = {}) {
    detail::Budget budget(options);
    ValidationReport r;
    try {
        std::vector<std::size_t> sizes;
        for (std::size_t i = 0; i < p.max_indices.size(); ++i) {
            sizes.push_back(std::min(p.max_indices[i], p.oracle_max_indices[i]) + 1);
        }
        detail::grid(sizes, [&](const auto& point) {
            if (r.counterexample) {
                return;
            }
            budget.check();
            ++r.exhaustive_cases;
            if (m.evaluate(point) != p.oracle(point)) {
                r.counterexample = detail::encode_indices(point);
            }
        });
        r.passed = !r.counterexample;
    } catch (const std::exception& e) {
        r.reason = e.what();
    }
    return r;
}

} // namespace naive2dp
