#pragma once

#include "polynomial.hpp"
#include "word.hpp"

namespace naive2dp::detail {

template <class Ring>
struct Euclidean;

template <>
struct Euclidean<Integer> {
    static Integer quotient(const Integer& a, const Integer& b) {
        return a / b;
    }

    static void normalize(std::vector<Integer>& row, std::size_t pivot) {
        if (row[pivot] < 0) {
            for (auto& x : row) {
                x = -x;
            }
        }
    }
};

template <class F>
struct Euclidean<Polynomial<F>> {
    using R = Polynomial<F>;

    static R quotient(const R& a, const R& b) {
        return a / b;
    }

    static void normalize(std::vector<R>& row, std::size_t pivot) {
        auto lead = row[pivot].coefficients.back();
        for (auto& p : row) {
            for (auto& x : p.coefficients) {
                x /= lead;
            }
        }
    }
};

template <class Ring>
std::vector<std::vector<Ring>> module_basis(std::vector<std::vector<Ring>> rows) {
    if (rows.empty()) {
        return {};
    }
    std::size_t rank = 0, width = rows.front().size();
    for (std::size_t col = 0; col < width && rank < rows.size(); ++col) {
        auto p = rank;
        while (p < rows.size() && rows[p][col] == Ring(0)) {
            ++p;
        }
        if (p == rows.size()) {
            continue;
        }
        std::swap(rows[rank], rows[p]);
        for (std::size_t i = rank + 1; i < rows.size(); ++i) {
            while (rows[i][col] != Ring(0)) {
                auto q = Euclidean<Ring>::quotient(rows[rank][col], rows[i][col]);
                for (std::size_t j = 0; j < width; ++j) {
                    rows[rank][j] -= q * rows[i][j];
                }
                std::swap(rows[rank], rows[i]);
            }
        }
        Euclidean<Ring>::normalize(rows[rank], col);
        for (std::size_t i = 0; i < rank; ++i) {
            auto q = Euclidean<Ring>::quotient(rows[i][col], rows[rank][col]);
            for (std::size_t j = 0; j < width; ++j) {
                rows[i][j] -= q * rows[rank][j];
            }
        }
        ++rank;
    }
    rows.resize(rank);
    return rows;
}

template <class Ring>
std::optional<std::vector<Ring>> module_coordinates(std::vector<Ring> value,
                                                    const std::vector<std::vector<Ring>>& basis) {
    std::vector<Ring> result;
    for (const auto& row : basis) {
        auto p =
            std::find_if(row.begin(), row.end(), [](const Ring& x) { return x != Ring(0); }) - row.begin();
        if (value[p] % row[p] != Ring(0)) {
            return std::nullopt;
        }
        auto c = Euclidean<Ring>::quotient(value[p], row[p]);
        result.push_back(c);
        for (std::size_t j = 0; j < value.size(); ++j) {
            value[j] -= c * row[j];
        }
    }
    for (const auto& x : value) {
        if (x != Ring(0)) {
            return std::nullopt;
        }
    }
    return result;
}

inline std::optional<Integer> to_integer(const Rational& q) {
    if (denominator(q) != 1) {
        return std::nullopt;
    }
    return numerator(q);
}

template <class F>
std::optional<Polynomial<F>> to_polynomial(const RationalFunction<F>& q) {
    if (q.denominator.size() != 1) {
        return std::nullopt;
    }
    auto p = q.numerator;
    for (auto& x : p.coefficients) {
        x /= q.denominator[0];
    }
    return p;
}

template <class Ring>
struct IntegralRealization {
    std::optional<LinearWordModel<Ring>> model;
    std::optional<std::string> counterexample;
};

// Observable coordinates expose actual function values. Closing their PID module
// either yields an integral realization or a word with nonintegral output.
// This is the constructive Q -> Z / K(z) -> K[z] reduction, not residue lifting.
template <class Field, class Ring, class Convert>
IntegralRealization<Ring> integral_realization(const LinearWordModel<Field>& source, Budget& budget,
                                               Convert convert) {
    const auto n = source.dimension();
    std::vector<std::vector<Field>> columns;
    std::vector<std::string> suffixes;
    VectorBasis<Field> backward;
    std::deque<std::pair<std::vector<Field>, std::string>> queue;
    if (backward.add(source.final)) {
        columns.push_back(source.final);
        suffixes.push_back("");
        queue.emplace_back(source.final, "");
    }
    while (!queue.empty()) {
        budget.check();
        auto [column, word] = std::move(queue.front());
        queue.pop_front();
        for (std::size_t c = 0; c < source.alphabet.size(); ++c) {
            auto next = column * transpose(source.transitions[c]);
            if (backward.add(next)) {
                columns.push_back(next);
                suffixes.push_back(source.alphabet[c] + word);
                queue.emplace_back(std::move(next), source.alphabet[c] + word);
            }
        }
    }
    const auto m = columns.size();
    Matrix<Field> b(n, m);
    for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            b(i, j) = columns[j][i];
        }
    }
    LinearWordModel<Field> observable;
    observable.alphabet = source.alphabet;
    observable.initial = source.initial * b;
    auto end = solve_linear(b, source.final);
    if (!end.consistent) {
        throw std::logic_error("backward basis does not contain final vector");
    }
    observable.final = std::move(end.particular);
    for (const auto& transition : source.transitions) {
        auto rhs = transition * b;
        Matrix<Field> a(m, m);
        for (std::size_t j = 0; j < m; ++j) {
            std::vector<Field> col(n);
            for (std::size_t i = 0; i < n; ++i) {
                col[i] = rhs(i, j);
            }
            auto solution = solve_linear(b, col);
            if (!solution.consistent) {
                throw std::logic_error("backward space is not invariant");
            }
            for (std::size_t i = 0; i < m; ++i) {
                a(i, j) = solution.particular[i];
            }
        }
        observable.transitions.push_back(std::move(a));
    }
    std::vector<std::string> words{""};
    std::vector<std::vector<Field>> reachable{observable.initial};
    auto convert_vector = [&](const std::vector<Field>& row, const std::string& word,
                              IntegralRealization<Ring>& result) -> std::optional<std::vector<Ring>> {
        std::vector<Ring> out;
        for (std::size_t i = 0; i < row.size(); ++i) {
            auto v = convert(row[i]);
            if (!v) {
                result.counterexample = word + suffixes[i];
                return std::nullopt;
            }
            out.push_back(std::move(*v));
        }
        return out;
    };
    IntegralRealization<Ring> result;
    auto start = convert_vector(observable.initial, "", result);
    if (!start) {
        return result;
    }
    std::vector<std::vector<Ring>> generators{*start};
    auto basis = module_basis(generators);
    for (;;) {
        budget.check();
        bool enlarged = false;
        for (std::size_t i = 0; i < words.size() && !enlarged; ++i) {
            for (std::size_t c = 0; c < source.alphabet.size(); ++c) {
                auto word = words[i] + source.alphabet[c];
                auto value = reachable[i] * observable.transitions[c];
                auto converted = convert_vector(value, word, result);
                if (!converted) {
                    return result;
                }
                if (!module_coordinates(*converted, basis)) {
                    budget.retain(word.size() + value.size() * (sizeof(Field) + sizeof(Ring)) + 64);
                    generators.push_back(std::move(*converted));
                    words.push_back(word);
                    reachable.push_back(std::move(value));
                    basis = module_basis(generators);
                    enlarged = true;
                    break;
                }
            }
        }
        if (!enlarged) {
            break;
        }
    }
    LinearWordModel<Ring> out;
    out.alphabet = source.alphabet;
    out.initial = *module_coordinates(*start, basis);
    for (const auto& row : basis) {
        std::vector<Field> converted;
        for (const auto& x : row) {
            converted.push_back(Field(x));
        }
        auto final = convert(dot(converted, observable.final));
        if (!final) {
            throw std::logic_error("integral reachable module has nonintegral final weights");
        }
        out.final.push_back(std::move(*final));
    }
    for (const auto& transition : observable.transitions) {
        Matrix<Ring> a(basis.size(), basis.size());
        for (std::size_t i = 0; i < basis.size(); ++i) {
            std::vector<Field> row;
            for (const auto& x : basis[i]) {
                row.push_back(Field(x));
            }
            auto value = row * transition;
            std::vector<Ring> converted;
            for (const auto& x : value) {
                auto v = convert(x);
                if (!v) {
                    throw std::logic_error("module closure failed");
                }
                converted.push_back(std::move(*v));
            }
            auto coordinates = module_coordinates(converted, basis);
            if (!coordinates) {
                throw std::logic_error("module is not closed");
            }
            for (std::size_t j = 0; j < basis.size(); ++j) {
                a(i, j) = (*coordinates)[j];
            }
        }
        out.transitions.push_back(std::move(a));
    }
    result.model = std::move(out);
    return result;
}

} // namespace naive2dp::detail

namespace naive2dp {

struct IntegerWordProblem {
    std::string name = "integer word", alphabet;
    std::function<Integer(std::string_view)> oracle;
    std::size_t oracle_max_length = 12;
    std::optional<std::size_t> max_length, dimension_bound;
    bool empty_is_valid = true;
    WordIO io = WordIO::LengthWord;
    std::optional<std::uint64_t> output_modulus;
    bool runtime_modulus = false;
    std::string custom_main;
    WordExecution execution = WordExecution::Full;
};

inline LearnResult<LinearWordModel<Integer>> learn(const IntegerWordProblem& p, const Options& options = {}) {
    LearnResult<LinearWordModel<Integer>> result;
    detail::Budget budget(options);
    try {
        WordProblem<Rational> rational;
        rational.name = p.name;
        rational.alphabet = p.alphabet;
        rational.oracle_max_length = p.oracle_max_length;
        rational.max_length = p.max_length;
        rational.dimension_bound = p.dimension_bound;
        rational.empty_is_valid = p.empty_is_valid;
        rational.oracle = [&](std::string_view w) { return Rational(p.oracle(w)); };
        detail::WordSession<Rational> session(rational, budget);
        detail::FieldWordLearner<Rational> learner(session);
        for (;;) {
            auto candidate = learner.candidate();
            auto report = detail::validate_words(
                session, [&](std::string_view w) { return candidate.evaluate(w); }, candidate.dimension());
            if (report.passed) {
                auto converted =
                    detail::integral_realization<Rational, Integer>(candidate, budget, detail::to_integer);
                if (converted.model) {
                    result.model = std::move(converted.model);
                    result.validation = std::move(report);
                    result.status =
                        result.validation.certificate.empty() ? Status::Validated : Status::Certified;
                    result.message =
                        "exact integral realization; target equivalence has the reported verification level";
                    break;
                }
                report.counterexample = converted.counterexample;
                session.oracle(*report.counterexample);
            }
            result.validation = report;
            if (!report.counterexample) {
                throw detail::Limit(report.reason);
            }
            result.counterexamples.push_back(*report.counterexample);
            learner.refine(*report.counterexample, candidate);
        }
        budget.stats.states = result.model->dimension();
        budget.stats.nonzeros = result.model->nonzeros();
        if (p.dimension_bound) {
            result.assumptions.push_back("target dimension <= " + std::to_string(*p.dimension_bound));
        }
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

inline ValidationReport verify(const LinearWordModel<Integer>& model, const IntegerWordProblem& p,
                               const Options& options = {}) {
    WordProblem<Integer> word;
    word.alphabet = p.alphabet;
    word.oracle = p.oracle;
    word.oracle_max_length = p.oracle_max_length;
    word.max_length = p.max_length;
    word.empty_is_valid = p.empty_is_valid;
    return verify(model, word, options);
}

} // namespace naive2dp
