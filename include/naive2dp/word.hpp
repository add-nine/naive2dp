#pragma once

#include "algebra.hpp"
#include <array>
#include <deque>

namespace naive2dp {

enum class WordIO { Word,
                    LengthWord,
                    LengthModulusWord,
                    Custom };

enum class WordExecution { Full,
                           Scan,
                           Repeat,
                           Range };

template <class F>
struct WordProblem {
    std::string name = "word";
    std::string alphabet;
    std::function<F(std::string_view)> oracle;
    std::size_t oracle_max_length = 12;
    std::optional<std::size_t> max_length;
    std::optional<std::size_t> dimension_bound;
    bool empty_is_valid = true;
    bool boolean_output = false;
    bool derived_oracle = false;
    WordIO io = WordIO::LengthWord;
    std::string custom_main;
    WordExecution execution = WordExecution::Full;
};

struct DfaModel {
    std::vector<std::vector<std::size_t>> transitions;
    std::vector<bool> accepting;
    std::size_t start = 0;
};

template <class F>
struct LinearWordModel {
    using Scalar = F;
    std::string alphabet;
    std::vector<F> initial, final;
    std::vector<Matrix<F>> transitions;
    std::vector<std::string> prefixes, suffixes;
    std::optional<DfaModel> dfa;
    std::vector<F> unary_recurrence, unary_initial;

    std::size_t dimension() const {
        return initial.size();
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& a : transitions) {
            for (const auto& x : a.data) {
                n += x != F(0);
            }
        }
        return n;
    }

    std::size_t symbol(char c) const {
        auto a = alphabet.find(c);
        if (a == std::string::npos) {
            throw std::invalid_argument("symbol outside declared alphabet");
        }
        return a;
    }

    F evaluate(std::string_view word) const {
        if (dfa) {
            auto state = dfa->start;
            for (char c : word) {
                state = dfa->transitions.at(state).at(symbol(c));
            }
            return F(dfa->accepting.at(state) ? 1 : 0);
        }
        auto state = initial;
        for (char c : word) {
            state = state * transitions.at(symbol(c));
        }
        return dot(state, final);
    }

    F repeat(std::string_view word, std::uint64_t repetitions) const {
        auto m = Matrix<F>::identity(dimension());
        for (char c : word) {
            m = m * transitions.at(symbol(c));
        }
        auto v = initial;
        for (; repetitions; repetitions >>= 1, m = m * m) {
            if (repetitions & 1) {
                v = v * m;
            }
        }
        return dot(v, final);
    }
};

// Noncommutative range products. Public ranges are zero-based and half open.
template <class F>
class RangeProduct {
    LinearWordModel<F> model;
    std::size_t n = 1, length = 0;
    std::vector<Matrix<F>> tree;

  public:
    RangeProduct(const LinearWordModel<F>& model, std::string_view word)
        : model(model)
        , length(word.size()) {
        while (n < length) {
            n *= 2;
        }
        tree.assign(2 * n, Matrix<F>::identity(model.dimension()));
        for (std::size_t i = 0; i < length; ++i) {
            tree[n + i] = model.transitions.at(model.symbol(word[i]));
        }
        for (std::size_t i = n; i-- > 1;) {
            tree[i] = tree[2 * i] * tree[2 * i + 1];
        }
    }

    void set(std::size_t i, char c) {
        if (i >= length) {
            throw std::out_of_range("range update index");
        }
        i += n;
        tree[i] = model.transitions.at(model.symbol(c));
        while (i > 1) {
            i /= 2;
            tree[i] = tree[2 * i] * tree[2 * i + 1];
        }
    }

    Matrix<F> product(std::size_t l, std::size_t r) const {
        if (l > r || r > length) {
            throw std::out_of_range("range query indices");
        }
        auto left = Matrix<F>::identity(model.dimension()), right = left;
        for (l += n, r += n; l < r; l /= 2, r /= 2) {
            if (l & 1) {
                left = left * tree[l++];
            }
            if (r & 1) {
                right = tree[--r] * right;
            }
        }
        return left * right;
    }

    F evaluate(std::size_t l, std::size_t r) const {
        return dot(model.initial * product(l, r), model.final);
    }
};

namespace detail {

template <class F>
void validate_spec(const WordProblem<F>& p) {
    if (p.alphabet.empty() || !p.oracle) {
        throw OracleFailure("alphabet and oracle are required");
    }
    std::set<char> chars(p.alphabet.begin(), p.alphabet.end());
    if (chars.size() != p.alphabet.size()) {
        throw OracleFailure("alphabet contains duplicate symbols");
    }
    if (p.max_length && *p.max_length < p.oracle_max_length) {
        // Queries are clamped to the declared domain by the session.
    }
}

template <class F>
class WordSession {
  public:
    const WordProblem<F>& problem;
    Budget& budget;
    std::size_t horizon;
    Oracle<F> oracle;

    WordSession(const WordProblem<F>& p, Budget& b)
        : problem(p)
        , budget(b)
        , horizon(std::min(p.oracle_max_length, p.max_length.value_or(p.oracle_max_length)))
        , oracle(
              b,
              [this](std::string_view w) {
                  if (w.size() > horizon) {
                      throw Limit("Hankel query exceeds the oracle size limit");
                  }
                  for (char c : w) {
                      if (problem.alphabet.find(c) == std::string::npos) {
                          throw OracleFailure("query contains an invalid symbol");
                      }
                  }
                  if (w.empty() && !problem.empty_is_valid) {
                      return F(0);
                  }
                  auto value = problem.oracle(w);
                  if (problem.boolean_output && value != F(0) && value != F(1)) {
                      throw OracleFailure("Boolean oracle returned a value other than zero or one");
                  }
                  return value;
              },
              p.derived_oracle) {
        validate_spec(p);
    }
};

template <class F, class Evaluate>
ValidationReport validate_words(WordSession<F>& session, Evaluate evaluate, std::size_t rank,
                                bool check_cache = true) {
    auto& p = session.problem;
    auto& b = session.budget;
    ValidationReport report;
    report.dimension_bound = p.dimension_bound;
    if (check_cache) {
        session.oracle.for_each([&](const std::string& w, const F& value) {
            if (!report.counterexample && evaluate(w) != value) {
                report.counterexample = w;
            }
        });
    }
    if (report.counterexample) {
        report.reason = "candidate disagrees with an observed answer";
        return report;
    }
    std::optional<std::size_t> certificate_length;
    if (p.dimension_bound) {
        if (*p.dimension_bound == 0 && rank == 0) {
            certificate_length = 0;
        } else if (*p.dimension_bound <= std::numeric_limits<std::size_t>::max() - rank) {
            certificate_length = *p.dimension_bound + rank - 1;
        }
    }
    std::size_t completed = 0;
    bool exhausted_all = true;
    auto test = [&](const std::string& w, bool random) {
        b.check();
        bool heldout = session.oracle.heldout(w);
        auto value = session.oracle(w, true);
        if (random) {
            ++report.random_cases;
        } else {
            ++report.exhaustive_cases;
        }
        report.heldout_cases += heldout;
        if (evaluate(w) != value) {
            report.counterexample = w;
            return false;
        }
        return true;
    };
    // Stream a depth at a time: no exponentially large frontier allocation.
    for (std::size_t n = 0; n <= session.horizon; ++n) {
        bool depth_complete = true;
        std::string word(n, p.alphabet[0]);
        std::function<void(std::size_t)> visit = [&](std::size_t i) {
            if (!depth_complete || report.counterexample) {
                return;
            }
            if (i == n) {
                if (report.exhaustive_cases >= b.options.exhaustive_cases) {
                    depth_complete = false;
                    return;
                }
                test(word, false);
                return;
            }
            for (char c : p.alphabet) {
                word[i] = c;
                visit(i + 1);
                if (!depth_complete || report.counterexample) {
                    break;
                }
            }
        };
        visit(0);
        if (report.counterexample) {
            report.reason = "exhaustive validation found a counterexample";
            return report;
        }
        if (!depth_complete) {
            exhausted_all = false;
            break;
        }
        completed = n;
        if (n == session.horizon) {
            break;
        }
    }
    report.checked_length = completed;
    report.complete_domain = p.max_length && *p.max_length <= session.horizon && exhausted_all;
    if (!report.complete_domain && p.dimension_bound && rank > *p.dimension_bound) {
        throw OracleFailure("observed rank exceeds the declared dimension upper bound");
    }
    if (report.complete_domain) {
        report.certificate = "exhaustive declared input domain";
    } else if (certificate_length && completed >= *certificate_length && report.exhaustive_cases) {
        report.certificate = "all words through D + r - 1, conditional on the declared dimension bound";
    }
    std::mt19937_64 rng(b.options.seed ^ 0xd1ff3e3eULL);
    for (std::size_t k = 0; k < b.options.random_cases; ++k) {
        std::size_t n = session.horizon ? rng() % (session.horizon + 1) : 0;
        if (k % 4 == 0) {
            n = session.horizon;
        }
        std::string word(n, p.alphabet[0]);
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t a;
            if (k % 4 == 1) {
                a = k % p.alphabet.size();
            } else if (k % 4 == 2) {
                a = (i / std::max<std::size_t>(1, n / 3) + k) % p.alphabet.size();
            } else {
                a = rng() % p.alphabet.size();
            }
            word[i] = p.alphabet[a];
        }
        if (!test(word, true)) {
            report.reason = "independent validation found a counterexample";
            return report;
        }
    }
    report.passed = report.exhaustive_cases + report.random_cases > 0;
    if (!report.passed) {
        report.reason = "no validation cases were requested";
    }
    return report;
}

template <class F>
class FieldWordLearner {
    WordSession<F>& ctx;
    std::vector<std::string> prefixes, suffixes;
    Matrix<F> basis_inv;

  public:
    explicit FieldWordLearner(WordSession<F>& s)
        : ctx(s) {
    }

    LinearWordModel<F> candidate() {
        auto r = prefixes.size(), k = ctx.problem.alphabet.size();
        ctx.budget.check();
        ctx.budget.memory(checked_product(checked_product(r, r), sizeof(F) * (k + 8)));
        LinearWordModel<F> m;
        m.alphabet = ctx.problem.alphabet;
        m.prefixes = prefixes;
        m.suffixes = suffixes;
        std::vector<F> first;
        for (const auto& e : suffixes) {
            first.push_back(ctx.oracle(e));
        }
        m.initial = first * basis_inv;
        for (const auto& p : prefixes) {
            m.final.push_back(ctx.oracle(p));
        }
        for (char c : m.alphabet) {
            Matrix<F> shifted(r, r);
            for (std::size_t i = 0; i < r; ++i) {
                for (std::size_t j = 0; j < r; ++j) {
                    shifted(i, j) = ctx.oracle(prefixes[i] + c + suffixes[j]);
                }
            }
            m.transitions.push_back(shifted * basis_inv);
        }
        return m;
    }

    void add_basis(const std::string& p, const std::string& e) {
        auto r = prefixes.size();
        if (r >= ctx.budget.options.max_states) {
            throw Limit("state budget exhausted");
        }
        ctx.budget.memory(checked_product((r + 1) * (r + 1), sizeof(F) * 8));
        std::vector<F> column, row;
        for (const auto& q : prefixes) {
            column.push_back(ctx.oracle(q + e));
        }
        for (const auto& f : suffixes) {
            row.push_back(ctx.oracle(p + f));
        }
        auto next = extend_inverse(basis_inv, column, row, ctx.oracle(p + e));
        ctx.budget.retain((2 * r + 1) * sizeof(F) + p.size() + e.size() + 64);
        basis_inv = std::move(next);
        prefixes.push_back(p);
        suffixes.push_back(e);
        ++ctx.budget.stats.refinements;
    }

    void refine(std::string word, const LinearWordModel<F>& m) {
        // Minimize a discovered witness before asking about its contexts. This
        // both reduces oracle cost and leaves room for distinguishing suffixes.
        for (std::size_t i = 0; i < word.size();) {
            auto shorter = word.substr(0, i) + word.substr(i + 1);
            if (m.evaluate(shorter) != ctx.oracle(shorter)) {
                word = std::move(shorter);
                i = 0;
            } else {
                ++i;
            }
        }
        if (prefixes.empty()) {
            auto split = word.size() / 2;
            add_basis(word.substr(0, split), word.substr(split));
            return;
        }
        auto coordinates = m.initial;
        std::string prefix;
        for (char c : word) {
            auto next = coordinates * m.transitions[m.symbol(c)];
            for (const auto& suffix : suffixes) {
                std::vector<F> column;
                for (const auto& p : prefixes) {
                    column.push_back(ctx.oracle(p + suffix));
                }
                if (dot(next, column) != ctx.oracle(prefix + c + suffix)) {
                    add_basis(prefix, std::string(1, c) + suffix);
                    return;
                }
            }
            prefix += c;
            coordinates = std::move(next);
        }
        add_basis(word, "");
    }

    WordSession<F>& session() {
        return ctx;
    }
};

template <class F>
std::optional<LinearWordModel<F>> finite_domain_model(WordSession<F>& session) {
    const auto& p = session.problem;
    auto& b = session.budget;
    if (!p.max_length || *p.max_length > session.horizon) {
        return {};
    }
    std::size_t count = 1, layer = 1;
    auto cap = std::min(b.options.exhaustive_cases, b.options.max_states);
    if (count > cap) {
        return {};
    }
    for (std::size_t i = 0; i < *p.max_length; ++i) {
        if (layer > cap / p.alphabet.size()) {
            return {};
        }
        layer *= p.alphabet.size();
        if (layer > cap - count) {
            return {};
        }
        count += layer;
    }
    b.memory(checked_product(checked_product(count, count), sizeof(F) * (p.alphabet.size() + 2)));
    std::vector<std::string> words{""};
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (words[i].size() < *p.max_length) {
            for (char c : p.alphabet) {
                words.push_back(words[i] + c);
            }
        }
    }
    std::map<std::string, std::size_t> id;
    for (std::size_t i = 0; i < words.size(); ++i) {
        id[words[i]] = i;
    }
    LinearWordModel<F> m;
    m.alphabet = p.alphabet;
    m.initial.assign(words.size(), F(0));
    m.initial[0] = F(1);
    for (const auto& w : words) {
        m.final.push_back(session.oracle(w));
    }
    m.transitions.assign(p.alphabet.size(), Matrix<F>(words.size(), words.size()));
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (words[i].size() < *p.max_length) {
            for (std::size_t c = 0; c < p.alphabet.size(); ++c) {
                m.transitions[c](i, id.at(words[i] + p.alphabet[c])) = F(1);
            }
        }
    }
    return m;
}

template <class F>
std::vector<F> berlekamp_massey(const std::vector<F>& sequence) {
    std::vector<F> c{F(1)}, b{F(1)};
    std::size_t length = 0, shift = 1;
    F last(1);
    for (std::size_t n = 0; n < sequence.size(); ++n) {
        F discrepancy = sequence[n];
        for (std::size_t i = 1; i < c.size() && i <= n; ++i) {
            discrepancy += c[i] * sequence[n - i];
        }
        if (discrepancy == F(0)) {
            ++shift;
            continue;
        }
        auto old = c;
        F factor = discrepancy / last;
        if (c.size() < b.size() + shift) {
            c.resize(b.size() + shift, F(0));
        }
        for (std::size_t i = 0; i < b.size(); ++i) {
            c[i + shift] -= factor * b[i];
        }
        if (2 * length <= n) {
            length = n + 1 - length;
            b = std::move(old);
            last = discrepancy;
            shift = 1;
        } else {
            ++shift;
        }
    }
    c.resize(length + 1, F(0));
    c.erase(c.begin());
    for (auto& x : c) {
        x = -x;
    }
    return c;
}

template <class F>
LinearWordModel<F> companion_model(const std::string& alphabet, const std::vector<F>& values,
                                   const std::vector<F>& recurrence) {
    auto r = recurrence.size();
    LinearWordModel<F> m;
    m.alphabet = alphabet;
    m.initial.assign(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(r));
    m.final.assign(r, F(0));
    if (r) {
        m.final[0] = F(1);
    }
    Matrix<F> a(r, r);
    for (std::size_t i = 1; i < r; ++i) {
        a(i, i - 1) = F(1);
    }
    for (std::size_t j = 0; j < r; ++j) {
        a(r - 1 - j, r - 1) = recurrence[j];
    }
    m.transitions.push_back(std::move(a));
    m.unary_recurrence = recurrence;
    m.unary_initial = m.initial;
    return m;
}

template <class F>
std::optional<std::string> equivalence_witness(const LinearWordModel<F>& a, const LinearWordModel<F>& b,
                                               Budget& budget) {
    if (a.alphabet != b.alphabet) {
        throw std::invalid_argument("equivalence alphabet mismatch");
    }
    auto n = a.dimension(), m = b.dimension();
    VectorBasis<F> basis;
    auto v = a.initial;
    v.insert(v.end(), b.initial.begin(), b.initial.end());
    std::deque<std::pair<std::vector<F>, std::string>> queue;
    if (basis.add(v)) {
        queue.emplace_back(v, "");
    }
    while (!queue.empty()) {
        budget.check();
        auto [row, word] = std::move(queue.front());
        queue.pop_front();
        F value(0);
        for (std::size_t i = 0; i < n; ++i) {
            value += row[i] * a.final[i];
        }
        for (std::size_t i = 0; i < m; ++i) {
            value -= row[n + i] * b.final[i];
        }
        if (value != F(0)) {
            return word;
        }
        for (std::size_t c = 0; c < a.alphabet.size(); ++c) {
            std::vector<F> av(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(n));
            std::vector<F> bv(row.begin() + static_cast<std::ptrdiff_t>(n), row.end());
            av = av * a.transitions[c];
            bv = bv * b.transitions[c];
            av.insert(av.end(), bv.begin(), bv.end());
            if (basis.add(av)) {
                queue.emplace_back(std::move(av), word + a.alphabet[c]);
            }
        }
    }
    return std::nullopt;
}

template <class F>
std::optional<DfaModel> try_dfa(WordSession<F>& s, const LinearWordModel<F>& target) {
    if (!s.problem.boolean_output || !s.budget.options.compare_dfa) {
        return std::nullopt;
    }
    std::vector<std::string> p{""}, e{""};
    auto row = [&](const std::string& w) {
        std::vector<bool> r;
        for (const auto& t : e) {
            r.push_back(s.oracle(w + t) == F(1));
        }
        return r;
    };
    try {
        for (std::size_t iteration = 0; iteration < s.budget.options.max_states; ++iteration) {
            s.budget.check();
            bool changed = false;
            std::map<std::vector<bool>, std::size_t> representatives;
            for (std::size_t i = 0; i < p.size(); ++i) {
                representatives.emplace(row(p[i]), i);
            }
            for (std::size_t i = 0; i < p.size() && !changed; ++i) {
                for (char c : s.problem.alphabet) {
                    if (!representatives.contains(row(p[i] + c))) {
                        p.push_back(p[i] + c);
                        changed = true;
                        break;
                    }
                }
            }
            if (changed) {
                continue;
            }
            for (std::size_t i = 0; i < p.size() && !changed; ++i) {
                for (std::size_t j = 0; j < i && !changed; ++j) {
                    if (row(p[i]) == row(p[j])) {
                        for (char c : s.problem.alphabet) {
                            auto ri = row(p[i] + c), rj = row(p[j] + c);
                            for (std::size_t k = 0; k < e.size(); ++k) {
                                if (ri[k] != rj[k]) {
                                    e.push_back(std::string(1, c) + e[k]);
                                    changed = true;
                                    break;
                                }
                            }
                            if (changed) {
                                break;
                            }
                        }
                    }
                }
            }
            if (changed) {
                continue;
            }
            std::vector<std::string> reps;
            std::map<std::vector<bool>, std::size_t> ids;
            for (const auto& w : p) {
                if (!ids.contains(row(w))) {
                    ids[row(w)] = reps.size();
                    reps.push_back(w);
                }
            }
            if (reps.size() > s.budget.options.max_states) {
                return std::nullopt;
            }
            DfaModel dfa;
            dfa.start = ids.at(row(""));
            LinearWordModel<F> linear;
            linear.alphabet = s.problem.alphabet;
            linear.initial.assign(reps.size(), F(0));
            linear.initial[dfa.start] = F(1);
            linear.transitions.assign(linear.alphabet.size(), Matrix<F>(reps.size(), reps.size()));
            for (std::size_t i = 0; i < reps.size(); ++i) {
                dfa.accepting.push_back(s.oracle(reps[i]) == F(1));
                linear.final.push_back(F(dfa.accepting.back() ? 1 : 0));
                std::vector<std::size_t> next;
                for (std::size_t c = 0; c < linear.alphabet.size(); ++c) {
                    auto j = ids.at(row(reps[i] + linear.alphabet[c]));
                    next.push_back(j);
                    linear.transitions[c](i, j) = F(1);
                }
                dfa.transitions.push_back(std::move(next));
            }
            auto witness = equivalence_witness(target, linear, s.budget);
            if (!witness) {
                return dfa;
            }
            if (witness->size() > s.horizon) {
                return std::nullopt;
            }
            for (std::size_t k = 0; k <= witness->size(); ++k) {
                auto pre = witness->substr(0, k);
                if (std::find(p.begin(), p.end(), pre) == p.end()) {
                    p.push_back(std::move(pre));
                }
            }
        }
    } catch (const Limit&) {
        return std::nullopt;
    }
    return std::nullopt;
}

template <class F>
LinearWordModel<F> reachable_reduction(const LinearWordModel<F>& source, Budget& budget) {
    VectorBasis<F> basis;
    std::vector<std::vector<F>> rows;
    std::deque<std::vector<F>> pending;
    if (basis.add(source.initial)) {
        rows.push_back(source.initial);
        pending.push_back(source.initial);
    }
    while (!pending.empty()) {
        budget.check();
        auto row = std::move(pending.front());
        pending.pop_front();
        for (const auto& a : source.transitions) {
            auto next = row * a;
            if (basis.add(next)) {
                rows.push_back(next);
                pending.push_back(std::move(next));
            }
        }
    }
    Matrix<F> b(rows.size(), source.dimension());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::size_t j = 0; j < source.dimension(); ++j) {
            b(i, j) = rows[i][j];
        }
    }
    auto bt = transpose(b);
    auto coordinates = [&](const std::vector<F>& row) {
        auto solution = solve_linear(bt, row);
        if (!solution.consistent) {
            throw std::logic_error("reachable reduction invariant failed");
        }
        return solution.particular;
    };
    LinearWordModel<F> out;
    out.alphabet = source.alphabet;
    out.initial = coordinates(source.initial);
    for (const auto& row : rows) {
        out.final.push_back(dot(row, source.final));
    }
    for (const auto& a : source.transitions) {
        Matrix<F> reduced(rows.size(), rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto values = coordinates(rows[i] * a);
            for (std::size_t j = 0; j < rows.size(); ++j) {
                reduced(i, j) = values[j];
            }
        }
        out.transitions.push_back(std::move(reduced));
    }
    out.prefixes = source.prefixes;
    out.suffixes = source.suffixes;
    return out;
}

template <class F>
LinearWordModel<F> optimize_linear(const LinearWordModel<F>& source, Budget& budget) {
    auto out = reachable_reduction(source, budget);
    std::swap(out.initial, out.final);
    for (auto& a : out.transitions) {
        a = transpose(a);
    }
    out = reachable_reduction(out, budget);
    std::swap(out.initial, out.final);
    for (auto& a : out.transitions) {
        a = transpose(a);
    }
    if (out.nonzeros() + out.dimension() < source.nonzeros() + source.dimension()) {
        return out;
    }
    return source;
}

} // namespace detail

template <class F>
ValidationReport verify(const LinearWordModel<F>& model, const WordProblem<F>& problem,
                        const Options& options = {}) {
    detail::Budget b(options);
    try {
        detail::WordSession<F> session(problem, b);
        return detail::validate_words(
            session, [&](std::string_view w) { return model.evaluate(w); }, model.dimension());
    } catch (const std::exception& e) {
        ValidationReport r;
        r.reason = e.what();
        return r;
    }
}

template <class F>
LearnResult<LinearWordModel<F>> learn(const WordProblem<F>& problem, const Options& options = {}) {
    static_assert(is_field<F>, "WordProblem requires a field; use IntegerWordProblem for integer oracles");
    LearnResult<LinearWordModel<F>> result;
    detail::Budget budget(options);
    try {
        detail::WordSession<F> session(problem, budget);
        if (auto finite = detail::finite_domain_model(session)) {
            auto report = detail::validate_words(
                session, [&](std::string_view w) { return finite->evaluate(w); }, finite->dimension());
            if (!report.complete_domain || !report.passed) {
                throw std::logic_error("finite-domain construction failed validation");
            }
            result.status = Status::Certified;
            result.model = std::move(finite);
            result.validation = std::move(report);
            result.message = "exact finite-domain prefix model";
            budget.stats.states = result.model->dimension();
            budget.stats.nonzeros = result.model->nonzeros();
            detail::finish(result, budget);
            return result;
        }
        if (problem.dimension_bound) {
            result.assumptions.push_back("target dimension <= " + std::to_string(*problem.dimension_bound));
        }
        if (!problem.empty_is_valid) {
            result.assumptions.push_back("invalid empty word is extended with value zero");
        }
        if (problem.alphabet.size() == 1) {
            std::vector<F> values;
            std::size_t wanted = std::min<std::size_t>(session.horizon + 1, 4);
            for (;;) {
                while (values.size() < wanted) {
                    values.push_back(session.oracle(std::string(values.size(), problem.alphabet[0])));
                }
                auto model =
                    detail::companion_model(problem.alphabet, values, detail::berlekamp_massey(values));
                auto validation = detail::validate_words(
                    session, [&](std::string_view w) { return model.evaluate(w); }, model.dimension());
                if (validation.passed) {
                    result.status = validation.certificate.empty() ? Status::Validated : Status::Certified;
                    result.model = std::move(model);
                    result.validation = std::move(validation);
                    break;
                }
                result.validation = validation;
                if (!validation.counterexample) {
                    throw detail::Limit(validation.reason);
                }
                result.counterexamples.push_back(*validation.counterexample);
                ++budget.stats.refinements;
                auto next = std::max(wanted * 2, validation.counterexample->size() + 1);
                wanted = std::min(session.horizon + 1, next);
                if (wanted <= values.size()) {
                    throw detail::Limit("unary samples cannot resolve the counterexample");
                }
            }
        } else {
            detail::FieldWordLearner<F> learner(session);
            for (;;) {
                auto model = learner.candidate();
                auto validation = detail::validate_words(
                    session, [&](std::string_view w) { return model.evaluate(w); }, model.dimension());
                if (validation.passed) {
                    auto dfa = detail::try_dfa(session, model);
                    // DFA comparison can discover new answers after validation.
                    // Feed any contradiction back to the original Hankel basis.
                    std::optional<std::string> observed;
                    session.oracle.for_each([&](const std::string& word, const F& answer) {
                        if (!observed && model.evaluate(word) != answer) {
                            observed = word;
                        }
                    });
                    if (observed) {
                        result.counterexamples.push_back(*observed);
                        learner.refine(*observed, model);
                        continue;
                    }
                    model = detail::optimize_linear(model, budget);
                    if (dfa) {
                        model.dfa = std::move(dfa);
                    }
                    budget.check();
                    result.status = validation.certificate.empty() ? Status::Validated : Status::Certified;
                    result.model = std::move(model);
                    result.validation = std::move(validation);
                    break;
                }
                result.validation = validation;
                if (!validation.counterexample) {
                    throw detail::Limit(validation.reason);
                }
                result.counterexamples.push_back(*validation.counterexample);
                learner.refine(*validation.counterexample, model);
            }
        }
        budget.stats.states = result.model->dimension();
        budget.stats.nonzeros = result.model->nonzeros();
        result.message = result.validation.certificate.empty()
                             ? "independent tests passed; equivalence is unproved"
                             : result.validation.certificate;
    } catch (const detail::OracleFailure& e) {
        result.status = Status::OracleError;
        result.message = e.what();
        result.model.reset();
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

} // namespace naive2dp
