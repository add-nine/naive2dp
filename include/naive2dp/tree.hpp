#pragma once

#include "algebra.hpp"
#include <memory>

namespace naive2dp {

struct RootedTree {
    std::vector<long long> labels;
    std::vector<int> parent; // Exactly one -1 root; all other entries are vertex indices.
};

namespace detail {

inline std::pair<std::vector<std::vector<std::size_t>>, std::vector<std::size_t>>
tree_order(const RootedTree& t) {
    auto n = t.labels.size();
    if (!n || t.parent.size() != n) {
        throw std::invalid_argument("invalid tree sizes");
    }
    std::vector<std::vector<std::size_t>> children(n);
    std::size_t root = n;
    for (std::size_t i = 0; i < n; ++i) {
        int p = t.parent[i];
        if (p == -1) {
            if (root != n) {
                throw std::invalid_argument("multiple tree roots");
            }
            root = i;
        } else {
            if (p < 0 || static_cast<std::size_t>(p) >= n || static_cast<std::size_t>(p) == i) {
                throw std::invalid_argument("invalid tree parent");
            }
            children[p].push_back(i);
        }
    }
    if (root == n) {
        throw std::invalid_argument("tree has no root");
    }
    std::vector<std::size_t> order{root};
    for (std::size_t i = 0; i < order.size(); ++i) {
        for (auto v : children[order[i]]) {
            order.push_back(v);
        }
    }
    if (order.size() != n) {
        throw std::invalid_argument("tree is disconnected or cyclic");
    }
    return {std::move(children), std::move(order)};
}
struct TermNode;
using Term = std::shared_ptr<const TermNode>;

struct TermNode {
    bool hole = false;
    long long label = 0;
    Term left, right;
    std::size_t size = 0;
};

inline Term leaf(long long label) {
    return std::make_shared<TermNode>(TermNode{false, label, {}, {}, 1});
}

inline Term hole() {
    return std::make_shared<TermNode>(TermNode{true, 0, {}, {}, 0});
}

inline Term attach(Term left, Term right) {
    auto size = left->size + right->size;
    return std::make_shared<TermNode>(TermNode{false, 0, std::move(left), std::move(right), size});
}

inline Term plug(const Term& context, const Term& value) {
    if (context->hole) {
        return value;
    }
    if (!context->left) {
        return context;
    }
    return attach(plug(context->left, value), plug(context->right, value));
}

inline std::string term_key(const Term& t) {
    if (t->hole) {
        return "#";
    }
    if (!t->left) {
        return "[" + std::to_string(t->label) + "]";
    }
    return "(" + term_key(t->left) + term_key(t->right) + ")";
}

inline Term parse_term(std::string_view s) {
    std::size_t i = 0;
    std::function<Term()> parse = [&]() -> Term {
        if (i >= s.size()) {
            throw std::invalid_argument("invalid term encoding");
        }
        char c = s[i++];
        if (c == '#') {
            return hole();
        }
        if (c == '[') {
            auto end = s.find(']', i);
            if (end == std::string_view::npos) {
                throw std::invalid_argument("invalid leaf encoding");
            }
            auto x = std::stoll(std::string(s.substr(i, end - i)));
            i = end + 1;
            return leaf(x);
        }
        if (c == '(') {
            auto a = parse(), b = parse();
            if (i >= s.size() || s[i++] != ')') {
                throw std::invalid_argument("invalid attachment");
            }
            return attach(a, b);
        }
        throw std::invalid_argument("invalid term");
    };
    auto t = parse();
    if (i != s.size()) {
        throw std::invalid_argument("trailing term data");
    }
    return t;
}

inline RootedTree realize(const Term& term) {
    RootedTree t;
    std::function<std::size_t(const Term&)> add = [&](const Term& a) -> std::size_t {
        if (a->hole) {
            throw std::invalid_argument("cannot evaluate an unfilled context");
        }
        if (!a->left) {
            auto i = t.labels.size();
            t.labels.push_back(a->label);
            t.parent.push_back(-1);
            return i;
        }
        auto u = add(a->left), v = add(a->right);
        t.parent[v] = static_cast<int>(u);
        return u;
    };
    add(term);
    return t;
}

inline Term tree_term(const RootedTree& tree) {
    auto [children, order] = tree_order(tree);
    std::vector<Term> terms(tree.labels.size());
    for (std::size_t i = order.size(); i-- > 0;) {
        auto v = order[i];
        auto t = leaf(tree.labels[v]);
        for (auto u : children[v]) {
            t = attach(t, terms[u]);
        }
        terms[v] = t;
    }
    return terms[order[0]];
}

} // namespace detail

template <class F>
struct TreeProblem {
    std::string name = "rooted tree";
    std::function<F(const RootedTree&)> oracle;
    std::vector<long long> labels{0};
    std::optional<std::pair<long long, long long>> weight_range;
    std::size_t oracle_max_nodes = 10;
    std::optional<std::size_t> max_nodes;
    bool read_labels = false;
    std::string custom_main;
};

template <class F>
struct TreeModel {
    using Scalar = F;
    std::map<long long, std::vector<F>> leaves;
    std::vector<std::vector<F>> leaf_coefficients;
    bool weighted = false;
    std::vector<F> final, tensor;

    std::size_t dimension() const {
        return final.size();
    }

    std::size_t nonzeros() const {
        std::size_t n = 0;
        for (const auto& x : tensor) {
            n += x != F(0);
        }
        return n;
    }

    std::vector<F> leaf_state(long long x) const {
        if (!weighted) {
            auto it = leaves.find(x);
            if (it == leaves.end()) {
                throw std::invalid_argument("unknown tree label");
            }
            return it->second;
        }
        std::vector<F> v(dimension(), F(0));
        F power(1);
        for (const auto& row : leaf_coefficients) {
            for (std::size_t i = 0; i < v.size(); ++i) {
                v[i] += power * row[i];
            }
            power *= F(x);
        }
        return v;
    }

    std::vector<F> join(const std::vector<F>& a, const std::vector<F>& b) const {
        auto r = dimension();
        std::vector<F> c(r, F(0));
        for (std::size_t i = 0; i < r; ++i) {
            if (a[i] != F(0)) {
                for (std::size_t j = 0; j < r; ++j) {
                    if (b[j] != F(0)) {
                        for (std::size_t k = 0; k < r; ++k) {
                            if (tensor[(i * r + j) * r + k] != F(0)) {
                                c[k] += a[i] * b[j] * tensor[(i * r + j) * r + k];
                            }
                        }
                    }
                }
            }
        }
        return c;
    }

    F evaluate(const RootedTree& t) const {
        auto [children, order] = detail::tree_order(t);
        std::vector<std::vector<F>> state(t.labels.size());
        for (std::size_t q = order.size(); q-- > 0;) {
            auto v = order[q];
            state[v] = leaf_state(t.labels[v]);
            for (auto u : children[v]) {
                state[v] = join(state[v], state[u]);
            }
        }
        return dot(state[order[0]], final);
    }
};

namespace detail {

template <class F>
struct TreeSession {
    const TreeProblem<F>& problem;
    Budget& budget;
    Oracle<F> oracle;

    TreeSession(const TreeProblem<F>& p, Budget& b)
        : problem(p)
        , budget(b)
        , oracle(b, [&p](std::string_view key) {
            auto term = parse_term(key);
            if (term->size > p.oracle_max_nodes || (p.max_nodes && term->size > *p.max_nodes)) {
                throw Limit("tree context exceeds oracle size limit");
            }
            auto tree = realize(term);
            for (auto x : tree.labels) {
                if (p.weight_range) {
                    if (x < p.weight_range->first || x > p.weight_range->second) {
                        throw OracleFailure("tree weight outside declared range");
                    }
                } else if (std::find(p.labels.begin(), p.labels.end(), x) == p.labels.end()) {
                    throw OracleFailure("unknown tree label");
                }
            }
            return p.oracle(tree);
        }) {
        if (!p.oracle || p.labels.empty() || p.oracle_max_nodes == 0) {
            throw OracleFailure("invalid tree specification");
        }
        if (p.weight_range && p.weight_range->first > p.weight_range->second) {
            throw OracleFailure("invalid tree weight range");
        }
    }

    F query(const Term& t, bool validation = false) {
        return oracle(term_key(t), validation);
    }
};

template <class F, class Eval>
ValidationReport validate_trees(TreeSession<F>& s, Eval eval) {
    ValidationReport report;
    auto& p = s.problem;
    auto& b = s.budget;
    s.oracle.for_each([&](const std::string& key, const F& value) {
        if (!report.counterexample && eval(parse_term(key)) != value) {
            report.counterexample = key;
        }
    });
    if (report.counterexample) {
        return report;
    }
    auto test = [&](const Term& t, bool random) {
        auto key = term_key(t);
        bool held = s.oracle.heldout(key);
        auto value = s.query(t, true);
        report.heldout_cases += held;
        if (random) {
            ++report.random_cases;
        } else {
            ++report.exhaustive_cases;
        }
        if (eval(t) != value) {
            report.counterexample = key;
            return false;
        }
        return true;
    };
    auto limit = std::min(p.oracle_max_nodes, p.max_nodes.value_or(p.oracle_max_nodes));
    std::vector<long long> labels = p.labels;
    if (p.weight_range) {
        labels = {p.weight_range->first, p.weight_range->second};
        if (p.weight_range->first <= 0 && p.weight_range->second >= 0) {
            labels.push_back(0);
        }
    }
    std::sort(labels.begin(), labels.end());
    labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
    std::vector<std::vector<Term>> levels(limit + 1);
    for (auto x : labels) {
        if (report.exhaustive_cases < b.options.exhaustive_cases) {
            auto t = leaf(x);
            levels[1].push_back(t);
            if (!test(t, false)) {
                return report;
            }
        }
    }
    for (std::size_t n = 2; n <= limit && report.exhaustive_cases < b.options.exhaustive_cases; ++n) {
        for (std::size_t left = 1; left < n && report.exhaustive_cases < b.options.exhaustive_cases; ++left) {
            for (const auto& a : levels[left]) {
                for (const auto& c : levels[n - left]) {
                    if (report.exhaustive_cases >= b.options.exhaustive_cases) {
                        break;
                    }
                    auto t = attach(a, c);
                    levels[n].push_back(t);
                    if (!test(t, false)) {
                        return report;
                    }
                }
                if (report.exhaustive_cases >= b.options.exhaustive_cases) {
                    break;
                }
            }
        }
        report.checked_length = n;
    }
    std::mt19937_64 rng(b.options.seed ^ 0x7ee123ULL);
    for (std::size_t k = 0; k < b.options.random_cases; ++k) {
        auto n = k % 3 == 0 ? limit : 1 + rng() % limit;
        RootedTree t;
        t.labels.resize(n);
        t.parent.resize(n);
        t.parent[0] = -1;
        for (std::size_t i = 0; i < n; ++i) {
            if (p.weight_range) {
                t.labels[i] = std::uniform_int_distribution<long long>(p.weight_range->first,
                                                                       p.weight_range->second)(rng);
            } else {
                t.labels[i] = labels[rng() % labels.size()];
            }
            if (i) {
                t.parent[i] = static_cast<int>(k % 4 == 0 ? i - 1 : k % 4 == 1 ? 0
                                                                               : rng() % i);
            }
        }
        if (!test(tree_term(t), true)) {
            return report;
        }
    }
    report.passed = report.exhaustive_cases + report.random_cases > 0;
    return report;
}

template <class F>
class TreeLearner {
    TreeSession<F>& ctx;
    std::vector<Term> trees, contexts;
    Matrix<F> basis_inv;
    std::size_t degree = 0;

    std::vector<F> projected(const Term& t) {
        std::vector<F> v;
        for (const auto& c : contexts) {
            v.push_back(ctx.query(plug(c, t)));
        }
        return v * basis_inv;
    }

  public:
    explicit TreeLearner(TreeSession<F>& s)
        : ctx(s) {
    }

    TreeModel<F> candidate() {
        auto r = trees.size();
        ctx.budget.memory(checked_product(checked_product(r, r), sizeof(F) * (r + 12)));
        TreeModel<F> m;
        for (const auto& t : trees) {
            m.final.push_back(ctx.query(t));
        }
        m.weighted = ctx.problem.weight_range.has_value();
        if (m.weighted) {
            auto [low, high] = *ctx.problem.weight_range;
            long long base = (low <= 0 && high >= static_cast<long long>(degree)) ? 0 : low;
            if (Integer(base) + degree > high) {
                throw Limit("tree leaf degree exceeds label domain");
            }
            Matrix<F> vand(degree + 1, degree + 1);
            std::vector<std::vector<F>> samples;
            for (std::size_t i = 0; i <= degree; ++i) {
                auto x = base + static_cast<long long>(i);
                F power(1);
                for (std::size_t j = 0; j <= degree; ++j) {
                    vand(i, j) = power;
                    power *= F(x);
                }
                samples.push_back(projected(leaf(x)));
            }
            auto weights = inverse(vand);
            m.leaf_coefficients.assign(degree + 1, std::vector<F>(r, F(0)));
            for (std::size_t i = 0; i <= degree; ++i) {
                for (std::size_t j = 0; j <= degree; ++j) {
                    for (std::size_t k = 0; k < r; ++k) {
                        m.leaf_coefficients[i][k] += weights(i, j) * samples[j][k];
                    }
                }
            }
        } else {
            for (auto x : ctx.problem.labels) {
                m.leaves[x] = projected(leaf(x));
            }
        }
        m.tensor.assign(r * r * r, F(0));
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < r; ++j) {
                auto value = projected(attach(trees[i], trees[j]));
                for (std::size_t k = 0; k < r; ++k) {
                    m.tensor[(i * r + j) * r + k] = value[k];
                }
            }
        }
        return m;
    }

    void add(const Term& p, const Term& c) {
        auto r = trees.size();
        if (r >= ctx.budget.options.max_states) {
            throw Limit("tree state budget exhausted");
        }
        std::vector<F> column, row;
        for (const auto& t : trees) {
            column.push_back(ctx.query(plug(c, t)));
        }
        for (const auto& context : contexts) {
            row.push_back(ctx.query(plug(context, p)));
        }
        basis_inv = extend_inverse(basis_inv, column, row, ctx.query(plug(c, p)));
        trees.push_back(p);
        contexts.push_back(c);
        ctx.budget.retain((2 * r + 1) * sizeof(F) + (p->size + c->size) * sizeof(TermNode));
        ++ctx.budget.stats.refinements;
    }

    void refine(const Term& t, const TreeModel<F>& m) {
        if (trees.empty()) {
            add(t, hole());
            return;
        }
        bool changed = false;
        std::function<std::vector<F>(const Term&)> visit = [&](const Term& a) -> std::vector<F> {
            if (changed) {
                return {};
            }
            std::vector<F> state;
            if (a->left) {
                auto left = visit(a->left);
                if (changed) {
                    return {};
                }
                auto right = visit(a->right);
                if (changed) {
                    return {};
                }
                state = m.join(left, right);
            } else {
                state = m.leaf_state(a->label);
            }
            for (const auto& context : contexts) {
                std::vector<F> column;
                for (const auto& basis : trees) {
                    column.push_back(ctx.query(plug(context, basis)));
                }
                auto truth = ctx.query(plug(context, a));
                if (dot(state, column) == truth) {
                    continue;
                }
                if (!a->left) {
                    if (degree >= ctx.budget.options.max_degree) {
                        throw Limit("tree leaf interpolation degree exhausted");
                    }
                    ++degree;
                    ++ctx.budget.stats.refinements;
                    changed = true;
                    return {};
                }
                auto qa = projected(a->left);
                std::vector<F> partial;
                for (const auto& basis : trees) {
                    partial.push_back(ctx.query(plug(context, attach(basis, a->right))));
                }
                if (dot(qa, partial) != truth) {
                    add(a->left, plug(context, attach(hole(), a->right)));
                    changed = true;
                    return {};
                }
                auto qb = projected(a->right);
                for (std::size_t i = 0; i < trees.size(); ++i) {
                    std::vector<F> row;
                    for (const auto& basis : trees) {
                        row.push_back(ctx.query(plug(context, attach(trees[i], basis))));
                    }
                    if (partial[i] != dot(qb, row)) {
                        add(a->right, plug(context, attach(trees[i], hole())));
                        changed = true;
                        return {};
                    }
                }
                throw std::logic_error("tree witness decomposition failed");
            }
            return state;
        };
        visit(t);
        if (!changed) {
            add(t, hole());
        }
    }
};

} // namespace detail

template <class F>
LearnResult<TreeModel<F>> learn(const TreeProblem<F>& p, const Options& options = {}) {
    static_assert(
        is_field<F>,
        "Tree inference requires field arithmetic; integer oracles are promoted by the umbrella API");
    LearnResult<TreeModel<F>> result;
    detail::Budget budget(options);
    try {
        detail::TreeSession<F> session(p, budget);
        detail::TreeLearner<F> learner(session);
        for (;;) {
            auto model = learner.candidate();
            auto report = detail::validate_trees(
                session, [&](const detail::Term& t) { return model.evaluate(detail::realize(t)); });
            if (report.passed) {
                result.status = Status::Validated;
                result.model = std::move(model);
                result.validation = std::move(report);
                break;
            }
            result.validation = report;
            if (!report.counterexample) {
                throw detail::Limit("no tree validation cases");
            }
            result.counterexamples.push_back(*report.counterexample);
            learner.refine(detail::parse_term(*report.counterexample), model);
        }
        result.message = "subtree/context tensor model; target equivalence is empirical";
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
ValidationReport verify(const TreeModel<F>& m, const TreeProblem<F>& p, const Options& options = {}) {
    detail::Budget budget(options);
    try {
        detail::TreeSession<F> s(p, budget);
        return detail::validate_trees(s,
                                      [&](const detail::Term& t) { return m.evaluate(detail::realize(t)); });
    } catch (const std::exception& e) {
        ValidationReport r;
        r.reason = e.what();
        return r;
    }
}

} // namespace naive2dp
