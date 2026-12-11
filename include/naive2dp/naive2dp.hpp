#pragma once

#include "auto_tree.hpp"
#include "autolearn.hpp"
#include "codegen.hpp"
#include "codegen/queries.hpp"
#include "grid.hpp"
#include "indexed.hpp"
#include "naive.hpp"
#include "numeric.hpp"
#include "ordered.hpp"
#include "parameter.hpp"
#include "permutation.hpp"
#include "recurrence.hpp"
#include "reroot.hpp"
#include "structured.hpp"
#include "tree.hpp"
#include "tropical.hpp"
#include <variant>

namespace naive2dp {

inline IndexedWordProblem<Rational> promote(const IndexedWordProblem<Integer>& p) {
    IndexedWordProblem<Rational> q;
    q.name = p.name;
    q.alphabet = p.alphabet;
    q.oracle_max_length = p.oracle_max_length;
    q.max_length = p.max_length;
    q.dimension_bound = p.dimension_bound;
    q.max_support = p.max_support;
    q.support_bound = p.support_bound;
    q.custom_main = p.custom_main;
    q.oracle = [f = p.oracle](std::string_view w, std::size_t k) { return Rational(f(w, k)); };
    return q;
}

inline ParametricWordProblem<Rational> promote(const ParametricWordProblem<Integer>& p) {
    ParametricWordProblem<Rational> q;
    q.name = p.name;
    q.alphabet = p.alphabet;
    q.minimum = p.minimum;
    q.maximum = p.maximum;
    q.oracle_max_length = p.oracle_max_length;
    q.max_length = p.max_length;
    q.custom_main = p.custom_main;
    q.oracle = [f = p.oracle](std::string_view w, long long x) { return Rational(f(w, x)); };
    return q;
}

inline auto learn(const IndexedWordProblem<Integer>& p, const Options& o = {}) {
    return learn(promote(p), o);
}

inline auto learn(const ParametricWordProblem<Integer>& p, const Options& o = {}) {
    return learn(promote(p), o);
}

inline auto verify(const IndexedWordModel<Rational>& m, const IndexedWordProblem<Integer>& p,
                   const Options& o = {}) {
    return verify(m, promote(p), o);
}

inline auto verify(const ParametricWordModel<Rational>& m, const ParametricWordProblem<Integer>& p,
                   const Options& o = {}) {
    return verify(m, promote(p), o);
}

inline auto emit_cpp(const LearnResult<IndexedWordModel<Rational>>& r, const IndexedWordProblem<Integer>& p) {
    return emit_cpp(r, promote(p));
}

inline auto emit_cpp(const LearnResult<ParametricWordModel<Rational>>& r,
                     const ParametricWordProblem<Integer>& p) {
    return emit_cpp(r, promote(p));
}

inline TreeProblem<Rational> promote(const TreeProblem<Integer>& p) {
    TreeProblem<Rational> q;
    q.name = p.name;
    q.labels = p.labels;
    q.weight_range = p.weight_range;
    q.oracle_max_nodes = p.oracle_max_nodes;
    q.max_nodes = p.max_nodes;
    q.read_labels = p.read_labels;
    q.custom_main = p.custom_main;
    q.oracle = [f = p.oracle](const RootedTree& t) { return Rational(f(t)); };
    return q;
}

inline SequenceProblem<Rational> promote(const SequenceProblem<Integer>& p) {
    SequenceProblem<Rational> q;
    q.name = p.name;
    q.oracle_max_index = p.oracle_max_index;
    q.max_index = p.max_index;
    q.custom_main = p.custom_main;
    q.oracle = [f = p.oracle](std::size_t n) { return Rational(f(n)); };
    return q;
}

inline MultiSequenceProblem<Rational> promote(const MultiSequenceProblem<Integer>& p) {
    MultiSequenceProblem<Rational> q;
    q.name = p.name;
    q.oracle_max_indices = p.oracle_max_indices;
    q.max_indices = p.max_indices;
    q.custom_main = p.custom_main;
    q.oracle = [f = p.oracle](const auto& point) { return Rational(f(point)); };
    return q;
}

inline auto learn(const TreeProblem<Integer>& p, const Options& o = {}) {
    return learn(promote(p), o);
}

inline auto learn(const SequenceProblem<Integer>& p, const Options& o = {}) {
    return learn(promote(p), o);
}

inline auto learn(const MultiSequenceProblem<Integer>& p, const Options& o = {}) {
    return learn(promote(p), o);
}

inline auto verify(const TreeModel<Rational>& m, const TreeProblem<Integer>& p, const Options& o = {}) {
    return verify(m, promote(p), o);
}

inline auto verify(const RecurrenceModel<Rational>& m, const SequenceProblem<Integer>& p,
                   const Options& o = {}) {
    return verify(m, promote(p), o);
}

inline auto verify(const MultiRecurrenceModel<Rational>& m, const MultiSequenceProblem<Integer>& p,
                   const Options& o = {}) {
    return verify(m, promote(p), o);
}

inline auto emit_cpp(const LearnResult<TreeModel<Rational>>& r, const TreeProblem<Integer>& p) {
    return emit_cpp(r, promote(p));
}

inline auto emit_cpp(const LearnResult<RecurrenceModel<Rational>>& r, const SequenceProblem<Integer>& p) {
    return emit_cpp(r, promote(p));
}

inline auto emit_cpp(const LearnResult<MultiRecurrenceModel<Rational>>& r,
                     const MultiSequenceProblem<Integer>& p) {
    return emit_cpp(r, promote(p));
}
template <class Input, class Value>
struct ProblemFor;

template <class Value>
struct ProblemFor<std::string, Value> {
    using type = WordProblem<Value>;
};

template <>
struct ProblemFor<std::string, Integer> {
    using type = IntegerWordProblem;
};

template <class Value>
struct ProblemFor<NumericWord, Value> {
    using type = NumericProblem<Value>;
};

template <class Value>
struct ProblemFor<RootedTree, Value> {
    using type = TreeProblem<Value>;
};

template <class Value>
struct ProblemFor<std::size_t, Value> {
    using type = SequenceProblem<Value>;
};

template <class Value>
struct ProblemFor<std::vector<std::size_t>, Value> {
    using type = MultiSequenceProblem<Value>;
};
template <class Input, class Value>
using ProblemSpec = typename ProblemFor<Input, Value>::type;
template <class F>
using ModelIR = std::variant<LinearWordModel<F>, NumericModel<F>, OrderedNumericModel<F>, IndexedWordModel<F>, IndexedNumericModel<F>,
                             TreeModel<F>, TropicalWordModel, TropicalNumericModel, RecurrenceModel<F>,
                             MultiRecurrenceModel<F>, ParametricWordModel<F>, RegisterModel<F>, SubsequenceHistoryModel,
                             MaximumSubsequenceScore, UniqueSubsequenceCount<F>, DistinctIntervalCount, MinimumMergeCost,
                             SubsetSumCount<F>, ConnectedSubtreeCount<F>, detail::SegmentModel, detail::QueryModel, detail::SplitModel, GridModel<F>>;
using Budget = detail::Budget;
template <class Value>
using Oracle = detail::Oracle<Value>;

struct Learner {
    template <class P>
    static auto fit(const P& p, const Options& o = {}) {
        return naive2dp::learn(p, o);
    }
};

struct Verifier {
    template <class M, class P>
    static auto check(const M& m, const P& p, const Options& o = {}) {
        return naive2dp::verify(m, p, o);
    }
};

struct Codegen {
    template <class R, class P>
    static auto cpp(const R& r, const P& p) {
        return naive2dp::emit_cpp(r, p);
    }
};

template <class P>
int run(const P& problem, const Options& options = {}) {
#ifdef NAIVE2DP_NAIVE
    return run_naive(problem);
#else
    auto result = learn(problem, options);
    detail::explain_result(result);
    if (!result) {
        std::cerr << result.message << '\n';
        return 1;
    }
    std::cout << emit_cpp(result, problem);
    return 0;
#endif
}

template <class P, class Main>
    requires std::is_invocable_r_v<int, Main>
int run(const P& problem, Main naive_main, const Options& options = {}) {
#ifdef NAIVE2DP_NAIVE
    return naive_main();
#else
    return run(problem, options);
#endif
}

} // namespace naive2dp
