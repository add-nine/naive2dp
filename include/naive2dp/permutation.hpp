#pragma once

#include "ordered.hpp"

namespace naive2dp {

template <class F>
struct PermutationProblem {
    std::string name = "permutation";
    std::size_t oracle_max_length = 8;
    std::optional<std::size_t> max_length;
    std::function<F(const NumericWord&)> oracle;
    std::string custom_main;
};

namespace detail {

template <class F>
OrderedNumericProblem<F> permutation_order_problem(const PermutationProblem<F>& p) {
    OrderedNumericProblem<F> q;
    q.name = p.name;
    q.oracle_max_length = p.oracle_max_length;
    q.max_length = p.max_length;
    q.oracle = p.oracle;
    q.custom_main = p.custom_main;
    q.permutation_input = true;
    return q;
}

} // namespace detail

template <class F>
using PermutationModel = OrderedNumericModel<F>;

template <class F>
auto learn(const PermutationProblem<F>& p, const Options& options = {}) {
    return naive2dp::learn(detail::permutation_order_problem(p), options);
}

template <class F>
ValidationReport verify(const PermutationModel<F>& model, const PermutationProblem<F>& p, const Options& options = {}) {
    return naive2dp::verify(model, detail::permutation_order_problem(p), options);
}

} // namespace naive2dp
