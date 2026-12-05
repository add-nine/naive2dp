#pragma once

#include "../permutation.hpp"
#include "ordered.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<PermutationModel<F>>& result, const PermutationProblem<F>& p) {
    return naive2dp::emit_cpp(result, detail::permutation_order_problem(p));
}

} // namespace naive2dp
