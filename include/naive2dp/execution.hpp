#pragma once

#include "input.hpp"
#include "word.hpp"
#include <bit>
#include <cmath>

namespace naive2dp {

enum class Schedule { Scan,
                      OrderedScan,
                      Repeat,
                      Range };
enum class ValueAlgebra { IntegerRing,
                          RationalField,
                          PrimeField,
                          Tropical };

struct ExecutionPlan {
    Schedule schedule;
    ValueAlgebra algebra;
    long double operations_per_step, steps, live_cells;
    std::size_t cell_bytes;

    long double total_operations() const {
        return operations_per_step * steps;
    }

    long double storage_bytes() const {
        return live_cells * cell_bytes;
    }

    bool variable_width() const {
        return algebra != ValueAlgebra::PrimeField;
    }
};

namespace detail {

template <class F>
constexpr ValueAlgebra value_algebra() {
    if constexpr (std::is_same_v<F, Integer>) return ValueAlgebra::IntegerRing;
    if constexpr (std::is_same_v<F, Rational>) return ValueAlgebra::RationalField;
    if constexpr (std::is_same_v<F, std::optional<Integer>>) return ValueAlgebra::Tropical;
    return ValueAlgebra::PrimeField;
}

template <class P, class Spec, class Model>
ExecutionPlan plan_execution(const P& problem, const Spec& spec, const LearnResult<Model>& result) {
    using Key = std::conditional_t<std::is_same_v<Spec, TextInput>, std::string, NumericWord>;
    using F = decltype(problem.oracle(std::declval<const Key&>()));
    long double d = std::max<std::size_t>(1, result.statistics.states);
    long double z = std::max<long double>(d, result.statistics.nonzeros);
    ExecutionPlan plan{Schedule::Scan, value_algebra<F>(), z, static_cast<long double>(spec.maximum), z + d, sizeof(F)};
    if constexpr (requires { result.model->transitions.front().data; problem.execution; }) {
        // A scan reads one symbol matrix per step. All matrices stay resident.
        plan.operations_per_step = std::min(z, d * d);
    }
    if constexpr (requires { problem.permutation_input; }) {
        plan.schedule = Schedule::OrderedScan;
        plan.operations_per_step *= std::bit_width(spec.maximum);
        plan.live_cells += spec.maximum * d;
    }
    if constexpr (requires { problem.execution; }) {
        if (problem.execution == WordExecution::Repeat || problem.execution == WordExecution::Range) {
            plan.operations_per_step = d * d * d;
            plan.live_cells += d * d;
            if (problem.execution == WordExecution::Repeat) {
                plan.schedule = Schedule::Repeat;
                plan.steps += std::bit_width(static_cast<std::uint64_t>(spec.argument.maximum));
            } else {
                plan.schedule = Schedule::Range;
                auto depth = std::bit_width(spec.maximum - (spec.maximum != 0));
                plan.steps += static_cast<long double>(spec.argument.maximum) * (depth + 1);
                plan.live_cells += 2.0L * std::exp2(depth) * d * d;
            }
        }
    }
    return plan;
}

} // namespace detail
} // namespace naive2dp
