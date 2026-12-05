#pragma once

#include "indexed.hpp"
#include "ordered.hpp"
#include "parameter.hpp"
#include "permutation.hpp"
#include "recurrence.hpp"
#include "tree.hpp"
#include "tropical.hpp"
#include <iostream>

namespace naive2dp {
namespace detail {

template <class T>
void print_naive_answer(std::ostream& out, const T& value,
                        std::optional<std::uint64_t> modulus = {}) {
    if (!modulus) {
        out << value << '\n';
        return;
    }
    if (!*modulus) throw std::invalid_argument("output modulus must be positive");
    if constexpr (requires { T::modulus; }) {
        if (*modulus != T::modulus)
            throw std::invalid_argument("a prime-field oracle is tied to its modulus");
        out << value << '\n';
    } else {
        Rational q(value);
        Integer a = denominator(q), b = *modulus, u = 1, v = 0;
        while (b != 0) {
            Integer t = a / b, next = a - t * b;
            a = b;
            b = next;
            next = u - t * v;
            u = v;
            v = next;
        }
        if (a != 1) throw std::invalid_argument("answer denominator is not invertible modulo the output modulus");
        Integer answer = numerator(q) * u % *modulus;
        if (answer < 0) answer += *modulus;
        out << answer << '\n';
    }
}

inline void print_naive_answer(std::ostream& out, const std::optional<Integer>& value,
                               std::optional<std::uint64_t> = {}) {
    if (value) out << *value << '\n';
    else out << "IMPOSSIBLE\n";
}

template <class P>
int naive_word(const P& p, std::istream& in, std::ostream& out, bool runtime_modulus = false,
               std::optional<std::uint64_t> modulus = {}) {
    if (runtime_modulus != (p.io == WordIO::LengthModulusWord))
        throw std::invalid_argument("runtime modulus requires LengthModulusWord IO");
    std::size_t n = 0;
    if (p.io != WordIO::Word && !(in >> n)) return 1;
    if (runtime_modulus) {
        std::uint64_t m;
        if (!(in >> m)) return 1;
        modulus = m;
    }
    std::string s;
    if ((p.io == WordIO::Word || n) && !(in >> s)) return 1;
    print_naive_answer(out, p.oracle(s), modulus);
    return 0;
}

template <class F>
int naive_input(const WordProblem<F>& p, std::istream& in, std::ostream& out) {
    return naive_word(p, in, out);
}

inline int naive_input(const IntegerWordProblem& p, std::istream& in, std::ostream& out) {
    return naive_word(p, in, out, p.runtime_modulus, p.output_modulus);
}

inline int naive_input(const TropicalWordProblem& p, std::istream& in, std::ostream& out) {
    return naive_word(p, in, out);
}

template <class P>
int naive_numeric(const P& p, std::istream& in, std::ostream& out, bool runtime_modulus = false,
                  std::optional<std::uint64_t> modulus = {}) {
    std::size_t n;
    if (!(in >> n)) return 1;
    if (runtime_modulus) {
        std::uint64_t m;
        if (!(in >> m)) return 1;
        modulus = m;
    }
    NumericWord a(n);
    for (auto& x : a)
        if (!(in >> x)) return 1;
    print_naive_answer(out, p.oracle(a), modulus);
    return 0;
}

template <class F>
int naive_input(const NumericProblem<F>& p, std::istream& in, std::ostream& out) {
    return naive_numeric(p, in, out, p.runtime_modulus, p.output_modulus);
}

template <class F>
int naive_input(const OrderedNumericProblem<F>& p, std::istream& in, std::ostream& out) {
    return naive_numeric(p, in, out);
}

template <class F>
int naive_input(const PermutationProblem<F>& p, std::istream& in, std::ostream& out) {
    return naive_numeric(p, in, out);
}

inline int naive_input(const TropicalNumericProblem& p, std::istream& in, std::ostream& out) {
    return naive_numeric(p, in, out);
}

template <class F>
int naive_input(const ParametricWordProblem<F>& p, std::istream& in, std::ostream& out) {
    std::size_t n;
    long long parameter;
    if (!(in >> n >> parameter)) return 1;
    std::string s;
    if (n && !(in >> s)) return 1;
    print_naive_answer(out, p.oracle(s, parameter));
    return 0;
}

template <class F>
int naive_input(const IndexedWordProblem<F>& p, std::istream& in, std::ostream& out) {
    std::size_t n, k;
    if (!(in >> n >> k)) return 1;
    std::string s;
    if (n && !(in >> s)) return 1;
    print_naive_answer(out, p.oracle(s, k));
    return 0;
}

template <class F>
int naive_input(const IndexedNumericProblem<F>& p, std::istream& in, std::ostream& out) {
    std::size_t n, k;
    if (!(in >> n >> k)) return 1;
    NumericWord a(n);
    for (auto& x : a)
        if (!(in >> x)) return 1;
    print_naive_answer(out, p.oracle(a, k));
    return 0;
}

template <class F>
int naive_input(const TreeProblem<F>& p, std::istream& in, std::ostream& out) {
    std::size_t n;
    if (!(in >> n) || !n || (!p.weight_range && p.labels.empty())) return 1;
    RootedTree t;
    t.labels.assign(n, p.weight_range ? p.weight_range->first : p.labels.front());
    if (p.read_labels)
        for (auto& x : t.labels)
            if (!(in >> x)) return 1;
    std::vector<std::vector<int>> graph(n);
    for (std::size_t i = 1; i < n; ++i) {
        std::size_t u, v;
        if (!(in >> u >> v) || !u || !v || u > n || v > n) return 1;
        graph[u - 1].push_back(v - 1);
        graph[v - 1].push_back(u - 1);
    }
    t.parent.assign(n, -2);
    t.parent[0] = -1;
    std::vector<int> order{0};
    for (std::size_t i = 0; i < order.size(); ++i)
        for (auto u : graph[order[i]])
            if (t.parent[u] == -2) {
                t.parent[u] = order[i];
                order.push_back(u);
            }
    if (order.size() != n) return 1;
    print_naive_answer(out, p.oracle(t));
    return 0;
}

template <class F>
int naive_input(const SequenceProblem<F>& p, std::istream& in, std::ostream& out) {
    std::size_t n;
    if (!(in >> n)) return 1;
    print_naive_answer(out, p.oracle(n));
    return 0;
}

template <class F>
int naive_input(const MultiSequenceProblem<F>& p, std::istream& in, std::ostream& out) {
    std::vector<std::size_t> point(p.max_indices.size());
    for (auto& x : point)
        if (!(in >> x)) return 1;
    print_naive_answer(out, p.oracle(point));
    return 0;
}

} // namespace detail

template <class P>
int run_naive(const P& problem, std::istream& in = std::cin, std::ostream& out = std::cout) {
    bool custom;
    if constexpr (requires { problem.io; }) custom = problem.io == WordIO::Custom;
    else custom = !problem.custom_main.empty();
    if (custom) {
        std::cerr << "独自の入力形式には run(problem, naive_main) で愚直解の入出力を指定してください\n";
        return 1;
    }
    return detail::naive_input(problem, in, out);
}

} // namespace naive2dp
