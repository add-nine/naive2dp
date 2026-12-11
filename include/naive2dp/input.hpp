#pragma once

#include "numeric.hpp"

namespace naive2dp {

struct IntegerInput {
    long long minimum, maximum;
};

inline IntegerInput integer(long long minimum, long long maximum) {
    return {minimum, maximum};
}

enum class TextOperation { Evaluate,
                           Repeat,
                           PointUpdates };

struct TextInput {
    std::string alphabet;
    std::size_t minimum, maximum;
    bool length_prefix = false, multiple = false, runtime_modulus = false;
    TextOperation operation = TextOperation::Evaluate;
    IntegerInput argument{0, 0};
};

struct ArrayInput {
    IntegerInput elements;
    std::size_t minimum, maximum;
    bool permutation = false, multiple = false, runtime_modulus = false;
};

inline TextInput word(std::string alphabet, std::size_t minimum, std::size_t maximum) {
    return {std::move(alphabet), minimum, maximum};
}

inline TextInput sized(TextInput input) {
    input.length_prefix = true;
    return input;
}

inline ArrayInput array(IntegerInput elements, std::size_t minimum, std::size_t maximum) {
    return {elements, minimum, maximum};
}

inline ArrayInput permutation(std::size_t minimum, std::size_t maximum) {
    return {{1, std::numeric_limits<long long>::max()}, minimum, maximum, true};
}

inline TextInput repeat(TextInput input, IntegerInput times) {
    if (input.operation != TextOperation::Evaluate) throw std::invalid_argument("repeat requires a word");
    input.operation = TextOperation::Repeat;
    input.argument = times;
    return input;
}

inline TextInput point_updates(TextInput input, long long maximum_queries) {
    if (input.operation != TextOperation::Evaluate) throw std::invalid_argument("point_updates requires a word");
    input.operation = TextOperation::PointUpdates;
    input.length_prefix = true;
    input.argument = {0, maximum_queries};
    return input;
}

template <class P>
    requires(std::is_same_v<P, TextInput> || std::is_same_v<P, ArrayInput>)
P cases(P input) {
    input.multiple = true;
    return input;
}

// M precedes the data, after the length and query count if present.
template <class P>
    requires(std::is_same_v<P, TextInput> || std::is_same_v<P, ArrayInput>)
P runtime_modulus(P input) {
    input.runtime_modulus = true;
    return input;
}

namespace detail {

inline void check_input(const TextInput& s) {
    if (s.alphabet.empty() || s.alphabet.size() != std::set<char>(s.alphabet.begin(), s.alphabet.end()).size())
        throw OracleFailure("文字集合に空または重複があります");
    if (s.minimum > s.maximum || (!s.length_prefix && s.minimum == 0))
        throw OracleFailure("文字列の長さの範囲を確認してください");
    if (s.argument.minimum < 0 || s.argument.minimum > s.argument.maximum)
        throw OracleFailure("繰り返し回数または更新回数の範囲を確認してください");
    if (s.operation == TextOperation::PointUpdates && s.maximum > (std::size_t(1) << 29))
        throw OracleFailure("一点更新で扱える文字列の長さを超えています");
}

inline void check_input(const ArrayInput& s) {
    if (s.minimum > s.maximum || s.elements.minimum > s.elements.maximum)
        throw OracleFailure("数列の長さまたは要素の範囲を確認してください");
    if (s.permutation && s.maximum > static_cast<std::size_t>(std::numeric_limits<long long>::max()))
        throw OracleFailure("順列の長さが値の範囲を超えています");
}

inline std::size_t logical_max(const TextInput& s) {
    if (s.operation != TextOperation::Repeat) return s.maximum;
    auto k = static_cast<std::uint64_t>(s.argument.maximum);
    // Only the observation horizon needs a bound. The generated solver never expands the word.
    if (k && s.maximum > std::numeric_limits<std::size_t>::max() / k)
        return std::numeric_limits<std::size_t>::max();
    return s.maximum * k;
}

inline std::size_t logical_min(const TextInput& s) {
    if (s.operation != TextOperation::Repeat) return s.minimum;
    return checked_product(s.minimum, static_cast<std::size_t>(s.argument.minimum));
}

// A length is observed only if some legal base and repeat count produce it.
inline std::vector<std::size_t> period_lengths(const TextInput& s, std::size_t n) {
    if (!n) return (!s.minimum || !s.argument.minimum) ? std::vector<std::size_t>{0} : std::vector<std::size_t>{};
    std::vector<std::size_t> periods;
    for (auto k = std::max(1LL, s.argument.minimum); static_cast<std::size_t>(k) <= n && k <= s.argument.maximum; ++k) {
        auto length = n / static_cast<std::size_t>(k);
        if (n % k == 0 && s.minimum <= length && length <= s.maximum) periods.push_back(length);
    }
    return periods;
}

inline bool legal_expansion(const TextInput& s, std::string_view w) {
    if (s.operation != TextOperation::Repeat) return w.size() >= s.minimum && w.size() <= s.maximum;
    for (auto period : period_lengths(s, w.size())) {
        bool same = true;
        for (std::size_t i = period; i < w.size(); ++i)
            if (w[i] != w[i - period]) {
                same = false;
                break;
            }
        if (same) return true;
    }
    return false;
}

inline bool valid_word(std::string_view w, const TextInput& s) {
    return s.minimum <= w.size() && w.size() <= s.maximum && w.find_first_not_of(s.alphabet) == std::string_view::npos;
}

inline bool valid_array(const NumericWord& a, const ArrayInput& s) {
    if (a.size() < s.minimum || a.size() > s.maximum) return false;
    if (!s.permutation) {
        return std::all_of(a.begin(), a.end(), [&](auto x) { return s.elements.minimum <= x && x <= s.elements.maximum; });
    }
    std::vector<bool> seen(a.size());
    for (auto x : a) {
        if (x < 1 || static_cast<std::uint64_t>(x) > a.size() || seen[x - 1]) return false;
        seen[x - 1] = true;
    }
    return true;
}

} // namespace detail
} // namespace naive2dp
