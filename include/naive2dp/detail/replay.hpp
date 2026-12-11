#pragma once

#include "../input.hpp"
#include "../naive.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace naive2dp::detail {

struct ReplayInput {
    std::string text;
    std::optional<std::uint64_t> modulus;
};

inline std::optional<ReplayInput> replay_input(const ArrayInput& s, const NumericWord& a) {
    std::ostringstream out;
    if (s.multiple) out << "1\n";
    out << a.size() << '\n';
    std::optional<std::uint64_t> m;
    if (s.runtime_modulus) {
        m = 1'000'000'000;
        out << *m << '\n';
    }
    for (auto x : a) out << x << ' ';
    return ReplayInput{out.str() + '\n', m};
}

inline std::optional<ReplayInput> replay_input(const TextInput& s, std::string_view w) {
    std::ostringstream out;
    if (s.multiple) out << "1\n";
    std::optional<std::uint64_t> m;
    if (s.runtime_modulus) m = 1'000'000'000;
    if (s.operation == TextOperation::PointUpdates) {
        if (w.empty() || !s.argument.maximum) return {};
        auto wrong = s.alphabet.find_first_not_of(w.front());
        auto first = wrong == std::string::npos ? w.front() : s.alphabet[wrong];
        out << w.size() << " 1\n";
        if (m) out << *m << '\n';
        out << first << w.substr(1) << "\n1 " << w.front() << '\n';
    } else if (s.operation == TextOperation::Repeat) {
        // A replay may choose a smaller base word if the logical word is periodic.
        for (long long k = std::min<long long>(std::max<std::size_t>(w.size(), 1), s.argument.maximum);
             k >= std::max(1LL, s.argument.minimum); --k) {
            if (w.size() % k) continue;
            auto base = w.substr(0, w.size() / k);
            if (!valid_word(base, s)) continue;
            bool same = true;
            for (std::size_t i = base.size(); i < w.size(); ++i)
                if (w[i] != base[i % base.size()]) same = false;
            if (!same) continue;
            if (s.length_prefix) out << base.size() << '\n';
            if (m) out << *m << '\n';
            out << base << '\n'
                << k << '\n';
            return ReplayInput{out.str(), m};
        }
        if (!w.empty() || s.argument.minimum || s.minimum == 0) return {};
        if (s.length_prefix) out << s.minimum << '\n';
        if (m) out << *m << '\n';
        out << std::string(s.minimum, s.alphabet.front()) << "\n0\n";
    } else {
        if (s.length_prefix) out << w.size() << '\n';
        if (m) out << *m << '\n';
        out << w << '\n';
    }
    return ReplayInput{out.str(), m};
}

inline bool replay_requested() {
    auto dir = std::getenv("NAIVE2DP_REPLAY_DIR");
    return dir && *dir;
}

template <class F>
void save_replay(std::size_t id, const ReplayInput& replay, const F& expected) {
    if (!replay_requested()) return;
    auto prefix = std::filesystem::path(std::getenv("NAIVE2DP_REPLAY_DIR")) / std::to_string(id);
    std::ofstream input(prefix.string() + ".in"), output(prefix.string() + ".out");
    input << replay.text;
    print_naive_answer(output, expected, replay.modulus);
    if (!input || !output) throw std::runtime_error("検証用の入出力を書き出せませんでした");
}

} // namespace naive2dp::detail
