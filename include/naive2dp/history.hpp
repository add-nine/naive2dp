#pragma once

#include "common.hpp"
#include <array>
#include <bit>

namespace naive2dp {

struct SubsequenceHistoryModel {
    static constexpr int max_letters = 12;

    enum Event { Fresh,
                 Same,
                 Revisit };

    bool accept_empty = false, accept_singleton = false;
    // next[event][previous acceptance] describes one selected position.
    std::array<std::array<bool, 2>, 3> next{};

    bool needs_rejected() const {
        bool reachable = !accept_singleton, productive = false;
        for (const auto& row : next) {
            reachable |= !row[1];
            productive |= row[0];
        }
        return reachable && productive;
    }

    template <class F>
    F evaluate(std::string_view word) const {
        std::array<int, 256> id;
        id.fill(-1);
        int k = 0;
        for (unsigned char c : word)
            if (id[c] < 0) id[c] = k++;
        if (k > max_letters) throw std::invalid_argument("history alphabet exceeds the subset DP limit");
        const int masks = 1 << k;
        using Counts = std::array<F, 2>;
        std::vector<Counts> total(masks), ending(k * masks);
        int used = 0;
        F result(accept_empty ? 1 : 0);
        for (unsigned char c : word) {
            int x = id[c], bit = 1 << x;
            used |= bit;
            for (int mask = used; mask; mask = (mask - 1) & used) {
                if (!(mask & bit)) continue;
                auto& last = ending[x * masks + mask];
                Counts add{};
                if (mask == bit) add[accept_singleton] += F(1);
                for (int q = 0; q < 2; ++q) {
                    add[next[Fresh][q]] += total[mask ^ bit][q];
                    add[next[Same][q]] += last[q];
                    add[next[Revisit][q]] += total[mask][q] - last[q];
                }
                for (int q = 0; q < 2; ++q) {
                    total[mask][q] += add[q];
                    last[q] += add[q];
                }
                result += add[1];
            }
        }
        return result;
    }
};

namespace detail {

// Invert the sum over subsets of positions. Two masks that spell the same
// word contribute separately, while their oracle call is shared by the cache.
template <class F, class Query>
std::optional<SubsequenceHistoryModel> fit_history(std::string_view alphabet, std::size_t horizon, bool empty, Query query) {
    SubsequenceHistoryModel m;
    m.accept_empty = empty;
    auto accept = [&](std::string_view w) -> int {
        F weight(0);
        unsigned limit = 1U << w.size();
        for (unsigned mask = 0; mask < limit; ++mask) {
            std::string sub;
            for (std::size_t i = 0; i < w.size(); ++i)
                if ((mask >> i) & 1U) sub += w[i];
            F y = sub.empty() ? F(empty ? 1 : 0) : query(sub);
            if ((w.size() - std::popcount(mask)) % 2) weight -= y;
            else weight += y;
        }
        return weight == F(0) ? 0 : weight == F(1) ? 1
                                                   : -1;
    };

    int singleton = accept(alphabet.substr(0, 1));
    if (singleton < 0) return {};
    m.accept_singleton = singleton;
    for (char c : alphabet)
        if (query(std::string(1, c)) != F(int(empty) + singleton)) return {};

    int observed[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
    std::string w(1, alphabet[0]);
    // Restricted growth strings enumerate all equality patterns once.
    auto extend = [&](auto&& self, int used, int previous) -> bool {
        if (w.size() == std::min<std::size_t>(5, horizon)) return true;
        for (int i = 0; i < std::min<int>(used + 1, alphabet.size()); ++i) {
            auto event = i == used ? m.Fresh : w.back() == alphabet[i] ? m.Same
                                                                       : m.Revisit;
            w += alphabet[i];
            int q = accept(w);
            int& known = observed[event][previous];
            if (q < 0 || (known >= 0 && known != q)) return false;
            known = q;
            if (!self(self, used + (i == used), q)) return false;
            w.pop_back();
        }
        return true;
    };
    if (!extend(extend, 1, singleton)) return {};

    bool uses_history = false;
    for (int q = 0; q < 2; ++q) {
        auto fresh = observed[m.Fresh][q], revisit = observed[m.Revisit][q];
        uses_history |= fresh >= 0 && revisit >= 0 && fresh != revisit;
        for (int e = 0; e < 3; ++e)
            m.next[e][q] = observed[e][q] < 0 ? q : observed[e][q];
    }
    if (!uses_history) return {};
    return m;
}

} // namespace detail
} // namespace naive2dp
