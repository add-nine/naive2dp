#pragma once

#include "autolearn.hpp"

namespace naive2dp {

// Range endpoints follow the contest input (one based, inclusive).
struct Query {
    int type, l, r;
    auto operator<=>(const Query&) const = default;
};

struct QueryInput {
    TextInput data;
    IntegerInput counts;
    std::vector<int> tags;
    bool distinct_endpoints = false;
    std::optional<int> required_tag;
    std::vector<int> point_character_tags;
    std::optional<std::pair<std::string, std::string>> boolean_words;
};

inline QueryInput queries(TextInput data, IntegerInput counts, std::vector<int> tags) {
    return {std::move(data), counts, std::move(tags)};
}

namespace detail {

inline bool point_character(const QueryInput& s, int tag) {
    return std::find(s.point_character_tags.begin(), s.point_character_tags.end(), tag) != s.point_character_tags.end();
}

inline void check_queries(const QueryInput& s) {
    if (s.data.alphabet.empty() || s.data.minimum > s.data.maximum || s.data.maximum >= (1U << 29) ||
        s.data.multiple || s.data.runtime_modulus || s.data.operation != TextOperation::Evaluate ||
        s.counts.minimum < 0 || s.counts.minimum > s.counts.maximum || s.tags.empty())
        throw OracleFailure("クエリの入力仕様を確認してください");
    if (s.boolean_words && (s.boolean_words->first.empty() || s.boolean_words->second.empty() || s.boolean_words->first == s.boolean_words->second))
        throw OracleFailure("真偽の出力には異なる二つの文字列が必要です");
    std::set<int> tags(s.tags.begin(), s.tags.end());
    std::set<char> letters(s.data.alphabet.begin(), s.data.alphabet.end());
    if (tags.size() != s.tags.size() || letters.size() != s.data.alphabet.size() ||
        (s.required_tag && !tags.contains(*s.required_tag))) throw OracleFailure("クエリのタグまたは文字集合が不正です");
    for (int tag : s.point_character_tags)
        if (!tags.contains(tag)) throw OracleFailure("未定義のクエリタグです");
}

inline bool valid_queries(const QueryInput& s, std::string_view w, const std::vector<Query>& qs) {
    if (!valid_word(w, s.data) || static_cast<long long>(qs.size()) < s.counts.minimum ||
        static_cast<long long>(qs.size()) > s.counts.maximum) return false;
    bool included = !s.required_tag;
    for (auto q : qs) {
        if (std::find(s.tags.begin(), s.tags.end(), q.type) == s.tags.end() || q.l < 1 || std::size_t(q.l) > w.size()) return false;
        if (point_character(s, q.type)) {
            if (q.r < 0 || q.r > 255 || s.data.alphabet.find(char(q.r)) == std::string::npos) return false;
        } else if (q.r < q.l + int(s.distinct_endpoints) || std::size_t(q.r) > w.size()) return false;
        included |= s.required_tag == q.type;
    }
    return included;
}

template <class T>
std::string query_answer(const T& x, const QueryInput& s) {
    if constexpr (std::is_convertible_v<T, std::string_view>) return std::string(x);
    else if (s.boolean_words) return x ? s.boolean_words->second : s.boolean_words->first;
    else return show(+x);
}

inline std::string query_text(const QueryInput& s, std::string_view w, const std::vector<Query>& qs) {
    std::ostringstream out;
    out << w.size() << ' ' << qs.size() << '\n'
        << w << '\n';
    for (auto q : qs) {
        out << q.type << ' ' << q.l << ' ';
        if (point_character(s, q.type)) out << char(q.r);
        else out << q.r;
        out << '\n';
    }
    return out.str();
}

template <class Fn>
class TranscriptOracle {
    Fn& fn;
    const QueryInput& spec;
    std::map<std::pair<std::string, std::vector<Query>>, std::vector<long long>> cache;

  public:
    Budget budget;

    TranscriptOracle(Fn& f, const QueryInput& s, const Options& o)
        : fn(f)
        , spec(s)
        , budget(o) {
    }

    const std::vector<long long>& ask(const std::string& w, const std::vector<Query>& qs, bool validation = false) {
        budget.check();
        if (!valid_queries(spec, w, qs)) throw Limit("有効なクエリ列で観測できませんでした");
        auto key = std::pair{w, qs};
        auto it = cache.find(key);
        if (it != cache.end()) {
            ++budget.stats.cache_hits;
            return it->second;
        }
        std::vector<long long> ys;
        auto start = budget.elapsed();
        try {
            auto out = fn(w, qs);
            for (auto x : out) {
                auto str = query_answer(x, spec);
                if (spec.boolean_words && str == spec.boolean_words->first) ys.push_back(0);
                else if (spec.boolean_words && str == spec.boolean_words->second) ys.push_back(1);
                else {
                    std::size_t used = 0;
                    auto v = std::stoll(str, &used);
                    if (used != str.size()) throw OracleFailure("整数のクエリ出力を読み取れませんでした");
                    ys.push_back(v);
                }
            }
        } catch (const Limit&) {
            throw;
        } catch (const std::exception& e) {
            throw OracleFailure(std::string("クエリの愚直解: ") + e.what());
        } catch (...) {
            throw OracleFailure("クエリの愚直解で例外が発生しました");
        }
        auto seconds = budget.elapsed() - start;
        budget.stats.oracle_seconds += seconds;
        ++budget.stats.oracle_calls;
        budget.retain(w.size() + qs.size() * sizeof(Query) + ys.size() * sizeof(long long) + 160);
        if (budget.options.record_queries) {
            auto input = query_text(spec, w, qs);
            std::string output;
            for (auto y : ys) output += query_answer(y, spec) + "\n";
            budget.retain(sizeof(QueryRecord) + input.size() + output.size());
            budget.queries.push_back({std::move(input), std::move(output), validation, seconds});
        }
        budget.check();
        return cache.emplace(std::move(key), std::move(ys)).first->second;
    }

    bool fresh(const std::string& w, const std::vector<Query>& qs) const {
        return !cache.contains({w, qs});
    }
};

enum class QueryKind { Read,
                       Swap,
                       Map,
                       Set };

struct QueryAction {
    QueryKind kind;
    std::string image;
};

inline void update_word(std::string& w, Query q, const QueryAction& op, std::string_view alphabet) {
    if (op.kind == QueryKind::Swap) std::swap(w[q.l - 1], w[q.r - 1]);
    if (op.kind == QueryKind::Set) w[q.l - 1] = char(q.r);
    if (op.kind == QueryKind::Map)
        for (int i = q.l - 1; i < q.r; ++i) w[i] = op.image[alphabet.find(w[i])];
}

inline std::vector<QueryAction> possible_updates(const QueryInput& s, int tag) {
    if (point_character(s, tag)) return {{QueryKind::Set, {}}};
    std::vector<QueryAction> result{{QueryKind::Swap, {}}};
    auto& a = s.data.alphabet;
    if (a.size() > 4) return result;
    std::size_t count = 1;
    for (std::size_t i = 0; i < a.size(); ++i) count *= a.size();
    for (std::size_t mask = 0; mask < count; ++mask) {
        auto image = a;
        auto z = mask;
        for (auto& c : image) {
            c = a[z % a.size()];
            z /= a.size();
        }
        result.push_back({QueryKind::Map, std::move(image)});
    }
    return result;
}

struct QueryModel {
    SegmentModel segment;
    std::map<int, QueryAction> actions;
    std::string alphabet;

    std::vector<long long> evaluate(std::string w, const std::vector<Query>& qs) const {
        std::vector<long long> out;
        for (auto q : qs) {
            auto& op = actions.at(q.type);
            if (op.kind == QueryKind::Read) {
                auto sub = std::string_view(w).substr(q.l - 1, q.r - q.l + 1);
                auto y = segment.evaluate(segment_word(sub));
                if (y < std::numeric_limits<long long>::min() || y > std::numeric_limits<long long>::max()) throw Limit("クエリ出力の値域を超えました");
                out.push_back(static_cast<long long>(y));
            } else update_word(w, q, op, alphabet);
        }
        return out;
    }
};

inline Query draw_query(const QueryInput& s, int tag, int n, std::mt19937_64& rng) {
    if (point_character(s, tag)) return {tag, 1 + int(rng() % n), static_cast<unsigned char>(s.data.alphabet[rng() % s.data.alphabet.size()])};
    int l = 1 + rng() % (n - int(s.distinct_endpoints)), r = l + int(s.distinct_endpoints);
    r += rng() % (n - r + 1);
    return {tag, l, r};
}

inline void pad_queries(const QueryInput& s, std::vector<Query>& qs, int n) {
    int tag = s.required_tag.value_or(s.tags.front());
    Query fill{tag, 1, point_character(s, tag) ? static_cast<unsigned char>(s.data.alphabet.front()) : n};
    if (s.required_tag && std::none_of(qs.begin(), qs.end(), [&](auto q) { return q.type == tag; })) qs.push_back(fill);
    while (static_cast<long long>(qs.size()) < s.counts.minimum) qs.push_back(fill);
}

template <class Fn>
LearnResult<QueryModel> learn_queries(const QueryInput& s, Fn& fn, const Options& options) {
    LearnResult<QueryModel> r;
    r.seed = options.seed;
    r.options = options;
    TranscriptOracle oracle(fn, s, options);
    try {
        check_queries(s);
        std::mt19937_64 rng(options.seed);
        auto minimum = std::max(s.data.minimum, std::size_t(1 + s.distinct_endpoints));
        auto horizon = std::min<std::size_t>(12, s.data.maximum);
        if (horizon < minimum || s.counts.minimum > 16 || s.counts.maximum < std::max(2LL, s.counts.minimum + 1))
            throw Limit("クエリを区別するための小入力が足りません");
        auto sample = text_samples(s.data);
        auto word = [&](std::size_t i, auto& engine) { return sample(minimum + engine() % (horizon - minimum + 1), i, engine); };
        QueryModel model{{}, {}, s.data.alphabet};
        int reader = 0;
        bool found = false;
        for (int tag : s.tags) {
            auto w = word(2, rng);
            std::vector<Query> tail;
            pad_queries(s, tail, w.size());
            auto base = oracle.ask(w, tail).size();
            tail.insert(tail.begin(), draw_query(s, tag, w.size(), rng));
            auto n = oracle.ask(w, tail).size();
            if (n == base) continue;
            if (n != base + 1 || found || point_character(s, tag)) throw Limit("区間を観測するタグを一つに特定できません");
            found = true;
            reader = tag;
            model.actions[tag] = {QueryKind::Read, {}};
        }
        if (!found) throw Limit("出力を返すクエリが見つかりません");
        auto first = [&](const std::string& w, std::vector<Query> qs) {
            pad_queries(s, qs, w.size());
            auto& ys = oracle.ask(w, qs);
            if (ys.empty()) throw Limit("観測クエリの出力が一定しません");
            return ys.front();
        };
        // Embed short slices in a legal outer word, even when N has a larger lower bound.
        auto min_slice = std::size_t(1 + s.distinct_endpoints);
        auto draw_slice = [&](std::size_t i, auto& engine) {
            auto n = min_slice + engine() % (horizon - min_slice + 1);
            return segment_word(sample(n, i, engine));
        };
        auto observe_slice = [&](const NumericWord& a) {
            std::string w(a.begin(), a.end());
            w.resize(std::max(minimum, w.size()), s.data.alphabet.front());
            return first(w, {{reader, 1, static_cast<int>(a.size())}});
        };
        auto valid_slice = [&](const NumericWord& a) { return a.size() >= min_slice && a.size() <= horizon; };
        auto discovery = discover_segment(segment_weights(s.data.alphabet), oracle.budget, draw_slice, observe_slice, valid_slice);
        if (!discovery) throw Limit("区間の観測状態を復元できません");
        model.segment = std::move(discovery->model);
        r.counterexamples = std::move(discovery->counterexamples);
        std::vector<std::pair<int, std::vector<QueryAction>>> choices;
        for (int tag : s.tags) {
            if (tag == reader) continue;
            auto candidates = possible_updates(s, tag);
            for (std::size_t i = 0; i < 192 && !candidates.empty(); ++i) {
                auto w = word(i, rng);
                auto u = draw_query(s, tag, w.size(), rng), q = draw_query(s, reader, w.size(), rng);
                auto repetitions = std::min<long long>(1 + i % 4, std::max(1LL, s.counts.maximum - 2));
                std::vector<Query> calls(repetitions, u);
                calls.push_back(q);
                auto expected = first(w, std::move(calls));
                std::erase_if(candidates, [&](auto& op) {
                    auto changed = w;
                    for (int step = 0; step < repetitions; ++step) update_word(changed, u, op, s.data.alphabet);
                    return model.segment.evaluate(segment_word(std::string_view(changed).substr(q.l - 1, q.r - q.l + 1))) != expected;
                });
            }
            if (candidates.empty()) throw Limit("更新後の答えを再現する操作が見つかりません");
            choices.emplace_back(tag, std::move(candidates));
        }
        auto transcript = [&](const std::string& w, auto& engine) {
            std::vector<Query> qs;
            auto count = std::max(1LL, std::min(18LL, s.counts.maximum) - 1);
            for (int j = 1 + engine() % count; j > 0; --j) qs.push_back(draw_query(s, s.tags[engine() % s.tags.size()], w.size(), engine));
            pad_queries(s, qs, w.size());
            return qs;
        };
        // Two symbol maps can have identical effects on a single observed answer,
        // yet differ once another update exposes a previously invisible symbol.
        using Trace = std::tuple<std::string, std::vector<Query>, std::vector<long long>>;
        std::vector<Trace> witnesses;
        auto consistent = [&](auto&& self, std::size_t i) -> bool {
            oracle.budget.check();
            if (i == choices.size()) {
                for (const auto& [w, qs, ys] : witnesses)
                    if (model.evaluate(w, qs) != ys) return false;
                return true;
            }
            auto& [tag, alternatives] = choices[i];
            for (const auto& op : alternatives) {
                model.actions[tag] = op;
                if (self(self, i + 1)) return true;
            }
            return false;
        };
        for (;;) {
            if (!consistent(consistent, 0)) throw Limit("複数の更新を合成すると反例が生じます");
            bool fits = true;
            for (std::size_t i = 0; i < 64 && fits; ++i) {
                auto w = word(i, rng);
                auto qs = transcript(w, rng);
                auto& ys = oracle.ask(w, qs);
                if (model.evaluate(w, qs) != ys) {
                    fits = false;
                    witnesses.emplace_back(w, qs, ys);
                    r.counterexamples.push_back(query_text(s, w, qs));
                }
            }
            if (fits) break;
        }
        std::mt19937_64 test(options.seed ^ 0xbb67ae8584caa73bULL);
        for (std::size_t i = 0; i < 256; ++i) {
            auto w = word(i, test);
            auto qs = transcript(w, test);
            bool fresh = oracle.fresh(w, qs);
            const auto& ys = oracle.ask(w, qs, true);
            if (model.evaluate(w, qs) != ys) {
                r.counterexamples.push_back(query_text(s, w, qs));
                throw Limit("クエリ列の独立検証で不一致");
            }
            if (fresh && r.validation.heldout_cases++ < 12 && replay_requested()) {
                std::string answers;
                for (auto y : ys) answers += query_answer(y, s) + "\n";
                auto base = std::filesystem::path(std::getenv("NAIVE2DP_REPLAY_DIR")) / std::to_string(i);
                std::ofstream in(base.string() + ".in"), out(base.string() + ".out");
                if (!(in << query_text(s, w, qs)) || !(out << answers)) throw std::runtime_error("クエリ列の再検証用入力を書き出せません");
            }
        }
        if (!r.validation.heldout_cases) throw Limit("独立したクエリ列が不足しています");
        r.message = segment_description(model.segment);
        r.status = Status::Validated;
        r.validation.passed = true;
        r.model = std::move(model);
    } catch (const OracleFailure& e) {
        r.status = Status::OracleError;
        r.message = e.what();
    } catch (const Limit& e) { r.message = e.what(); }
    r.queries = std::move(oracle.budget.queries);
    r.statistics = oracle.budget.stats;
    if (r.model) r.statistics.states = r.model->segment.terms.size();
    r.statistics.elapsed_seconds = oracle.budget.elapsed();
    return r;
}

} // namespace detail
} // namespace naive2dp
