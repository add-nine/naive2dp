#pragma once

#include "codegen.hpp"
#include "codegen/history.hpp"
#include "detail/replay.hpp"
#include "detail/segment_search.hpp"
#include "execution.hpp"
#include "input.hpp"
#include "monotone.hpp"
#include "naive.hpp"
#include "splits.hpp"
#include <cstdlib>

namespace naive2dp::detail {

template <class T>
concept StaticModint = requires(const T& a) {
    typename std::integral_constant<int, T::mod()>;
    a.val();
};

template <class T>
inline constexpr bool optional_integer = false;
template <class T>
inline constexpr bool optional_integer<std::optional<T>> = std::is_integral_v<T> || std::is_same_v<T, Integer>;

template <class T>
auto normalized_answer(const T& value) {
    if constexpr (std::is_same_v<T, bool>) {
        return ModInt<2>(value);
    } else if constexpr (std::is_integral_v<T>) {
        return Integer(value);
    } else if constexpr (StaticModint<T>) {
        return ModInt<T::mod()>(value.val());
    } else if constexpr (optional_integer<T>) {
        return value ? std::optional<Integer>(*value) : std::nullopt;
    } else {
        static_assert(is_field<T> || std::is_same_v<T, Integer>, "return bool, an integer, optional integer, modint, or Rational from naive");
        return value;
    }
}

inline Options contest_options() {
    Options o;
    if (!std::getenv("NAIVE2DP_DEEP")) o.time_limit = std::chrono::seconds(10);
    o.record_queries = false;
    return o;
}

template <class M>
void explain_result(const LearnResult<M>& r) {
    if (!std::getenv("NAIVE2DP_EXPLAIN")) return;
    std::cerr << status_name(r.status) << " " << r.message << " (states=" << r.statistics.states
              << ", queries=" << r.statistics.oracle_calls << ", heldout=" << r.validation.heldout_cases
              << ", seed=" << r.seed << ", seconds=" << r.statistics.elapsed_seconds << ")\n";
    if (!r.counterexamples.empty()) std::cerr << "counterexample: " << json_quote(r.counterexamples.back()) << '\n';
}

inline std::string encode_auto(const std::string& word);
inline std::string encode_auto(const NumericWord& a);

template <class T>
std::string comparable_answer(const T& x) {
    std::ostringstream out;
    print_naive_answer(out, x);
    return out.str();
}

template <class Input, class F>
class SharedObservations {
    std::map<Input, F, std::less<>> cache;
    std::vector<const std::pair<const Input, F> *> history;
    std::function<F(const Input&)> naive;

    // Keep the method tied to the selected candidate, even if several models pass validation.
    template <class M>
    static const char *scalar_method(const M& model) {
        if constexpr (std::is_same_v<M, LinearWordModel<F>>) return model.dfa ? "dfa" : "word";
        if constexpr (std::is_same_v<M, SegmentModel>) return "segment";
        if constexpr (std::is_same_v<M, SubsequenceHistoryModel>) return "subsequence";
        if constexpr (std::is_same_v<M, MaximumSubsequenceScore>) return "monotone";
        if constexpr (std::is_same_v<M, SplitModel>) return "split";
        if constexpr (std::is_same_v<M, RegisterModel<F>>) return "register";
        if constexpr (std::is_same_v<M, NumericModel<F>>) return "numeric";
        if constexpr (std::is_same_v<M, OrderedNumericModel<F>>) {
            if (model.mode == OrderMode::Adjacent) return "adjacent";
            if (model.mode == OrderMode::Endpoints) return "endpoints";
            return "ordered";
        }
        if constexpr (std::is_same_v<M, TropicalWordModel> || std::is_same_v<M, TropicalNumericModel>) return "tropical";
        return "";
    }

    struct Candidate {
        std::string cpp, name;
        const char *method;
        std::function<std::string(const Input&)> predict;
        ExecutionPlan plan;
        std::size_t checked;
        bool certified;
    };

    std::vector<Candidate> candidates;

  public:
    Budget budget;
    std::size_t horizon = 0, validation_round = 0;
    bool cheap_extensions = false;

    SharedObservations(std::function<F(const Input&)> f, const Options& options)
        : naive(std::move(f))
        , budget(options) {
    }

    template <class M, class Evaluate>
    void offer(const LearnResult<M>& r, std::string cpp, Evaluate predict, long double operations, long double cells) {
        ExecutionPlan plan{Schedule::Scan, value_algebra<F>(), std::max(1.0L, operations), -1, std::max(1.0L, cells), sizeof(F)};
        offer(r, std::move(cpp), std::move(predict), plan);
    }

    template <class M, class Evaluate>
    void offer(const LearnResult<M>& r, std::string cpp, Evaluate predict, ExecutionPlan plan) {
        if (std::any_of(candidates.begin(), candidates.end(), [&](const auto& c) { return c.cpp == cpp; })) return;
        budget.retain(cpp.size() + sizeof(Candidate));
        candidates.push_back({std::move(cpp), r.message, scalar_method(*r.model),
                              [f = std::move(predict)](const Input& x) { return comparable_answer(f(x)); },
                              plan, history.size(), r.status == Status::Certified});
    }

    template <class Draw>
    bool select(Draw draw, std::size_t maximum) {
        if (candidates.empty()) return false;
        // A constant trace cannot distinguish the zero series from a rare event.
        // Keep exhaustively checked candidates even on a singleton domain.
        if (!history.empty() && maximum > horizon && std::all_of(history.begin(), history.end(), [&](const auto *e) { return e->second == history.front()->second; })) {
            std::erase_if(candidates, [](const auto& c) { return !c.certified; });
            if (candidates.empty()) return false;
        }
        // A later learner may have discovered a new counterexample to an earlier one.
        std::erase_if(candidates, [&](const auto& c) {
            for (std::size_t i = c.checked; i < history.size(); ++i) {
                budget.check();
                const auto& [x, y] = *history[i];
                if (c.predict(x) != comparable_answer(y)) return true;
            }
            return false;
        });
        std::mt19937_64 rng(budget.options.seed ^ 0x6a09e667ULL);
        std::vector<double> times(candidates.size());
        for (std::size_t i = 0; candidates.size() > 1 && i < 96; ++i) {
            budget.check();
            auto n = cheap_extensions && i % 3 == 0 ? std::min({maximum, horizon + 4, budget.options.auto_oracle_max_length}) : horizon;
            auto x = draw(n, i, rng);
            auto predictions = std::vector<std::string>();
            for (std::size_t j = 0; j < candidates.size(); ++j) {
                auto start = budget.elapsed();
                predictions.push_back(candidates[j].predict(x));
                times[j] += budget.elapsed() - start;
            }
            if (std::all_of(predictions.begin() + 1, predictions.end(), [&](auto& y) { return y == predictions[0]; })) continue;
            auto expected = comparable_answer(query(x));
            for (std::size_t j = candidates.size(); j-- > 0;)
                if (predictions[j] != expected) {
                    if (std::getenv("NAIVE2DP_EXPLAIN")) std::cerr << "候補の予測を区別した入力 " << encode_auto(x) << '\n';
                    candidates.erase(candidates.begin() + j);
                    times.erase(times.begin() + j);
                }
        }
        if (candidates.empty()) return false;
        for (auto& c : candidates)
            if (c.plan.steps < 0) c.plan.steps = maximum;
        auto rank = [&](std::size_t i) {
            const auto& c = candidates[i];
            return std::tuple{!c.certified, c.plan.total_operations(), c.plan.storage_bytes(), times[i], c.cpp.size()};
        };
        std::size_t best = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i)
            if (rank(i) < rank(best)) best = i;
        if (std::getenv("NAIVE2DP_EXPLAIN")) {
            const auto& p = candidates[best].plan;
            std::cerr << "n2dp-plan {\"scalar_method\":\"" << candidates[best].method << "\",\"operations\":" << p.total_operations() << ",\"live_cells\":" << p.live_cells
                      << ",\"peak_bytes\":" << p.storage_bytes() << ",\"variable_width\":" << (p.variable_width() ? "true" : "false") << "}\n";
            std::cerr << "採用: " << candidates[best].name << '\n';
        }
        std::cout << candidates[best].cpp;
        return true;
    }

    template <class Key>
    bool fresh(const Key& key) const {
        return cache.find(key) == cache.end();
    }

    template <class Key>
    F query(const Key& key) {
        budget.check();
        auto found = cache.find(key);
        if (found != cache.end()) return found->second;
        Input input(key);
        if (input.size() > budget.options.auto_oracle_max_length) throw Limit("oracle length exceeds small domain");
        auto start = budget.elapsed();
        F answer;
        try {
            answer = naive(input);
        } catch (const Limit&) { throw; } catch (const std::exception& e) {
            throw OracleFailure("oracle input " + encode_auto(input) + ": " + e.what());
        } catch (...) { throw OracleFailure("oracle threw a non-standard exception"); }
        auto seconds = budget.elapsed() - start;
        budget.stats.oracle_seconds += seconds;
        ++budget.stats.oracle_calls;
        std::size_t bytes = sizeof(Input) + sizeof(F) + 64 + input.size() * sizeof(typename Input::value_type);
        if constexpr (optional_integer<F>) {
            if (answer) bytes += show(*answer).size();
        } else {
            bytes += show(answer).size();
        }
        budget.retain(bytes);
        auto it = cache.emplace(std::move(input), answer).first;
        history.push_back(&*it);
        budget.check();
        return answer;
    }

    template <class Evaluate>
    std::optional<Input> known_mismatch(Evaluate evaluate) const {
        for (const auto& [input, expected] : cache) {
            budget.check();
            if (evaluate(input) != expected) return input;
        }
        return {};
    }

    Options remaining() const {
        budget.check();
        auto o = budget.options;
        o.time_limit -= std::chrono::ceil<std::chrono::milliseconds>(std::chrono::duration<double>(budget.elapsed()));
        o.memory_limit -= budget.stats.accounted_bytes;
        return o;
    }
};

inline std::string encode_auto(const std::string& word) {
    return word;
}

inline std::string encode_auto(const NumericWord& a) {
    return encode_numbers(a);
}

template <class Probe, class Model, class Sample, class Input, class Evaluate>
bool check_independent(Probe& probe, LearnResult<Model>& r, Sample sample, std::size_t horizon, const Input& spec, Evaluate evaluate) {
    auto reject = [&](const auto& input) {
        r.counterexamples.push_back(encode_auto(input));
        r.message = "追加検証で不一致: " + json_quote(r.counterexamples.back());
        r.status = Status::NotFound;
        return false;
    };
    if (auto counterexample = probe.known_mismatch(evaluate)) return reject(*counterexample);
    auto minimum = spec.minimum;
    bool check_tail = false;
    if constexpr (std::is_same_v<Input, TextInput>) {
        minimum = logical_min(spec);
        if constexpr (requires { r.model->prefixes; r.model->suffixes; }) {
            // A fitted transition uses prefix + one letter + suffix. Reserve
            // two further lengths for extrapolation when the domain is larger.
            if (r.status != Status::Certified && spec.operation == TextOperation::Evaluate && logical_max(spec) > horizon && !r.model->prefixes.empty()) {
                auto longest = [](const auto& words) {
                    std::size_t n = 0;
                    for (const auto& w : words) n = std::max(n, w.size());
                    return n;
                };
                auto fitted = longest(r.model->prefixes) + 1 + longest(r.model->suffixes);
                if (horizon < fitted + 2 || horizon <= minimum) {
                    r.status = Status::NotFound;
                    r.message = "遷移を復元した長さの先に、検査用の長さを 2 段階確保できません";
                    return false;
                }
                check_tail = true;
            }
        }
    }
    std::mt19937_64 rng((probe.budget.options.seed ^ 0x6e61697665326470ULL) + probe.validation_round++);
    using Key = decltype(sample(horizon, 0, rng));
    using F = decltype(probe.query(std::declval<Key>()));
    std::vector<std::pair<ReplayInput, F>> replays;
    std::size_t fresh = 0;
    for (std::size_t trial = 0; trial < (r.status == Status::Certified ? 12 : 128); ++trial) {
        auto n = trial < 64 ? horizon : minimum + rng() % (horizon - minimum + 1);
        if (check_tail && trial >= 32 && trial < 64) n = horizon - 1;
        auto input = sample(n, trial, rng);
        bool heldout = probe.fresh(input);
        const auto answer = probe.query(input);
        if (evaluate(input) != answer) return reject(input);
        if (replay_requested() && replays.size() < 12 && (heldout || r.status == Status::Certified)) {
            if (auto test = replay_input(spec, input)) replays.emplace_back(std::move(*test), answer);
        }
        fresh += heldout;
    }
    r.validation.heldout_cases = fresh;
    if (fresh > 0 || r.status == Status::Certified) {
        r.validation.passed = true;
        for (std::size_t i = 0; i < replays.size(); ++i) save_replay(i, replays[i].first, replays[i].second);
        return true;
    }
    r.status = Status::NotFound;
    r.message = "独立した検証入力を確保できませんでした";
    return false;
}

template <class Probe, class Model, class Sample, class Input>
bool check_independent(Probe& probe, LearnResult<Model>& r, Sample sample, std::size_t horizon, const Input& spec) {
    return check_independent(probe, r, sample, horizon, spec, [&](const auto& input) { return r.model->evaluate(input); });
}

template <class P, class Probe, class Sample, class Input>
bool try_problem(P& p, Probe& probe, Sample sample, const Input& spec, std::string& reason) {
    auto options = probe.remaining();
    // Leave time for the independent end-to-end comparison and other model families.
    options.time_limit /= 3;
    options.record_queries = false;
    auto r = learn(p, options);
    if (r.status == Status::OracleError) throw OracleFailure(r.message);
    if (r && check_independent(probe, r, sample, probe.horizon, spec)) {
        r.statistics.oracle_calls = probe.budget.stats.oracle_calls;
        r.statistics.elapsed_seconds = probe.budget.elapsed();
        explain_result(r);
        auto plan = plan_execution(p, spec, r);
        auto cpp = emit_cpp(r, p);
        probe.offer(r, std::move(cpp), [model = std::move(*r.model)](const auto& x) { return model.evaluate(x); }, plan);
        return true;
    }
    if (reason.empty() || !r.counterexamples.empty()) reason = r.message;
    explain_result(r);
    return false;
}

template <class Probe, class Sample>
void profile(Probe& probe, Sample sample, std::size_t minimum, std::size_t maximum, std::size_t cap) {
    auto last = std::min({maximum, cap, probe.budget.options.auto_oracle_max_length});
    if (minimum > last) throw Limit("指定範囲に有効な小入力がありません");
    std::mt19937_64 rng(probe.budget.options.seed);
    // Reserve most of the budget for real observations. Probe growing, structured inputs first.
    for (std::size_t n = minimum; n <= last; ++n) {
        auto start = probe.budget.elapsed();
        for (std::size_t trial = 0; trial < 3; ++trial) probe.query(sample(n, trial, rng));
        probe.horizon = n;
        auto step = probe.budget.elapsed() - start;
        double target = std::chrono::duration<double>(probe.budget.options.time_limit).count();
        probe.cheap_extensions = step < std::min(0.0001, target / 8192);
        if (step > target / 512) break;
    }
}

inline auto text_samples(const TextInput& s) {
    return [&s](std::size_t n, std::size_t trial, auto& rng) {
        std::size_t base = n;
        if (s.operation == TextOperation::Repeat) {
            auto periods = period_lengths(s, n);
            while (periods.empty() && n > logical_min(s)) periods = period_lengths(s, --n);
            if (periods.empty()) throw Limit("観測可能な反復入力がありません");
            base = periods[rng() % periods.size()];
        }
        std::string w(n, s.alphabet.back());
        for (std::size_t i = 0; i < base && trial; ++i) {
            std::size_t j = trial == 1 ? i % s.alphabet.size() : rng() % s.alphabet.size();
            if (trial > 2 && trial % 16 == 0) j = (i < n / 2 ? 0 : s.alphabet.size() - 1);
            if (trial > 2 && trial % 16 == 1) j = (i < n / 2 ? s.alphabet.size() - 1 : 0);
            w[i] = s.alphabet[j];
        }
        for (std::size_t i = base; i < n; ++i) w[i] = w[i - base];
        return w;
    };
}

inline auto array_samples(const ArrayInput& s) {
    return [&s](std::size_t n, std::size_t trial, auto& rng) {
        NumericWord a(n);
        if (s.permutation) {
            for (std::size_t i = 0; i < n; ++i) a[i] = i + 1;
            if (trial == 1) std::reverse(a.begin(), a.end());
            else if (trial) std::shuffle(a.begin(), a.end(), rng);
        } else {
            const auto [lo, hi] = s.elements;
            std::uniform_int_distribution<long long> values(lo, hi);
            for (std::size_t i = 0; i < n; ++i) {
                if (trial % 8 == 0) a[i] = hi;
                else if (trial % 8 == 1) a[i] = i & 1 ? lo : hi;
                else if (trial % 8 == 2) a[i] = values(rng);
                else {
                    auto width = static_cast<unsigned long long>(hi) - static_cast<unsigned long long>(lo);
                    auto small = static_cast<long long>(std::min<unsigned long long>(width, trial % 7));
                    a[i] = lo + static_cast<long long>(rng() % (small + 1));
                }
            }
        }
        return a;
    };
}

template <class F, class P>
std::string auto_main(const P& s, bool nullable = false, std::string_view array_answer = "evaluate(a)") {
    std::string code = "int main() {\nios::sync_with_stdio(false);cin.tie(nullptr);\n";
    if (s.multiple) code += "size_t cases; if (!(cin >> cases)) return 1; while (cases--) {\n";
    auto output = [&](std::string_view expression) {
        if (nullable) return "auto ans=" + std::string(expression) + ";if(ans){" +
                             print_answer<Integer>("ans.value()") + "}else cout<<\"IMPOSSIBLE\\n\";";
        return print_answer<F>(expression, s.runtime_modulus);
    };
    auto read_modulus = [&] {
        if (s.runtime_modulus) code += "uint64_t m; if (!(cin >> m) || !m) return 1; V::mod=m;\n";
    };
    if constexpr (std::is_same_v<P, TextInput>) {
        if (s.length_prefix) code += "size_t n; if (!(cin >> n)) return 1;\n";
        if (s.operation == TextOperation::PointUpdates) code += "size_t q; if (!(cin >> q)) return 1;\n";
        read_modulus();
        code += "string s; ";
        code += s.length_prefix ? "if (n && !(cin >> s)) return 1;\n" : "if (!(cin >> s)) return 1;\n";
        if (s.operation == TextOperation::PointUpdates) {
            code += "RangeProduct seg(make_model(), s); while(q--){size_t i;char c;if(!(cin>>i>>c))return 1;seg.set(i-1,c);";
            code += output("seg.evaluate()") + "}\n";
        } else if (s.operation == TextOperation::Repeat) {
            code += "uint64_t k; if (!(cin >> k)) return 1;\n";
            code += output("repeat(s,k)");
        } else {
            code += output("evaluate(s)");
        }
    } else {
        code += "size_t n; if (!(cin >> n)) return 1;\n";
        read_modulus();
        code += "vector<long long> a(n); for(auto& x:a)if(!(cin>>x))return 1;\n";
        code += output(array_answer);
    }
    if (s.multiple) code += "}\n";
    return code + "}\n";
}

template <class F, class P>
void print_auto(const F& answer, const P& s, std::uint64_t m) {
    if constexpr (is_field<F> && !std::is_same_v<F, Rational>) {
        std::cout << answer << '\n';
    } else {
        print_naive_answer(std::cout, answer, s.runtime_modulus ? std::optional(m) : std::nullopt);
    }
}

template <class F, class Fn>
int naive_auto(const TextInput& s, Fn naive) {
    std::size_t count = 1;
    if (s.multiple && !(std::cin >> count)) return 1;
    while (count--) {
        std::size_t n = 0;
        long long q = 0;
        std::uint64_t m = 0;
        std::string w;
        if (s.length_prefix && !(std::cin >> n)) return 1;
        if (s.operation == TextOperation::PointUpdates && (!(std::cin >> q) || q < 0 || q > s.argument.maximum)) return 1;
        if (s.runtime_modulus && (!(std::cin >> m) || !m)) return 1;
        if ((!s.length_prefix || n) && !(std::cin >> w)) return 1;
        if ((s.length_prefix && n != w.size()) || !valid_word(w, s)) return 1;
        if (s.operation == TextOperation::Repeat) {
            long long k;
            if (!(std::cin >> k) || k < s.argument.minimum || k > s.argument.maximum) return 1;
            constexpr std::size_t cap = 1 << 20;
            if (!w.empty() && static_cast<std::uint64_t>(k) > cap / w.size())
                throw Limit("展開した文字列が愚直解の実行上限を超えています");
            std::string v;
            if (!w.empty())
                for (long long i = 0; i < k; ++i) v += w;
            print_auto<F>(naive(v), s, m);
        } else if (s.operation == TextOperation::PointUpdates) {
            while (q--) {
                std::size_t i;
                char c;
                if (!(std::cin >> i >> c) || !i || i > w.size() || s.alphabet.find(c) == std::string::npos) return 1;
                w[i - 1] = c;
                print_auto<F>(naive(w), s, m);
            }
        } else {
            print_auto<F>(naive(w), s, m);
        }
    }
    return 0;
}

template <class F, class Fn>
int naive_auto(const ArrayInput& s, Fn naive) {
    std::size_t count = 1;
    if (s.multiple && !(std::cin >> count)) return 1;
    while (count--) {
        std::size_t n;
        std::uint64_t m = 0;
        if (!(std::cin >> n) || n < s.minimum || n > s.maximum) return 1;
        if (s.runtime_modulus && (!(std::cin >> m) || !m)) return 1;
        NumericWord a(n);
        for (auto& x : a)
            if (!(std::cin >> x)) return 1;
        if (!valid_array(a, s)) return 1;
        print_auto<F>(naive(a), s, m);
    }
    return 0;
}

enum class SourceUse { Unknown,
                       Equality,
                       Order,
                       Numeric,
                       Partition };

struct SourceAnalysis {
    SourceUse use = SourceUse::Unknown;
    std::vector<long long> constants, lengths;
    std::set<std::string> facts;
};

inline SourceAnalysis source_analysis() {
    const char *path = std::getenv("NAIVE2DP_SOURCE_HINT");
    if (!path || !*path) return {};
    std::ifstream in(path);
    std::string hint;
    in >> hint;
    if (std::getenv("NAIVE2DP_EXPLAIN")) {
        if (hint == "equality") std::cerr << "愚直解の解析: 入力値の等値比較。値ごとの状態を先に試します\n";
        else if (hint == "order") std::cerr << "愚直解の解析: 入力値の大小比較。順序の遷移を先に試します\n";
        else if (hint == "partition") std::cerr << "愚直解の解析: 定数との比較で値域を分割し、有限文字列の遷移を調べます\n";
        else if (hint == "numeric") std::cerr << "愚直解の解析: 入力値を数として使用。多項式遷移を先に試します\n";
        else std::cerr << "愚直解の解析: 候補を絞れませんでした。入出力から規則を推定します\n";
    }
    SourceAnalysis result;
    if (hint == "equality") result.use = SourceUse::Equality;
    if (hint == "order") result.use = SourceUse::Order;
    if (hint == "numeric") result.use = SourceUse::Numeric;
    if (hint == "partition") result.use = SourceUse::Partition;
    std::string token;
    while (in >> token) {
        if (token == "fact") {
            if (in >> token) {
                result.facts.insert(token);
                if (std::getenv("NAIVE2DP_EXPLAIN")) std::cerr << "観測した依存関係 " << token << '\n';
            }
        } else if (token == "length") {
            long long n;
            if (in >> n && result.lengths.size() < 16) result.lengths.push_back(n);
        } else if (result.constants.size() < 16) {
            std::istringstream scalar(token);
            long long value;
            if (scalar >> value) result.constants.push_back(value);
        }
    }
    return result;
}

template <class Probe, class Sample>
void probe_lengths(Probe& probe, Sample sample, std::size_t minimum, const SourceAnalysis& source) {
    std::mt19937_64 rng(probe.budget.options.seed);
    for (auto n : source.lengths)
        for (int delta : {-1, 0, 1}) {
            auto length = Integer(n) + delta;
            if (length < minimum || length > probe.horizon) continue;
            for (std::size_t trial = 0; trial < 4; ++trial) probe.query(sample(length.convert_to<std::size_t>(), trial, rng));
        }
}

template <class F, class P, class Probe, class Sample>
bool try_segment(const P& s, Probe& probe, Sample sample, std::vector<long long> pivots = {}) {
    if (s.runtime_modulus || probe.horizon <= s.minimum || probe.horizon < 3) return false;
    std::string alphabet;
    if constexpr (std::is_same_v<P, TextInput>) {
        if (s.operation != TextOperation::Evaluate || s.alphabet.size() > 8) return false;
        alphabet = s.alphabet;
    } else if (s.permutation) return false;
    auto convert = [&](const NumericWord& w) {
        if constexpr (std::is_same_v<P, TextInput>) return std::string(w.begin(), w.end());
        else return w;
    };
    auto draw = [&](std::size_t i, auto& rng) {
        auto n = s.minimum + rng() % (probe.horizon - s.minimum + 1);
        return NumericWord(segment_word(sample(n, i, rng)));
    };
    auto limits = probe.remaining();
    limits.time_limit /= 4;
    Budget local(limits);
    std::optional<SegmentDiscovery> learned;
    try {
        learned = discover_segment(segment_weights(alphabet, std::move(pivots)), local, draw, [&](const NumericWord& w) -> SegmentValue {
                local.check();
                auto y=probe.query(convert(w));
                if constexpr(std::is_same_v<F,Integer>) {
                    if(abs(y)>=(Integer(1)<<110)) throw Limit("interval score range exhausted");
                    return y.template convert_to<SegmentValue>();
                } else return y.value(); }, [&](const NumericWord& w) { return w.size() >= s.minimum && w.size() <= probe.horizon; });
    } catch (const Limit&) {
        probe.budget.check();
        return false;
    }
    if (!learned) return false;
    LearnResult<SegmentModel> r;
    r.model = std::move(learned->model);
    r.status = Status::Validated;
    r.seed = probe.budget.options.seed;
    r.options = probe.budget.options;
    r.counterexamples = std::move(learned->counterexamples);
    auto eval = [&](const auto& input) {
        auto v = r.model->evaluate(segment_word(input));
        if constexpr (std::is_same_v<F, Integer>) return Integer(v);
        else return F(static_cast<int>(v != 0));
    };
    if (!check_independent(probe, r, sample, probe.horizon, s, eval)) return false;
    r.message = segment_description(*r.model);
    r.statistics = probe.budget.stats;
    r.statistics.states = r.model->terms.size();
    r.statistics.elapsed_seconds = probe.budget.elapsed();
    explain_result(r);
    auto wide = wide_segment(s);
    std::string main = "int main(){ios::sync_with_stdio(false);cin.tie(nullptr);";
    if (s.multiple) main += "size_t cases; cin>>cases; while(cases--){";
    main += "auto state=identity_state();";
    if constexpr (std::is_same_v<P, TextInput>) {
        if (s.length_prefix) main += "size_t n;cin>>n;string s;if(n)cin>>s;";
        else main += "string s;cin>>s;";
        main += "for(unsigned char x:s)state=merge_state(state,leaf(x));";
    } else main += "size_t n;cin>>n;while(n--){long long x;cin>>x;state=merge_state(state,leaf(x));}";
    if constexpr (std::is_same_v<F, ModInt<2>>) main += "cout<<(answer(state)!=0)<<'\\n';";
    else main += "cout<<answer(state)<<'\\n';";
    if (s.multiple) main += "}";
    main += "}\n";
    auto code = result_comment(r) + segment_headers(wide) + "using namespace std;\nnamespace naive2dp {\n" + segment_body(*r.model, wide) + "}\nusing namespace naive2dp;\n";
    probe.offer(r, format_cpp(code + main, main, provenance_comment(r)), [model = *r.model](const auto& x) {
        auto y=model.evaluate(segment_word(x));
        if constexpr(std::is_same_v<F,Integer>) return Integer(y);
        else return F(static_cast<int>(y!=0)); }, r.model->terms.size(), r.model->terms.size());

    return true;
}

template <class F, class Probe, class Sample>
bool try_history(const TextInput& s, Probe& probe, Sample sample) {
    if (s.operation != TextOperation::Evaluate || s.minimum > 1 || probe.horizon < 3 ||
        s.alphabet.size() < 2 || s.alphabet.size() > SubsequenceHistoryModel::max_letters) return false;
    auto query = [&](const std::string& w) { return probe.query(w); };
    for (bool empty : {false, true}) {
        if (s.minimum == 0 && query("") != F(int(empty))) continue;
        auto model = fit_history<F>(s.alphabet, probe.horizon, empty, query);
        if (!model) continue;
        auto states = 1U + model->needs_rejected();
        if (states > probe.budget.options.max_states) continue;
        auto masks = std::size_t(1) << s.alphabet.size();
        if (2 * masks * (s.alphabet.size() + 1) * sizeof(std::uint64_t) > probe.remaining().memory_limit) return false;
        // Exercise every pair of letter names, including the least frequently sampled ones.
        for (char x : s.alphabet)
            for (char y : s.alphabet)
                if (x != y) query(std::string{x, y, x});
        auto predict = [m = *model](const std::string& w) -> F {
            if (w.size() < 63) return F(static_cast<long long>(m.template evaluate<std::uint64_t>(w)));
            return m.template evaluate<F>(w);
        };
        LearnResult<SubsequenceHistoryModel> r;
        r.model = *model;
        r.status = Status::Validated;
        r.seed = probe.budget.options.seed;
        r.options = probe.budget.options;
        if (!check_independent(probe, r, sample, probe.horizon, s, predict)) continue;
        r.message = "部分列の使用済み文字集合と末尾による遷移（集合マスク最大 " + std::to_string(masks) + " 通り）";
        r.statistics = probe.budget.stats;
        r.statistics.states = states;
        r.statistics.elapsed_seconds = probe.budget.elapsed();
        explain_result(r);
        auto main = auto_main<F>(s);
        auto cpp = result_comment(r) + scalar_cpp<F>(s.runtime_modulus) + history_body(*model) + main;
        probe.offer(r, format_cpp(cpp, main, provenance_comment(r)), predict, masks * states, masks * (1 + s.alphabet.size()) * states);
        return true;
    }
    return false;
}

template <class F, class Fn>
int learn_auto(const TextInput& s, Fn naive, bool boolean, const Options& options) {
    SharedObservations<std::string, F> probe(naive, options);
    auto sample = text_samples(s);
    auto max = logical_max(s);
    auto min = logical_min(s);
    profile(probe, sample, min, max, s.alphabet.size() == 1 ? 20 : 12);
    probe_lengths(probe, sample, min, source_analysis());
    if constexpr (std::is_same_v<F, Integer> || std::is_same_v<F, ModInt<2>>) {
        if (boolean || std::is_same_v<F, Integer>) try_segment<F>(s, probe, sample);
    }
    auto oracle = [&](std::string_view w) { return legal_expansion(s, w) ? probe.query(w) : F{}; };
    auto set = [&](auto& p, std::size_t n) {
        p.alphabet = s.alphabet;
        p.oracle_max_length = n;
        p.max_length = max;
        p.io = WordIO::Custom;
        if constexpr (requires { p.execution; }) {
            switch (s.operation) {
            case TextOperation::Evaluate: p.execution = WordExecution::Scan; break;
            case TextOperation::Repeat: p.execution = WordExecution::Repeat; break;
            case TextOperation::PointUpdates: p.execution = WordExecution::Range; break;
            }
        }
    };
    std::string reason;
    if constexpr (!optional_integer<F>) {
        auto first_horizon = std::min(std::max(min, std::size_t(8)), probe.horizon);
        for (auto n = first_horizon;; n = std::min(n + 2, probe.horizon)) {
            if constexpr (std::is_same_v<F, Integer>) {
                IntegerWordProblem p;
                set(p, n);
                p.oracle = oracle;
                p.runtime_modulus = s.runtime_modulus;
                p.custom_main = auto_main<F>(s);
                if (try_problem(p, probe, sample, s, reason)) break;
            } else {
                WordProblem<F> p;
                set(p, n);
                p.oracle = oracle;
                p.boolean_output = boolean && s.operation == TextOperation::Evaluate;
                p.custom_main = auto_main<F>(s);
                if (try_problem(p, probe, sample, s, reason)) break;
            }
            if (n == first_horizon && !boolean && try_history<F>(s, probe, sample)) break;
            if (n == probe.horizon) break;
        }
    }
    if constexpr (optional_integer<F> || std::is_same_v<F, Integer>) {
        if (!s.runtime_modulus && s.operation == TextOperation::Evaluate) {
            for (bool minimize : {false, true}) {
                TropicalWordProblem p;
                set(p, probe.horizon);
                p.minimize = minimize;
                p.oracle = [&](std::string_view w) -> std::optional<Integer> { return oracle(w); };
                p.custom_main = auto_main<Integer>(s, true);
                if (try_problem(p, probe, sample, s, reason)) break;
            }
        }
    }
    if (probe.select(sample, max)) return 0;
    throw Limit(reason.empty() ? "文字列の DP を復元できませんでした" : reason);
}

template <class Probe, class Sample>
bool try_monotone(const ArrayInput& s, Probe& probe, Sample sample) {
    if (s.minimum > 1 || !s.maximum || probe.horizon < 2 || s.maximum >= (std::size_t(1) << 29))
        return false;
    Integer base = s.minimum == 0 ? probe.query(NumericWord{}) : Integer(0);
    std::map<long long, Integer> singles;
    for (int i = 0; i <= 8; ++i) {
        Integer x = Integer(s.elements.minimum) + (Integer(s.elements.maximum) - s.elements.minimum) * i / 8;
        auto value = x.convert_to<long long>();
        if (!singles.contains(value)) singles.emplace(value, probe.query(NumericWord{value}) - base);
    }
    for (int sign : {1, -1}) {
        std::vector<std::pair<long long, Integer>> positive;
        for (const auto& [x, y] : singles) {
            if (y * sign < 0) {
                positive.clear();
                break;
            }
            if (y * sign > 0) positive.emplace_back(x, y * sign);
        }
        if (positive.empty()) continue;
        auto [x, y] = positive.front();
        auto [z, w] = positive.back();
        Integer slope = 0;
        if (z != x) {
            Integer width = Integer(z) - x;
            if ((w - y) % width != 0) continue;
            slope = (w - y) / width;
        }
        Integer intercept = y - slope * x;
        bool consistent = true;
        for (const auto& [v, observed] : singles) {
            Integer score = slope * v + intercept;
            if (std::max(Integer(0), score) != observed * sign) consistent = false;
        }
        if (!consistent) continue;
        for (auto order : {SubsequenceOrder::Increasing, SubsequenceOrder::Nondecreasing,
                           SubsequenceOrder::Decreasing, SubsequenceOrder::Nonincreasing}) {
            LearnResult<MaximumSubsequenceScore> r;
            r.status = Status::Validated;
            r.model = MaximumSubsequenceScore{order, {slope, intercept}, sign == -1, base};
            if (!check_independent(probe, r, sample, probe.horizon, s)) continue;
            r.options = probe.budget.options;
            r.seed = r.options.seed;
            r.message = "derived a monotone subsequence optimum";
            r.statistics = probe.budget.stats;
            r.statistics.elapsed_seconds = probe.budget.elapsed();
            explain_result(r);
            auto main = auto_main<Integer>(s);
            auto cpp = result_comment(r) + "#include <atcoder/segtree>\n" + scalar_cpp<Integer>() +
                       monotone_body(*r.model) + "\n}\nusing namespace naive2dp;\n" + main;
            probe.offer(r, format_cpp(cpp, main, provenance_comment(r)), [model = *r.model](const auto& x) { return model.evaluate(x); }, std::bit_width(s.maximum), 3.0L * s.maximum);
            return true;
        }
    }
    return false;
}

template <class Probe>
void probe_source_constants(Probe& probe, const ArrayInput& s, const SourceAnalysis& analysis) {
    auto length = std::max(s.minimum, std::size_t(1));
    if (s.permutation || length > probe.horizon) return;
    const auto [lo, hi] = s.elements;
    std::set<long long> values;
    for (auto x : analysis.constants) {
        if (lo <= x && x <= hi) values.insert(x);
        if (lo < x && x - 1 <= hi) values.insert(x - 1);
        if (x < hi && lo <= x + 1) values.insert(x + 1);
    }
    for (auto x : values) {
        probe.query(NumericWord(length, x));
        if (probe.horizon > length) {
            NumericWord a(probe.horizon, lo);
            a.back() = x;
            probe.query(a);
        }
    }
}

template <class F, class Probe, class Sample, class Oracle>
bool try_value_partition(const ArrayInput& s, const SourceAnalysis& source, Probe& probe,
                         Sample sample, Oracle oracle, std::string& reason) {
    if (s.permutation) return false;
    auto [lo, hi] = s.elements;
    std::vector<long long> cuts{lo};
    for (auto x : source.constants) {
        if (lo < x && x <= hi) cuts.push_back(x);
        if (lo <= x && x < hi) cuts.push_back(x + 1);
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    std::string alphabet = std::string("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ").substr(0, cuts.size());

    std::ostringstream main;
    main << "V evaluate_array(const vector<long long>& a) {\n"
         << "// 愚直解の比較結果が同じ範囲を一つの記号にまとめる\n"
         << "constexpr long long cuts[] = ";
    std::vector<std::string> cells;
    for (auto x : cuts) {
        cells.push_back(x == std::numeric_limits<long long>::min() ? "numeric_limits<long long>::min()" : std::to_string(x) + "LL");
    }
    write_row(main, cells);
    main << ";\nconstexpr auto alphabet = " << cpp_string_view(alphabet) << ";\n"
         << "string word;word.reserve(a.size());for(auto x:a)word+=alphabet[upper_bound(begin(cuts),end(cuts),x)-begin(cuts)-1];"
            "return evaluate(string_view(word));}\n"
         << auto_main<F>(s, false, "evaluate_array(a)");

    using P = std::conditional_t<std::is_same_v<F, Integer>, IntegerWordProblem, WordProblem<F>>;
    P p;
    p.alphabet = alphabet;
    p.oracle_max_length = probe.horizon;
    p.max_length = s.maximum;
    p.io = WordIO::Custom;
    p.execution = WordExecution::Scan;
    if constexpr (std::is_same_v<F, Integer>) p.runtime_modulus = s.runtime_modulus;
    p.custom_main = main.str();
    p.oracle = [&](std::string_view word) {
        NumericWord a;
        a.reserve(word.size());
        for (char c : word) a.push_back(cuts[alphabet.find(c)]);
        return oracle(a);
    };
    auto o = probe.remaining();
    o.time_limit /= 3;
    o.record_queries = false;
    auto r = learn(p, o);
    if (r.status == Status::OracleError) throw OracleFailure(r.message);
    if (r) {
        // Exhausting the representative words does not exhaust the original numeric inputs.
        r.status = Status::Validated;
        r.validation.complete_domain = false;
        r.validation.certificate.clear();
        auto evaluate = [&](const NumericWord& a) {
            std::string w;
            for (auto x : a) w += alphabet[std::upper_bound(cuts.begin(), cuts.end(), x) - cuts.begin() - 1];
            return r.model->evaluate(w);
        };
        if (check_independent(probe, r, sample, probe.horizon, s, evaluate)) {
            r.message = "derived transitions for " + std::to_string(cuts.size()) + " input classes from source comparisons";
            r.statistics.oracle_calls = probe.budget.stats.oracle_calls;
            r.statistics.elapsed_seconds = probe.budget.elapsed();
            explain_result(r);
            probe.offer(r, emit_cpp(r, p), [cuts, alphabet, model = *r.model](const NumericWord& a) {
                std::string w;
                for(auto x:a) w+=alphabet[std::upper_bound(cuts.begin(),cuts.end(),x)-cuts.begin()-1];
                return model.evaluate(w); }, r.model->nonzeros(), r.model->nonzeros() + cuts.size());
            return true;
        }
    }
    if (reason.empty() || !r.counterexamples.empty()) reason = r.message;
    explain_result(r);
    return false;
}

template <class Probe, class Sample>
void try_splits(const ArrayInput& s, Probe& probe, Sample sample) {
    if (s.permutation || s.runtime_modulus || s.minimum > 1 || s.maximum > 512 || probe.horizon < 3) return;
    std::mt19937_64 rng(probe.budget.options.seed ^ 0xab1c5ed5ULL);
    std::vector<std::array<Integer, 2>> single;
    std::vector<Integer> sy;
    for (int i = 0; i < 12; ++i) {
        auto w = sample(1, i, rng);
        single.push_back({1, w[0]});
        sy.push_back(probe.query(w));
    }
    auto base = fit_integral_form(single, sy);
    if (!base) return;
    std::vector<std::array<Integer, 3>> rows;
    std::array<std::vector<Integer>, 2> ys;
    for (std::size_t i = 0; i < 36; ++i) {
        auto w = sample(2 + rng() % (probe.horizon - 1), i, rng);
        std::vector<Integer> splits;
        for (auto it = w.begin() + 1; it != w.end(); ++it) {
            auto a = probe.query(NumericWord(w.begin(), it));
            auto b = probe.query(NumericWord(it, w.end()));
            splits.emplace_back(a + b);
        }
        auto [lo, hi] = std::minmax_element(splits.begin(), splits.end());
        auto value = probe.query(w);
        ys[0].push_back(value - *lo);
        ys[1].push_back(value - *hi);
        rows.push_back({1, w.size(), std::accumulate(w.begin(), w.end(), Integer(0))});
    }
    for (int i = 0; i < 2; ++i) {
        auto cost = fit_integral_form(rows, ys[i]);
        if (!cost) continue;
        LearnResult<SplitModel> r;
        r.model = SplitModel{i == 0, *base, *cost, s.minimum == 0 ? probe.query(NumericWord{}) : Integer(0)};
        r.status = Status::Validated;
        r.options = probe.budget.options;
        r.seed = r.options.seed;
        if (!check_independent(probe, r, sample, probe.horizon, s)) continue;
        r.statistics = probe.budget.stats;
        r.statistics.elapsed_seconds = probe.budget.elapsed();
        r.message = "区間分割の局所費用 = " + (*cost)[0].str() + " + 長さ * " + (*cost)[1].str() + " + 和 * " + (*cost)[2].str();
        explain_result(r);
        bool wide = false;
        auto body = split_body(*r.model, s, wide);
        // auto_main normally prints a multiprecision scalar. Both selected widths support streaming.
        auto main = std::string("int main(){ios::sync_with_stdio(false);cin.tie(nullptr);");
        if (s.multiple) main += "size_t cases;cin>>cases;while(cases--){";
        main += "size_t n;cin>>n;vector<long long>a(n);for(auto& x:a)cin>>x;cout<<evaluate(a)<<'\\n';";
        if (s.multiple) main += "}";
        main += "}\n";
        auto code = result_comment(r) + segment_headers(wide) + "using namespace std;\nnamespace naive2dp {\n" + body + "}\nusing namespace naive2dp;\n";
        probe.offer(r, format_cpp(code + main, main, provenance_comment(r)), [m = *r.model](const auto& x) { return m.evaluate(x); }, s.maximum * s.maximum, s.maximum * s.maximum);
        break;
    }
}

template <class F, class Fn>
int learn_auto(const ArrayInput& s, Fn naive, bool boolean, const Options& options) {
    SharedObservations<NumericWord, F> probe(naive, options);
    auto sample = array_samples(s);
    profile(probe, sample, s.minimum, s.maximum, 10);
    auto source = source_analysis();
    probe_lengths(probe, sample, s.minimum, source);
    probe_source_constants(probe, s, source);
    if constexpr (std::is_same_v<F, Integer> || std::is_same_v<F, ModInt<2>>) {
        if (boolean || std::is_same_v<F, Integer>) try_segment<F>(s, probe, sample, source.constants);
    }
    if constexpr (std::is_same_v<F, Integer>) try_splits(s, probe, sample);
    auto oracle = [&](const NumericWord& a) { return a.size() < s.minimum ? F{} : probe.query(a); };
    std::string reason;
    if constexpr (!optional_integer<F>) {
        auto registers = [&] {
            if (s.permutation || probe.horizon < 4 || Integer(s.elements.maximum) - s.elements.minimum + 1 < probe.horizon)
                return false;
            NumericProblem<F> p;
            p.minimum = s.elements.minimum;
            p.maximum = s.elements.maximum;
            p.max_length = s.maximum;
            p.oracle_max_length = probe.horizon;
            p.runtime_modulus = s.runtime_modulus;
            p.oracle = oracle;
            p.custom_main = auto_main<F>(s);
            auto o = probe.remaining();
            o.time_limit /= 4;
            o.record_queries = false;
            auto r = learn_registers(p, o);
            if (r.status == Status::OracleError) throw OracleFailure(r.message);
            if (r && r.model->idle.rows && check_independent(probe, r, sample, probe.horizon, s)) {
                r.statistics.oracle_calls = probe.budget.stats.oracle_calls;
                r.statistics.elapsed_seconds = probe.budget.elapsed();
                explain_result(r);
                probe.offer(r, emit_cpp(r, p), [model = *r.model](const NumericWord& a) { return model.evaluate(a); }, static_cast<long double>(r.model->nonzeros()) * std::bit_width(s.maximum), static_cast<long double>(s.maximum) * r.model->idle.rows + r.model->nonzeros());
                return true;
            }
            explain_result(r);
            return false;
        };
        auto ordered = [&] {
            if (s.runtime_modulus) return false;
            OrderedNumericProblem<F> p;
            p.oracle = oracle;
            p.minimum = s.elements.minimum;
            p.maximum = s.elements.maximum;
            p.max_length = s.maximum;
            p.permutation_input = s.permutation;
            p.oracle_max_length = probe.horizon;
            p.custom_main = auto_main<F>(s);
            return try_problem(p, probe, sample, s, reason);
        };
        auto numeric = [&] {
            if (s.permutation) return false;
            NumericProblem<F> p;
            p.oracle = oracle;
            p.minimum = s.elements.minimum;
            p.maximum = s.elements.maximum;
            p.max_length = s.maximum;
            p.runtime_modulus = s.runtime_modulus;
            p.oracle_max_length = probe.horizon;
            p.custom_main = auto_main<F>(s);
            return try_problem(p, probe, sample, s, reason);
        };
        switch (source.use) {
        case SourceUse::Partition:
            try_value_partition<F>(s, source, probe, sample, oracle, reason);
            numeric();
            registers();
            ordered();
            break;
        case SourceUse::Order:
            ordered();
            registers();
            numeric();
            break;
        case SourceUse::Numeric:
            numeric();
            registers();
            ordered();
            break;
        case SourceUse::Equality:
        case SourceUse::Unknown:
            registers();
            ordered();
            numeric();
            break;
        }
    }
    if constexpr (std::is_same_v<F, Integer>) {
        if (!s.runtime_modulus && !s.permutation) try_monotone(s, probe, sample);
    }
    if constexpr (optional_integer<F> || std::is_same_v<F, Integer>) {
        if (!s.runtime_modulus && !s.permutation) {
            for (bool minimize : {false, true}) {
                TropicalNumericProblem p;
                p.oracle = [&](const NumericWord& a) -> std::optional<Integer> {
                    if (a.size() > s.maximum) throw Limit("問い合わせが数列の最大長を超えました");
                    return oracle(a);
                };
                p.minimum = s.elements.minimum;
                p.maximum = s.elements.maximum;
                p.oracle_max_length = probe.horizon;
                p.minimize = minimize;
                p.custom_main = auto_main<Integer>(s, true);
                if (try_problem(p, probe, sample, s, reason)) break;
            }
        }
    }
    if (probe.select(sample, s.maximum)) return 0;
    throw Limit(reason.empty() ? "数列の DP を復元できませんでした" : reason);
}

} // namespace naive2dp::detail

namespace naive2dp {

template <class Fn, class P>
    requires((std::is_same_v<P, TextInput> && std::is_invocable_v<Fn&, const std::string&>) ||
             (std::is_same_v<P, ArrayInput> && (std::is_invocable_v<Fn&, const NumericWord&> ||
                                                std::is_invocable_v<Fn&, const std::vector<int>&>)))
int run(Fn naive, const P& input, const Options& options = detail::contest_options()) {
    using Key = std::conditional_t<std::is_same_v<P, TextInput>, std::string, NumericWord>;
    constexpr bool native_input = std::is_invocable_v<Fn&, const Key&>;
    using Argument = std::conditional_t<native_input, Key, std::vector<int>>;
    using Raw = std::remove_cvref_t<std::invoke_result_t<Fn&, const Argument&>>;
    using F = decltype(detail::normalized_answer(std::declval<Raw>()));
    auto oracle = [&](const Key& key) {
        if constexpr (native_input) return detail::normalized_answer(std::invoke(naive, key));
        else {
            const Argument a(key.begin(), key.end());
            return detail::normalized_answer(std::invoke(naive, a));
        }
    };
    try {
        detail::check_input(input);
        if constexpr (!native_input) {
            auto lo = input.permutation ? 1 : input.elements.minimum;
            auto hi = input.permutation ? static_cast<long long>(input.maximum) : input.elements.maximum;
            if (lo < std::numeric_limits<int>::min() || hi > std::numeric_limits<int>::max())
                throw detail::OracleFailure("入力の値域が vector<int> に収まりません");
        }
        if (input.runtime_modulus && !std::is_same_v<F, Integer>)
            throw detail::OracleFailure("実行時の法を指定するには愚直解が正確な整数を返す必要があります");
        if constexpr (std::is_same_v<P, TextInput> && detail::optional_integer<F>) {
            if (input.operation != TextOperation::Evaluate)
                throw detail::OracleFailure("到達不能を含む答えには繰り返し・更新を適用できません");
        }
#ifdef NAIVE2DP_NAIVE
        return detail::naive_auto<F>(input, oracle);
#else
        return detail::learn_auto<F>(input, oracle, std::is_same_v<Raw, bool>, options);
#endif
    } catch (const detail::OracleFailure& e) {
        std::cerr << "OracleError " << e.what() << '\n';
    } catch (const detail::Limit& e) {
        std::cerr << "NotFound " << e.what() << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
    }
    return 1;
}

} // namespace naive2dp
