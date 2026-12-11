#pragma once

#include "digits.hpp"
#include "reroot.hpp"

namespace naive2dp {

struct AxesInput {
    std::vector<IntegerInput> ranges;
};

inline AxesInput axes(std::initializer_list<IntegerInput> ranges) {
    return {ranges};
}

struct IndexedTextInput {
    TextInput text;
    IntegerInput index;
    std::size_t length_offset = 0;
    std::function<IntegerInput(std::size_t)> index_bounds;
};

inline IndexedTextInput indexed(TextInput input, IntegerInput index) {
    return {std::move(input), index};
}

namespace detail {

template <class Raw>
using AutoScalar = decltype(normalized_answer(std::declval<Raw>()));
template <class Raw>
using AutoField = std::conditional_t<std::is_same_v<AutoScalar<Raw>, Integer>, Rational, AutoScalar<Raw>>;

template <class Fn, class... Args>
decltype(auto) invoke_naive(Fn& fn, Args&&...args) {
    try {
        return std::invoke(fn, std::forward<Args>(args)...);
    } catch (const Limit&) {
        throw;
    } catch (const OracleFailure&) {
        throw;
    } catch (const std::exception& e) {
        throw OracleFailure(e.what());
    } catch (...) {
        throw OracleFailure("愚直解で例外が発生しました");
    }
}

template <class Fn>
int run_domain(Fn run) {
    try {
        return run();
    } catch (const OracleFailure& e) { std::cerr << "OracleError " << e.what() << '\n'; } catch (const Limit& e) {
        std::cerr << "NotFound " << e.what() << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; }
    return 1;
}

inline Options remaining(const Budget& b) {
    b.check();
    auto o = b.options;
    o.time_limit -= std::chrono::ceil<std::chrono::milliseconds>(std::chrono::duration<double>(b.elapsed()));
    o.memory_limit -= b.stats.accounted_bytes;
    return o;
}

template <class F>
void replay_scalar(std::size_t id, const std::string& input, const F& answer) {
    save_replay(id, ReplayInput{input, {}}, answer);
}

inline void check_axes(const AxesInput& s) {
    if (s.ranges.empty()) throw OracleFailure("添字の範囲が必要です");
    for (auto a : s.ranges)
        if (a.minimum < 0 || a.minimum > a.maximum) throw OracleFailure("非負の整数範囲を指定してください");
}

inline std::string axes_main(const AxesInput& s, const std::string& output) {
    std::string main = "int main(){vector<size_t> x(" + std::to_string(s.ranges.size()) + ");for(auto& n:x)cin>>n;";
    for (std::size_t i = 0; i < s.ranges.size(); ++i)
        if (s.ranges[i].minimum) main += "x[" + std::to_string(i) + "]-=" + std::to_string(s.ranges[i].minimum) + "ULL;";
    return main + output + "}\n";
}

template <bool Single, class Fn>
int run_axes(Fn fn, const AxesInput& s, const Options& o) {
    check_axes(s);
    auto raw = [&](const std::vector<std::size_t>& point) {
        if constexpr (Single) return normalized_answer(invoke_naive(fn, point.front()));
        else return normalized_answer(invoke_naive(fn, point));
    };
    using F = AutoField<decltype(raw(std::vector<std::size_t>{}))>;
#ifdef NAIVE2DP_NAIVE
    std::vector<std::size_t> point(s.ranges.size());
    for (std::size_t i = 0; i < point.size(); ++i)
        if (!(std::cin >> point[i]) || point[i] < static_cast<std::size_t>(s.ranges[i].minimum) || point[i] > static_cast<std::size_t>(s.ranges[i].maximum)) return 1;
    print_naive_answer(std::cout, raw(point));
#else
    Budget b(o);
    std::map<std::vector<std::size_t>, F> cache;
    auto oracle = [&](std::vector<std::size_t> point) -> F {
        for (std::size_t i = 0; i < point.size(); ++i) point[i] += s.ranges[i].minimum;
        b.check();
        if (auto it = cache.find(point); it != cache.end()) return it->second;
        auto value = F(raw(point));
        b.retain(point.size() * sizeof(std::size_t) + sizeof(F) + show(value).size() + 128);
        ++b.stats.oracle_calls;
        b.check();
        if (b.stats.oracle_calls <= 12) replay_scalar(b.stats.oracle_calls, encode_indices(point) + "\n", value);
        return cache.emplace(std::move(point), value).first->second;
    };
    auto fit = [&](auto& p) {
        auto r = learn(p, remaining(b));
        r.statistics.oracle_calls = b.stats.oracle_calls;
        r.statistics.elapsed_seconds = b.elapsed();
        explain_result(r);
        if (!r) {
            std::cerr << r.message << '\n';
            return 1;
        }
        std::cout << emit_cpp(r, p);
        return 0;
    };
    if constexpr (Single) {
        SequenceProblem<F> p;
        p.max_index = s.ranges[0].maximum - s.ranges[0].minimum;
        p.oracle = [&](std::size_t n) { return oracle({n}); };
        for (std::size_t n = 0; n <= std::min<std::size_t>(p.max_index, 96); ++n) {
            double start = b.elapsed();
            p.oracle(n);
            p.oracle_max_index = n;
            if (b.elapsed() - start > o.time_limit.count() / 512000.0) break;
        }
        p.custom_main = axes_main(s, print_answer<F>("evaluate(x[0])"));
        auto limits = remaining(b);
        limits.time_limit -= limits.time_limit / 3;
        auto r = learn(p, limits);
        if (r.status == Status::OracleError) throw OracleFailure(r.message);
        std::size_t safe = p.oracle_max_index;
        if (safe >= 64 && r.status != Status::Certified) {
            for (std::size_t n = safe + 1; n <= std::min<std::size_t>(p.max_index, 4096); n += std::max<std::size_t>(1, n / 4)) {
                auto start = b.elapsed();
                auto y = p.oracle(n);
                if (r && r.model->evaluate(n) != y) {
                    r.status = Status::NotFound;
                    r.message = "数列の延長で不一致";
                    r.counterexamples.push_back(std::to_string(n));
                }
                safe = n;
                if (b.elapsed() - start > o.time_limit.count() / 1000000.0) break;
            }
        }
        if (r) {
            r.statistics.oracle_calls = b.stats.oracle_calls;
            r.statistics.elapsed_seconds = b.elapsed();
            explain_result(r);
            std::cout << emit_cpp(r, p);
            return 0;
        }
        explain_result(r);
        if (try_digits<F>(s.ranges[0], safe, p.oracle, remaining(b))) return 0;
        throw Limit(r.message);
    } else {
        MultiSequenceProblem<F> p;
        p.oracle = oracle;
        for (auto a : s.ranges) p.max_indices.push_back(a.maximum - a.minimum);
        std::size_t side = 2;
        auto fits = [&](std::size_t n) {
            std::size_t points = 1;
            for (auto max : p.max_indices) {
                auto width = std::min(n, max + 1);
                if (points > 4096 / width) return false;
                points *= width;
            }
            return true;
        };
        while (side < 16 && fits(side + 1)) ++side;
        for (auto max : p.max_indices) p.oracle_max_indices.push_back(std::min(max, side - 1));
        p.custom_main = axes_main(s, print_answer<F>("evaluate(x)"));
        return fit(p);
    }
#endif
    return 0;
}

template <class Fn, class Key>
auto indexed_oracle(Fn& fn, Budget& b, std::function<std::size_t(const Key&)>& support) {
    if constexpr (std::is_invocable_v<Fn&, const Key&, long long>) {
        using F = AutoField<std::invoke_result_t<Fn&, const Key&, long long>>;
        return [&, cache = std::map<std::pair<Key, long long>, F>{}](const Key& w, long long k) mutable -> F {
            b.check();
            auto key = std::pair{w, k};
            if (auto it = cache.find(key); it != cache.end()) return it->second;
            F value(normalized_answer(invoke_naive(fn, w, k)));
            ++b.stats.oracle_calls;
            b.retain(w.size() * sizeof(typename Key::value_type) + sizeof(F) + show(value).size() + 144);
            b.check();
            return cache.emplace(std::move(key), value).first->second;
        };
    } else {
        using Row = std::remove_cvref_t<std::invoke_result_t<Fn&, const Key&>>;
        using F = AutoField<typename Row::value_type>;
        auto cache = std::make_shared<std::map<Key, Row>>();
        auto row_for = [&b, &fn, cache](const Key& w) -> const Row& {
            b.check();
            auto it = cache->find(w);
            if (it == cache->end()) {
                Row row = invoke_naive(fn, w);
                b.retain(row.size() * sizeof(typename Row::value_type) + w.size() * sizeof(typename Key::value_type) + 128);
                ++b.stats.oracle_calls;
                b.check();
                it = cache->emplace(w, std::move(row)).first;
            }
            return it->second;
        };
        support = [row_for](const Key& w) {
            auto n = row_for(w).size();
            return n ? n - 1 : 0;
        };
        return [row_for](const Key& w, long long k) -> F {
            if (k < 0) throw OracleFailure("ベクトルの添字は非負です");
            const auto& row = row_for(w);
            return std::size_t(k) < row.size() ? F(normalized_answer(typename Row::value_type(row[k]))) : F(0);
        };
    }
}

template <class Fn, class Spec>
int run_indexed(Fn& fn, const Spec& spec, const Options& o) {
    constexpr bool text = std::is_same_v<Spec, IndexedTextInput>;
    using Key = std::conditional_t<text, std::string, NumericWord>;
    auto& data = [&]() -> const auto& {
        if constexpr (text) return spec.text;
        else return spec.array;
    }();
    auto range = spec.index;
    check_input(data);
    if (range.minimum > range.maximum) throw OracleFailure("整数パラメータの範囲が不正です");
    if constexpr (text) {
        if (data.operation != TextOperation::Evaluate) throw Limit("添字と反復・更新の組み合わせは未対応です");
    } else if (data.permutation) throw Limit("順列と添字の組み合わせは未対応です");
    if (data.runtime_modulus || data.multiple) throw Limit("添字付き入力のこの入出力形式は未対応です");
    Budget budget(o);
    auto bounds = [&](std::size_t n) {
        auto valid = range;
        if constexpr (text)
            if (spec.index_bounds) {
                auto local = spec.index_bounds(n);
                valid.minimum = std::max(valid.minimum, local.minimum);
                valid.maximum = std::min(valid.maximum, local.maximum);
            }
        if (valid.minimum > valid.maximum) throw Limit("この長さに有効な添字がありません");
        return valid;
    };
    std::size_t offset = 0;
    if constexpr (text) offset = spec.length_offset;
    if (data.maximum > std::numeric_limits<std::size_t>::max() - offset) throw OracleFailure("長さの上限が大きすぎます");
    std::function<std::size_t(const Key&)> support;
    auto scalar = indexed_oracle<Fn, Key>(fn, budget, support);
    using F = std::invoke_result_t<decltype(scalar)&, const Key&, long long>;
#ifdef NAIVE2DP_NAIVE
    std::size_t n;
    long long k;
    Key input;
    if (!(std::cin >> n >> k) || n < offset || n - offset < data.minimum || n - offset > data.maximum) return 1;
    n -= offset;
    auto valid = bounds(n);
    if (k < valid.minimum || k > valid.maximum) return 1;
    if constexpr (text) {
        if (n && !(std::cin >> input)) return 1;
        if (input.size() != n || !valid_word(input, data)) return 1;
    } else {
        input.resize(n);
        for (auto& x : input)
            if (!(std::cin >> x)) return 1;
        if (!valid_array(input, data)) return 1;
    }
    print_naive_answer(std::cout, scalar(input, k));
    return 0;
#else
    auto sample = [&]() {
        if constexpr (text) return text_samples(data);
        else return array_samples(data);
    }();
    auto horizon = std::min<std::size_t>(8, data.maximum);
    if (data.minimum > horizon) throw Limit("添字付きの有効な小入力がありません");
    std::set<std::pair<Key, long long>> training;
    std::set<Key> training_rows;
    auto oracle = [&](const auto& w, long long k) -> F {
        // The internal series is extended by zero outside the input domain.
        // Public observations below always go through scalar on a valid input.
        if (w.size() < data.minimum) return F(0);
        auto valid = bounds(w.size());
        if (!support && (k < valid.minimum || k > valid.maximum)) return F(0);
        if (support && k < 0) return F(0);
        if (support) training_rows.insert(Key(w));
        else if (training.emplace(Key(w), k).second) budget.retain(sizeof(Key) + w.size() * sizeof(typename Key::value_type) + 64);
        return scalar(Key(w), k);
    };
    std::vector<std::tuple<Key, long long, F>> checks;
    std::mt19937_64 test(o.seed ^ 0x3c6ef372ULL);

    auto draw = [&](std::size_t i, auto& test) {
        auto limit = std::min(data.maximum, horizon + 2);
        auto n = i % 3 == 0 ? limit : data.minimum + test() % (limit - data.minimum + 1);
        auto w = sample(n, i, test);
        auto valid = bounds(n);
        auto k = i % 4 == 0 ? valid.minimum : i % 4 == 1 ? valid.maximum
                                          : i % 4 == 2   ? std::uniform_int_distribution<long long>(valid.minimum, valid.maximum)(test)
                                                         : std::clamp(static_cast<long long>(test() % 20), valid.minimum, valid.maximum);
        return std::pair{std::move(w), k};
    };
    for (std::size_t i = 0; i < 96; ++i) {
        auto [w, k] = draw(i, test);
        checks.emplace_back(w, k, scalar(w, k));
    }
    std::function<F(const Key&, long long)> predict;
    std::string chosen, reason;
    long double cost = std::numeric_limits<long double>::infinity();
    auto attempt = [&](auto& p, bool indexed) {
        auto opt = remaining(budget);
        opt.time_limit -= opt.time_limit / 3;
        p.custom_main = "int main(){size_t n;long long k;cin>>n>>k;";
        if constexpr (text) p.custom_main += "string s;if(n>" + std::to_string(offset) + "ULL)cin>>s;";
        else p.custom_main += "vector<long long>s(n);for(auto& x:s)cin>>x;";
        p.custom_main += print_answer<F>("evaluate(s,k)") + "}\n";
        auto r = learn(p, opt);
        if (r.status == Status::OracleError) throw OracleFailure(r.message);
        if (!r) {
            reason = r.message;
            explain_result(r);
            return;
        }
        std::set<std::pair<Key, long long>> independent;
        for (auto& [w, k, y] : checks) {
            budget.check();
            if (!training.contains({w, k}) && !training_rows.contains(w)) independent.emplace(w, k);
            if (r.model->evaluate(w, k) != y) {
                reason = "独立した添字・パラメータで不一致";
                return;
            }
        }
        if (independent.empty() && r.status != Status::Certified) {
            reason = "独立した添字検証の入力が不足しています";
            return;
        }
        r.status = Status::Validated;
        r.validation.certificate.clear();
        r.validation.complete_domain = false;
        r.validation.heldout_cases = independent.size();
        r.statistics.oracle_calls = budget.stats.oracle_calls;
        r.statistics.elapsed_seconds = budget.elapsed();
        explain_result(r);
        long double work = std::max<std::size_t>(1, r.model->nonzeros());
        if (indexed) work *= std::max(1.L, static_cast<long double>(range.maximum) + 1);
        if (work < cost) {
            chosen = emit_cpp(r, p);
            predict = [m = *r.model](const Key& w, long long k) { return m.evaluate(w, k); };
            cost = work;
        }
    };
    if constexpr (text) {
        if (range.minimum >= 0) {
            IndexedWordProblem<F> p;
            p.alphabet = data.alphabet;
            p.max_length = data.maximum;
            p.oracle_max_length = horizon;
            p.max_support = support ? o.memory_limit / 1024 : std::min<long long>(range.maximum, 64);
            // A bounded coefficient window is only a hypothesis. Validate at the true K boundary.
            p.support_bound = [&](std::string_view w) {
                if (support && w.size() >= data.minimum) return support(std::string(w));
                return std::min(p.max_support, 2 * w.size() + 4);
            };
            p.oracle = oracle;
            attempt(p, true);
        }
        ParametricWordProblem<F> p;
        p.alphabet = data.alphabet;
        p.max_length = data.maximum;
        p.oracle_max_length = horizon;
        p.minimum = range.minimum;
        p.maximum = range.maximum;
        p.oracle = oracle;
        attempt(p, false);
    } else {
        if (range.minimum < 0 || data.elements.minimum < 0) throw Limit("数列の生成関数は非負の添字と重みが必要です");
        IndexedNumericProblem<F> p;
        p.minimum = data.elements.minimum;
        p.maximum = data.elements.maximum;
        p.oracle_max_value = std::min(p.maximum, std::max(8LL, p.minimum));
        p.oracle_max_index = std::min(range.maximum, 24LL);
        p.oracle_max_length = horizon;
        p.min_length = data.minimum;
        p.min_index = range.minimum;
        p.oracle_max_index = std::max(p.min_index, p.oracle_max_index);
        p.oracle = oracle;
        attempt(p, true);
    }
    if (chosen.empty()) throw Limit(reason.empty() ? "添字付きの規則が見つかりません" : reason);
    std::mt19937_64 heldout(o.seed ^ 0x1f83d9abULL);
    for (std::size_t i = 0; i < 128; ++i) {
        auto [w, k] = draw(i, heldout);
        auto y = scalar(w, k);
        if (predict(w, k) != y) throw Limit("採用候補が最終検証で不一致: K=" + std::to_string(k) + " " + encode_auto(w));
        if (i >= 12) continue;
        std::ostringstream in;
        in << w.size() + offset << ' ' << k << '\n';
        if constexpr (text) in << w;
        else
            for (auto x : w) in << x << ' ';
        replay_scalar(i, in.str() + "\n", y);
    }
    std::cout << chosen;
    return 0;
#endif
}

} // namespace detail

template <class Fn>
    requires std::is_invocable_v<Fn&, std::size_t>
int run(Fn naive, IntegerInput range, const Options& o = detail::contest_options()) {
    return detail::run_domain([&] { return detail::run_axes<true>(naive, AxesInput{{range}}, o); });
}

template <class Fn>
    requires std::is_invocable_v<Fn&, const std::vector<std::size_t>&>
int run(Fn naive, const AxesInput& s, const Options& o = detail::contest_options()) {
    return detail::run_domain([&] { return detail::run_axes<false>(naive, s, o); });
}

template <class Fn, class Spec>
    requires(std::is_same_v<Spec, IndexedTextInput> || std::is_same_v<Spec, IndexedArrayInput>)
int run(Fn naive, const Spec& spec, const Options& o = detail::contest_options()) {
    return detail::run_domain([&] {
        if constexpr (std::is_same_v<Spec, IndexedArrayInput> && !std::is_invocable_v<Fn&, const NumericWord&> &&
                      !std::is_invocable_v<Fn&, const NumericWord&, long long>) {
            if (spec.array.elements.minimum < std::numeric_limits<int>::min() || spec.array.elements.maximum > std::numeric_limits<int>::max())
                throw detail::OracleFailure("入力の値域が vector<int> に収まりません");
            if constexpr (std::is_invocable_v<Fn&, const std::vector<int>&, long long>) {
                auto adapt = [&](const NumericWord& a, long long k) { return naive(std::vector<int>(a.begin(), a.end()), k); };
                return detail::run_indexed(adapt, spec, o);
            } else {
                auto adapt = [&](const NumericWord& a) { return naive(std::vector<int>(a.begin(), a.end())); };
                return detail::run_indexed(adapt, spec, o);
            }
        } else return detail::run_indexed(naive, spec, o);
    });
}

} // namespace naive2dp
