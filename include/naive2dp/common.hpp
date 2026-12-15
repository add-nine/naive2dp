#pragma once

#include "detail/provenance.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#endif

namespace naive2dp {

enum class Status { Validated,
                    Certified,
                    NotFound,
                    OracleError };

inline std::string_view status_name(Status s) {
    switch (s) {
    case Status::Validated:
        return "Validated";
    case Status::Certified:
        return "Certified";
    case Status::NotFound:
        return "NotFound";
    case Status::OracleError:
        return "OracleError";
    }
    return "Unknown";
}

struct Options {
    std::chrono::milliseconds time_limit{300000};
    std::size_t memory_limit = 512ULL << 20;
    std::uint64_t seed = 0x48414e4b454cULL;
    std::size_t exhaustive_cases = 2048;
    std::size_t random_cases = 256;
    std::size_t max_states = 512;
    std::size_t max_degree = 8;
    std::size_t max_recurrence_order = 16;
    std::size_t max_recurrence_steps = 10000000;
    bool compare_dfa = true;
    bool record_queries = true;
    std::string oracle_source{detail::default_oracle_source};
    std::size_t auto_oracle_max_length = std::numeric_limits<std::size_t>::max();
};

struct QueryRecord {
    std::string input, value;
    bool validation = false;
    double seconds = 0;
};

struct Statistics {
    std::size_t oracle_calls = 0, cache_hits = 0, accounted_bytes = 0;
    std::size_t derived_calls = 0;
    std::size_t refinements = 0, states = 0, nonzeros = 0;
    double elapsed_seconds = 0, oracle_seconds = 0;
};

struct ValidationReport {
    bool passed = false;
    std::size_t exhaustive_cases = 0, random_cases = 0, heldout_cases = 0;
    bool complete_domain = false;
    std::optional<std::size_t> dimension_bound;
    std::size_t checked_length = 0;
    std::string certificate, reason;
    std::optional<std::string> counterexample;
};

template <class Model>
struct LearnResult {
    Status status = Status::NotFound;
    std::optional<Model> model;
    ValidationReport validation;
    Statistics statistics;
    std::uint64_t seed = 0;
    Options options;
    std::vector<QueryRecord> queries;
    std::vector<std::string> counterexamples, assumptions;
    std::string message;

    explicit operator bool() const {
        return model.has_value() && (status == Status::Validated || status == Status::Certified);
    }
};

namespace detail {

struct Limit : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct OracleFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class T>
std::string show(const T& value) {
    std::ostringstream out;
    out << value;
    return out.str();
}

inline std::size_t checked_product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) {
        throw Limit("size overflow");
    }
    return a * b;
}

class Budget {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    mutable std::size_t checks = 0;

  public:
    Options options;
    Statistics stats;
    bool validation_phase = false;
    std::vector<QueryRecord> queries;

    explicit Budget(Options o)
        : options(std::move(o)) {
    }

    double elapsed() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    void check() const {
        if (std::chrono::steady_clock::now() - start >= options.time_limit) {
            throw Limit("derivation/verification time budget exhausted");
        }
#if defined(__APPLE__) || defined(__linux__)
        if ((checks++ & 63) == 0) {
            struct rusage usage{};
            if (getrusage(RUSAGE_SELF, &usage) == 0) {
                auto resident = static_cast<std::size_t>(usage.ru_maxrss);
#if defined(__linux__)
                resident *= 1024;
#endif
                if (resident > options.memory_limit) {
                    throw Limit("process resident memory budget exhausted");
                }
            }
        }
#endif
    }

    void memory(std::size_t extra) const {
        if (stats.accounted_bytes > options.memory_limit ||
            extra > options.memory_limit - stats.accounted_bytes) {
            throw Limit("accounted memory budget exhausted");
        }
    }

    void retain(std::size_t bytes) {
        memory(bytes);
        stats.accounted_bytes += bytes;
    }

    void release(std::size_t bytes) {
        stats.accounted_bytes -= std::min(bytes, stats.accounted_bytes);
    }
};

struct MemoryReservation {
    Budget& budget;
    std::size_t bytes;

    MemoryReservation(Budget& b, std::size_t n)
        : budget(b)
        , bytes(n) {
        budget.retain(bytes);
    }

    ~MemoryReservation() {
        budget.release(bytes);
    }

    MemoryReservation(const MemoryReservation&) = delete;
};

// One evaluation context per fit: answers are shared by discovery and validation.
// The first use is retained so a cached training answer is never called held out.
template <class Value>
class Oracle {
    struct Entry {
        Value value;
        bool training;
    };

    std::map<std::string, Entry> cache;

  public:
    Budget& budget;
    std::function<Value(std::string_view)> evaluate;
    bool derived = false;

    Oracle(Budget& b, std::function<Value(std::string_view)> f, bool d = false)
        : budget(b)
        , evaluate(std::move(f))
        , derived(d) {
    }

    Value operator()(const std::string& key, bool validation = false) {
        budget.check();
        auto found = cache.find(key);
        if (found != cache.end()) {
            ++budget.stats.cache_hits;
            if (!validation) {
                found->second.training = true;
            }
            return found->second.value;
        }
        budget.memory(sizeof(Entry) + key.size() + 128);
        auto start = std::chrono::steady_clock::now();
        Value value;

        struct Phase {
            bool& current;
            bool previous;

            ~Phase() {
                current = previous;
            }
        } phase{budget.validation_phase, budget.validation_phase};

        budget.validation_phase = validation;
        try {
            value = evaluate(key);
        } catch (const Limit&) {
            throw;
        } catch (const OracleFailure&) {
            throw;
        } catch (const std::exception& e) {
            throw OracleFailure("oracle input " + key + ": " + e.what());
        } catch (...) {
            throw OracleFailure("oracle threw a non-standard exception");
        }
        auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        auto encoded = show(value);
        budget.retain(sizeof(Entry) + key.size() + encoded.size() + 128);
        cache.emplace(key, Entry{value, !validation});
        if (derived) {
            ++budget.stats.derived_calls;
        } else {
            ++budget.stats.oracle_calls;
            budget.stats.oracle_seconds += seconds;
        }
        if (budget.options.record_queries && !derived) {
            budget.retain(sizeof(QueryRecord) + key.size() + encoded.size());
            budget.queries.push_back({key, std::move(encoded), validation, seconds});
        }
        budget.check();
        return value;
    }

    bool heldout(const std::string& key) const {
        auto it = cache.find(key);
        return it == cache.end() || !it->second.training;
    }

    template <class Callback>
    void for_each(Callback callback) const {
        for (const auto& [key, entry] : cache) {
            budget.check();
            callback(key, entry.value);
        }
    }
};

template <class Model>
void finish(LearnResult<Model>& result, Budget& budget) {
    budget.stats.elapsed_seconds = budget.elapsed();
    result.statistics = budget.stats;
    result.seed = budget.options.seed;
    result.options = budget.options;
    result.queries = std::move(budget.queries);
}

inline std::string json_quote(std::string_view text) {
    bool utf8 = true;
    for (std::size_t i = 0; i < text.size() && utf8;) {
        auto first = static_cast<unsigned char>(text[i++]);
        if (first < 128) {
            continue;
        }
        std::size_t length = first >= 0xf0 ? 4 : first >= 0xe0 ? 3
                                             : first >= 0xc2   ? 2
                                                               : 0;
        std::uint32_t point = length ? first & ((1U << (7 - length)) - 1) : 0;
        if (!length || first > 0xf4 || length > 4 || i + length - 1 > text.size()) {
            utf8 = false;
            break;
        }
        for (std::size_t j = 1; j < length; ++j) {
            auto c = static_cast<unsigned char>(text[i++]);
            if ((c & 0xc0) != 0x80) {
                utf8 = false;
                break;
            }
            point = (point << 6) | (c & 63);
        }
        if ((length == 2 && point < 128) || (length == 3 && point < 2048) || (length == 4 && point < 65536) ||
            point > 0x10ffff || (point >= 0xd800 && point <= 0xdfff)) {
            utf8 = false;
        }
    }
    std::ostringstream out;
    out << '"';
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : text) {
        switch (c) {
        case '"':
            out << "\\\"";
            break;
        case '\\':
            out << "\\\\";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            if (c < 32 || (!utf8 && c >= 128)) {
                out << "\\u00" << hex[c >> 4] << hex[c & 15];
            } else {
                out << static_cast<char>(c);
            }
        }
    }
    return out.str() + '"';
}

inline std::string hex_string(std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() * 2);
    for (unsigned char c : text) {
        out += hex[c >> 4];
        out += hex[c & 15];
    }
    return out;
}

} // namespace detail
} // namespace naive2dp
