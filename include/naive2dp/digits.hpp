#pragma once

#include "autolearn.hpp"

namespace naive2dp::detail {

inline std::string digit_word(std::size_t n, unsigned base) {
    std::string w;
    do {
        w += char('0' + n % base);
        n /= base;
    } while (n);
    std::reverse(w.begin(), w.end());
    return w;
}

// On this representation each digit appends one letter to a word. The oracle
// still receives the original scalar index (with the domain offset applied).
template <class F, class Query>
bool try_digits(IntegerInput range, std::size_t safe, Query query, const Options& o) {
    auto max = static_cast<std::size_t>(range.maximum - range.minimum);
    Budget budget(o);
    std::mt19937_64 rng(o.seed ^ 0x510e527fULL);
    for (unsigned base : {2U, 10U}) {
        WordProblem<F> p;
        p.alphabet = std::string("0123456789").substr(0, base);
        std::size_t power = 1, horizon = 0;
        while (power <= (safe + 1) / base) {
            power *= base;
            ++horizon;
        }
        if (horizon < 2) continue;
        p.oracle_max_length = horizon;
        p.max_length = digit_word(max, base).size();
        p.execution = WordExecution::Scan;
        std::set<std::size_t> training;
        p.oracle = [&](std::string_view w) {
            std::size_t n = 0;
            for (char c : w) n = n * base + (c - '0');
            training.insert(n);
            return query(n);
        };
        p.io = WordIO::Custom;
        p.custom_main = "int main(){size_t n;cin>>n;n-=" + std::to_string(range.minimum) + "ULL;string s;do{s+=char('0'+n%" +
                        std::to_string(base) + ");n/=" + std::to_string(base) + ";}while(n);reverse(s.begin(),s.end());" + print_answer<F>("evaluate(s)") + "}\n";
        budget.check();
        auto opt = o;
        opt.time_limit -= std::chrono::ceil<std::chrono::milliseconds>(std::chrono::duration<double>(budget.elapsed()));
        if (base == 2) opt.time_limit /= 2;
        auto r = learn(p, opt);
        if (r.status == Status::OracleError) throw OracleFailure(r.message);
        if (!r) continue;
        bool okay = true;
        std::set<std::size_t> independent;
        for (std::size_t i = 0; i < 256 && okay; ++i) {
            budget.check();
            std::size_t n = i % 3 == 0 ? safe - i % (safe + 1) : rng() % (safe + 1);
            auto expected = query(n);
            if (!training.contains(n)) independent.insert(n);
            if (r.model->evaluate(digit_word(n, base)) != expected) {
                okay = false;
                break;
            }
            if (i < 12) save_replay(i, {std::to_string(n + range.minimum) + "\n", {}}, expected);
        }
        if (!okay || independent.empty()) continue;
        r.status = Status::Validated;
        r.validation.heldout_cases = independent.size();
        r.validation.complete_domain = false;
        r.validation.certificate.clear();
        r.message = std::to_string(base) + " 進展開の桁遷移";
        explain_result(r);
        std::cout << emit_cpp(r, p);
        return true;
    }
    return false;
}

} // namespace naive2dp::detail
