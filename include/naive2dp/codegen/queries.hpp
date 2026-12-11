#pragma once

#include "../range_queries.hpp"

namespace naive2dp::detail {

inline std::string emit_queries(const LearnResult<QueryModel>& r, const QueryInput& s) {
    auto& m = *r.model;
    auto seg = m.segment;
    std::vector<std::string> maps{m.alphabet};
    for (auto& [tag, op] : m.actions)
        if (op.kind == QueryKind::Map && std::find(maps.begin(), maps.end(), op.image) == maps.end()) maps.push_back(op.image);
    auto id = [&](const std::string& image) { return std::find(maps.begin(), maps.end(), image) - maps.begin(); };
    auto compose = [&](const std::string& a, std::string b) {
        for (char& c : b) c = a[m.alphabet.find(c)];
        return b;
    };
    for (std::size_t i = 0; i < maps.size(); ++i)
        for (std::size_t j = 0; j < maps.size(); ++j) {
            auto c = compose(maps[i], maps[j]);
            if (id(c) == static_cast<long>(maps.size())) maps.push_back(c);
        }
    // Pull back the leaf score through each letter map. Restrictions and extrema
    // commute with this substitution, so mapping a segment only permutes fields.
    std::vector<std::vector<SegmentTerm>> transformed(maps.size());
    for (std::size_t i = 0; i < seg.terms.size(); ++i) {
        auto t = seg.terms[i];
        auto original = seg.weights[t.weight];
        for (std::size_t f = 0; f < maps.size(); ++f) {
            SegmentWeight w;
            for (std::size_t j = 0; j < m.alphabet.size(); ++j)
                w.table[static_cast<unsigned char>(m.alphabet[j])] = original(static_cast<unsigned char>(maps[f][j]));
            auto pos = std::find(seg.weights.begin(), seg.weights.end(), w) - seg.weights.begin();
            if (pos == static_cast<long>(seg.weights.size())) seg.weights.push_back(w);
            auto mapped = t;
            mapped.weight = static_cast<int>(pos);
            seg.require(mapped);
            transformed[f].push_back(mapped);
        }
    }
    if (std::getenv("NAIVE2DP_EXPLAIN")) {
        std::cerr << "更新を含む状態数 " << seg.terms.size() << '\n';
        for (const auto& [tag, op] : m.actions) {
            std::cerr << "タグ " << tag << " ";
            switch (op.kind) {
            case QueryKind::Swap: std::cerr << "2点交換"; break;
            case QueryKind::Set: std::cerr << "1点代入"; break;
            case QueryKind::Read: std::cerr << "区間の観測"; break;
            case QueryKind::Map: std::cerr << m.alphabet << " → " << op.image; break;
            }
            std::cerr << '\n';
        }
    }
    std::ostringstream out;
    bool lazy = maps.size() > 1;
    out << result_comment(r) << segment_headers(false) << "#include <atcoder/" << (lazy ? "lazysegtree" : "segtree") << ">\nusing namespace std;\nnamespace naive2dp {\n"
        << segment_body(seg, false, true);
    if (lazy) {
        out << "// 各文字への写像を区間の状態に適用する\nState apply_map(int f,State s){switch(f){\n";
        for (std::size_t f = 1; f < maps.size(); ++f) {
            out << "case " << f << ":return {";
            for (auto t : transformed[f]) out << "s." << term_name(t) << ", ";
            out << "};\n";
        }
        out << "default:return s;}}\nint no_change(){return 0;}\nint compose(int f,int g){\n// clang-format off\nstatic constexpr int op[][" << maps.size() << "] = {\n";
        for (auto& a : maps) {
            std::vector<std::string> row;
            for (auto& b : maps) row.push_back(std::to_string(id(compose(a, b))));
            out << "    ";
            write_row(out, row);
            out << ",\n";
        }
        out << "};\n// clang-format on\nreturn op[f][g];}\n";
    }
    out << "}\nusing namespace naive2dp;\nint main(){ios::sync_with_stdio(false);cin.tie(nullptr);int n;uint64_t q;cin>>n>>q;string s;if(n)cin>>s;"
           "vector<State> initial; initial.reserve(n);for(unsigned char x:s)initial.push_back(leaf(x));\n";
    if (lazy) out << "atcoder::lazy_segtree<State,merge_state,identity_state,int,apply_map,compose,no_change> seg(initial);\n";
    else out << "atcoder::segtree<State,merge_state,identity_state> seg(initial);\n";
    out << "while(q--){int type,l;cin>>type>>l;--l;switch(type){";
    for (auto& [tag, op] : m.actions) {
        out << "case " << tag << ":{";
        if (op.kind == QueryKind::Set) out << "char x;cin>>x;seg.set(l,leaf(static_cast<unsigned char>(x)));";
        else {
            out << "int r;cin>>r;\n";
            if (op.kind == QueryKind::Read) {
                out << "// 指定区間の状態から答えを取り出す\n";
                if (s.boolean_words) out << "cout<<(answer(seg.prod(l,r))?" << json_quote(s.boolean_words->second) << ":" << json_quote(s.boolean_words->first) << ")";
                else out << "cout<<answer(seg.prod(l,r))";
                out << "<<'\\n';";
            } else if (op.kind == QueryKind::Swap) out << "// 両端の要素を交換する\nauto left=seg.get(l),right=seg.get(r-1);seg.set(l,right);seg.set(r-1,left);";
            else if (lazy) out << "seg.apply(l,r," << id(op.image) << ");";
        }
        out << "break;}\n";
    }
    out << "}}}\n";
    return format_cpp(out.str(), {}, provenance_comment(r));
}

} // namespace naive2dp::detail

namespace naive2dp {

template <class Fn>
    requires std::is_invocable_v<Fn&, const std::string&, const std::vector<Query>&>
auto learn(Fn naive, const QueryInput& spec, const Options& options = detail::contest_options()) {
    return detail::learn_queries(spec, naive, options);
}

inline std::string emit_cpp(const LearnResult<detail::QueryModel>& r, const QueryInput& spec) {
    if (!r) throw std::invalid_argument("検証済みのクエリモデルが必要です");
    return detail::emit_queries(r, spec);
}

template <class Fn>
ValidationReport verify(const detail::QueryModel& model, Fn naive, const QueryInput& s, const Options& o = detail::contest_options()) {
    ValidationReport report;
    try {
        detail::check_queries(s);
        detail::TranscriptOracle oracle(naive, s, o);
        auto lo = std::max(s.data.minimum, std::size_t(1 + s.distinct_endpoints));
        auto hi = std::min<std::size_t>(16, s.data.maximum);
        if (lo > hi || s.counts.minimum > 32 || s.counts.maximum < 1) throw detail::Limit("クエリ列の検証範囲が足りません");
        std::mt19937_64 rng(o.seed ^ 0xd807aa98ULL);
        for (std::size_t i = 0; i < o.random_cases; ++i) {
            auto w = detail::text_samples(s.data)(lo + rng() % (hi - lo + 1), i, rng);
            std::vector<Query> qs;
            auto n = std::min(32LL, s.counts.maximum);
            for (std::size_t j = 0; j < 1 + i % static_cast<std::size_t>(n); ++j)
                qs.push_back(detail::draw_query(s, s.tags[rng() % s.tags.size()], w.size(), rng));
            if (s.required_tag && static_cast<long long>(qs.size()) == s.counts.maximum) qs.pop_back();
            detail::pad_queries(s, qs, w.size());
            bool fresh = oracle.fresh(w, qs);
            if (model.evaluate(w, qs) != oracle.ask(w, qs, true)) {
                report.counterexample = detail::query_text(s, w, qs);
                return report;
            }
            ++report.random_cases;
            report.heldout_cases += fresh;
        }
        report.passed = report.heldout_cases > 0;
    } catch (const std::exception& e) { report.reason = e.what(); }
    return report;
}

template <class Fn>
    requires std::is_invocable_v<Fn&, const std::string&, const std::vector<Query>&>
int run(Fn naive, const QueryInput& spec, const Options& options = detail::contest_options()) {
    try {
        detail::check_queries(spec);
#ifdef NAIVE2DP_NAIVE
        std::size_t n, m;
        std::string w;
        if (!(std::cin >> n >> m) || n < spec.data.minimum || n > spec.data.maximum || m > static_cast<std::size_t>(spec.counts.maximum)) return 1;
        if (n && !(std::cin >> w)) return 1;
        std::vector<Query> qs(m);
        for (auto& q : qs) {
            if (!(std::cin >> q.type >> q.l)) return 1;
            if (detail::point_character(spec, q.type)) {
                char c;
                if (!(std::cin >> c)) return 1;
                q.r = static_cast<unsigned char>(c);
            } else if (!(std::cin >> q.r)) return 1;
        }
        if (w.size() != n || !detail::valid_queries(spec, w, qs)) return 1;
        for (auto x : naive(w, qs)) std::cout << detail::query_answer(x, spec) << '\n';
#else
        auto r = detail::learn_queries(spec, naive, options);
        detail::explain_result(r);
        if (!r) {
            std::cerr << status_name(r.status) << ' ' << r.message << '\n';
            return 1;
        }
        std::cout << detail::emit_queries(r, spec);
#endif
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

} // namespace naive2dp
