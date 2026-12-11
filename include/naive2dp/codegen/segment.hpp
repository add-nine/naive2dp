#pragma once

#include "../segment.hpp"
#include "common.hpp"
#include "format.hpp"

namespace naive2dp::detail {

inline std::string term_name(SegmentTerm t) {
    constexpr const char *scopes[] = {"total", "prefix", "suffix", "inside"};
    std::string name = scopes[static_cast<int>(t.span)];
    if (t.span != Span::Whole) name += t.minimum ? "_min" : "_max";
    if (t.empty) name += "_or_zero";
    return name + "_" + std::to_string(t.weight);
}

inline std::string score_literal(SegmentValue v) {
    return v == missing_score ? "nullopt" : "Score(" + std::to_string(static_cast<long long>(v)) + ")";
}

inline std::string segment_weight_cpp(const SegmentWeight& w) {
    if (!w.table.empty()) {
        auto it = w.table.rbegin();
        std::string code = score_literal(it->second);
        for (++it; it != w.table.rend(); ++it)
            code = "(x == " + std::to_string(it->first) + " ? " + score_literal(it->second) + " : " + code + ")";
        return code;
    }
    if (w.rule == WeightRule::Element) return "Score(x)";
    if (w.rule == WeightRule::Unit) return "Score(1)";
    auto comp = w.comparison == Comparison::Less ? " < " : w.comparison == Comparison::Greater ? " > "
                                                                                               : " == ";
    auto p = w.pivot == std::numeric_limits<long long>::min() ? "LLONG_MIN" : std::to_string(w.pivot) + "LL";
    auto condition = "x" + std::string(comp) + p;
    if (w.rule == WeightRule::Indicator) return "Score(" + condition + ")";
    if (w.rule == WeightRule::Signed) return "Score(" + condition + " ? 1 : -1)";
    return "(" + condition + " ? Score(1) : nullopt)";
}

inline std::string segment_read_cpp(SegmentTerm t, SegmentTest pred) {
    std::string value = "s." + term_name(t) + ".value_or(0)";
    if (pred == SegmentTest::Value) return value;
    auto cmp = pred == SegmentTest::Zero ? " == 0" : pred == SegmentTest::Nonnegative ? " >= 0"
                                                                                      : " <= 0";
    return "(" + value + cmp + ")";
}

inline std::string segment_body(const SegmentModel& m, bool wide, bool compact = false) {
    std::ostringstream out;
    out << "using Value = " << (wide ? "boost::multiprecision::cpp_int" : compact ? "int"
                                                                                  : "long long")
        << ";\nusing Score=optional<Value>;\n"
           "struct State {\n";
    for (auto t : m.terms) out << "Score " << term_name(t) << ";\n";
    out << "};\nScore plus_score(Score a,Score b){if(!a || !b)return nullopt;return Value(*a+*b);}\n";
    for (bool minimum : {false, true}) {
        auto op = minimum ? "min" : "max";
        if (std::none_of(m.terms.begin(), m.terms.end(), [&](auto t) { return t.span != Span::Whole && t.minimum == minimum; })) continue;
        out << "Score " << op << "_score(Score a, Score b){if(!a)return b;if(!b)return a;return " << op << "(*a,*b);}\n";
    }
    out << "// 空区間と一要素の区間を初期化する\nState identity_state(){return {";
    for (auto t : m.terms) out << (t.span == Span::Whole || t.empty ? "Score(0)" : "nullopt") << ",";
    out << "};}\nState leaf(long long x){\n";
    std::set<int> used;
    for (auto t : m.terms)
        if (used.insert(t.weight).second) out << "const Score w" << t.weight << "=" << segment_weight_cpp(m.weights[t.weight]) << ";\n";
    out << "return {";
    for (auto t : m.terms) {
        auto v = "w" + std::to_string(t.weight);
        if (t.empty) v = std::string(t.minimum ? "min" : "max") + "_score(" + v + ", Score(0))";
        out << v << ",";
    }
    out << "};}\n// 区間をまたぐ候補は左の末尾と右の先頭をつないで求める\nState merge_state(State l, State r){return {\n";
    for (auto t : m.terms) {
        auto s = split(t);
        auto v = "plus_score(l." + term_name(s.tail) + ", r." + term_name(s.head) + ")";
        auto best = std::string(t.minimum ? "min" : "max") + "_score(";
        if (s.left) v = best + "l." + term_name(t) + ", " + v + ")";
        if (s.right) v = best + "r." + term_name(t) + ", " + v + ")";
        out << v << ",\n";
    }
    auto& p = m.output;
    auto value = segment_read_cpp(p.first, p.lhs);
    if (p.b) {
        auto v = segment_read_cpp(p.second, p.rhs);
        if (p.conjunction) value += " && " + v;
        else value += (p.b < 0 ? " - " : " + ") + std::string(std::abs(p.b) == 2 ? "2 * " : "") + v;
    }
    if (p.offset) value += (p.offset > 0 ? " + " : " - ") + std::to_string(std::abs(p.offset));
    out << "};}\nValue answer(const State& s){return Value(" << value << ");}\n";
    return out.str();
}

inline std::string segment_headers(bool wide) {
    return std::string("#include <bits/stdc++.h>\n") + (wide ? "#include <boost/multiprecision/cpp_int.hpp>\n" : "");
}

inline bool wide_segment(const ArrayInput& s) {
    Integer bound = std::max({Integer(1), Integer(abs(Integer(s.elements.minimum))), Integer(abs(Integer(s.elements.maximum)))});
    return bound * s.maximum * 3 + 64 > std::numeric_limits<long long>::max();
}

inline bool wide_segment(const TextInput& s) {
    return s.maximum > static_cast<std::size_t>((std::numeric_limits<long long>::max() - 64) / 3);
}

} // namespace naive2dp::detail
