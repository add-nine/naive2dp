#pragma once

#include "../history.hpp"
#include "common.hpp"

namespace naive2dp::detail {

inline std::string history_body(const SubsequenceHistoryModel& m) {
    bool both = m.needs_rejected();
    std::ostringstream out;
    out << R"cpp(
V evaluate(string_view s) {
    // 現れる文字に番号を振り、選んだ文字の集合をビットで表す
    array<int, 256> id;
    id.fill(-1);
    int k = 0;
    for (unsigned char c : s) if (id[c] < 0) id[c] = k++;
    int masks = 1 << k;
)cpp";
    auto type = both ? "array<V, 2>" : "V";
    out << "// total は集合ごとの個数、ending は最後に選んだ文字ごとの内訳\n";
    if (both) out << "// 配列の添字 0, 1 は、それぞれ現時点で条件を満たさない列と満たす列\n";
    out << "vector<" << type << "> total(masks);vector<vector<" << type << ">> ending(k,vector<" << type << ">(masks));\n"
        << "V answer(" << m.accept_empty << ");int used=0;for(unsigned char c:s){int x=id[c], bit=1<<x;used|=bit;\n"
        << "// この位置を選ぶ場合の増分。選ばない場合は元の個数が残る\n"
        << "for(int mask=used;mask;mask=(mask-1)&used){if(!(mask&bit))continue;auto& last=ending[x][mask];\n";
    for (int dest = both ? 0 : 1; dest < 2; ++dest) {
        std::vector<std::string> terms;
        if (dest == m.accept_singleton) terms.push_back("V(mask == bit)");
        for (int q = both ? 0 : 1; q < 2; ++q) {
            auto index = both ? "[" + std::to_string(q) + "]" : std::string{};
            if (m.next[m.Fresh][q] == dest) terms.push_back("total[mask ^ bit]" + index);
            bool same = m.next[m.Same][q] == dest, revisit = m.next[m.Revisit][q] == dest;
            if (same && !revisit) terms.push_back("last" + index);
            if (revisit) terms.push_back("total[mask]" + index + (same ? "" : " - last" + index));
        }
        out << "V " << (dest ? "accepted" : "rejected") << " = ";
        if (terms.empty()) out << "V(0)";
        for (std::size_t i = 0; i < terms.size(); ++i) out << (i ? " + " : "") << terms[i];
        out << ";\n";
    }
    for (int q = both ? 0 : 1; q < 2; ++q) {
        std::string index = both ? "[" + std::to_string(q) + "]" : "";
        auto name = q ? "accepted" : "rejected";
        out << "last" << index << " += " << name << ";total[mask]" << index << " += " << name << ";\n";
    }
    out << "answer+=accepted;}} return answer;}\n}\nusing namespace naive2dp;\n";
    return out.str();
}

} // namespace naive2dp::detail
