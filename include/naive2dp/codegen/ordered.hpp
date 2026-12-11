#pragma once

#include "../ordered.hpp"
#include "endpoints.hpp"
#include "word.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<OrderedNumericModel<F>>& result, const OrderedNumericProblem<F>& p) {
    if (result && result.model->mode == OrderMode::Endpoints) return detail::emit_endpoints(result, p);
    std::ostringstream out;
    out << detail::result_comment(result);
    const auto& m = *result.model;
    out << detail::scalar_cpp<F>() << detail::linear_runtime(detail::constexpr_scalar<F>(), false);
    detail::emit_linear_model(out, m.automaton, false, {}, false);
    detail::EmbeddedScalars<F> pool;
    auto empty = pool(m.empty_value);
    pool.emit(out);
    out << "V evaluate(const vector<long long>& A){const auto& C=embedded_values();";
    if (m.mode == OrderMode::Adjacent) {
        out << "if(A.empty())return " << empty << ";\n"
            << "// 隣接する値の大小関係を記号にし、学習した遷移を適用する\n"
            << "string word;for(size_t i=1;i<A.size();++i)word+=A[i-1]<A[i]?'<':A[i-1]==A[i]?'=':'>';"
            << "return evaluate(string_view(word));}\n";
    } else {
        out << "\n// 同じ値を同じ座標にまとめ、大小関係を保って圧縮する\n"
            << "auto values=A;sort(values.begin(),values.end());values.erase(unique(values.begin(),values.end()),values.end());"
            << "using State=array<V,DIM>;vector<State> tree(values.size()+1);State total{};const auto& model=make_model();"
            << "auto prefix=[&](size_t k){State sum{};for(;k;k-=k&-k)for(size_t j=0;j<DIM;++j)sum[j]+=tree[k][j];return sum;};"
            << "for(auto x:A){size_t k=lower_bound(values.begin(),values.end(),x)-values.begin();"
            << "\n// 末尾の値が小さい・等しい・大きい部分列の状態を集計する\n"
            << "auto less=prefix(k),leq=prefix(k+1);array<State,3> sums={less,leq,total};"
            << "for(size_t j=0;j<DIM;++j){sums[1][j]-=less[j];sums[2][j]-=leq[j];}"
            << "\n// 一要素の部分列と、既存の部分列に今の要素を追加する場合を合わせる\n"
            << "auto next=model.initial;for(size_t c=0;c<3;++c)for(size_t e=model.offsets[c];e<model.offsets[c+1];++e){"
            << "const auto& [i,j,value]=model.edges[e];next[j]+=sums[c][i]*value;}"
            << "\n// Fenwick 木へ加算し、同じ末尾を持つ過去の部分列も残す\n"
            << "for(size_t j=0;j<DIM;++j)total[j]+=next[j];"
            << "for(size_t at=k+1;at<=values.size();at+=at&-at)for(size_t j=0;j<DIM;++j)tree[at][j]+=next[j];}"
            << "\n// 空の部分列の寄与と、学習した終端重みを加える\n"
            << "return " << empty << "+dot(total,model.final);}\n";
    }
    out << "}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) out << p.custom_main;
    else {
        out << "int main(){ios::sync_with_stdio(false);cin.tie(nullptr);size_t N;cin>>N;vector<long long>A(N);for(auto& x:A)cin>>x;"
            << detail::print_answer<F>("evaluate(A)") << "}\n";
    }
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(result));
}

} // namespace naive2dp
