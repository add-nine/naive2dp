#pragma once

#include "../tree.hpp"
#include "common.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<TreeModel<F>>& r, const TreeProblem<F>& p) {
    std::ostringstream out;
    out << detail::result_comment(r) << detail::scalar_cpp<F>();
    const auto& m = *r.model;
    detail::EmbeddedScalars<F> pool;
    std::ostringstream body;
    std::string cx = detail::constexpr_scalar<F>() ? "constexpr " : "";
    body << "using State=std::array<V," << m.dimension() << ">;\n"
         << "// 一つの頂点のラベルから、その頂点の初期状態を作る\n"
         << cx << "State leaf(long long label){const auto& C=embedded_values();State v{};\n";
    if (m.weighted) {
        body << "V power(1);\n";
        for (const auto& row : m.leaf_coefficients) {
            for (std::size_t i = 0; i < row.size(); ++i) {
                if (row[i] != F(0)) {
                    body << "v[" << i << "]+=power*" << pool(row[i]) << ";\n";
                }
            }
            body << "power*=V(label);\n";
        }
    } else {
        body << "switch(label){\n";
        for (const auto& [x, row] : m.leaves) {
            body << "case " << x << ":v=";
            body << '{';
            for (const auto& v : row) {
                body << pool(v) << ',';
            }
            body << '}';
            body << ";break;\n";
        }
        body << "default:throw std::invalid_argument(\"unknown label\");}\n";
    }
    body << "return v;}\n// 学習した結合テンソルで、親側の状態に子部分木を結合する\n"
         << cx
         << "State join(const State& a,const State& b){const auto& C=embedded_values();State "
            "c{};\n";
    auto n = m.dimension();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < n; ++k) {
                if (m.tensor[(i * n + j) * n + k] != F(0)) {
                    body << "c[" << k << "]+=a[" << i << "]*b[" << j << "]*"
                         << pool(m.tensor[(i * n + j) * n + k]) << ";\n";
                }
            }
        }
    }
    body << "return c;}\nV evaluate(const std::vector<long long>&labels,const "
            "std::vector<int>&parent){std::size_t n=labels.size();if(!n||parent.size()!=n)throw "
            "std::invalid_argument(\"invalid "
            "tree\");\n// 親配列から子の一覧と根を求める\nstd::vector<std::vector<std::size_t>>children(n);std::size_t root=n;for(std::size_t "
            "i=0;i<n;++i){if(parent[i]==-1){if(root!=n)throw std::invalid_argument(\"multiple "
            "roots\");root=i;}else{if(parent[i]<0||static_cast<std::size_t>(parent[i])>=n)throw "
            "std::invalid_argument(\"bad parent\");children[parent[i]].push_back(i);}}if(root==n)throw "
            "std::invalid_argument(\"no root\");\n// 根からの走査順を作り、逆順で子から親へ計算する\nstd::vector<std::size_t>order{root};for(std::size_t "
            "i=0;i<order.size()&&i<n;++i)for(auto "
            "u:children[order[i]])order.push_back(u);if(order.size()!=n)throw "
            "std::invalid_argument(\"disconnected tree\");std::vector<State>state(n);for(std::size_t "
            "i=n;i-->0;){auto v=order[i];state[v]=leaf(labels[v]);for(auto "
            "u:children[v])state[v]=join(state[v],state[u]);}\n// 根の状態に終端重みを掛けて答えを求める\nconst auto& "
            "C=embedded_values();const State final={";
    for (const auto& v : m.final) {
        body << pool(v) << ',';
    }
    body << '}';
    body << ";V answer(0);for(std::size_t i=0;i<final.size();++i)answer+=state[root][i]*final[i];return "
            "answer;}\n}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) {
        body << p.custom_main;
    } else {
        body << "int main(){std::ios::sync_with_stdio(false);std::cin.tie(nullptr);"
                "std::size_t N;std::cin>>N;std::vector<long long>labels(N,"
             << (p.weight_range ? p.weight_range->first : p.labels.front()) << ");";
        if (p.read_labels) body << "for(auto& x:labels)std::cin>>x;";
        body << "std::vector<std::vector<int>>g(N);for(std::size_t i=1;i<N;++i){"
                "std::size_t u,v;std::cin>>u>>v;--u;--v;g[u].push_back(v);g[v].push_back(u);}"
                "std::vector<int>parent(N,-2),order{0};parent[0]=-1;"
                "for(std::size_t i=0;i<order.size();++i)for(auto u:g[order[i]])"
                "if(parent[u]==-2){parent[u]=order[i];order.push_back(u);}"
             << detail::print_answer<F>("evaluate(labels,parent)") << "}\n";
    }
    pool.emit(out);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

} // namespace naive2dp
