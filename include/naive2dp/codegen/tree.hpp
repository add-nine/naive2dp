#pragma once

#include "../tree.hpp"
#include "common.hpp"

namespace naive2dp {

struct TreeExecution {
    bool all_roots = false, runtime_modulus = false, multiple = false;
};

template <class F>
std::string emit_cpp(const LearnResult<TreeModel<F>>& r, const TreeProblem<F>& p, TreeExecution execution = {}) {
    std::ostringstream out;
    out << detail::result_comment(r) << detail::scalar_cpp<F>(execution.runtime_modulus);
    const auto& m = *r.model;
    detail::EmbeddedScalars<F> pool;
    std::ostringstream body;
    std::string cx = detail::constexpr_scalar<F>(execution.runtime_modulus) ? "constexpr " : "";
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
    body << "return c;}\nV finish(const State& s){ const auto& C=embedded_values(); const State final={";
    for (const auto& v : m.final) {
        body << pool(v) << ',';
    }
    body << '}';
    body << ";V result(0);for(size_t i=0;i<final.size();++i)result+=s[i]*final[i];return result;}\n";
    if (!execution.all_roots) {
        body << "V evaluate(const std::vector<long long>&labels,const "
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
                "u:children[v])state[v]=join(state[v],state[u]);}\nreturn finish(state[root]);}\n";
    } else {
        body << R"cpp(
// 子から親への状態を求めた後、各辺の逆向きの状態を求める
vector<V> evaluate(const vector<long long>& labels,const vector<int>& parent) {
    int n=labels.size(), root=0;
    vector<vector<int>> g(n);
    for(int i=0;i<n;++i) {
        if(parent[i]<0){root=i;continue;}
        g[parent[i]].push_back(i);g[i].push_back(parent[i]);
    }
    for(auto& row:g)sort(row.begin(),row.end());
    vector<int> order{root};
    for(size_t i=0;i<order.size();++i)for(int u:g[order[i]])if(u!=parent[order[i]])order.push_back(u);
    vector<State> down(n),up(n);
    for(size_t i=n;i-->0;){
        int v=order[i];down[v]=leaf(labels[v]);
        for(int u:g[v])if(u!=parent[v])down[v]=join(down[v],down[u]);
    }
    constexpr size_t d=tuple_size_v<State>;
    vector<V> result(n);
    for(int v:order) {
        vector<State> prefix{leaf(labels[v])};
        for(int u:g[v])prefix.push_back(join(prefix.back(),u==parent[v]?up[v]:down[u]));
        result[v]=finish(prefix.back());
        array<State,d> suffix{};
        for(size_t j=0;j<d;++j)suffix[j][j]=V(1);
        auto apply=[&](const State& a){
            State b{};
            for(size_t j=0;j<d;++j)for(size_t k=0;k<d;++k)b[k]+=a[j]*suffix[j][k];
            return b;
        };
        // この隣接頂点だけを取り除き、左右の寄与を元の順に合成する
        for(size_t i=g[v].size();i-->0;){
            int u=g[v][i];
            if(u!=parent[v])up[u]=apply(prefix[i]);
            auto neighbor=u==parent[v]?up[v]:down[u];
            array<State,d> next{};
            for(size_t j=0;j<d;++j){State e{};e[j]=V(1);next[j]=apply(join(e,neighbor));}
            suffix=next;
        }
    }
    return result;
}
)cpp";
    }
    body << "}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) {
        body << p.custom_main;
    } else {
        body << "int main(){std::ios::sync_with_stdio(false);std::cin.tie(nullptr);";
        if (execution.multiple) body << "size_t cases;cin>>cases;while(cases--){";
        body << "std::size_t N;std::cin>>N;std::vector<long long>labels(N,"
             << (p.weight_range ? p.weight_range->first : p.labels.front()) << ");";
        if (execution.runtime_modulus) body << "cin>>V::mod;";
        if (p.read_labels) body << "for(auto& x:labels)std::cin>>x;";
        body << "std::vector<std::vector<int>>g(N);for(std::size_t i=1;i<N;++i){"
                "std::size_t u,v;std::cin>>u>>v;--u;--v;g[u].push_back(v);g[v].push_back(u);}"
                "std::vector<int>parent(N,-2),order{0};parent[0]=-1;"
                "for(std::size_t i=0;i<order.size();++i)for(auto u:g[order[i]])"
                "if(parent[u]==-2){parent[u]=order[i];order.push_back(u);}";
        if (execution.all_roots) body << "for(const auto& y:evaluate(labels,parent)){" << detail::print_answer<F>("y", execution.runtime_modulus) << "}";
        else body << detail::print_answer<F>("evaluate(labels,parent)", execution.runtime_modulus);
        if (execution.multiple) body << "}";
        body << "}\n";
    }
    if constexpr (std::is_same_v<F, Rational>) {
        if (execution.runtime_modulus)
            for (const auto& x : pool.values)
                if (denominator(x) != 1)
                    throw detail::Limit("実行時の法で使える整数係数の木表現が得られません");
    }
    pool.emit(out, execution.runtime_modulus);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

} // namespace naive2dp
