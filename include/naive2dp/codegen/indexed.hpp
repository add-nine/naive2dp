#pragma once

#include "../indexed.hpp"
#include "common.hpp"
#include "subset_sum.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<IndexedWordModel<F>>& r, const IndexedWordProblem<F>& p) {
    std::ostringstream out;
    out << detail::result_comment(r) << detail::scalar_cpp<F>();
    const auto& m = r.model->linear;
    detail::EmbeddedScalars<F> pool;
    std::ostringstream body;
    body << R"cpp(
using Poly = std::vector<V>;

// 生成関数を掛け合わせ、必要な次数 k までの係数を求める
template <class A, class B>
Poly mul(const A& a, const B& b, std::size_t k) {
    if (a.empty() || b.empty()) {
        return {};
    }
    Poly c(std::min(k + 1, a.size() + b.size() - 1), V(0));
    for (std::size_t i = 0; i < a.size() && i < c.size(); ++i) {
        for (std::size_t j = 0; j < b.size() && i + j < c.size(); ++j) {
            c[i + j] += a[i] * b[j];
        }
    }
    return c;
}

void add(Poly& a, const Poly& b) {
    a.resize(std::max(a.size(), b.size()), V(0));
    for (std::size_t i = 0; i < b.size(); ++i) {
        a[i] += b[i];
    }
}
)cpp";
    body << "V evaluate(std::string_view word,std::size_t k){\n// 各状態を、添字ごとの値を持つ生成関数として初期化する\nconst auto& C=embedded_values();auto "
            "copy=[](std::span<const V> p){return Poly(p.begin(),p.end());};std::array<Poly,"
         << m.dimension() << "> state={";
    for (const auto& q : m.initial) {
        body << "copy(" << pool.span(q.coefficients) << "),";
    }
    body << "};const std::array<std::span<const V>," << m.dimension() << "> final={";
    for (const auto& q : m.final) {
        body << pool.span(q.coefficients) << ',';
    }
    body << "};\n// 記号ごとの多項式行列を適用して状態を更新する\nfor(char c:word){std::array<Poly," << m.dimension()
         << "> next{};switch(static_cast<unsigned char>(c)){\n";
    for (std::size_t a = 0; a < m.alphabet.size(); ++a) {
        body << "case " << int(static_cast<unsigned char>(m.alphabet[a])) << ":\n";
        for (std::size_t i = 0; i < m.dimension(); ++i) {
            for (std::size_t j = 0; j < m.dimension(); ++j) {
                if (!m.transitions[a](i, j).zero()) {
                    body << "add(next[" << j << "],mul(state[" << i << "],"
                         << pool.span(m.transitions[a](i, j).coefficients);
                    body << ",k));\n";
                }
            }
        }
        body << "break;\n";
    }
    body << "default:throw std::invalid_argument(\"invalid symbol\");}state=std::move(next);}\n// 終端重みを掛け合わせ、次数 k の係数を取り出す\nPoly "
            "answer;for(std::size_t i=0;i<state.size();++i)add(answer,mul(state[i],final[i],k));return "
            "k<answer.size()?answer[k]:V(0);}\n}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) {
        body << p.custom_main;
    } else {
        body << "int main(){std::size_t N,K;std::string S;std::cin>>N>>K>>S;"
             << detail::print_answer<F>("evaluate(S,K)") << "}\n";
    }
    pool.emit(out);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

template <class F>
std::string emit_cpp(const LearnResult<IndexedNumericModel<F>>& r, const IndexedNumericProblem<F>& p) {
    std::ostringstream out;
    if (r && r.model->kernel == IndexedKernel::OnePlusShift) {
        out << detail::result_comment(r);
        if constexpr (detail::subset_ntt<F>) out << "#include <atcoder/convolution>\n";
        out << detail::scalar_cpp<F>() << detail::subset_sum_runtime<F>() << "}\nusing namespace naive2dp;\n";
        if (!p.custom_main.empty()) out << p.custom_main;
        else
            out << "int main(){std::size_t N,K;std::cin>>N>>K;std::vector<long long>A(N);"
                   "for(auto& x:A)std::cin>>x;"
                << detail::print_answer<F>("evaluate(A,K)") << "}\n";
        return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
    }
    auto mode = static_cast<int>(r.model->kernel);
    bool fast_product = false;
    if constexpr (detail::prime_scalar<F>) {
        if constexpr (F::modulus == 998244353) {
            fast_product = r.model->kernel == IndexedKernel::WeightedChoice;
        }
    }
    out << detail::result_comment(r);
    if (fast_product) out << "#include <atcoder/convolution>\n";
    out << detail::scalar_cpp<F>();
    if (fast_product) {
        out << R"cpp(
using Poly = std::vector<V>;
// ACL の畳込みで多項式を掛け、必要な次数まで残す
Poly convolution(const Poly& a,const Poly& b,std::size_t k) {
    if(a.empty()||b.empty())return {};
    if(a.size()+b.size()-1>(1U<<23))throw std::length_error("NTT root order exceeded");
    auto c=atcoder::convolution(a,b);
    c.resize(std::min(k+1,c.size()));
    return c;
}
// 各要素の (1 + w[i] z) を分割統治で掛け合わせる
V product(const std::vector<long long>& w,std::size_t k) {
    std::function<Poly(std::size_t,std::size_t)> go=[&](std::size_t l,std::size_t r)->Poly {
        if(l==r)return {V(1)};
        if(r-l==1)return k?Poly{V(1),V(w[l])}:Poly{V(1)};
        auto m=l+(r-l)/2;
        return convolution(go(l,m),go(m,r),k);
    };
    auto a=go(0,w.size());
    return k<a.size()?a[k]:V(0);
}
)cpp";
    }
    out << "V evaluate(const std::vector<long long>& w,std::size_t k){";
    if (fast_product) {
        out << "if(w.size()>128 && k>64)return product(w,k);";
    }
    if (mode == static_cast<int>(IndexedKernel::Shift)) {
        out << "// 添字のシフト量を合計し、目標の添字と一致するか調べる\nstd::size_t sum=0;for(auto x:w){if(x<0)throw std::invalid_argument(\"negative "
               "shift\");if(static_cast<unsigned long long>(x)>k-sum)return "
               "V(0);sum+=static_cast<std::size_t>(x);}return V(sum==k?1:0);";
    }
    out << "\n// dp[j] は生成関数の次数 j の係数を表す\nstd::vector<V> dp(k+1,V(0));dp[0]=V(1);for(auto x:w){if(x<0)throw "
           "std::invalid_argument(\"negative shift\");std::vector<V> next(k+1,V(0));";
    if (mode == static_cast<int>(IndexedKernel::Geometric)) {
        out << "\n// 累積和を使って、幅 x+1 の区間和を求める\nV sum(0);for(std::size_t i=0;i<=k;++i){sum+=dp[i];if(static_cast<unsigned long "
               "long>(x)<i)sum-=dp[i-static_cast<std::size_t>(x)-1];next[i]=sum;}";
    } else if (mode == static_cast<int>(IndexedKernel::WeightedChoice)) {
        out << "\n// 選ばない場合と、重み x を掛けて一つ選ぶ場合を足す\nfor(std::size_t i=0;i<=k;++i){next[i]+=dp[i];if(i<k)next[i+1]+=dp[i]*V(x);}";
    } else {
        out << "\n// 選択した要素の分だけ添字を x ずらす\nfor(std::size_t i=0;i<=k;++i){";
        if (mode == static_cast<int>(IndexedKernel::OnePlusShift)) {
            out << "next[i]+=dp[i];";
        }
        out << "if(static_cast<unsigned long long>(x)<=k-i)next[i+static_cast<std::size_t>(x)]+=dp[i];}";
    }
    out << "dp=std::move(next);}\n// 目標の添字に対応する係数を返す\nreturn dp[k];}\n}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) {
        out << p.custom_main;
    } else {
        out << "int main(){std::size_t N,K;std::cin>>N>>K;std::vector<long long>A(N);"
               "for(auto& x:A)std::cin>>x;"
            << detail::print_answer<F>("evaluate(A,K)") << "}\n";
    }
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

} // namespace naive2dp
