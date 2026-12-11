#pragma once

#include <string>

namespace naive2dp::detail {

inline std::string word_runtime(bool literal, bool repeats, bool ranges) {
    std::string code = R"cpp(
template <class A, class B>
CONSTEXPR V dot(const A& a, const B& b) {
    V result(0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        result += a[i] * b[i];
    }
    return result;
}

struct Edge {
    std::size_t from, to;
    V value;
};

template <class T>
struct CoefEdge {
    std::size_t from, to;
    T value;
};

template <std::size_t D, std::size_t A, std::size_t E>
struct WordModel {
    std::string_view alphabet;
    std::array<V, D> initial, final;
    std::array<std::size_t, A + 1> offsets;
    std::array<Edge, E> edges;

    template <class P, class M, class Q>
    CONSTEXPR WordModel(std::string_view alphabet, const P& p, const M& a, const Q& q)
        : alphabet(alphabet), initial{}, final{}, offsets{}, edges{} {
        // 埋め込んだ初期状態と終端重みを数値型に変換
        for (std::size_t i=0;i<D;++i) { initial[i]=to_value(p[i]); final[i]=to_value(q[i]); }
        // 遷移行列の零でない要素を、記号ごとに辺の列にまとめる
        std::size_t e=0;
        for (std::size_t c=0;c<A;++c) {
            for (std::size_t i=0;i<D;++i) for (std::size_t j=0;j<D;++j) {
                V value=to_value(a[c][i][j]);
                if(value!=V(0)) edges[e++]={i,j,value};
            }
            offsets[c+1]=e;
        }
    }

    template <class T, class P, class Q>
    CONSTEXPR WordModel(std::string_view alphabet, const P& p, const std::array<CoefEdge<T>,E>& a, const Q& q, const std::array<std::size_t,A+1>& offsets)
        : alphabet(alphabet), initial{}, final{}, offsets(offsets), edges{} {
        // 疎な形式で保存した状態と遷移係数を数値型に変換する
        for(std::size_t i=0;i<D;++i) {initial[i]=to_value(p[i]);final[i]=to_value(q[i]);}
        for(std::size_t i=0;i<E;++i) edges[i]={a[i].from,a[i].to,to_value(a[i].value)};
    }

    constexpr std::size_t symbol(char c) const {
        return alphabet.find(c);
    }

)cpp";
    if (ranges) code += R"cpp(
    Matrix<V> matrix(char c) const {
        // 指定した記号の遷移を区間積に使う行列に戻す
        Matrix<V> a(D, D);
        auto k = symbol(c);
        for (auto e = offsets[k]; e < offsets[k + 1]; ++e) {
            const auto& [i, j, value] = edges[e];
            a(i, j) = value;
        }
        return a;
    }

)cpp";
    code += R"cpp(
    CONSTEXPR V evaluate(std::string_view word) const {
        // 空文字列に対応する状態から計算を始める
        auto dp = initial;
        // 記号を一つ読むたびに、零でない遷移だけを使って状態を更新する
        for (char c : word) {
            std::array<V, D> next{};
            auto k = symbol(c);
            for (auto e = offsets[k]; e < offsets[k + 1]; ++e) {
                const auto& [i, j, value] = edges[e];
                next[j] += dp[i] * value;
            }
            dp = std::move(next);
        }
        // 最後の状態と終端重みの内積を答えにする
        return dot(dp, final);
    }

)cpp";
    if (repeats) code += R"cpp(
    V repeat(std::string_view word, std::uint64_t count) const {
        // 零でない遷移を使って一つのブロックの積を作る
        if (!count) return dot(initial, final);
        auto a = Matrix<V>::identity(D);
        for (char c : word) {
            Matrix<V> next(D, D);
            auto k = symbol(c);
            for (auto e = offsets[k]; e < offsets[k + 1]; ++e) {
                const auto& [i, j, value] = edges[e];
                for (std::size_t p = 0; p < D; ++p) next(p, j) += a(p, i) * value;
            }
            a = std::move(next);
        }
        // 一つのブロックの積を二分累乗する
        std::vector<V> dp(initial.begin(), initial.end());
        while (count) {
            if (count & 1) dp = apply_vector(dp, a);
            count >>= 1;
            if (count) a *= a;
        }
        return dot(dp, final);
    }
)cpp";
    code += "};\n";
    if (ranges) code += R"cpp(
using Product = std::optional<Matrix<V>>;
Product matrix_product(const Product& a, const Product& b) {
    if(!a)return b;
    if(!b)return a;
    return *a * *b;
}
Product matrix_identity(){return {};}

template <class M>
class RangeProduct {
    M model;
    std::size_t length;
    atcoder::segtree<Product, matrix_product, matrix_identity> tree;

    static std::vector<Product> build(const M& model,std::string_view word) {
        if(word.size()>std::numeric_limits<int>::max())throw std::length_error("too many elements");
        std::vector<Product> a;
        a.reserve(word.size());
        for(char c:word)a.emplace_back(model.matrix(c));
        return a;
    }

  public:
    RangeProduct(const M& model,std::string_view word):model(model),length(word.size()),tree(build(model,word)){}

    void set(std::size_t i,char c) {
        // 一文字の遷移を差し替え、区間の積を更新する
        if(i>=length)throw std::out_of_range("update index");
        tree.set(static_cast<int>(i),model.matrix(c));
    }

    Matrix<V> product(std::size_t l,std::size_t r)const {
        // 半開区間 [l, r) の遷移を、文字列の左から右の順に合成する
        if(l>r||r>length)throw std::out_of_range("query range");
        auto a=tree.prod(static_cast<int>(l),static_cast<int>(r));
        return a?*a:Matrix<V>::identity(model.initial.size());
    }

    V evaluate(std::size_t l,std::size_t r)const {
        return dot(apply_vector(model.initial,product(l,r)),model.final);
    }

    V evaluate() const {
        // 全体の答えには根に保持した積を使う
        auto a = tree.all_prod();
        return a ? dot(apply_vector(model.initial, *a), model.final) : dot(model.initial, model.final);
    }
};

)cpp";
    for (std::size_t pos = 0; (pos = code.find("CONSTEXPR ", pos)) != std::string::npos;) {
        code.replace(pos, 10, literal ? "constexpr " : "");
    }
    return code;
}

} // namespace naive2dp::detail
