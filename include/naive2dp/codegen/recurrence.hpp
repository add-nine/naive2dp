#pragma once

#include "../recurrence.hpp"
#include "common.hpp"

namespace naive2dp {

template <class F>
std::string emit_cpp(const LearnResult<RecurrenceModel<F>>& r, const SequenceProblem<F>& p) {
    std::ostringstream out;
    out << detail::result_comment(r) << detail::scalar_cpp<F>();
    const auto& m = *r.model;
    auto order = m.initial.size();
    detail::EmbeddedScalars<F> pool;
    std::ostringstream body;
    body << (detail::constexpr_scalar<F>() ? "constexpr " : "") << "V evaluate(std::size_t index){if(index>"
         << p.max_index
         << "ULL)throw std::out_of_range(\"sequence domain\");const auto& C=embedded_values();";
    if (!order) {
        body << "return V(0);";
    } else {
        body << "\n// 漸化式を適用するための初期値を読み込む\nstd::array<V," << order << "> values={";
        for (const auto& v : m.initial) {
            body << pool(v) << ',';
        }
        body << '}';
        body << ";if(index<values.size())return values[index];\n";
        if (m.constant()) {
            std::vector<F> relation;
            for (std::size_t j = 0; j < order; ++j) {
                relation.push_back(-m.coefficients[j][0] / m.coefficients[order][0]);
            }
            body << "\n// 積を漸化式の特性多項式で還元し、必要な次数だけ保持する\nconst auto relation=" << pool.span(relation);
            body << ";auto multiply=[&](const auto&a,const auto&b){std::array<V," << 2 * order - 1
                 << ">c{};for(std::size_t i=0;i<" << order << ";++i)for(std::size_t j=0;j<" << order
                 << ";++j)c[i+j]+=a[i]*b[j];for(std::size_t k=" << 2 * order - 1 << ";k-->" << order
                 << ";)for(std::size_t j=0;j<" << order << ";++j)c[k-" << order
                 << "+j]+=c[k]*relation[j];std::array<V," << order
                 << ">result{};std::copy_n(c.begin(),result.size(),result.begin());return "
                    "result;};std::array<V,"
                 << order << ">a{},b{};a[0]=V(1);";
            if (order == 1) {
                body << "b[0]=relation[0];";
            } else {
                body << "b[1]=V(1);";
            }
            body << "\n// 二分累乗で目標の添字に対応する初期値の線形結合を求める\nfor(;index;index>>=1,b=multiply(b,b))if(index&1)a=multiply(a,b);V "
                    "answer(0);for(std::size_t i=0;i<a.size();++i)answer+=a[i]*values[i];return answer;";
        } else {
            body << "\n// 添字に依存する漸化式の係数を、多項式として評価する\nconst std::array<std::span<const V>," << m.coefficients.size() << "> polynomials={";
            for (const auto& q : m.coefficients) {
                body << pool.span(q.coefficients);
                body << ',';
            }
            body << "};auto coefficient=[&](std::size_t j,V x){V value(0);for(std::size_t "
                    "k=polynomials[j].size();k-->0;)value=value*x+polynomials[j][k];return "
                    "value;};\n// 漸化式を順に適用する。先頭係数が零なら保存済みの境界値を使う\nfor(std::size_t n=0;n<=index-"
                 << order << ";++n){V x(static_cast<long long>(n)),lead=coefficient(" << order
                 << ",x),value(0);if(lead==V(0)){switch(n+" << order << "){";
            for (const auto& [index, value] : m.singular_values) {
                body << "case " << index << ":value=" << pool(value) << ";break;";
            }
            body << "default:throw std::domain_error(\"unresolved singularity\");}}else{for(std::size_t "
                    "j=0;j<values.size();++j)value-=coefficient(j,x)*values[j];value/"
                    "=lead;}std::move(values.begin()+1,values.end(),values.begin());values.back()=value;}"
                    "return values.back();";
        }
    }
    body << "}\n}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) {
        body << p.custom_main;
    } else {
        body << "int main(){std::size_t N;std::cin>>N;"
             << detail::print_answer<F>("evaluate(N)") << "}\n";
    }
    pool.emit(out);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

template <class F>
std::string emit_cpp(const LearnResult<MultiRecurrenceModel<F>>& r, const MultiSequenceProblem<F>& p) {
    std::ostringstream out;
    out << detail::result_comment(r) << detail::scalar_cpp<F>();
    const auto& m = *r.model;
    detail::EmbeddedScalars<F> pool;
    std::ostringstream body;
    body << "// 各軸の漸化式の次数と、既知の境界値を保存する\ninline constexpr std::array<std::size_t," << m.axes.size() << "> orders={";
    for (const auto& a : m.axes) {
        body << a.order << ',';
    }
    body << "};\nusing Boundary=std::pair<std::array<std::size_t," << m.axes.size() << ">,std::size_t>;\n";
    auto boundaries = [&](std::string_view name, const auto& values) {
        body << "inline constexpr std::array<Boundary," << values.size() << "> " << name << "={{";
        for (const auto& [point, value] : values) {
            body << "{{";
            for (auto x : point) {
                body << x << ',';
            }
            body << "}," << pool.index(value) << "},";
        }
        body << "}};\n";
    };
    boundaries("initial", m.initial);
    boundaries("singular", m.singular_values);
    body << "V evaluate(std::vector<std::size_t> point){if(point.size()!=" << m.axes.size()
         << ")throw std::invalid_argument(\"index arity\");const auto& C=embedded_values();auto "
            "boundary=[&](const auto& table,const auto& point)->const V*{auto it="
            "std::lower_bound(table.begin(),table.end(),point,[](const auto& entry,const auto& key){"
            "return "
            "std::lexicographical_compare(entry.first.begin(),entry.first.end(),key.begin(),key.end());});"
            "if(it!=table.end()&&std::equal(it->first.begin(),it->first.end(),point.begin(),point.end()))"
            "return &C[it->second];"
            "return nullptr;};auto "
            "coefficient=[&](std::size_t axis,std::size_t j,const std::vector<std::size_t>& n){V "
            "value(0);switch(axis){";
    for (std::size_t axis = 0; axis < m.axes.size(); ++axis) {
        body << "case " << axis << ":switch(j){";
        const auto& a = m.axes[axis];
        for (std::size_t j = 0; j <= a.order; ++j) {
            body << "case " << j << ":";
            for (std::size_t k = 0; k < a.powers.size(); ++k) {
                if (a.coefficients[j][k] != F(0)) {
                    body << "{V v=" << pool(a.coefficients[j][k]) << ';';
                    for (std::size_t q = 0; q < a.powers[k].size(); ++q) {
                        for (std::size_t e = 0; e < a.powers[k][q]; ++e) {
                            body << "v*=V(static_cast<long long>(n[" << q << "]));";
                        }
                    }
                    body << "value+=v;}";
                }
            }
            body << "break;";
        }
        body << "}break;";
    }
    body << "}return value;};\n// 宣言した軸順に境界を延長し、目標の添字の値を求める\nstd::function<V(int)>extend=[&](int axis)->V{if(axis<0){auto value="
            "boundary(initial,point);if(!value)throw std::out_of_range(\"missing boundary\");return *value;}"
            "auto target=point[axis],order=orders[axis];if(target<order)return "
            "extend(axis-1);std::vector<V>values;for(std::size_t "
            "j=0;j<order;++j){point[axis]=j;values.push_back(extend(axis-1));}for(std::size_t "
            "n=0;n<=target-order;++n){point[axis]=n;V "
            "lead=coefficient(axis,order,point),value(0);if(lead==V(0)){auto key=point;key[axis]+=order;auto "
            "value_at=boundary(singular,key);if(!value_at)throw "
            "std::domain_error(\"singularity\");value=*value_at;}else{for(std::size_t "
            "j=0;j<order;++j)value-=coefficient(axis,j,point)*values[j];value/"
            "=lead;}std::move(values.begin()+1,values.end(),values.begin());values.back()=value;}point[axis]="
            "target;return values.back();};return extend("
         << m.axes.size() - 1 << ");}\n}\nusing namespace naive2dp;\n";
    if (!p.custom_main.empty()) {
        body << p.custom_main;
    } else {
        body << "int main(){std::vector<std::size_t>P(" << m.axes.size()
             << ");for(auto& x:P)std::cin>>x;"
             << detail::print_answer<F>("evaluate(P)") << "}\n";
    }
    pool.emit(out);
    out << body.str();
    return detail::format_cpp(out.str(), p.custom_main, detail::provenance_comment(r));
}

} // namespace naive2dp
