// Included only when compiling a modular oracle. The public Answer type stays integral.
namespace n2dp_oracle {

template <class T>
concept ModInt = requires(const T& x) {
    { T::mod() } -> std::integral;
    { x.val() } -> std::integral;
};

template <int Mod, class T>
    requires(!ModInt<T>)
T normalize(T value) {
    return value;
}

template <int Mod, ModInt T>
long long normalize(const T& value) {
    static_assert(T::mod() == Mod, "naive: mod() must be constant and match the @output modulus");
    return value.val();
}

template <int Mod, ModInt T>
std::vector<long long> normalize(const std::vector<T>& values) {
    std::vector<long long> result;
    result.reserve(values.size());
    for (const auto& x : values) result.push_back(normalize<Mod>(x));
    return result;
}

} // namespace n2dp_oracle
