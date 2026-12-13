// 各行動の費用と分岐の重みは非負整数。行動がない状態で終了する。
template <class S>
struct Action {
    long long cost;
    vector<pair<long long, S>> outcomes;
};
