"""Lower the discovered equations independently of problem and field names."""

import json

from .model import Linear, Recurrence


def entries(items):
    return ", ".join("{" + ", ".join(map(str, row)) + "}" for row in items)


def linear_cpp(model, word, index):
    alphabet = "".join(model.initial)
    initial = [(a, *row) for a, c in enumerate(alphabet) for row in model.initial[c]]
    edges = [(a, *row) for a, c in enumerate(alphabet) for row in model.edges[c]]
    k = f"x.{index}" if index else "0"
    return f"""
using mint = atcoder::static_modint<{model.modulus}>;
Answer evaluate(const Input& x) {{
    const auto& word = x.{word};
    const int width = {k} + 1;
    constexpr string_view alphabet = {json.dumps(alphabet)};
    // 各状態は、末尾に決まった文字列を補ったときの答えを表す。
    struct Start {{ int letter, state, offset, value; }};
    struct Edge {{ int letter, from, to, shift, weight; }};
    static constexpr array<Start, {len(initial)}> start = {{{{{entries(initial)}}}}};
    static constexpr array<Edge, {len(edges)}> edges = {{{{{entries(edges)}}}}};
    vector<mint> row(width * {len(model.suffixes)}), next(row.size());
    // 先頭の一文字で初期化する。
    for (auto [a, j, d, v] : start)
        if (alphabet[a] == word[0] && d < width) row[j * width + d] = v;
    for (int pos = 1; pos < ssize(word); ++pos) {{
        fill(next.begin(), next.end(), mint(0));
        // 文字に対応する遷移だけを使い、添字をずらして寄与を加える。
        for (auto [a, i, j, d, v] : edges) {{
            if (alphabet[a] != word[pos]) continue;
            for (int k = d; k < width; ++k)
                next[j * width + k] += row[i * width + k - d] * v;
        }}
        row.swap(next);
    }}
    // 空の接尾辞に対応する座標を読む。
    return row[width - 1].val();
}}
"""


def recurrence_cpp(m, *, recursive):
    # Both implementations use the complete argument tuple. A table is local to one input.
    args = "".join(f", bool n2_b{i}" for i in range(len(m.parameters)))
    bits = "".join(f" + (int(n2_b{i}) << {i})" for i in range(len(m.parameters)))
    unpack = "".join(f", bool((n2_key >> {i}) & 1)" for i in range(len(m.parameters)))
    init = sum((v in {"1", "true"}) << i for i, v in enumerate(m.initial))
    head = f"""
Answer evaluate(const Input& {m.argument}) {{
    {m.definition}
    // 位置と全ての状態引数をキーにする。
    using n2_value = {m.result};
    constexpr int n2_states = {m.states};
    vector<optional<n2_value>> n2_table(({m.argument}.{m.length} + 1) * n2_states);
"""
    if recursive:
        start = "".join(", " + v for v in m.initial)
        return (
            head
            + f"""
        auto n2_visit = [&](auto&& n2_self, int n2_i{args}) -> n2_value {{
            int n2_key = n2_i * n2_states{bits};
            auto& n2_slot = n2_table[n2_key];
            if (!n2_slot) n2_slot = {m.name}(n2_self, n2_i{unpack});
            return *n2_slot;
        }};
        return n2_visit(n2_visit, 0{start});
    }}
"""
        )
    return (
        head
        + f"""
    // まだ値のない子を先に計算する。到達しない状態の式は評価しない。
    auto n2_read = [&](auto&&, int n2_i{args}) -> n2_value {{
        int n2_key = n2_i * n2_states{bits};
        if (!n2_table[n2_key]) throw n2_key;
        return *n2_table[n2_key];
    }};
    vector<int> n2_pending = {{{init}}};
    while (!n2_pending.empty()) {{
        int n2_key = n2_pending.back();
        try {{
            n2_table[n2_key] = {m.name}(n2_read, n2_key / n2_states{unpack});
            n2_pending.pop_back();
        }} catch (int n2_child) {{
            n2_pending.push_back(n2_child);
        }}
    }}
    return *n2_table[{init}];
}}
"""
    )


def emit(model, word=None, index=None):
    if isinstance(model, Linear):
        return linear_cpp(model, word, index)
    if isinstance(model, Recurrence):
        return recurrence_cpp(model, recursive=False)
    raise TypeError("no representation")
