# naive2dp

**小さい入力を解く C++ の愚直解から DP を推定し、提出用の `solver.cpp` を生成します。** 入力の形式と制約、答えの型を宣言すれば、状態や遷移を指定せずに試せます。提出先では復元した DP だけを実行します。

[導入と使い方](docs/getting-started.md) ・ [入力の書き方](docs/input.md) ・ [適用例](docs/capabilities.md) ・ [コマンド一覧](cli/README.md)

手元で愚直解を実行し、あらかじめ実装した変換規則や線形代数の計算で状態と遷移を求めます。C++ は決められた書式で出力します。これらの処理に生成 AI は使いません。

通常の利用には `./n2dp` を使います。小入力での照合を通過しても、未検査の入力で誤答する可能性があります。公式例を登録し、生成された遷移と制約を確認してください。

ソースツリーには、問い合わせの選び方や状態の合成を調べる実験用の `./n2dp-lab` もあります。扱える入力と出力は限られます。通常版とは独立して動作し、どちらも作業ディレクトリの `solver.cpp` に出力します。[設計原則と実験手順](https://github.com/add-nine/naive2dp/blob/main/DESIGN.md) に出力先を分ける例を掲載しています。

## まず動かす

Python 3.11 以上、GCC 15、Boost、clang-format 23、CMake 3.20 以上を使う例です。macOS と Linux を対象にしています。

```sh
git clone --recurse-submodules https://github.com/add-nine/naive2dp.git
cd naive2dp
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-15
./n2dp doctor
./n2dp naive
printf '4\nAABB\n' | ./naive
./n2dp derive
```

同梱の [problem.cpp](problem.cpp) は、文字列から順番に `A` と `B` を選ぶ方法を二重ループで数えます。`AABB` に対する答えは `4` です。`derive` は小さい入力で愚直解を実行し、推定した規則が検査を通過すると、実行したディレクトリに `solver.cpp` を保存します。

```sh
g++-15 -std=c++23 -O2 -Ithird_party/ac-library solver.cpp -o solver
printf '4\nAABB\n' | ./solver
```

ビット全探索や DFS、順列列挙の一部では、愚直解の C++ を解析して、続きを決めるために必要な値を探します。[任意の依存パッケージ](docs/getting-started.md#準備)を導入すると、通常の `derive` でこの方法も試します。例えば複数の引数を更新する DFS で、[二つの合計の差だけを状態にする](docs/algorithms.md#二つの合計の差だけを状態にする例)ことがあります。[対応する全探索と変換例](docs/algorithms.md#全探索から状態を作る)を参照してください。

## 全探索を DP に変換する

例えば、整数列から隣り合う 2 個を同時に選ばず、和を最大にします。[この例の全文](examples/rolling/problem.cpp)は次のとおりです。

```cpp
/* n2dp
N
A[N]
1 <= N <= 200000
-10^9 <= A <= 10^9
*/
#include "input.hpp"

// 隣り合う 2 個を同時に選ばず、選んだ数の和を最大にする。空集合も許す。
long long naive(const Input& x) {
    auto dfs = [&](auto&& self, int i, bool used) -> long long {
        if (i == x.N) return 0;
        long long skip = self(self, i + 1, false);
        if (used) return skip;
        return max(skip, x.A[i] + self(self, i + 1, true));
    };
    return dfs(dfs, 0, false);
}
```

```sh
cd examples/rolling
../../n2dp test
../../n2dp derive
../../n2dp explain
cd ../..
```

サンプルでは `N = 5` で、数列は `6 10 7 -1 4` です。6、7、4 を選ぶと答えは 17 です。再帰では要素を選ぶかどうかを毎回試します。生成コードは `i` が必ず 1 増えることを利用して末尾から計算します。各位置で必要なのは直前の要素を選んだ場合と選ばなかった場合の 2 通りです。時間は O(N)、入力を除く追加メモリは O(1) です。

[ナップサックの例](examples/knapsack/problem.cpp)では `N W` と N 組の重さ・価値を読み、全部分集合を調べる再帰を書きます。`cd examples/knapsack` で同じ手順を試すと、重さを添字にした DP を生成します。サンプルの容量は 7、最大価値は 12 です。

## 自分の問題で使う

リポジトリのルートで試すなら `problem.cpp` を直接編集します。問題ごとに作業場所を分けるには、空のディレクトリで `n2dp init` を実行します。

```sh
mkdir -p build/first
cd build/first
../../n2dp init
```

`problem.cpp` で入力の形式と制約、出力の型、愚直解を指定します。たとえば、次のように書きます。

```cpp
/* n2dp
N
S: string[N]

1 <= N <= 200000
S in "AB"
@output mod 1000000007
*/
#include "input.hpp"

Answer naive(const Input& x) {
    long long ans = 0;
    for (int i = 0; i < x.N; ++i)
        for (int j = i + 1; j < x.N; ++j)
            if (x.S[i] == 'A' && x.S[j] == 'B') ++ans;
    return ans % 1000000007;
}
```

`input.hpp` は入力宣言から自動生成されます。状態や遷移、`main`、入出力処理を書く必要はありません。`1 <= K <= N` や `1 <= l <= r <= N` のような[変数を使った不等式](docs/input.md#変数を使った不等式)も指定できます。

剰余を返す場合、`@output mod 998244353` なら `mint`、`@output vector[N] mod=998244353` なら `vector<mint>` をそのまま返せます。[固定法の modint を使う例](docs/input.md#modint-をそのまま返す)も参照してください。

愚直解に渡す入力の範囲は実行時間を測って選びます。愚直解に固定長の配列などがあれば [`@small` で範囲を指定](docs/input.md#小入力の範囲と失敗時の確認)できます。

以下は `build/first` で使うコマンドです。

| 目的 | コマンド |
|---|---|
| エディタ用の `input.hpp` を更新する | `../../n2dp sync` |
| 手動で入力を試す `./naive` を作る | `../../n2dp naive` |
| 愚直解を `samples/*.in` と対応する `.out` で検査する | `../../n2dp test` |
| DP を導出して提出コードを生成する | `../../n2dp derive` |
| GCC の解析結果や途中の値も使って探索する | `../../n2dp derive --analyze` |
| 別の入力で追加検査する | `../../n2dp stress` |
| 採用した実行方法や反例を確認する | `../../n2dp explain` |

## どんな問題を扱えるか

文字列、部分集合、順列、区間更新、木、数列などが対象です。[ナップサックの例](examples/knapsack/problem.cpp)では、部分集合の全探索から重さごとに最大価値を求める DP を推定します。[区間更新の例](examples/range-updates/problem.cpp) では、要素を直接更新する関数から、AC Library の遅延セグメント木を使う提出コードを生成できます。

複数の列を受け取る問題では、[答えを独立した部分に分ける方法](docs/algorithms.md#答えを独立した部分に分ける)も試します。部分ごとの答えや分け方の指定は不要です。[導出の流れ](docs/algorithms.md#dp-を導出するしくみ)と採用条件も参照してください。

`derive` は対応する形の再帰ラムダを自動で解析します。探索を広げるときは `derive --analyze` も試せます。[完全順列の例](examples/derangements/problem.cpp)では、選んだ順番を `vector<int>` に記録しているだけの愚直解から、使用済みの集合を状態とする O(N 2^N) の DP を生成します。[対応する再帰の書き方](cli/README.md#再帰の続きを調べる)も参照してください。

| 愚直解の特徴 | 試す変換 |
|---|---|
| 位置と残り回数を渡す再帰 | 隣り合う層だけを保持する DP |
| 同じキーの行や辺を毎回探す | キー別の和や隣接リスト |
| 連続する範囲の答えを足す | 累積和、除外区間の引き算 |
| 書き換えた文字列や格子を読む | 後で参照する範囲を状態に追加 |
| 木の辺の選択や区間の消去を全列挙する | 部分木や区間を独立に計算して併合 |

[入力宣言の早見表](docs/input.md#入力宣言の早見表)で表現できる問題にも、規則を発見できないものがあります。[解析の条件と限界](docs/algorithms.md#再帰からの状態の抽出)を確認してください。

## AtCoder で使う前に

naive2dp の開発には生成 AI を利用しています。開催中の ABC・ARC・AGC での利用を検討する場合は、[AtCoder の公式ルール](https://info.atcoder.jp/entry/llm-rules-ja)と[利用前の確認事項](cli/contest.md)を読んでください。DP の導出ツールについて個別の許可を得ているわけではありません。

使う版のコードと公開日時を大会開始前に第三者が Web で確認できるようにし、提出コードには参照 URL を残してください。`solver.cpp` には生成元の URL、計算方法、導出に用いたソースが入ります。使用した版を特定できるときは、そのコミットのソースへのリンクも入ります。手元の変更や自分で追加したコードの出典は別途確認してください。

## 提出前の確認

**検証通過は試した入力での一致を示します。未知の入力で誤答する可能性があります。** `derive` に失敗しても、以前の `solver.cpp` が残ります。提出前に `n2dp explain` で今回の結果か確認してください。

- [検証の限界と反例の調べ方](docs/limitations.md)
- [手元の版と提出コードを照合する方法](cli/README.md#提出前の確認)

## ライセンス

naive2dp 本体、ドキュメント、雛形の `problem.cpp`、生成コード中の本ライブラリ由来のテンプレート部分は、[CC0 1.0 Universal](LICENSE) で公開します。

外部ライブラリには、各ライブラリのライセンスが適用されます。利用者が与える愚直コード・補助関数・独自の `main` は、その権利者の条件に従います。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

## 謝辞と参考資料

愚直解から DP を推定する着想と、その適用範囲の拡張は、えこってさんの[自動 DP の研究・技術メモ](https://scrapbox.io/ecotteaCP/自動_DP)を参考にしています。有限文字集合での推定手法の正当性については、maspy さんの[解説と証明](https://maspypy.com/ecottea_dp_estimate_method)を参考にしています。

DP の復元には次の研究も参考にしています。

- [補助状態と結合関数を分解して合成する AutoLifter](https://doi.org/10.1145/3648440)
- [体上の重み付きオートマトンの復元](https://www.cs.ox.ac.uk/people/james.worrell/MA-learning.pdf)
- [整数係数表現への変換](https://arxiv.org/abs/2310.14725)
- [記号的な重み付きオートマトン](https://proceedings.mlr.press/v153/suzuki21a.html)
- [木オートマトンの復元](https://www.jmlr.org/papers/v16/marusic15a.html)
- [max-plus の閉包検査](https://arxiv.org/abs/2407.09775)
