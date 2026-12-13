# naive2dp

**小さい入力を解く C++ の愚直解から DP を推定し、提出用の `solver.cpp` を生成します。** 入力の形式と制約、答えの型を宣言すれば、状態や遷移を指定せずに試せます。生成したプログラムは提出先で学習しません。

[導入と使い方](docs/getting-started.md) ・ [入力の書き方](docs/input.md) ・ [適用例](docs/capabilities.md) ・ [コマンド一覧](cli/README.md)

## まず動かす

Python 3.11 以上、GCC 15、Boost、clang-format 23、CMake 3.20 以上を使う例です。macOS と Linux を対象にしています。

```sh
git clone --recurse-submodules https://github.com/add-nine/naive2dp.git
cd naive2dp
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-15
./n2dp doctor
./n2dp naive
printf '4\nAABB\n' | ./naive
./n2dp learn
```

同梱の [problem.cpp](problem.cpp) は、文字列から順番に `A` と `B` を選ぶ方法を二重ループで数えます。`AABB` に対する答えは `4` です。`learn` は小さい入力で愚直解を実行し、推定した規則が検査を通過すると、実行したディレクトリに `solver.cpp` を保存します。

```sh
g++-15 -std=c++23 -O2 -Ithird_party/ac-library solver.cpp -o solver
printf '4\nAABB\n' | ./solver
```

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

`input.hpp` は入力宣言から自動生成されます。状態や遷移、`main`、入出力処理を書く必要はありません。学習範囲は実行時間を測って選びます。愚直解に固定長の配列などがあれば [`@small` で範囲を指定](docs/input.md#小入力の範囲と失敗時の確認)できます。

以下は `build/first` で使うコマンドです。

| 目的 | コマンド |
|---|---|
| エディタ用の `input.hpp` を更新する | `../../n2dp sync` |
| 手動で入力を試す `./naive` を作る | `../../n2dp naive` |
| 愚直解を `samples/*.in` と対応する `.out` で検査する | `../../n2dp test` |
| 学習して提出コードを生成する | `../../n2dp learn` |
| 再帰呼び出しも解析する | `../../n2dp learn --analyze` |
| 別の入力で追加検査する | `../../n2dp stress` |
| 採用した実行方法や反例を確認する | `../../n2dp explain` |

## どんな問題を扱えるか

文字列、部分集合、順列、区間更新、木、数列などが対象です。[ナップサックの例](examples/knapsack/problem.cpp)では、部分集合の全探索から重さごとに最大価値を求める DP を推定します。[区間更新の例](examples/range-updates/problem.cpp) では、要素を直接更新する関数から、AC Library の遅延セグメント木を使う提出コードを生成できます。[学習のしくみ](docs/algorithms.md)も参照してください。

## 提出前の確認

**検証通過は試した入力での一致を示します。未知の入力で誤答する可能性があります。** 学習に失敗しても、以前の `solver.cpp` が残ります。提出前に `n2dp explain` で今回の結果か確認してください。

- [検証の限界と反例の調べ方](docs/limitations.md)
- [大会での利用を確認するための仕様](cli/contest.md)。参加する大会の規則を確認してください。生成コードには愚直解がコメントとして含まれます。

## ライセンス

naive2dp 本体、ドキュメント、雛形の `problem.cpp`、生成コード中の本ライブラリ由来のテンプレート部分は、[CC0 1.0 Universal](LICENSE) で公開します。

外部ライブラリには、各ライブラリのライセンスが適用されます。利用者が与える愚直コード・補助関数・独自の `main` は、その権利者の条件に従います。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

## 謝辞と参考資料

愚直解から DP を推定する着想と、その適用範囲の拡張は、えこってさんの[自動 DP の研究・技術メモ](https://scrapbox.io/ecotteaCP/自動_DP)を参考にしています。有限文字集合での推定手法の正当性については、maspy さんの[解説と証明](https://maspypy.com/ecottea_dp_estimate_method)を参考にしています。

各学習器の設計では、以下の手法も参照しています。

- [補助状態と結合関数を分解して合成する AutoLifter](https://doi.org/10.1145/3648440)
- [体上の重み付きオートマトンの厳密学習](https://www.cs.ox.ac.uk/people/james.worrell/MA-learning.pdf)
- [整数係数表現への変換](https://arxiv.org/abs/2310.14725)
- [記号的な重み付きオートマトン](https://proceedings.mlr.press/v153/suzuki21a.html)
- [木オートマトンの学習](https://www.jmlr.org/papers/v16/marusic15a.html)
- [max-plus の閉包検査](https://arxiv.org/abs/2407.09775)
