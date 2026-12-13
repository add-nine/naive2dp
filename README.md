# naive2dp

**小さい入力を解く C++ の愚直解から DP を推定し、提出用の `solver.cpp` を生成します。** 入力の形式と制約、答えの型を宣言すれば、状態や遷移を指定せずに試せます。生成したプログラムは提出先で学習しません。

[インストール](docs/getting-started.md) ・ [入力の書き方](docs/input.md) ・ [適用例](docs/capabilities.md) ・ [コマンド一覧](cli/README.md) ・ [C++ API](docs/cpp-api.md)

## ナップサックを試す

Python 3.11 以上、GCC 15、Boost、clang-format 23、CMake 3.20 以上を使う例です。macOS と Linux に対応しています。

```sh
git clone --recurse-submodules https://github.com/add-nine/naive2dp.git
cd naive2dp
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-15
./n2dp doctor
cp -R examples/knapsack build/first
cd build/first
../../n2dp test
../../n2dp learn
```

[この例の problem.cpp](examples/knapsack/problem.cpp) では全ての部分集合を列挙します。`test` はサンプルの答えが 12 になるかを確認します。`learn` は重さごとに最大価値を求める方法を推定し、検証に通ると `build/first/solver.cpp` に保存します。

## 自分の問題で使う

空の作業ディレクトリで `n2dp init` を実行し、作成された `problem.cpp` を編集します。例えばナップサックの入力宣言は次のようになります。

```cpp
/* n2dp
N W
items[N]: (w v:int64)
1 <= N <= 100
1 <= W,w <= 10^5
0 <= v <= 10^9
@output int64
*/
```

続けて `#include "input.hpp"` と `Answer naive(const Input& x)` を書きます。`input.hpp` は自動生成されます。学習範囲は実行時間を測って選びます。配列長などに実装上の制限があれば [`@small` で制限](docs/input.md#小入力の範囲と失敗時の確認)できます。

| 目的 | コマンド |
|---|---|
| 愚直解を `samples/*.in` と対応する `.out` で検査する | `n2dp test` |
| 学習して提出コードを生成する | `n2dp learn` |
| 再帰呼び出しの情報も使う | `n2dp learn --analyze` |
| 別の入力で追加検査する | `n2dp stress` |
| 採用した実行方法や反例を確認する | `n2dp explain` |

## どんな問題を扱えるか

文字列、部分集合、順列、区間更新、木、数列などが対象です。例えば [区間更新の例](examples/range-updates/problem.cpp) では、要素を直接更新する関数から、AC Library の遅延セグメント木を使う提出コードを生成できます。[学習のしくみ](docs/algorithms.md)も参照してください。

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
