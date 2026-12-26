# はじめての naive2dp

大会で使う場合は、先に[利用前の確認事項](../cli/contest.md)を確認してください。

## 準備

Python 3.11 以降が必要です。macOS と Linux の x86-64、AArch64 を対象にしています。macOS では `sandbox-exec`、Linux では seccomp を使用します。コンパイラには `<bits/stdc++.h>` と C++23 の `std::println` が使える GCC を推奨します。

GCC 15、Boost のヘッダ、clang-format 23、Git、CMake 3.20 以上を用意します。コンパイラ名が異なる場合は `g++-15` を置き換えてください。コンパイラとフォーマッタは環境変数 `CXX` と `CLANG_FORMAT`、CMake で設定した値、PATH の順に探します。

```sh
git clone --recurse-submodules https://github.com/add-nine/naive2dp.git
cd naive2dp
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-15
./n2dp doctor
```

`doctor` は C++23 のヘッダ、Boost、AC Library を使うプログラムがコンパイルできるか、フォーマッタが設定を読めるかを確認します。すでに取得済みのリポジトリで AC Library がない場合は `git submodule update --init third_party/ac-library` を実行してください。

標準の入力記法は Python の標準ライブラリで処理できます。インデント形式の YAML には PyYAML、遷移コストの推定と状態をまとめる条件の検査には Z3 を追加します。ビット全探索・DFS・順列列挙を構文から読み取るには、さらに Tree-sitter と C++ の文法を使います。

```sh
python3 -m venv build/cli-env
build/cli-env/bin/python -m pip install PyYAML z3-solver tree-sitter tree-sitter-cpp
./n2dp doctor
```

他の仮想環境を有効化していないとき、`n2dp` はこの環境を自動で使います。`doctor` の「全探索の構文解析」は C++ の構文解析器を起動できるかを示します。解析器を導入していない環境でも、愚直解の実行結果から規則を探せます。

## 同梱の愚直解で動作を確認する

リポジトリのルートには [problem.cpp](../problem.cpp) が用意されています。入力は文字数 N と長さ N の文字列 S です。`A` を選び、その後ろから `B` を選ぶ方法を数えます。

```sh
./n2dp naive
printf '4\nAABB\n' | ./naive
./n2dp derive
./n2dp explain
```

`./naive` を実行してサンプルを貼り付けることもできます。上の入力なら `4` と表示されます。ファイルを編集したら、再度 `./n2dp naive` を実行してビルドし直します。手動で実行する愚直解には `derive` の実行制限がかからないので、小さな入力を使ってください。

## 任意のディレクトリから使う

インストールすると、リポジトリまでの相対パスを指定せずに `n2dp` を実行できます。

```sh
cmake --install build --prefix "$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
```

インストール先には CLI と導出に使うヘッダ、雛形、説明書が入ります。コンパイラ、Boost、clang-format は設定した環境のものを利用します。Python の追加パッケージが必要な場合は、そのパッケージが入った仮想環境を有効にしてください。

## 最初の一問

ここではナップサックを例に、**`problem.cpp` だけ**を編集して試します。リポジトリのルートから、新しい作業ディレクトリを用意します。

```sh
mkdir -p build/knapsack-demo
cd build/knapsack-demo
../../n2dp init
```

`init` は同梱の文字列の例と同じ雛形を作ります。既存のファイルは上書きしません。ここでは重さの合計が W 以下になる品物の選び方のうち、価値の合計の最大値を求めます。入力宣言には本番の制約をそのまま書きます。愚直解を実行する入力の大きさは自動で決まります。`problem.cpp` を次の内容にしてください。

```cpp
/* n2dp
N W
items[N]: (w v:int64)

1 <= N <= 100
1 <= W,w <= 10^5
0 <= v <= 10^9
@output int64
*/
#include "input.hpp"

Answer naive(const Input& x) {
    auto dfs = [&](auto&& self, int i, long long weight, long long value) -> long long {
        if (i == x.N) return weight <= x.W ? value : 0;
        auto [w, v] = x.items[i];
        return max(self(self, i + 1, weight, value), self(self, i + 1, weight + w, value + v));
    };
    return dfs(dfs, 0, 0, 0);
}
```

```sh
../../n2dp sync
mkdir samples
printf '4 7\n2 3\n4 8\n7 10\n2 4\n' > samples/01.in
printf '12\n' > samples/01.out
../../n2dp test
../../n2dp derive
../../n2dp explain
../../n2dp stress --seed 76543 --cases 100
```

`sync` はエディタの補完用に `input.hpp` を作ります。`naive`、`test`、`derive`、`stress` でも自動で同期します。`test` でサンプルと愚直解を照合し、`derive` が成功すると提出用の **`solver.cpp`** ができます。`input.hpp` は提出に不要です。サンプルを置かなければ、`test` は同じ入力への応答が安定しているかだけを調べます。

`explain --json` の `plan.schedule` が `capacity` なら、重さごとに最大価値を保持します。上の例で W の上限を `10^9`、w を `10^5`、v を `1000` に変更すると、価値ごとに最小重量を保持する `value` が候補になります。

## ソース名を指定する

`problem.cpp` 以外を使うときは、同じ `--source` を各コマンドに付けます。例えば空の作業ディレクトリで次のように実行します。

```sh
n2dp init --source a.cpp
n2dp sync --source a.cpp
n2dp derive --source a.cpp
```

`--source abc123/e.cpp` のようにパスも指定できます。`input.hpp` はソースと同じ場所に、`solver.cpp` と検証記録はコマンドを実行した場所に作られます。複数の問題を試すときは、問題ごとに作業ディレクトリを分けると結果を残せます。

次は [入力宣言の早見表](input.md) と [検証結果の読み方](../cli/README.md#結果の読み方) を参照してください。
