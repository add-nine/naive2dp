# はじめての naive2dp

## 準備

[naive2dp のビルド環境](cpp-api.md#必要な環境)に加えて、Python 3.11 以降が必要です。macOS と Linux の x86-64、AArch64 を対象にしています。macOS では `sandbox-exec`、Linux では seccomp を使用します。コンパイラには GCC の C++23 環境を推奨します。

GCC 15、Boost のヘッダ、clang-format 23、Git、CMake 3.20 以上を用意します。コンパイラ名が異なる場合は `g++-15` を置き換えてください。コンパイラとフォーマッタは環境変数 `CXX` と `CLANG_FORMAT`、`build/CMakeCache.txt`、PATH の順に探します。

```sh
git clone --recurse-submodules https://github.com/add-nine/naive2dp.git
cd naive2dp
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++-15
./n2dp doctor
```

`doctor` は C++23 のヘッダ、Boost、AC Library を使うプログラムがコンパイルできるか、フォーマッタが設定を読めるかを確認します。すでに取得済みのリポジトリで AC Library がない場合は `git submodule update --init third_party/ac-library` を実行してください。

標準の入力記法は Python の標準ライブラリで処理できます。インデント形式の YAML には PyYAML、遷移コストの推定と一部の式の検査には Z3 を追加します。

```sh
python3 -m venv build/cli-env
build/cli-env/bin/python -m pip install PyYAML z3-solver
```

他の仮想環境を有効化していないとき、`n2dp` はこの環境を自動で使います。

## 最初の一問

新しい問題では、**編集するのは `problem.cpp` だけ**です。空のフォルダで始めます。

```sh
mkdir -p build/first
cd build/first
../../n2dp init
```

例えば重さの合計が W 以下になる品物の選び方のうち、価値の合計の最大値を求めます。入力宣言には本番の制約をそのまま書きます。学習用の大きさは自動で決まります。`problem.cpp` を次の内容にしてください。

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
../../n2dp learn
../../n2dp explain
../../n2dp stress --seed 76543 --cases 100
```

`sync` はエディタの補完用に `input.hpp` を作ります。`test`、`learn`、`stress` でも自動で同期します。`test` でサンプルと愚直解を照合し、`learn` が成功すると提出用の **`solver.cpp`** ができます。`input.hpp` は提出に不要です。サンプルを置かなければ、`test` は同じ入力への応答が安定しているかだけを調べます。

`explain --json` の `plan.schedule` が `capacity` なら、重さごとに最大価値を保持します。上の例で W の上限を `10^9`、w を `10^5`、v を `1000` に変更すると、価値ごとに最小重量を保持する `value` が候補になります。

次は [入力宣言の早見表](input.md) と [検証結果の読み方](../cli/README.md#結果の読み方) を参照してください。
