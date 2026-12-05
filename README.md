# naive2dp

愚直解と入力仕様から DP のモデルを学習し、C++ の提出コードを生成するライブラリです。小さな入力で動く愚直解を用意し、文字集合や値域、入力サイズ、入出力形式を指定して使います。状態や遷移を手で記述する必要はありません。

基本的な流れは、`problem.cpp` に問題を記述し、愚直解でサンプルを確認してから、提出用の `solver.cpp` を生成することです。以下のコマンド例は、特に断りがなければリポジトリのルートで実行します。

## 必要な環境

- C++23 と `std::println` に対応したコンパイラ・標準ライブラリ（GCC 15 で動作確認）
- Boost のヘッダ
- CMake 3.20 以上
- clang-format 23
- Git、Bash

ライブラリ本体は C++20 のヘッダで構成され、生成する提出コードは C++23 を使います。生成コードが使う ac-library は submodule に含まれています。Boost は環境にインストールしたものを使います。

## 最初の実行

### 取得とビルド設定

```sh
git clone https://github.com/add-nine/naive2dp.git
cd naive2dp
git submodule update --init third_party/ac-library
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-15
```

`g++-15` は使用するコンパイラ名に置き換えてください。clang-format や Boost が見つからない場合は、最後のコマンドに次の設定を追加します。

```sh
cmake -S . -B build \
    -DNAIVE2DP_CLANG_FORMAT=/path/to/clang-format \
    -DCMAKE_PREFIX_PATH=/path/to/boost
```

### 雛形を試す

同梱の [problem.cpp](problem.cpp) は、「文字列の部分列 `AB` の個数を 1000000007 で割った余り」を求める例です。

```sh
./naive.sh
```

ビルドが終わると入力待ちになります。次の入力を貼り付けてください。

```text
4
AABB
```

答えとして `4` が出力されます。`naive.sh` は実行ファイル `naive` も作るため、同じプログラムを試し直すときは `./naive` で起動できます。

次に提出コードを生成します。

```sh
./learn.sh
g++-15 -std=c++23 -O2 -Ithird_party/ac-library solver.cpp -o build/solver
printf '4\nAABB\n' | ./build/solver
```

こちらも `4` を出力します。`learn.sh` は登録された愚直解に小さな入力を問い合わせてモデルを作るため、実行時に問題の入力を渡す必要はありません。提出するファイルは `solver.cpp` です。提出時には、生成済みのモデルで答えを計算します。

| ファイル・ディレクトリ | 役割 |
|---|---|
| `problem.cpp` | 利用者が編集する愚直解と問題設定 |
| `naive` | サンプル確認用の愚直解の実行ファイル |
| `solver.cpp` | 自動生成される提出用ソース |
| `build/` | ビルドに使う作業ファイル |

`naive` と `solver.cpp` は各スクリプトの実行時に上書きされます。`build/` とあわせて Git の管理対象から除外しています。

## 新しい問題を記述する

`problem.cpp` の愚直解と設定を書き換えます。問題ごとに別のソースを作ることもできます。文字列の問題なら、次の形が基本です。

```cpp
#include <iostream>
#include <naive2dp/naive2dp.hpp>

using F = naive2dp::ModInt<1000000007>;

F naive(std::string_view s) {
    F answer(0);
    for (std::size_t i = 0; i < s.size(); ++i)
        for (std::size_t j = i + 1; j < s.size(); ++j)
            if (s[i] == 'A' && s[j] == 'B') answer += F(1);
    return answer;
}

int main() {
    naive2dp::WordProblem<F> problem;
    problem.alphabet = "AB";
    problem.oracle = naive;
    problem.oracle_max_length = 12;
    problem.max_length = 200000;

    return naive2dp::run(problem);
}
```

`naive` は入力を引数で受け、答えを返す関数です。入出力処理は別に指定するため、この関数では標準入力・標準出力を使いません。既存の愚直解がある場合は、その計算部分を関数に取り出してください。

| 設定 | 指定する内容 |
|---|---|
| `F` | 答えの数値型。例では 1000000007 を法とする剰余 |
| `WordProblem<F>` | 入力が文字列で、答えの型が `F` であること |
| `alphabet` | 入力に現れる全記号。`?` も現れるなら、例えば `"ABC?"` |
| `oracle` | 小さな入力の答えを求める関数。この例では `naive` |
| `oracle_max_length` | 学習中に愚直解へ渡してよい文字列の最大長 |
| `max_length` | 解きたい問題の文字列の最大長 |
| `io` | 実行時の入出力形式。省略すると `N S` |

学習では空文字列や、指定した文字集合からなる様々な短い文字列も評価します。愚直解はそれらに対して答えを返せるようにし、同じ引数には同じ答えを返してください。`oracle_max_length` は1回の問い合わせの入力サイズであり、問い合わせ回数ではありません。

### 文字列の入力形式を選ぶ

`N S` が与えられる場合は、`main` の問題設定に次を追加します。これは既定値なので、省略しても同じ動作です。

```cpp
problem.io = naive2dp::WordIO::LengthWord;
```

`S` のみが与えられる場合は、次を指定します。

```cpp
problem.io = naive2dp::WordIO::Word;
```

空白区切り・改行区切りのどちらでも読み込めます。どちらの形式でも、愚直解の引数は文字列だけです。複数テストケースや追加の入力項目がある場合は、[Custom 入出力](#custom-入出力)を参照してください。

### ソースを指定して実行する

両スクリプトの第1引数に、ソースの相対パス・絶対パスを指定できます。引数を省略すると、実行したディレクトリの `problem.cpp` を使います。

```sh
./naive.sh a.cpp
./learn.sh a.cpp

./naive.sh abc111/a.cpp
./learn.sh abc111/a.cpp
```

例えば次のコマンドは、`work/a.cpp` を使い、`work/naive` と `work/solver.cpp` を作ります。

```sh
cd /path/to/work
/path/to/naive2dp/naive.sh a.cpp
/path/to/naive2dp/learn.sh a.cpp
```

ソースの相対パスと出力先は、コマンドを実行したディレクトリが基準です。ビルド用のファイルは、どこから実行してもライブラリの `build/` に置きます。

愚直解の出力を再確認するには `./naive` を起動し、入力を貼り付けます。ファイルに保存した入力も使えます。

```sh
./naive < sample.in
```

出力を問題文の期待出力と比較してください。ソースを変更したら `naive.sh` でビルドし直します。入力が1ケースの形式なら、別のサンプルを試すたびに `./naive` を起動します。

## Custom 入出力

例えば、最初にテストケース数 `T` が与えられ、その後に `T` 組の `N S` が続く形式は、Custom で指定できます。1ケース分の計算は `naive(S)` のままにして、入力を読む処理と答えを出力する処理を用意します。

| 書く場所 | 用途 | 答えを求める関数 |
|---|---|---|
| `problem.custom_main` | 生成される `solver.cpp` の `main` | 学習済みの `naive2dp::evaluate(...)` |
| `run(problem, naive_main)` の第2引数 | `naive.sh`・`./naive` で動く入出力処理 | 自分で書いた `naive(...)` |

文字列の問題では、あわせて `problem.io = naive2dp::WordIO::Custom;` を設定します。`NumericProblem` など `io` メンバを持たない登録型では、`custom_main` に文字列を設定すると提出用の独自形式になります。

### 複数テストケースの完全な例

次の内容を `custom.cpp` に保存してください。この例も、各文字列の部分列 `AB` の個数を数えます。

```cpp
#include <iostream>
#include <naive2dp/naive2dp.hpp>

using F = naive2dp::ModInt<1000000007>;

F naive(std::string_view s) {
    F answer(0);
    for (std::size_t i = 0; i < s.size(); ++i)
        for (std::size_t j = i + 1; j < s.size(); ++j)
            if (s[i] == 'A' && s[j] == 'B') answer += F(1);
    return answer;
}

int main() {
    naive2dp::WordProblem<F> problem;
    problem.alphabet = "AB";
    problem.oracle = naive;
    problem.oracle_max_length = 12;
    problem.max_length = 200000;
    problem.io = naive2dp::WordIO::Custom;

    // 提出コードに入れる main のソース
    problem.custom_main = R"cpp(
int main() {
    int T;
    if (!(std::cin >> T)) return 1;
    while (T--) {
        int N;
        std::string S;
        std::cin >> N >> S;
        std::cout << naive2dp::evaluate(S) << '\n';
    }
    return 0;
}
)cpp";

    // 手元で愚直解を実行するときの入出力
    auto naive_main = [&]() -> int {
        int T;
        if (!(std::cin >> T)) return 1;
        while (T--) {
            int N;
            std::string S;
            std::cin >> N >> S;
            std::cout << naive(S) << '\n';
        }
        return 0;
    };

    return naive2dp::run(problem, naive_main);
}
```

`R"cpp(` から `)cpp"` までは C++ の raw 文字列リテラルです。その中のコードは `custom.cpp` 自体の `main` として実行されず、コード生成時に `solver.cpp` へ書き込まれます。引用符や改行をそのまま書けるため、通常の `main` と同じ形で入出力処理を記述できます。

一方、`naive_main` は実際の C++ の関数（この例ではラムダ）です。`naive.sh` でビルドした実行ファイルでは、この関数が呼ばれます。`learn.sh` では、登録した `oracle` で学習して提出コードを生成します。

### 両方の実行結果を確認する

まず愚直解を起動します。

```sh
./naive.sh custom.cpp
```

次の入力を貼り付けます。

```text
2
4 AABB
4 ABAB
```

期待出力は次のとおりです。

```text
4
3
```

提出コードも同じ入力で確認できます。

```sh
./learn.sh custom.cpp
g++-15 -std=c++23 -O2 -Ithird_party/ac-library solver.cpp -o build/solver
./build/solver
```

### 自分の問題へ書き換えるとき

`custom_main` と `naive_main` が、同じ形式の入力を読み、同じ形式の答えを出力するようにしてください。片方の入力形式を変えたら、もう片方も変更します。

学習中は `oracle` が1ケースずつ呼ばれます。この例の `T` や `N` は入出力処理で使う情報で、学習する関数の引数は `S` だけです。答えが独立したパラメータ `K` にも依存する問題なら、それも愚直解の引数に含め、対応する登録型を使います。入力形式を Custom にするだけでは、学習する関数の引数は増えません。

提出用の `custom_main` からは `naive2dp::evaluate` を呼びます。文字列なら `evaluate(S)`、数値列なら `evaluate(A)`、全体パラメータ付き文字列なら `evaluate(S, P)`、添字付きなら `evaluate(S, K)` や `evaluate(A, K)` です。木では `evaluate(labels, parent)`、数列では `evaluate(N)`、多変数の数列では `evaluate(point)` を使います。

生成先には、学習用の `naive` や型別名 `F`、学習用ソースに書いた補助関数は定義されません。生成側の数値型は `naive2dp::V` です。最小化・最大化の `evaluate` は `std::optional<naive2dp::V>` を返すため、値の有無を調べて到達不能時の出力を指定します。提出用の入出力に別のヘッダや補助関数が必要な場合は、それらも `custom_main` の文字列に含めてください。

## 対応する入力と登録型

文字列以外の問題では、入力構造に合う登録型を選びます。次の表は、独自形式を指定しないときの入力形式です。型はすべて `naive2dp::` 名前空間にあります。

| 対象 | 登録型 | 愚直解の引数 | 標準の入力形式 |
|---|---|---|---|
| 文字列 | `WordProblem<F>` | `std::string_view s` | `N S` |
| 整数出力の文字列 | `IntegerWordProblem` | `std::string_view s` | `N S` |
| 数値列 | `NumericProblem<F>` | `const NumericWord& a` | `N`、N 個の値 |
| 文字列と全体パラメータ | `ParametricWordProblem<F>` | `std::string_view s, long long p` | `N p S` |
| 文字列と個数・和の添字 | `IndexedWordProblem<F>` | `std::string_view s, std::size_t k` | `N K S` |
| 数値列と個数・和の添字 | `IndexedNumericProblem<F>` | `const NumericWord& a, std::size_t k` | `N K`、N 個の値 |
| 根付き木 | `TreeProblem<F>` | `const RootedTree& t` | `N`、必要ならラベル、辺 N-1 本 |
| 数列 | `SequenceProblem<F>` | `std::size_t n` | `n` |
| 複数の整数パラメータ | `MultiSequenceProblem<F>` | `const std::vector<std::size_t>& point` | 宣言した軸順の添字 |
| 文字列の最小化・最大化 | `TropicalWordProblem` | `std::string_view s` | `N S` |
| 数値列の最小化・最大化 | `TropicalNumericProblem` | `const NumericWord& a` | `N`、N 個の値 |

`NumericWord` は `std::vector<long long>` です。数値列と全体パラメータは `minimum`・`maximum` で値域を指定します。数値列の愚直解は、短い列について、宣言した値域のどの値でも評価できる必要があります。

`RootedTree` は頂点ラベル `labels` と親の配列 `parent` を持ちます。根の親は `-1`、他の親は0始まりの頂点番号です。標準入力の辺は1始まりで、頂点1を根とします。`read_labels = true` なら辺の前に各頂点のラベルを読みます。入力サイズは `oracle_max_nodes`・`max_nodes` で指定します。

数列では `oracle_max_index`・`max_index`、多変数の数列では軸順に `oracle_max_indices`・`max_indices` を指定します。

添字付き文字列には、答えが非零になりうる最大の添字を返す `support_bound(s)` も登録します。添字付き数値列の愚直解の範囲は `oracle_max_length`・`oracle_max_value`・`oracle_max_index` で指定します。添字付きの方式は、シフト・区間和・重み付き選択などの生成関数で表現できる演算を対象とします。

## 答えの数値型

| 型 | 用途 |
|---|---|
| `ModInt<P>` | 素数 `P` を法とする剰余 |
| `Integer` | 多倍長整数。`boost::multiprecision::cpp_int` |
| `Rational` | 厳密な有理数。`boost::multiprecision::cpp_rational` |

整数出力の文字列には `IntegerWordProblem` を使い、愚直解から `Integer` を返します。整数の木・数列などでは、学習時に厳密な有理数演算へ昇格します。

整数出力の文字列・数値列で、答えを固定の法で出力する場合は `output_modulus`、実行時に法を入力する場合は `runtime_modulus = true` を指定します。実行時の法を持つ文字列では、あわせて `io = WordIO::LengthModulusWord` を指定すると入力形式が `N M S` になります。剰余の愚直解から学んだモデルは、その愚直解と同じ法で使います。

最小化・最大化の愚直解は `std::optional<Integer>` を返します。到達不能は `std::nullopt`、最小化は `minimize = true`、最大化は `false` です。標準の出力では、到達不能を `IMPOSSIBLE` と表示します。問題で別の表示が必要なら Custom で出力を指定してください。

生成コードは数値型や計算に応じて ac-library・Boost を include します。Boost が標準の include パスにない場合は、提出コードのコンパイルにも `-I/path/to/boost/include` を追加します。

## 学習の設定と結果

既定の予算は、学習と検証を合わせて300秒、メモリ512 MiBです。変更する場合は `Options` を `run` に渡します。

```cpp
naive2dp::Options options;
options.time_limit = std::chrono::seconds(60);
options.memory_limit = 512ULL << 20;
options.seed = 12345;
return naive2dp::run(problem, options);
```

独自の愚直実行関数も指定する場合は `run(problem, naive_main, options)` とします。時間・メモリの予算は学習・検証に適用されます。時間上限は問い合わせ間で確認する方式のため、実行中の愚直解の呼び出しは中断しません。

学習結果をプログラムから扱うには `learn(problem, options)` を使います。戻り値の `status` は次のいずれかです。

| 状態 | 意味 |
|---|---|
| `Validated` | 独立した反例探索を通過。全入力との同値性は未証明 |
| `Certified` | 宣言した有限領域の完全検証、または既知の次元上界を仮定した検証を完了 |
| `NotFound` | 予算内に採用可能なモデルを得られなかった |
| `OracleError` | 愚直解の失敗や仕様の不整合 |

`run` は `Validated` または `Certified` のときにコードを生成します。失敗した場合は理由を標準エラー出力に表示し、終了コード1を返します。`NotFound` なら愚直解のサイズ上限や学習予算、適用できるモデルの種類を確認し、`OracleError` なら空入力を含めた愚直解の動作と登録した仕様を確認してください。

モデルを直接使う場合の操作は `learn(problem, options)`、`verify(model, problem, options)`、`emit_cpp(result, problem)` です。検証は愚直解の出力との一致を調べるため、愚直解自体の正しさはサンプルなどで確認してください。

有限文字集合には Hankel 基底、数値列には共通の基底での多項式補間、木には部分木と穴付き文脈、最適化には min/max-plus、数列には線形漸化式を使います。学習できるのは、これらの表現で扱える問題です。

## ビルドと外部プロジェクトでの利用

学習用ソースからは、そのソースと同じディレクトリにあるヘッダと、同梱の ac-library を include できます。追加の include パスは CMake で設定します。複数のパスは `;` で区切ります。

```sh
cmake -S . -B build \
    -DNAIVE2DP_PROBLEM_INCLUDE_DIRS="/path/to/library1;/path/to/library2"
```

設定は `build/` に保存され、次回以降の `learn.sh`・`naive.sh` でも使われます。

CMake プロジェクトからは `add_subdirectory` で追加し、`naive2dp::naive2dp` をリンクできます。インストールして使う場合は、次のコマンドを実行します。

```sh
cmake --install build --prefix /path/to/prefix
```

利用側では `find_package(naive2dp CONFIG REQUIRED)` と `naive2dp::naive2dp` を使います。Boost は利用側にも必要です。ac-library はインストール対象に含めないため、生成コードをコンパイルする際に別途 include パスを指定してください。

ヘッダを直接使う場合は `-I/path/to/naive2dp/include` を指定します。コード生成に使う clang-format のパスは、環境変数 `NAIVE2DP_CLANG_FORMAT` でも設定できます。

## 生成コードに記録される情報

`solver.cpp` の include 群の後には、naive2dp の出典 URL、生成手順の説明、生成に使った学習用ソースがコメントとして記録されます。`learn.sh` では、ビルド時点のソースを自動で取り込みます。学習用ソースに書いたコードはコメントとしても提出ファイルに含まれます。

独自のビルド方法でコードを生成する場合は、`Options::oracle_source` に記録したい学習用ソースを渡します。

出典 URL の既定値は `https://github.com/add-nine/naive2dp` です。特定のコミットなどを参照する場合は CMake で変更できます。

```sh
cmake -S . -B build \
    -DNAIVE2DP_SOURCE_URL=https://github.com/USER/naive2dp/tree/COMMIT
```

`USER` と `COMMIT` を参照先に置き換えてください。

## ライセンス

naive2dp 本体、ドキュメント、雛形の `problem.cpp`、生成コード中の本ライブラリ由来のテンプレート部分は [CC0 1.0 Universal](LICENSE) で公開します。

外部ライブラリには各ライブラリのライセンスが適用されます。利用者が与える愚直コード・補助関数・独自の `main` は、その権利者の条件に従います。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

## 謝辞と参考資料

愚直解から DP を推定する着想と、その適用範囲の拡張は、えこってさんの[自動 DP の研究・技術メモ](https://scrapbox.io/ecotteaCP/自動_DP)を参考にしています。有限文字集合での推定手法の正当性については、maspy さんの[解説と証明](https://maspypy.com/ecottea_dp_estimate_method)を参考にしています。

各学習器の設計では、以下の手法も参照しています。

- [体上の重み付きオートマトンの厳密学習](https://www.cs.ox.ac.uk/people/james.worrell/MA-learning.pdf)
- [整数係数表現への変換](https://arxiv.org/abs/2310.14725)
- [記号的な重み付きオートマトン](https://proceedings.mlr.press/v153/suzuki21a.html)
- [木オートマトンの学習](https://www.jmlr.org/papers/v16/marusic15a.html)
- [max-plus の閉包検査](https://arxiv.org/abs/2407.09775)
