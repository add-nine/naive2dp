# naive2dp

愚直解と入力仕様から DP のモデルを学習し、C++ の提出コードを生成するライブラリです。小さな入力で動く愚直解を用意し、文字集合や値域、入力サイズ、入出力形式を指定して使います。状態や遷移を手で記述する必要はありません。

基本的な流れは、`problem.cpp` に問題を記述し、愚直解でサンプルを確認してから、提出用の `solver.cpp` を生成することです。以下のコマンド例は、特に断りがなければリポジトリのルートで実行します。

## 必要な環境

- `<bits/stdc++.h>` と C++23 の `std::println` を利用できるコンパイラ・標準ライブラリ（GCC 15 で動作確認）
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
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;

using F = naive2dp::ModInt<1000000007>;

F naive(string_view s) {
    F answer(0);
    for (size_t i = 0; i < s.size(); ++i)
        for (size_t j = i + 1; j < s.size(); ++j)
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

雛形と生成される提出コードは、`#include <bits/stdc++.h>` と `using namespace std;` を使います。標準ライブラリの型や関数は、`vector`・`string`・`cin`・`println` のように `std::` を省略して書けます。Custom の入出力処理でも同じように使えます。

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
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;

using F = naive2dp::ModInt<1000000007>;

F naive(string_view s) {
    F answer(0);
    for (size_t i = 0; i < s.size(); ++i)
        for (size_t j = i + 1; j < s.size(); ++j)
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
    if (!(cin >> T)) return 1;
    while (T--) {
        int N;
        string S;
        cin >> N >> S;
        cout << naive2dp::evaluate(S) << '\n';
    }
    return 0;
}
)cpp";

    // 手元で愚直解を実行するときの入出力
    auto naive_main = [&]() -> int {
        int T;
        if (!(cin >> T)) return 1;
        while (T--) {
            int N;
            string S;
            cin >> N >> S;
            cout << naive(S) << '\n';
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

生成先には、学習用の `naive` や型別名 `F`、学習用ソースに書いた補助関数は定義されません。生成側の数値型は `naive2dp::V` です。最小化・最大化の `evaluate` は `std::optional<naive2dp::V>` を返すため、値の有無を調べて到達不能時の出力を指定します。提出用の入出力に標準ライブラリ以外のヘッダや補助関数が必要な場合は、それらも `custom_main` の文字列に含めてください。

## 対応する入力と登録型

`Problem` は、入力の種類や値域、愚直解をまとめて登録するための設定オブジェクトです。まず「1ケース分の答えを求める関数には、何を渡す必要があるか」で型を選びます。例えば、文字列 `S` を渡すなら `WordProblem`、数値の配列 `A` を渡すなら `NumericProblem`、整数 `N` だけを渡すなら `SequenceProblem` が出発点です。

文字列に追加の整数があるときは、その整数の意味も確認します。

- 各文字の計算に共通して使う基数や重み `P`：`ParametricWordProblem`
- 「選んだ値の合計がちょうど `K`」など、答えを分類する添字：`IndexedWordProblem`
- 入力の文字数 `N`：文字列から分かるので、通常は `WordProblem` のまま

次の表の型名から、各型の説明と設定例へ移動できます。型はすべて `naive2dp::` 名前空間にあります。「標準の入力形式」は、Custom を指定しないときの形式です。

| 対象 | 登録型 | 愚直解の引数 | 標準の入力形式 |
|---|---|---|---|
| 文字列 | [`WordProblem<F>`](#wordproblem) | `std::string_view s` | `N S` |
| 整数出力の文字列 | [`IntegerWordProblem`](#integerwordproblem) | `std::string_view s` | `N S` |
| 数値列 | [`NumericProblem<F>`](#numericproblem) | `const NumericWord& a` | `N`、N 個の値 |
| 文字列と全体パラメータ | [`ParametricWordProblem<F>`](#parametricwordproblem) | `std::string_view s, long long p` | `N p S` |
| 文字列と個数・和の添字 | [`IndexedWordProblem<F>`](#indexedwordproblem) | `std::string_view s, std::size_t k` | `N K S` |
| 数値列と個数・和の添字 | [`IndexedNumericProblem<F>`](#indexednumericproblem) | `const NumericWord& a, std::size_t k` | `N K`、N 個の値 |
| 根付き木 | [`TreeProblem<F>`](#treeproblem) | `const RootedTree& t` | `N`、必要ならラベル、辺 N-1 本 |
| 数列 | [`SequenceProblem<F>`](#sequenceproblem) | `std::size_t n` | `n` |
| 複数の整数パラメータ | [`MultiSequenceProblem<F>`](#multisequenceproblem) | `const std::vector<std::size_t>& point` | 宣言した軸順の添字 |
| 文字列の最小化・最大化 | [`TropicalWordProblem`](#tropicalwordproblem) | `std::string_view s` | `N S` |
| 数値列の最小化・最大化 | [`TropicalNumericProblem`](#tropicalnumericproblem) | `const NumericWord& a` | `N`、N 個の値 |

以下の設定例は `problem.cpp` の `main` 内に書き、最後に `return naive2dp::run(problem);` を呼びます。`naive` は各節で説明する引数と戻り値を持つ関数として、`main` の外に定義してください。`IndexedWordProblem` の節には、愚直解を含む完全なソース例もあります。

`F` を使う例では、`main` の外に次の型別名も用意します。例の答えは 998244353 を法とする剰余です。

```cpp
using F = naive2dp::ModInt<998244353>;
```

### WordProblem

文字列 `S` を受け取って答えを1つ返す問題に使います。例えば「`A`, `B` からなる文字列から、部分列 `AB` を選ぶ方法の数」です。`S = "AABB"` なら答えは `4` です。同じ文字が別の位置にあれば、別の選び方として数えます。

愚直解の形は `F naive(std::string_view s)` です。空文字列も含めて、`alphabet` の記号からなる短い文字列の答えを返します。

```cpp
naive2dp::WordProblem<F> problem;
problem.alphabet = "AB";
problem.oracle = naive;
problem.oracle_max_length = 12;
problem.max_length = 200000;
```

`alphabet` は、入力に現れる全記号を重複なく並べた文字列です。標準入力は `N S`、生成コードの計算関数は `evaluate(S)` です。`S` だけを読む形式なら `io = naive2dp::WordIO::Word` を指定します。愚直解と設定を含む完全な例は、[新しい問題を記述する](#新しい問題を記述する)を参照してください。

### IntegerWordProblem

文字列に対する答えを、法で割らずに整数のまま求める場合に使います。例えば、同じ部分列 `AB` の個数でも、正確な整数が必要ならこちらを選びます。

愚直解の形は `naive2dp::Integer naive(std::string_view s)` です。`Integer` は多倍長整数なので、答えが64ビット整数に収まらない場合にも使えます。

```cpp
naive2dp::IntegerWordProblem problem;
problem.alphabet = "AB";
problem.oracle = naive;
problem.oracle_max_length = 12;
problem.max_length = 200000;
```

標準入力は `N S`、生成コードでは `evaluate(S)` が整数を返します。`WordProblem` と同じように `io` を選べます。整数の愚直解から学習して、出力時だけ法を適用する設定については、[答えの数値型](#答えの数値型)を参照してください。

### NumericProblem

`A = [A_1, ..., A_N]` のような数値の配列を受け取る問題に使います。`NumericWord` は `std::vector<long long>` の型別名です。

例えば「すべての `i < j` について `A_i * A_j` を足す」問題なら、愚直解で二重ループを回します。`A = [1, 2, 3]` の答えは `1*2 + 1*3 + 2*3 = 11` です。愚直解の形は `F naive(const naive2dp::NumericWord& a)` で、空の配列の答えは `0` です。

```cpp
naive2dp::NumericProblem<F> problem;
problem.minimum = 0;
problem.maximum = 1000000000;
problem.oracle = naive;
problem.oracle_max_length = 8;
problem.max_length = 200000;
```

`minimum`・`maximum` は各要素 `A_i` の値域です。標準入力は `N` に続く `N` 個の値、生成コードの計算関数は `evaluate(A)` です。整数出力なら `NumericProblem<naive2dp::Integer>` も使えます。

学習では、空の配列や、重複・未整列の値を含む配列も問い合わせます。順列やソート済みの配列だけを想定した愚直解には、それらの入力に対しても一貫した答えを返す定義が必要です。現在の方式は値に関する多項式で遷移を表すため、任意の大小比較やソートを含む問題まで扱えるわけではありません。

### ParametricWordProblem

文字列 `S` に加えて、全体に共通する整数パラメータ `P` を受け取る問題に使います。例えば「`0`, `1` からなる文字列を `P` 進数として読んだ値」なら、`S = "101"`, `P = 3` の答えは `10` です。

愚直解の形は `F naive(std::string_view s, long long p)` です。この例では、先頭から `value = value * F(p) + F(c - '0')` を繰り返して答えを返します。空文字列の値は `0` と定義します。

```cpp
naive2dp::ParametricWordProblem<F> problem;
problem.alphabet = "01";
problem.minimum = 2;
problem.maximum = 1000000000;
problem.oracle = naive;
problem.oracle_max_length = 8;
problem.max_length = 200000;
```

`minimum`・`maximum` は `P` の範囲です。愚直解は、短い文字列について、その範囲のパラメータでも動く必要があります。標準入力は `N P S`、生成コードの計算関数は `evaluate(S, P)` です。この例の出力の法は `F` の 998244353 で、`P` は入力を読む基数を表します。

小さな有限範囲のパラメータは全値のモデルを作り、それ以外はパラメータに関する多項式で係数を学習します。`(S, P)` を引数に取るすべての関数が対象になるわけではありません。

### IndexedWordProblem

文字列 `S` を処理するときに、「選んだ個数」「合計値」「距離」などの値 `K` ごとに答えがある問題に使います。`Indexed` の添字とは、この `K` のことです。愚直解は `F naive(std::string_view s, std::size_t k)` として、指定された `k` に対する答えを1つ返します。

例えば、文字 `A` の値を1、`B` の値を2として、文字列の位置をいくつか選び、値の合計がちょうど `K` になる選び方を数える問題を考えます。

`S = "ABA"`, `K = 2` の答えは `2` です。

- 真ん中の `B` だけを選ぶ：合計2
- 両端の `A` を選ぶ：合計1 + 1 = 2

同じ `S` でも、`K = 0` なら何も選ばない1通り、`K = 1` なら左右どちらかの `A` を選ぶ2通りです。学習器は、このような `K` ごとの答えをまとめて、生成関数（`K` ごとの値を係数に並べた多項式）として扱います。利用者が DP の配列や遷移式を書く必要はありません。

次は、そのまま `problem.cpp` として使える完全な例です。

```cpp
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;

using F = naive2dp::ModInt<998244353>;

F naive(string_view s, size_t k) {
    F answer(0);
    for (size_t mask = 0; mask < (size_t(1) << s.size()); ++mask) {
        size_t sum = 0;
        for (size_t i = 0; i < s.size(); ++i)
            if ((mask >> i) & 1) sum += s[i] == 'A' ? 1 : 2;
        if (sum == k) answer += F(1);
    }
    return answer;
}

int main() {
    naive2dp::IndexedWordProblem<F> problem;
    problem.alphabet = "AB";
    problem.oracle = naive;
    problem.oracle_max_length = 8;
    problem.max_length = 2000;
    problem.max_support = 4000;
    problem.support_bound = [](string_view s) {
        size_t sum = 0;
        for (char c : s) sum += c == 'A' ? 1 : 2;
        return sum;
    };

    return naive2dp::run(problem);
}
```

標準入力は `N K S` です。次の入力に対し、愚直解・生成コードともに `2` を出力します。生成コードの計算関数は `evaluate(S, K)` です。

```text
3 2
ABA
```

この型では、文字列ごとに「どこまでの `K` に答えがありうるか」も指定します。

| 設定 | 意味 | 上の例 |
|---|---|---|
| `support_bound(s)` | この文字列で答えが非零になりうる `K` の上界。これを超えたら必ず答えは0 | 全文字の値の合計。`"ABA"` なら4 |
| `max_support` | 学習時に扱ってよい上界の最大値。各問い合わせで `support_bound(s)` がこれ以下であることが必要 | 4000 |
| `oracle_max_length` | 愚直解に渡してよい文字列の最大長 | 8 |
| `max_length` | 解きたい問題の文字列の最大長 | 2000 |

`support_bound` は、十分大きい上界でも構いません。上の例なら `2 * s.size()` も有効です。`K` が上界を超えたときの答えや、空文字列の答えも定義してください。この例の空文字列では、`k == 0` のときだけ `1` を返します。

学習中は、各文字列について `k = 0` から `support_bound(s)` までを評価します。`max_support` は実行時の `K` を固定する設定ではありません。生成コードの計算量は文字列の長さに加え、`K` や学習した状態数にも依存します。

`ParametricWordProblem` の `P` は各文字の計算に共通するパラメータとして使います。こちらの `K` は、生成関数のどの係数を答えにするかを指定します。部分和や選択数を追う DP では、まずこの型を検討してください。

### IndexedNumericProblem

数値の配列 `A` と添字 `K` を受け取る問題に使います。例えば「`A` の位置をいくつか選び、要素の和がちょうど `K` になる選び方を数える」問題です。`A = [1, 2, 1]`, `K = 2` の答えは `2` です。

愚直解の形は `F naive(const naive2dp::NumericWord& a, std::size_t k)` です。この例なら部分集合を全列挙し、和が `k` になった回数を返します。空の配列では、`k == 0` のときだけ `1` です。

```cpp
naive2dp::IndexedNumericProblem<F> problem;
problem.minimum = 0;
problem.maximum = 1000000000;
problem.oracle = naive;
problem.oracle_max_length = 6;
problem.oracle_max_value = 6;
problem.oracle_max_index = 24;
```

`minimum`・`maximum` は実入力の各要素の値域で、非負整数が対象です。学習中は長さが `oracle_max_length` 以下、各要素が `minimum` 以上かつ `min(maximum, oracle_max_value)` 以下、添字が `0..oracle_max_index` の入力を評価します。標準入力は `N K` に続く `N` 個の値、生成コードの計算関数は `evaluate(A, K)` です。

現在は、次の4種類の演算の候補から、愚直解に合うものを選びます。

| 各要素 `A_i` に対する選択 | 求める値 |
|---|---|
| 必ず `A_i` を足す | 全要素の和が `K` なら1、それ以外は0 |
| `0` または `A_i` を足す | 部分集合の和が `K` になる選び方の数 |
| `0..A_i` の整数を1つ足す | 合計が `K` になる選び方の数。有界ナップサック型 |
| 要素を選ばない、または重み `A_i` を掛けて選ぶ | ちょうど `K` 個選ぶ各部分集合の、重みの積の総和 |

`(A, K)` を受け取る一般の DP を学習する機能ではありません。`IndexedWordProblem` にある `support_bound` の登録は、この型では不要です。

### TreeProblem

根付き木を受け取る問題に使います。例えば「隣接する2頂点を同時に選ばないような頂点集合（独立集合）の数」です。愚直解では頂点の部分集合を全列挙し、各辺の両端が同時に選ばれていないか調べます。頂点3個で、根から2枚の葉へ辺がある木なら答えは `5` です。

愚直解の形は `F naive(const naive2dp::RootedTree& t)` です。`RootedTree` には次の2つの配列が入ります。

- `t.labels[i]`：頂点 `i` のラベルや重み
- `t.parent[i]`：頂点 `i` の親。根だけ `-1`、ほかは0始まりの頂点番号

```cpp
naive2dp::TreeProblem<F> problem;
problem.labels = {0};
problem.oracle = naive;
problem.oracle_max_nodes = 8;
problem.max_nodes = 200000;
```

`problem.labels` は、学習で使ってよいラベルの集合です。上の例は木の形だけを使い、全頂点のラベルを `0` とします。色付きの木なら、例えば `problem.labels = {0, 1}; problem.read_labels = true;` と指定します。数値の重みには `weight_range = std::pair{0LL, 1000000000LL}` を指定でき、重みに関する多項式で葉の状態を学習します。

標準入力は `N` と `N - 1` 本の無向辺です。辺の頂点番号は1始まりで、頂点1を根とします。`read_labels = true` なら、`N` と辺の間に `N` 個のラベルを読みます。Custom から生成済みモデルを呼ぶ形は `evaluate(labels, parent)` で、こちらの `parent` は0始まり、根の親は `-1` です。

学習では、1頂点の木や、鎖・星など様々な小さい木を評価します。愚直解は、それらの形にも答えを返してください。現在は部分木の状態を結合するモデルが対象で、木上の最小化・最大化や全方位 DP を自動生成する型は用意していません。

### SequenceProblem

入力が非負整数 `N` だけで、答えを数列の第 `N` 項 `f(N)` として扱う問題に使います。例えば「長さ `N` の `0`, `1` 列で、`1` が隣り合わないものの個数」です。`N = 3` なら `000`, `001`, `010`, `100`, `101` の5通りです。

愚直解の形は `F naive(std::size_t n)` です。この例なら短い `0`, `1` 列を全列挙して条件を調べます。`n = 0` では空の列1通りなので `1` を返します。

```cpp
naive2dp::SequenceProblem<F> problem;
problem.oracle = naive;
problem.oracle_max_index = 16;
problem.max_index = 1000000000;
```

`oracle_max_index` は愚直解で求めてよい最大の添字、`max_index` は解きたい最大の添字です。学習では `0` から始まる小さい添字に対する答えを調べ、線形漸化式を推定します。標準入力は `N`、生成コードの計算関数は `evaluate(N)` です。

入力として配列の各要素が与えられる場合は `NumericProblem` を使います。この型では、入力が添字 `N` で、数列の各項は愚直解の出力です。順列を全列挙して「長さ `N` の順列のうち条件を満たす個数」を返す愚直解も、漸化式で表現できれば対象になります。

定数係数の漸化式は遠くの項を高速に計算します。添字に依存する多項式係数の漸化式では、生成コードも順に項を計算するため、大きな `max_index` を指定すれば常に高速に解けるわけではありません。

### MultiSequenceProblem

入力が非負整数の組で、答えを `f(N, M)` などの多変数の数列として扱う問題に使います。例えば、縦 `N`・横 `M` マスだけ下・右へ進む、`(0, 0)` から `(N, M)` までの経路数です。`N = 2`, `M = 3` なら答えは `10` です。

愚直解の形は `F naive(const std::vector<std::size_t>& point)` です。先に軸の順番を決め、例では `point[0]` を `N`、`point[1]` を `M` として計算します。小さいグリッドを探索するなどして、各組の答えを返してください。

```cpp
naive2dp::MultiSequenceProblem<F> problem;
problem.oracle = naive;
problem.oracle_max_indices = {8, 8};
problem.max_indices = {1000, 1000};
```

`oracle_max_indices` は各軸について愚直解で評価してよい上限、`max_indices` は実入力の上限です。例では学習時に `0 <= N, M <= 8` の答えを評価します。標準入力は宣言した軸順に `N M`、生成コードからは `evaluate(std::vector<std::size_t>{N, M})` と呼びます。

各軸に沿う漸化式を学習して、宣言した軸順で答えを延長します。評価に必要な点数は各軸の大きさの積になる場合もあり、複数の整数を受け取るすべての問題を高速化できるわけではありません。

### TropicalWordProblem

文字列に対して、操作回数・費用・得点などの最小値または最大値を求める問題に使います。例えば「`0`, `1` 列の隣り合う2文字を同時に反転して、すべて `0` にする最小回数」です。`"101"` は2回で実現でき、`"100"` は実現できません。

愚直解の形は `std::optional<naive2dp::Integer> naive(std::string_view s)` です。この例なら BFS で最短の操作回数を返し、到達不能なら `std::nullopt` を返します。空文字列の答えは `Integer(0)` です。

```cpp
naive2dp::TropicalWordProblem problem;
problem.alphabet = "01";
problem.oracle = naive;
problem.minimize = true;
problem.oracle_max_length = 10;
problem.max_length = 200000;
```

`minimize = true` なら最小化、`false` なら最大化です。標準入力は `N S` で、`io` も指定できます。生成コードの `evaluate(S)` も `std::optional` を返します。標準の出力は、到達可能ならその値、到達不能なら `IMPOSSIBLE` です。問題の出力が `-1` などの場合は Custom を使います。

状態の候補から、加算と最小値・最大値で遷移するモデルを学習します。この方式では、一般の問題について学習の収束や最小状態数は保証していません。

### TropicalNumericProblem

数値の配列に対して、費用や得点の最小値・最大値を求める問題に使います。例えば「隣り合う位置を同時に選ばず、選んだ要素の和を最大にする」問題です。何も選ばなくてもよいとすると、`A = [3, 5, 4]` の答えは `3 + 4 = 7`、空の配列の答えは `0` です。

愚直解の形は `std::optional<naive2dp::Integer> naive(const naive2dp::NumericWord& a)` です。この例なら部分集合を全列挙して、選んだ位置が隣り合わないものの和の最大値を返します。

```cpp
naive2dp::TropicalNumericProblem problem;
problem.minimum = -1000000000;
problem.maximum = 1000000000;
problem.oracle = naive;
problem.minimize = false;
problem.oracle_max_length = 6;
```

`minimum`・`maximum` は各要素の値域です。長さの学習上限は `oracle_max_length` で指定します。この型には `max_length` のメンバはありません。標準入力は `N` に続く `N` 個の値、生成コードの計算関数は `evaluate(A)` です。到達不能の表現と `minimize` の意味は `TropicalWordProblem` と同じです。

各要素の値に対して、区分的な一次式を使った min/max-plus の遷移を学習します。数値を受け取る一般の最適化問題を扱えるわけではありません。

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
options.time_limit = chrono::seconds(60);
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
