# naive2dp

**小さな入力でしか動かない愚直解から DP を学習し、大きな入力を高速に解く C++ の提出コードを生成するライブラリです。**

全探索などの愚直解を C++ の関数にし、入力形式と制約を `run(naive, 入力仕様)` に渡します。学習方法と提出コードの実行方法はライブラリが選びます。全探索そのものを記述して最適化する [探索と集計の API](#探索と集計から-dp-を生成する) も使えます。

```text
problem.cpp ── 愚直解 naive(...) と入出力・制約を書く
   │
   ├─ ./naive.sh … 愚直解をそのまま実行し、サンプルの答えを確認する
   │
   └─ ./learn.sh … 愚直解に小さな入力を何千回も問い合わせ、
                   その答えを再現する DP を推定し、提出コードをコンパイルして検証する
        │
        ▼
solver.cpp ── 提出用のソース。学習した DP の係数が埋め込まれている
```

> [!IMPORTANT]
> naive2dp は、小さな入力で愚直解と一致することを確かめてからコードを出力します。通常は、すべての入力での正しさを証明するものではありません。対象外の問題でも、誤ったコードが出力されることがあります。提出前に[結果の信頼度](#結果の信頼度)を確認してください。

## 目次

1. [できることとできないこと](#できることとできないこと)
2. [クイックスタート](#クイックスタート)
3. [使い方](#使い方)
4. [うまくいかないとき](#うまくいかないとき)
5. [詳細な問題型を使う](#詳細な問題型を使う)
6. [問題型リファレンス](#問題型リファレンス)
7. [独自の入出力 Custom](#独自の入出力-custom)
8. [答えの数値型](#答えの数値型)
9. [学習の設定と結果](#学習の設定と結果)
10. [ビルドと外部プロジェクトでの利用](#ビルドと外部プロジェクトでの利用)
11. [生成コードに記録される情報](#生成コードに記録される情報)
12. [学習のしくみ](#学習のしくみ)
13. [ライセンス](#ライセンス)・[謝辞と参考資料](#謝辞と参考資料)

---

## できることとできないこと

### 学習できる問題の条件

通常の C++ 関数を使うときは、問題文から決まる入力形式・値域・出力形式を指定します。例えば文字列とクエリ列を渡す場合、どの操作が更新で、更新の合成に何を覚えるかは、短い操作列に対する愚直解の応答から学習します。集計や選択肢を専用 API で記述した場合は、その式から DP を導きます。

愚直解からの学習は、入力と答えの関係を小さなモデルで表せる場合に成功します。例えば数列では、要素の値を使う遷移や、大小関係だけを使う遷移を試します。

文字列では文字ごとの遷移、数値列では値の多項式や大小比較を使う遷移、木では子の状態の結合、最小化・最大化では加算と min/max、数列では線形漸化式を学習します。

添字付き DP は各状態に K ごとの値を持ち、比較学習は現れた値ごとに状態を保持する場合があります。扱える具体的な形と計算量は、[問題型リファレンス](#問題型リファレンス)で説明します。

### できること

「書き方」は、`dp::run(naive, 入力仕様)` に渡す[入力仕様](#愚直解と入力仕様を書く)と愚直解の戻り値です。学習器は自動で選ばれます。固定の法での出力や独自の入出力を指定する方法は、[詳細な問題型を使う](#詳細な問題型を使う)を参照してください。

| 問題の例 | 書き方 | 学習器・実行方法の候補 |
|---|---|---|
| `A`・`B` からなる文字列の部分列 `AB` の個数（mod 素数） | `dp::word(...)`、`ModInt<P>` を返す | [`WordProblem`](#wordproblem) |
| 0 以上 S 以下の整数のうち、桁和が 3 の倍数であるものの個数 | `dp::word("0123456789", ...)` で S を数字列として受け取る | [`WordProblem`](#wordproblem)（桁 DP） |
| 文字列が「`AB` を含み、`CC` を含まない」かの判定 | `dp::word(...)`、`bool` を返す | [`WordProblem`](#wordproblem)（状態遷移表） |
| 上のような数え上げの、mod を取らない正確な整数や、入力で与えられる法での余り | `Integer` などの整数を返す。法を入力から読むなら `dp::runtime_modulus(...)` | [`IntegerWordProblem`](#integerwordproblem) |
| `01` 列の隣り合う 2 文字を同時に反転して、すべて `0` にする最小回数 | `dp::word(...)`、`optional<整数型>` を返す | [`TropicalWordProblem`](#tropicalwordproblem) |
| 文字ごとに決まった値を持つとき、値の合計がちょうど K になる位置の選び方 | `dp::indexed(dp::word(...), dp::integer(...))` | [`IndexedWordProblem`](#indexedwordproblem) |
| すべての `i < j` に対する `A_i × A_j` の和 | `dp::array(...)` | [`NumericProblem`](#numericproblem) |
| 転倒数、山（`A_{i-1} < A_i > A_{i+1}`）の個数、単調増加・単調減少する部分列の個数 | `dp::array(...)`・`dp::permutation(...)` | [`OrderedNumericProblem`](#orderednumericproblem)・[`PermutationProblem`](#permutationproblem) |
| 文字列や数列の、異なる部分列の個数 | 文字列なら `dp::word(...)`、数列なら `dp::array(...)` | [`WordProblem`](#wordproblem)・[値の比較を使う学習](#一致と大小だけで答えが決まる問題) |
| 先頭と末尾が `A[first] <= A[last]` を満たす部分列の個数（ABC221 E） | `dp::array(...)` | [`OrderedNumericProblem`](#orderednumericproblem) の端点比較 |
| 値の付け替えで答えが変わらず、値ごとに状態を持つ数え上げ（ABC429 C など） | `dp::array(...)` | [値ごとの状態の学習](#値ごとの状態の学習) |
| 最長増加・最長減少部分列の長さ（狭義・広義）、各要素の得点が値の一次式で決まる単調部分列の最大得点 | `dp::array(...)`、または `dp::max_score(...)` | 単調部分列の最適化 |
| 隣り合わない要素を選んだときの和の最大値 | `dp::array(...)`、`optional<整数型>` を返す | [`TropicalNumericProblem`](#tropicalnumericproblem) |
| 和がちょうど K になる部分集合の個数 | `dp::indexed(dp::array(...), dp::integer(...))` | [`IndexedNumericProblem`](#indexednumericproblem) |
| 各文字がひと続きに現れる空でない部分列の個数（ABC215 E） | `dp::sized(dp::word("ABCDEFGHIJ", 1, 1000))`、`ModInt<998244353>` を返す | [使用済み文字集合の DP](#部分列で過去に選んだ文字を使う) |
| 区間反転後の得点の種類数（ARC137 B）、隣接する石の合体費用（EDPC N） | `dp::array(...)` | [区間状態・区間分割の学習](#区間の状態と結合式の学習) |
| 木の独立集合の個数（EDPC P） | `dp::tree(1, Nmax)` | [`TreeProblem`](#treeproblem) |
| 全頂点について連結な頂点集合を数える（EDPC V） | `dp::tree(...)` に、頂点ごとの答えを返す関数を渡す | 全方位木 DP |
| 障害物のある格子の経路数（EDPC H） | `dp::grid(...)` | 上・左・左上の部分長方形からの遷移 |
| `1` が隣り合わない長さ N の `01` 列の個数、カタラン数 | `dp::integer(0, Nmax)` | [`SequenceProblem`](#sequenceproblem) |
| `(0, 0)` から `(N, M)` までの格子経路の数 | `dp::axes({...})` | [`MultiSequenceProblem`](#multisequenceproblem) |
| 文字列の一点更新ごとの答え、文字列を 10^18 回繰り返したときの答え | `dp::point_updates(...)`・`dp::repeat(...)` | [`WordProblem`](#wordproblem) の遷移行列 |
| 取り出し方が一意な部分列（ARC125 D） | `dp::count_unique(...)` | [探索と集計の API](#探索と集計から-dp-を生成する) |
| 交換後の括弧列判定（ABC223 F）、区間反転後の最長連続長（ABC322 F） | `dp::queries(...)` | [クエリ列の学習](#クエリ列を受ける愚直解) |
| 複数テストケース | `dp::cases(...)` | — |
| `01` 列を P 進数として読んだ値 | `dp::indexed(dp::word("01", ...), dp::integer(Pmin, Pmax))` に、文字列と P を受け取る愚直解を渡す | [`ParametricWordProblem`](#parametricwordproblem) |
| 10^9 のように素数でない固定の法での数え上げ | 詳細な問題型のみ | [`IntegerWordProblem`](#integerwordproblem) の `output_modulus` |
| 独自の形式の区間クエリを読む、到達不能時に独自の値を出力する | 詳細な問題型で入出力を実装 | [Custom](#独自の入出力-custom) |

### できないこと

**そのまま愚直解に渡す型がないもの**

- 一般のグラフ。格子には長方形、木には根と親配列を扱う入口があります。
- 長さの異なる複数の文字列・数列。長さが同じなら、[1 文字ずつ組にして 1 本の文字列](#複数の列を-1-本の文字列にまとめる)として扱えます。
- 任意長の出力列や構成解。ベクトルを返す入口は、添字ごとの値、各頂点を根にした答え、クエリ順の答えに対応しています。例えば ABC443 F で求めるのは、左から読んだ桁が広義単調増加する最小の正の `N` の倍数です。このように入力 `N` から条件を満たす数字列を探索して復元する機能はありません。[ABC443 F 問題文](https://atcoder.jp/contests/abc443/tasks/abc443_f?lang=ja)
- 浮動小数点数を返す愚直解。有理数は `Rational` で厳密に扱えます。mod で出力する確率や期待値は `ModInt` で扱えます。

**DP の形として学習できないもの**

- 任意長の回文判定など、用意した遷移や区間状態で表せない文字列の問題。括弧列の整合性は、区間の総和と接頭辞の最小値にまとめられるので、区間状態を学習する方法で扱えます。
- 広い値域で、要素の剰余・偶奇・ビットや `2^{A_i}` など、低次の多項式で表せない形で値を使う数値列の DP（`NumericProblem`）
- 大小関係だけで決まる問題のうち、現状の遷移で表せないもの。例えば 132 パターンの個数や、値と位置を比較する順列の固定点の個数があります。
- 一般の木の最小化・最大化。通常の木の学習器は状態の和と積で子を結合します。
- 定数係数または多項式係数の有限階の線形漸化式で表せない数列（例：分割数）
- `IndexedNumericProblem` の[4 種類の形](#indexednumericproblem)以外の添字付き DP

**生成コードの計算量に注意が必要なもの**

- `IndexedWordProblem` の生成コードは、N と K の両方に比例する時間がかかります。
- 係数が添字に依存する漸化式（`SequenceProblem`）の生成コードは、項を順に計算します。N の上限は既定で 10^7 です（`Options::max_recurrence_steps`）。

### 結果の信頼度

`./learn.sh` が成功すると、`solver.cpp` の 1 行目に `// naive2dp: Validated` のような学習結果が記録されます。

| 状態 | 意味 |
|---|---|
| `Certified` | 宣言した入力を完全検査した、宣言した状態数の上界を仮定して検証した、または探索と集計の式を適用条件付きで同値変換した |
| `Validated` | 問題型に応じた反例探索で、愚直解と一致した。検証していない入力での一致は保証されない |

愚直解への問い合わせから得た結果は、多くの場合 `Validated` です。条件を満たさない問題の多くは学習に失敗しますが、**小さい入力にだけ合う誤ったモデルが `Validated` で出力されることもあります。**

`run(naive, 入力仕様)` では、学習器が出したモデルを、学習に使っていない入力でもう一度愚直解と比べます。合格したモデルが複数あれば、予測が分かれる入力を愚直解に問い合わせて選びます。さらに `learn.sh` は、生成した提出コードをコンパイルし、検証用の入力とサンプルで出力を照合します（[サンプルで確かめて提出コードを作る](#サンプルで確かめて提出コードを作る)）。それでも、検証した入力の外での一致は保証されません。

例えば、「`(` と `)` からなる文字列の部分列のうち、正しい括弧列になる位置の選び方」を、空の部分列も含めて数える問題を考えます。これには括弧の深さを区別する必要があり、[`WordProblem` の固定状態数という条件](#wordproblem)を満たしません。[詳細な問題型](#詳細な問題型を使う)で `WordProblem<ModInt<998244353>>`、`alphabet = "()"`、`oracle_max_length = 12` と既定の `Options` を指定すると、6 状態のモデルが `Validated` になります。しかし、14 文字の `((((((()))))))` に対しては、正解 3432 のところ 3382 を返します。12 文字の `(((((())))))` でも、正解 924 のところ 923 を返します。全列挙で検証する件数には上限があり、この入力は検証されていませんでした。同じ愚直解を `run(naive, dp::sized(dp::word("()", 1, 200000)))` に渡すと、追加の検証で `(((((())))))` の不一致が見つかり、`NotFound` で終了します。

提出前に、次の確認をおすすめします。

1. **サンプルで確認する。** 愚直解自体が誤っていると、生成コードも同じように誤ります。`./learn.sh --samples DIR` で、サンプルと提出コードの出力を照合できます。
2. **学習範囲より大きい入力で、愚直解と比較する。** 学習に使った入力より数文字長いランダムな入力で、`./naive` と生成コードの出力を比べます。`run(naive, 入力仕様)` は、通常の文字列では 12 文字（1 種類なら 20 文字）、整数列では 10 要素を目安に探索します。愚直解の実行時間に応じて探索を短くし、候補を比較するときにはさらに長い入力を試すこともあります。`WordProblem` では `oracle_max_length` が上限です。

   ```sh
   g++-15 -std=c++23 -O2 -Ithird_party/ac-library solver.cpp -o solver
   # 例：A, B からなる長さ 16 のランダムな文字列で 100 回比較する
   for i in $(seq 100); do
       s=$(LC_ALL=C tr -dc 'AB' </dev/urandom | head -c 16)
       [ "$(echo "16 $s" | ./naive)" = "$(echo "16 $s" | ./solver)" ] || echo "mismatch: $s"
   done
   ```

3. **状態数を確かめる。** `./learn.sh --explain` で、採用したモデルの状態数（`states=`）を確認できます（[学習結果を詳しく見る](#学習結果を詳しく見る)）。問題から想定される状態数より大きい場合は、小さい入力にだけ合うモデルの可能性があります。詳細な問題型では、`oracle_max_length` を増やして生成し直したときに状態数が増え続けるなら、条件を満たさない問題の可能性が高いです。上の括弧の例では、12 で 6 状態、16 で 7 状態に増えます。

---

## クイックスタート

### 必要な環境

- `<bits/stdc++.h>` と C++23 の `std::println` を利用できるコンパイラ・標準ライブラリ（GCC 15 で動作確認）
- Boost のヘッダ
- CMake 3.20 以上
- clang-format 23
- Git、Bash
- （任意）GCC のプラグイン用ヘッダと GMP のヘッダ。あれば[愚直解のソース解析](#愚直解のコードを解析する)が有効になります

ライブラリ本体は C++20 のヘッダで構成され、生成される提出コードは C++23 を使います。生成コードが使う ac-library は submodule に含まれています。Boost は環境にインストールしたものを使います。

### 取得とビルド設定

```sh
git clone https://github.com/add-nine/naive2dp.git
cd naive2dp
git submodule update --init third_party/ac-library
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-15
```

`g++-15` は、使用するコンパイラ名に置き換えてください。clang-format や Boost が見つからない場合は、最後のコマンドに次の設定を追加します。

```sh
cmake -S . -B build \
    -DNAIVE2DP_CLANG_FORMAT=/path/to/clang-format \
    -DCMAKE_PREFIX_PATH=/path/to/boost
```

### サンプルを動かす

同梱の [problem.cpp](problem.cpp) は、「文字列の部分列 `AB` の個数を 1000000007 で割った余り」を求める例です。以下のコマンドは、特に断りがなければリポジトリのルートで実行します。

まず、愚直解を実行します。

```sh
./naive.sh
```

ビルドが終わると入力待ちになります。次の入力を貼り付けると、`4` が出力されます。

```text
4
AABB
```

次に、提出コードを生成します。

```sh
./learn.sh
```

`learn.sh` は愚直解に小さな入力を自動で問い合わせるため、問題の入力を渡す必要はありません。生成した提出コードはコンパイルし、検証用の入力で愚直解と出力が一致することを確かめてから `solver.cpp` に書き出します。提出するファイルは `solver.cpp` です。

手元で実行するには、`solver.cpp` をコンパイルします。

```sh
g++-15 -std=c++23 -O2 -Ithird_party/ac-library solver.cpp -o solver
printf '4\nAABB\n' | ./solver
```

こちらも `4` を出力します。

| ファイル | 役割 |
|---|---|
| `problem.cpp` | 利用者が編集する愚直解と問題の設定 |
| `naive` | `naive.sh` が作る、愚直解の実行ファイル。2 回目以降は `./naive` で起動できる |
| `solver.cpp` | `learn.sh` が作る提出用ソース |
| `build/` | `cmake` で作った設定の保存先。各スクリプトは、ここからコンパイラなどの設定を読む |
| `.naive2dp.XXXXXX` | 各スクリプトが実行中だけ作る作業ディレクトリ。終了時に削除される |

`naive` は `naive.sh` を実行するたびに、`solver.cpp` は `learn.sh` が成功したときに上書きされます。これらと `build/`、作業ディレクトリ、手元でコンパイルした `solver` は、Git の管理対象から除外しています。

---

## 使い方

### 愚直解と入力仕様を書く

`problem.cpp` に、入力を引数で受け取り、答えを返す関数を書きます。例えば、文字列の部分列 `AB` を数えるなら次のとおりです。

```cpp
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;
namespace dp = naive2dp;
using F = dp::ModInt<1000000007>;

F naive(string_view s) {
    F ans(0);
    for (size_t i = 0; i < s.size(); ++i)
        for (size_t j = i + 1; j < s.size(); ++j)
            if (s[i] == 'A' && s[j] == 'B') ans += F(1);
    return ans;
}

int main() {
    return dp::run(naive, dp::sized(dp::word("AB", 1, 200000)));
}
```

入力仕様の数値は、問題の最小値・最大値を指定します。愚直解は、この範囲のうち小さい入力を渡されたときに答えられれば使えます。戻り値は、例えば `bool` なら `0/1`、整数なら正確な整数、`ModInt<P>` または ACL の素数法の `static_modint<P>` ならその法での余り、`Rational` なら厳密な有理数になります。到達不能は `optional<整数型>` の空値で表し、`IMPOSSIBLE` と出力します。

| 入力 | 指定 | `naive` に渡る値 |
|---|---|---|
| `S` | `dp::word("AB", 1, 200000)` | `string_view` または `const string&` |
| `N S` | `dp::sized(dp::word("AB", 1, 200000))` | 文字列 |
| `N` と `A_1 ... A_N` | `dp::array(dp::integer(1, 1000000000), 1, 200000)` | `const vector<long long>&` または `const vector<int>&` |
| `N` と `1..N` の順列 | `dp::permutation(1, 200000)` | `const vector<long long>&` または `const vector<int>&` |
| `S K`。答えは `S` を `K` 回連結した列で求める | `dp::repeat(dp::word("01?", 1, 100000), dp::integer(1, 1000000000))` | 連結後の文字列。提出コードは行列累乗を使う |
| `N Q S` と `Q` 組の `i c`。更新ごとに列全体の答えを出力 | `dp::point_updates(dp::word("01?", 1, 100000), 100000)` | 更新後の文字列 |
| 先頭にテストケース数 `T` がある文字列・整数列・木 | `dp::cases(入力仕様)` | テストケースごとの入力 |
| `N M A_1 ... A_N`。法 `M` が実行時に決まる | `dp::runtime_modulus(dp::array(...))` | 数列。愚直解は法を取る前の整数を返す |
| `N` | `dp::integer(lo, hi)` | 非負整数。数列の漸化式や 2 進・10 進表現上の遷移を探索 |
| `N M ...` | `dp::axes({dp::integer(...), dp::integer(...)})` | 軸順の `vector<size_t>` |
| `N K S` または `N K A_1 ... A_N` | `dp::indexed(dp::word(...), dp::integer(...))` または `dp::indexed(dp::array(...), dp::integer(...))` | 列と K、または列を受けて K ごとの値のベクトルを返す関数 |
| `N` と 1 始まりの辺 | `dp::tree(1, Nmax)` | `const dp::RootedTree&`。頂点 0 が根で、その `parent` は -1。整数ラベルは `dp::labeled(...)` で指定 |
| `H W` と H 行の文字列 | `dp::grid(".#", dp::integer(1, Hmax), dp::integer(1, Wmax))` | `const vector<string>&`。学習器は高さ・幅 1 の部分長方形も観測する。端点が空きマスなら `g.first = g.last = '.'` |
| `N Q S` と Q 個の操作 | `dp::queries(dp::word(...), dp::integer(Qmin, Qmax), {1, 2})` | 初期文字列と入力順の `vector<dp::Query>` |

添字付き入力でベクトルを返す場合、要素 `k` が K = k の答えで、省略した末尾の係数を 0 と扱います。例えば ARC119 F は `auto in = dp::indexed(dp::word("AB?", 1, 3999), dp::integer(1, 2000));` とし、`in.length_offset = 1;` で先頭の N が文字数 + 1 であることを指定します。`in.index_bounds = [](size_t n) { return dp::integer(1, (n + 2) / 2); };` の n は文字数です。これで `run(naive, in)` に全 K の答えを返す愚直解を渡せます。

### 愚直解の条件

愚直解は、次の条件を満たす必要があります。

- **標準入出力を使わない。** 入力の読み込みと出力は、ライブラリが行います。既存の愚直解がある場合は、計算部分を関数に取り出します。
- **宣言した入力仕様に合う小さな入力に答える。** 例えば `dp::array(...)` では重複や未整列の配列も渡されます。入力が順列なら `dp::permutation(...)`、有効な K が文字数で決まるなら `index_bounds` を使い、愚直解が前提とする制約を伝えます。
- **同じ入力には同じ答えを返す。** 乱択は使わないでください。
- **小さい入力に対して十分速い。** 合計で数千〜数万回呼ばれます。`static` 変数でのメモ化も使えます。

雛形と生成コードは `#include <bits/stdc++.h>` と `using namespace std;` を使うため、`std::` を省略して書けます。

### クエリ列を受ける愚直解

ABC322 F の例です。文字列を書き換える操作と答えを追加する操作を、実際の入力と同じ順に実行します。`Query` のフィールドは `type, l, r` で、位置は 1 始まり、区間は両端を含みます。

```cpp
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;
namespace dp = naive2dp;

vector<int> naive(string s, const vector<dp::Query>& qs) {
    vector<int> answers;
    for (auto [type, l, r] : qs) {
        if (type == 1) {
            for (int i = l - 1; i < r; ++i) s[i] = s[i] == '0' ? '1' : '0';
        } else {
            int best = 0, run = 0;
            for (int i = l - 1; i < r; ++i) {
                run = s[i] == '1' ? run + 1 : 0;
                best = max(best, run);
            }
            answers.push_back(best);
        }
    }
    return answers;
}

int main() {
    return dp::run(naive, dp::queries(dp::word("01", 1, 500000),
                                     dp::integer(1, 100000), {1, 2}));
}
```

学習器は短い操作列を実行し、どのタグで出力が増えるかを調べます。区間の観測を一種類、更新を複数種類扱えます。更新候補は両端の交換、一点への文字代入、各文字を一律に写し替える区間更新です。一律の写像は 4 文字以下の文字集合で探索します。更新後の区間への質問、続けて更新した場合の答え、生成したセグ木の入出力を照合します。

- ABC223 F のように常に `l < r` なら `in.distinct_endpoints = true;`、タグ 2 が必ず現れるなら `in.required_tag = 2;` と指定します。`vector<bool>` を `No / Yes` で出力するには `in.boolean_words = {{"No", "Yes"}};` を使います。
- 入力が `tag i c` のタグは `in.point_character_tags = {tag};` に含めます。愚直解で `char(q.r)` が入力の文字です。
- `./learn.sh --explain` で採用した区間状態とタグごとの操作を確認できます。C++ からは `learn(naive, in)`、`verify(*result.model, naive, in)`、`emit_cpp(result, in)` が使えます。

### 探索と集計から DP を生成する

選び方や集計を次の組み合わせで書くと、`./naive.sh` は列挙し、`./learn.sh` は等価な DP を生成します。例えば ARC125 D は「取り出し方が一意な部分列を数える」と記述できます。

```cpp
using F = dp::ModInt<998244353>;

int main() {
    return dp::run(dp::count_unique<F>(dp::subsequences()),
                   dp::array(dp::integer(1, 200000), 1, 200000));
}
```

| 求めるもの | 記述 | 変換後 |
|---|---|---|
| 取り出し方が一意な非空部分列の個数 | `dp::count_unique<F>(dp::subsequences())` | 同値要素の制約と区間和 |
| 区間を置換して得られる得点の種類数（ARC137 B） | `dp::distinct_count(dp::intervals(), dp::scores({0, 1}, {1, 0}))` | 区間の得点差の最小値・最大値。1要素を追加したときの得点差が -1、0、1 の場合 |
| 隣接する区間を結合する最小費用（EDPC N） | `dp::min_cost(dp::binary_splits(), dp::interval_sum())` | 区間 DP |
| 単調部分列の最適得点 | `dp::max_score(dp::increasing_subsequences(), dp::weight(2, -1))` | 値の範囲最大。各要素の得点は `2*x-1`、空の列も選べる |
| 総和が `K` の部分集合の個数 | `dp::count<F>(dp::subsets(), dp::sum_equals())` と `dp::indexed(dp::array(...), dp::integer(0, Kmax))` | 到達添字だけを保持する DP、配列 DP、または畳み込み。入力は `N K` と数列 |
| 各頂点を含む連結な頂点集合の個数（EDPC V） | `dp::connected_subtrees()` と `dp::runtime_modulus(dp::tree(1, 100000))` | 全方位木 DP。入力は `N M` と 1 始まりの辺 |

### サンプルで確かめて提出コードを作る

まず `./naive.sh [問題.cpp]` で愚直解をビルドして実行し、問題文のサンプル入力を貼り付けて期待出力と比べます。愚直解で扱える大きさの入力で試してください。2 回目以降や、ファイルに保存した入力には `./naive` を使えます。

```sh
./naive.sh
./naive < sample.in
```

標準の入力形式では、`./naive` は 1 ケースを処理して終了します。ソースを変更したら、`./naive.sh` でビルドし直してください。

次に `./learn.sh [問題.cpp]` で提出コードを生成します。`learn.sh` は次の順に処理し、すべて通ったときだけ、現在のディレクトリの `solver.cpp` を書き換えます。

1. 愚直解に小さな入力を問い合わせ、モデルを学習・検証する
2. 提出コードを生成してコンパイルする
3. 学習器が再実行用に保存した入出力と、`--samples` で指定したすべてのサンプルについて、提出コードの出力を照合する。比較は空白で区切った語ごとに行うので、空白・改行の違いは無視される

```sh
./learn.sh --samples samples    # samples/1.in と samples/1.out のような組も照合する
head -1 solver.cpp              # // naive2dp: Validated などと表示される
```

| オプション | 意味 |
|---|---|
| `--samples DIR` | `DIR` の `*.in` と、同じ名前の `*.out` の組で、提出コードの出力を照合する |
| `--explain` | 試した学習器ごとの結果・状態数・問い合わせ数と、採用した候補を表示する（[学習結果を詳しく見る](#学習結果を詳しく見る)） |
| `--deep` | 学習と検証の予算を 10 秒から 300 秒に増やす。愚直解の実行時間によっては、より長い入力も試せる |
| `--no-analyze` | [愚直解のソース解析](#愚直解のコードを解析する)を省く |

学習と検証の予算は、既定で 10 秒・512 MiB です。コンパイルの時間は含みません。この予算と `--deep` は、`run(naive, 入力仕様)` と探索と集計の API に適用されます。[詳細な問題型](#詳細な問題型を使う)の `run(problem)` は `Options` の設定に従います（既定 300 秒）。

学習・ビルド・照合のいずれかに失敗すると、理由を標準エラー出力に表示し、非ゼロの終了コードを返します。このとき新しい `solver.cpp` は書き出されず、既存の `solver.cpp` もそのまま残ります。対処は[うまくいかないとき](#うまくいかないとき)を参照してください。

成功したら、[結果の信頼度](#結果の信頼度)の確認をしてから提出します。

### 愚直解のコードを解析する

GCC でビルドし、GCC のプラグイン用ヘッダと GMP のヘッダが使える環境では、`learn.sh` は既定で愚直解のソースを解析します。GCC の中間表現から入力値の使われ方を調べ、配列の要素をループの添字や長さと区別して追跡します。入力値同士の等値比較なら値ごとの状態、大小比較なら順序に基づく遷移、算術演算なら多項式遷移を先に試します。入力値の使い道が定数との比較に限られる場合は、比較結果が変わる境界で値域を分割します。同じ区間の値を一つの記号として、文字列 DP を学習します。関数名は自由です。

解析は候補の順番と問い合わせに使います。例えば入力値を `123456789` と比較するコードでは、その値と前後の値を検証します。判断できない呼び出しに入力値を渡す場合などは、入出力からの探索に戻ります。どの候補も愚直解との検証が必要です。入力の範囲や読み取り方は、引き続き `dp::array(...)` などで指定します。

```sh
./learn.sh --explain    # 「愚直解の解析: …」「観測した依存関係 …」の行に解析結果が表示される
```

`--no-analyze` はソース解析を省き、同じ愚直解を実行して学習します。プラグインを使えない環境では、入出力から候補を探索します。

### ソースファイルを指定する

どちらのスクリプトも、引数にソースの相対パスまたは絶対パスを指定できます。省略すると、実行したディレクトリの `problem.cpp` を使います。

```sh
./naive.sh abc111/a.cpp
./learn.sh abc111/a.cpp
```

`naive` と `solver.cpp` は、コマンドを実行したディレクトリに作られます。例えば次のコマンドは、`work/a.cpp` から `work/naive` と `work/solver.cpp` を作ります。

```sh
cd /path/to/work
/path/to/naive2dp/naive.sh a.cpp
/path/to/naive2dp/learn.sh a.cpp
```

ビルドは、コマンドを実行したディレクトリに一時的に作る `.naive2dp.XXXXXX` で行い、終了時に削除します。コンパイラ・Boost・clang-format・追加の include パスなどの設定は、どこから実行してもライブラリの `build/` から読みます（[ビルドと外部プロジェクトでの利用](#ビルドと外部プロジェクトでの利用)）。

---

## うまくいかないとき

`./learn.sh` が失敗すると、理由が標準エラー出力に表示されます。`run(naive, 入力仕様)` では、`NotFound` は予算内に採用できるモデルが見つからなかったこと、`OracleError` は愚直解の失敗や入力仕様の誤りを表します。学習器によっては理由だけを表示します。`./learn.sh --explain` を付けると、試した学習器ごとの理由と反例も表示されます。

### learn.sh と入力仕様のメッセージ

| 表示・症状 | 主な原因 | 対処 |
|---|---|---|
| `提出コードが生成されませんでした` | 学習用ソースの `main` が何も出力せずに正常終了した。例えば、`run` の代わりに `learn` を呼んで `return 0;` している | `main` から `run(...)` の戻り値を返す |
| `提出コードが検証に失敗しました` と入力の内容 | 生成した提出コードの出力が、検証用の入力やサンプルの期待出力と一致しなかった | 表示された入力で `./naive` の出力を確かめる。サンプルの `.out` が正しいかも確認する。どちらも正しければ、[対象外](#できないこと)の問題の可能性がある |
| `検証用の出力が見つかりません` | `--samples` のディレクトリに、`.in` と同じ名前の `.out` がない | `.out` を用意する |
| `追加検証で不一致: （入力）` | 学習したモデルが、学習に使っていない入力で愚直解と一致しなかった | 小さい入力にだけ合うモデルだった。[対象外](#できないこと)の可能性が高い |
| `文字列の DP を復元できませんでした`・`数列の DP を復元できませんでした` | どの学習器もモデルを得られなかった | `--explain` で学習器ごとの理由を確認する |
| `Hankel query exceeds the oracle size limit` など、下の表の学習器のメッセージ | 採用できる候補がなく、試した学習器の理由が表示された | 下の表を参照する。`run(naive, 入力仕様)` の学習範囲は自動で決まるため、`oracle_max_length` の代わりに、愚直解を速くするか `--deep` を試す。より長い入力が必要なら、[詳細な問題型](#詳細な問題型を使う)で `oracle_max_length` を指定する |
| `有効な小入力が学習範囲にありません` | 入力仕様の最小の長さが大きく、愚直解に渡せる小さい入力がない | 指定した下限が問題文どおりか確認する。下限が正しい場合は、その長さを扱える詳細な問題型を検討する |
| `入力の値域が vector<int> に収まりません` | `vector<int>` を受け取る愚直解に、`int` を超える値域を指定した | 愚直解の引数を `const vector<long long>&` にする |
| `実行時の法を指定するには愚直解が正確な整数を返す必要があります` | `dp::runtime_modulus(...)` を指定したのに、愚直解が `ModInt` などを返している | 愚直解が法を取る前の整数を返すようにする |
| `到達不能を含む答えには繰り返し・更新を適用できません` | `optional` を返す愚直解に、`dp::repeat(...)`・`dp::point_updates(...)` を指定した | 対象外 |
| `文字集合に空または重複があります`・`文字列の長さの範囲を確認してください` など | 入力仕様の誤り | 表示に従って入力仕様を直す |

### 学習器のメッセージ

[詳細な問題型](#詳細な問題型を使う)の `run(problem)` は、次の理由をそのまま表示します。`run(naive, 入力仕様)` でも、`NotFound` などに続けて表示されることがあります。

| 表示・症状 | 主な原因 | 対処 |
|---|---|---|
| `Hankel query exceeds the oracle size limit`（数値列では `numeric query exceeds ...`、木では `tree context exceeds ...`） | 学習に必要な入力が、各型の愚直解のサイズ上限より大きい。または、対象の形の DP が存在しない | `oracle_max_length` を少しずつ増やす。増やし続けても成功しない場合は、[対象外](#できないこと)の可能性が高い |
| `learning/verification time budget exhausted` | 愚直解が遅い、または学習範囲が大きすぎる | 愚直解を速くする（メモ化など）、`oracle_max_length` を減らす、[`Options::time_limit`](#予算と検証の設定) を増やす。`run(naive, 入力仕様)` では `--deep` を使う |
| `accounted memory budget exhausted`・`process resident memory budget exhausted` | メモリの予算（既定 512 MiB）を超えた | 学習範囲を減らす、`Options::memory_limit` を増やす |
| `state budget exhausted`（`numeric state ...`・`tree state ...` を含む） | 状態数が `Options::max_states`（既定 512）の上限に達した | 型の選び方を見直すか上限を増やす。入力の上限を増やすたびに状態数が増え続けるなら、対象外の可能性がある |
| `subsequence contributions need more than adjacent comparisons`・`adjacent comparisons do not determine the answer` | `OrderedNumericProblem`・`PermutationProblem` で、答えが[隣接比較・部分列の寄与](#orderednumericproblem)のどちらの形でも表せない | 対象外。答えが値そのものに依存するなら `NumericProblem` などを検討する |
| `no recurrence passed validation ...` | `SequenceProblem` で、設定した階数・次数の範囲内に検証を通る漸化式が見つからない | `oracle_max_index` を増やし、`Options::max_recurrence_order`・`max_degree` を確認する。分割数のように、対象の漸化式で表せない数列は扱えない |
| `oracle input ...: （例外の内容）` | 愚直解が例外を投げた | 空の入力を含め、学習範囲のすべての入力で答えを返すようにする |
| `alphabet and oracle are required` | `alphabet` または `oracle` が未設定 | 設定を追加する |
| `observed rank exceeds the declared dimension upper bound` | `dimension_bound` が実際の状態数より小さい | `dimension_bound` を外すか増やす |
| `could not run clang-format` | clang-format が見つからない | CMake の `NAIVE2DP_CLANG_FORMAT` か、環境変数 `NAIVE2DP_CLANG_FORMAT` で指定する |
| `./naive` で「独自の入力形式には run(problem, naive_main) で…」 | Custom の入出力なのに、愚直解用の入出力処理がない | [`run(problem, naive_main)`](#独自の入出力-custom) を使う |
| `Validated` なのに、大きな入力で答えが合わない | 対象外の問題か、学習範囲が小さすぎる | `--explain` で状態数を確かめる。詳細な問題型では、`oracle_max_length` を増やして状態数の変化を見る（[結果の信頼度](#結果の信頼度)） |
| 生成コードが `out_of_range` で終了する | 入力が `max_index` や P の範囲を超えた | 本番の範囲の設定を見直す |

---

## 詳細な問題型を使う

`WordProblem` などの型を設定して `run(problem)` を呼ぶと、学習器を直接指定できます。`run(naive, 入力仕様)` にない、次のような設定が必要な場合に使います。

- パラメータ付き文字列に `ParametricWordProblem` を直接指定するなど、試す学習器を固定したい場合
- 素数でない固定の法での出力（`output_modulus`）
- [独自の入出力](#独自の入出力-custom)
- 学習中に愚直解へ渡す入力の大きさ（`oracle_max_length` など）

`naive.sh`・`learn.sh` の使い方は同じです。ただし、`run(naive, 入力仕様)` とは次の点が異なります。

- 学習中に愚直解へ渡す入力の範囲を、自分で設定します（手順 3）。
- 指定した問題型の中でモデルを探索します。例えば `WordProblem` で `boolean_output` を有効にすると、同じ問題型の中で DFA も試します。
- 予算は `Options` に従い、既定は 300 秒です。`--deep` は効きません。
- `learn.sh` が提出コードの出力を照合するのは、`--samples` のサンプルだけです。検証用の入力は記録されません。

### 手順 1：愚直解を関数にする

1 ケース分の入力を引数で受け取り、答えを返す関数を書きます。

```cpp
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;

using F = naive2dp::ModInt<1000000007>;

// 部分列 AB の個数を数える愚直解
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

愚直解は[愚直解の条件](#愚直解の条件)を満たす必要があります。加えて、次の点に注意します。

- **問題型が要求する入力に答える。** 型を直接設定すると、空文字列や空の配列、`n = 0` を問い合わせる型があります。
- **学習範囲のすべての入力に答える。** `alphabet` の記号の任意の並び、`minimum` 以上 `maximum` 以下の任意の値の配列（重複や未整列を含む）などが渡されます。

### 手順 2：問題型を選ぶ

愚直解に何を渡すかと、答えの種類で型を選びます。型はすべて `naive2dp::` 名前空間にあります。

```text
愚直解に渡すものは？
├─ 文字列 S
│   ├─ 答えが最小値・最大値（到達不能もありうる） ……… TropicalWordProblem
│   ├─ 答えが添字 K ごとに決まる（「和がちょうど K」など） … IndexedWordProblem<F>
│   ├─ 全体で共通の整数 P も使う（基数・重みなど） ……… ParametricWordProblem<F>
│   ├─ 正確な整数、または素数でない法で答える ………… IntegerWordProblem
│   ├─ 文字の一致・大小だけで答えが決まる …………… OrderedNumericProblem<F>（文字を数値に置き換える）
│   └─ 上記以外（mod 素数の数え上げ・判定） …………… WordProblem<F>
├─ 数値の配列 A
│   ├─ 1..N の順列しか受け付けない ………………………… PermutationProblem<F>
│   ├─ 値の大小・等号関係だけで答えが決まる …………… OrderedNumericProblem<F>
│   ├─ 答えが最小値・最大値 …………………………………… TropicalNumericProblem
│   ├─ 答えが添字 K ごとに決まる ……………………………… IndexedNumericProblem<F>
│   └─ 値の積や和で答えが決まる ……………………………… NumericProblem<F>
├─ 根付き木 ……………………………………………………………… TreeProblem<F>
├─ 整数 N だけ ……………………………………………………… SequenceProblem<F>
└─ 整数の組 (N, M, ...) …………………………………………… MultiSequenceProblem<F>
```

入力に含まれる整数が、文字列の長さ N のように他の入力から分かる値なら、愚直解の引数に含める必要はありません。複数テストケースの `T` のように入出力だけに使う値は、[Custom](#独自の入出力-custom) で読み込みます。

各型の詳細は[問題型リファレンス](#問題型リファレンス)を参照してください。

### 手順 3：学習範囲と本番の範囲を設定する

問題型に応じて、「学習中に愚直解へ渡す入力の範囲」と「本番の入力の範囲」を設定します。

| 設定の例 | 意味 |
|---|---|
| `oracle_max_length`（木は `oracle_max_nodes`、数列は `oracle_max_index`） | 学習中に愚直解へ渡す入力の最大サイズ。1 回の問い合わせの大きさで、回数ではない |
| `max_length`（木は `max_nodes`、数列は `max_index`） | 本番の入力の最大サイズ |
| `alphabet`・`minimum`・`maximum`・`labels` | 入力に現れる記号や値の範囲。学習中は、この範囲の入力だけを問い合わせる |

すべての型が同じメンバを持つわけではありません。例えば `TropicalNumericProblem` には `max_length` がありません。各型の設定例を参照してください。

`oracle_max_length` は、型ごとの既定値（多くは 6〜12）から始めます。

- 学習に失敗して `Hankel query exceeds the oracle size limit` などと表示されたら、少しずつ増やします。
- 時間切れになったら、愚直解を速くするか、値を減らします。
- 成功した場合も、値を増やして状態数が変わらないことを確かめると安心です（[結果の信頼度](#結果の信頼度)）。

設定したら、[サンプルで確かめて提出コードを作る](#サンプルで確かめて提出コードを作る)と同じ手順で `naive.sh`・`learn.sh` を実行します。

---

## 問題型リファレンス

### 一覧

| 型 | 愚直解の形 | 学習できる DP | 生成コードの計算量 | 標準の入力形式 |
|---|---|---|---|---|
| [`WordProblem<F>`](#wordproblem) | `F(string_view s)` | 文字ごとの線形な遷移 | O(N·(d + z)) | `N S` |
| [`IntegerWordProblem`](#integerwordproblem) | `Integer(string_view s)` | 同上（整数係数） | O(N·(d + z)) | `N S` |
| [`ParametricWordProblem<F>`](#parametricwordproblem) | `F(string_view s, long long p)` | 同上。係数が P の多項式 | O(N·(d + z)·(p + 1)) | `N P S` |
| [`IndexedWordProblem<F>`](#indexedwordproblem) | `F(string_view s, size_t k)` | 同上。係数を生成関数で表す | O(N·(K + 1)·(d + z)·(p + 1)) | `N K S` |
| [`TropicalWordProblem`](#tropicalwordproblem) | `optional<Integer>(string_view s)` | 加算と min/max の遷移 | O(N·(d + z)) | `N S` |
| [`NumericProblem<F>`](#numericproblem) | `F(const NumericWord& a)` | 係数が値の多項式の線形な遷移 | O(N·(d + z)·(p + 1)) | `N`、N 個の値 |
| [`OrderedNumericProblem<F>`](#orderednumericproblem) | `F(const NumericWord& a)` | 値の大小関係による遷移 | O(N log N + N·d·log N + N·z) | `N`、N 個の値 |
| [`PermutationProblem<F>`](#permutationproblem) | `F(const NumericWord& p)` | 同上（順列のみ） | 同上 | `N`、順列 |
| [`IndexedNumericProblem<F>`](#indexednumericproblem) | `F(const NumericWord& a, size_t k)` | 4 種類の決まった形 | O(N·(K + 1)) | `N K`、N 個の値 |
| [`TropicalNumericProblem`](#tropicalnumericproblem) | `optional<Integer>(const NumericWord& a)` | 値の区分的な一次式による min/max | O(N·(d + z)) | `N`、N 個の値 |
| [`TreeProblem<F>`](#treeproblem) | `F(const RootedTree& t)` | 子の状態を結合する木 DP | O(N·(d + z))（重み付きは次数にも依存） | `N`、必要ならラベル、辺 |
| [`SequenceProblem<F>`](#sequenceproblem) | `F(size_t n)` | 線形漸化式 | O(d² log N) または O(N·d·(p + 1)) | `N` |
| [`MultiSequenceProblem<F>`](#multisequenceproblem) | `F(const vector<size_t>& point)` | 軸ごとの線形漸化式 | 場合による | 軸の順に整数 |

- `d` は学習したモデルの次元、`z` は遷移行列や結合テンソルの非零係数の数、`p` は係数の多項式の最大次数です。比較学習では、値ごとに `d` 次元の状態を保持する場合があります。
- 計算量は主な遷移処理の目安です。多倍長整数・有理数の演算自体にかかる時間は別に必要です。
- `NumericWord` は `std::vector<long long>` の型別名です。
- 「標準の入力形式」は、Custom を指定しないときの形式です。

以下の設定例は `main` の中に書き、最後に `return naive2dp::run(problem);` を呼びます。`naive` は、各節で示す形の関数として `main` の外に定義します。`F` は次の型別名とします。

```cpp
using F = naive2dp::ModInt<998244353>;
```

### WordProblem

文字列 `S` から答えを 1 つ求める、数え上げや判定の問題に使います。

次の 3 つを満たす DP を学習します。

1. **入力を 1 要素ずつ順に読んで計算する。** 文字列なら先頭から 1 文字ずつ読みます。
2. **状態の数が入力の大きさによらず一定である。** 「直前の文字」や「ここまでの個数を 3 で割った余り」の状態数は一定です。一方、「ここまでの括弧の深さ」の状態数は入力が長いほど増えます。
3. **遷移が線形である。** 各状態の次の値を、現在の状態の定数倍の和で求めます。係数は読んだ文字ごとに決まります。

- **愚直解**：`F naive(std::string_view s)`
- **学習できる DP**：1 文字読むごとに、状態ベクトルに文字ごとの行列を掛ける DP（重み付きオートマトン）
- **生成コード**：`evaluate(S)`、O(N·(d + z))
- **既定値**：`oracle_max_length = 12`

```cpp
naive2dp::WordProblem<F> problem;
problem.alphabet = "AB";        // 入力に現れる全記号を重複なく並べる。'?' も現れるなら "AB?"
problem.oracle = naive;
problem.oracle_max_length = 12;
problem.max_length = 200000;
```

入力形式は `io` で選びます。どの形式でも、愚直解の引数は文字列だけです。空白区切りと改行区切りのどちらも読み込めます。

| `io` | 入力形式 |
|---|---|
| `WordIO::LengthWord`（既定） | `N S` |
| `WordIO::Word` | `S` |
| `WordIO::LengthModulusWord` | `N M S`（`IntegerWordProblem` で実行時に法を読むとき） |
| `WordIO::Custom` | 自分で書く（[Custom](#独自の入出力-custom)） |

**桁 DP**：整数 S 以下の数を数える問題は、S を数字列として受け取り、`alphabet = "0123456789"` とします。学習中は `007` のように先頭が `0` の文字列も問い合わせるので、数値として解釈して答えてください。

**判定問題**：答えが 0 か 1 の問題では、`problem.boolean_output = true;` を指定できます。学習中に愚直解の戻り値が 0・1 であることを確認し、状態遷移表（DFA）の学習も試します。採用できた場合は DFA の形で出力し、それ以外は線形なモデルを使います。`Yes`・`No` で出力する問題では、Custom で `evaluate(S) == naive2dp::V(1)` を判定して出力します。

### IntegerWordProblem

文字列に対する答えを、mod を取らずに正確な整数で求める場合や、素数でない法で出力する場合に使います。

- **愚直解**：`naive2dp::Integer naive(std::string_view s)`。`Integer` は多倍長整数です。
- **学習できる DP**：`WordProblem` と同じで、係数が整数のもの
- **生成コード**：`evaluate(S)`、O(N·(d + z))

```cpp
naive2dp::IntegerWordProblem problem;
problem.alphabet = "AB";
problem.oracle = naive;
problem.oracle_max_length = 12;
problem.max_length = 200000;
// problem.output_modulus = 1000000000;   // 64 ビット以下の任意の法で出力する（素数でなくてよい）
```

実行時に法を入力から読む場合は、`runtime_modulus = true` と `io = naive2dp::WordIO::LengthModulusWord` を指定します。入力形式は `N M S` になります。`io` は `WordProblem` と同じように選べます。

### ParametricWordProblem

文字列 `S` に加えて、全体に共通する整数パラメータ `P` を受け取る問題に使います。例えば「`0`・`1` からなる文字列を P 進数として読んだ値」なら、`S = "101"`、`P = 3` の答えは `10` です。

- **愚直解**：`F naive(std::string_view s, long long p)`。この例では、先頭から `value = value * F(p) + F(c - '0')` を繰り返します。空文字列の値は `0` です。
- **学習できる DP**：`WordProblem` と同じ形で、遷移の係数が P の多項式であるもの。P の範囲（`maximum - minimum`）が 32 未満なら、P の値ごとに別のモデルを学習します。
- **生成コード**：`evaluate(S, P)`、O(N·(d + z)·(p + 1))。範囲外の P では例外 `out_of_range` を投げます。

```cpp
naive2dp::ParametricWordProblem<F> problem;
problem.alphabet = "01";
problem.minimum = 2;            // P の範囲
problem.maximum = 1000000000;
problem.oracle = naive;
problem.oracle_max_length = 8;
problem.max_length = 200000;
```

愚直解は、短い文字列について、範囲内のどの P でも動く必要があります。標準の入力形式は `N P S` です。この例の答えの法は `F` の 998244353 で、P は入力を読む基数です。

### IndexedWordProblem

文字列 `S` について、「選んだ個数」「値の合計」などの値 `K` ごとに答えがある問題に使います。学習器は、K ごとの答えを係数に並べた多項式（生成関数）としてまとめて扱います。

- **愚直解**：`F naive(std::string_view s, std::size_t k)`。指定された `k` に対する答えを 1 つ返します。
- **学習できる DP**：`WordProblem` と同じ形で、遷移の係数が生成関数の変数に関する多項式であるもの。K は取り出す係数の添字です。
- **生成コード**：`evaluate(S, K)`。O(N·(K + 1)·(d + z)·(p + 1)) 程度です。

例として、文字 `A` の値を 1、`B` の値を 2 とします。文字列の位置をいくつか選び、値の合計がちょうど `K` になる選び方を数えます。`S = "ABA"`、`K = 2` の答えは、真ん中の `B` だけを選ぶか、両端の `A` を選ぶかの `2` です。次のソースは、そのまま `problem.cpp` として使えます。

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

標準の入力形式は `N K S` です。入力 `3 2` と `ABA` に対して、愚直解・生成コードともに `2` を出力します。

| 設定 | 意味 | 上の例 |
|---|---|---|
| `support_bound(s)` | 文字列 `s` で答えが非零になりうる K の上界。これを超える K では答えが必ず 0 | 全文字の値の合計。`"ABA"` なら 4 |
| `max_support` | 学習中に扱ってよい上界の最大値。各問い合わせで、`support_bound(s)` がこれ以下である必要がある | 4000 |

`support_bound` は十分大きい上界でも構いません。上の例なら `2 * s.size()` も有効です。学習中は、各文字列について `k = 0` から `support_bound(s)` までを評価します。愚直解は、上界を超える K や空文字列にも答えを返してください。この例の空文字列では、`k == 0` のときだけ `1` を返します。`max_support` は、本番の K を制限する設定ではありません。

`ParametricWordProblem` の P は、各文字の計算に共通して使う値です。一方、こちらの K は、生成関数のどの係数を答えにするかを指定します。部分和や選んだ個数を数える DP では、まずこの型を検討してください。

### TropicalWordProblem

文字列に対して、操作回数・費用・得点などの最小値または最大値を求める問題に使います。例えば「`0`・`1` からなる列の隣り合う 2 文字を同時に反転して、すべて `0` にする最小回数」です。`"101"` は 2 回で実現できますが、`"100"` は実現できません。

- **愚直解**：`std::optional<naive2dp::Integer> naive(std::string_view s)`。この例なら BFS で最小回数を求め、到達不能なら `std::nullopt` を返します。空文字列の答えは `Integer(0)` です。
- **学習できる DP**：1 文字読むごとに、各状態に定数を足したものの min または max を取る DP（min/max-plus オートマトン）。一般の問題について、学習の収束や最小の状態数は保証していません。
- **生成コード**：`evaluate(S)` が `std::optional` を返します。O(N·(d + z))

```cpp
naive2dp::TropicalWordProblem problem;
problem.alphabet = "01";
problem.oracle = naive;
problem.minimize = true;        // true なら最小化、false なら最大化
problem.oracle_max_length = 10;
problem.max_length = 200000;
```

標準の入力形式は `N S` で、`io` も指定できます。標準の出力は、到達可能ならその値、到達不能なら `IMPOSSIBLE` です。`-1` などを出力する問題では、Custom を使います。

### NumericProblem

`A = [A_1, ..., A_N]` のような数値の配列を受け取り、値の積や和で答えが決まる問題に使います。

- **愚直解**：`F naive(const naive2dp::NumericWord& a)`
- **学習できる DP**：要素 `x` を読むごとに、状態ベクトルに行列を掛ける DP。行列の各係数は `x` の多項式（既定で 8 次まで）です。すべての `i < j` に対する `A_i × A_j` の和や、部分列の積の総和などが対象です。
- **学習できない例**：大小比較を使う DP（[`OrderedNumericProblem`](#orderednumericproblem) が候補）、広い値域で `A_i` の偶奇・剰余で分岐する DP や `2^{A_i}` を使う DP
- **生成コード**：`evaluate(A)`、O(N·(d + z)·(p + 1))
- **既定値**：`oracle_max_length = 8`

例えば、すべての `i < j` に対する `A_i × A_j` の和は、`A = [1, 2, 3]` なら `1×2 + 1×3 + 2×3 = 11` です。愚直解は二重ループで計算し、空の配列には `0` を返します。

```cpp
naive2dp::NumericProblem<F> problem;
problem.minimum = 0;            // 各要素の値域
problem.maximum = 1000000000;
problem.oracle = naive;
problem.oracle_max_length = 8;
problem.max_length = 200000;
```

標準の入力形式は、`N` に続く N 個の値です。学習中は、空の配列や、重複・未整列の値を含む配列も問い合わせます。愚直解が順列しか受け付けない場合は、[`PermutationProblem`](#permutationproblem) を使います。

`NumericProblem<naive2dp::Integer>` で整数の答えも扱えます。この場合は `output_modulus` と `runtime_modulus` も使えます。`runtime_modulus = true` のときの入力形式は、`N M` に続く N 個の値です。

### OrderedNumericProblem

答えが値そのものではなく、値の大小関係（`<`・`=`・`>`）だけで決まる数値列の問題に使います。大小関係を保ったまま値を置き換えても、答えが変わらない問題が対象です。重複する値にも対応します。

- **愚直解**：`F naive(const naive2dp::NumericWord& a)`
- **学習できる DP**：次の形のいずれかで小さく表せるもの。学習器は隣接比較、部分列の寄与、端点の順に試します。比較条件や DP の遷移を書く必要はありません。

  | 形 | 答えの決まり方 | 例 |
  |---|---|---|
  | 隣接比較 | 隣り合う要素の比較結果を並べた記号列だけで決まる。例えば `[3, 1, 2, 2]` の記号列は `>` `<` `=` | 減少箇所の数、山の個数 |
  | 端点比較 | 部分列の寄与が長さと先頭・末尾の比較で決まり、長さに関して小さな線形漸化式になる | 先頭が末尾以下の部分列の数 |
  | 部分列の寄与 | すべての部分列の寄与の和で、各部分列の寄与は、その部分列の中で隣り合う要素の比較結果だけで決まる | 転倒数（`>` となる 2 要素の部分列が 1 ずつ寄与する）、狭義単調増加する部分列の個数、異なる部分列の個数 |

- **学習できない例**：
  - 部分列の中で隣り合わない要素の比較が必要な問題（132 パターンの個数など）
  - 寄与の和ではなく最大値で決まる問題（最長増加部分列の長さ）
  - 値そのものを使う積や和

  どの形でも表せないことが分かると、`subsequence contributions need more than adjacent comparisons` などを表示して学習に失敗します。
- **生成コード**：`evaluate(A)`。隣接比較の形なら O(N(d + z))、部分列の形なら座標圧縮と Fenwick 木を使い O(N log N + N·d·log N + N·z) 時間、O(N(d + 1)) メモリです。端点比較の遷移は固定次数で O(N log N) 時間です。
- **既定値**：`oracle_max_length = 8`。部分列の形では部分列を全列挙して問い合わせるので、8 程度から始めます。

次は、転倒数を求める完全な例です。`A = [3, 1, 2, 2]` なら答えは `3` です。

```cpp
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;

using F = naive2dp::ModInt<998244353>;

F naive(const naive2dp::NumericWord& A) {
    F answer(0);
    for (size_t i = 0; i < A.size(); ++i)
        for (size_t j = i + 1; j < A.size(); ++j)
            if (A[i] > A[j]) answer += F(1);
    return answer;
}

int main() {
    naive2dp::OrderedNumericProblem<F> problem;
    problem.minimum = -1000000000;
    problem.maximum = 1000000000;
    problem.oracle_max_length = 8;
    problem.max_length = 200000;
    problem.oracle = naive;

    return naive2dp::run(problem);
}
```

標準の入力形式は、`N` に続く N 個の値です。正確な整数の答えには `OrderedNumericProblem<naive2dp::Integer>`、有理数には `OrderedNumericProblem<naive2dp::Rational>` を使います。愚直解は空の配列にも答えを返してください。

`minimum`・`maximum` は各要素の値域です。英小文字を 0〜25 に置き換える場合のように、狭い範囲も指定できます。学習・検証では、値域の両端の値や、等しい値を多く含む配列も問い合わせます。

#### 一致と大小だけで答えが決まる問題

文字列の問題でも、答えが文字の一致や大小だけで決まるなら、文字を数値に置き換えて `OrderedNumericProblem` を使えます。学習するモデルの次元は値の種類の数によらないため、値が 10^9 まである数列でも、上で説明した形で表せれば学習できます。生成コードでは、現れた値ごとの集計が必要になる場合があります。

英小文字の文字列なら `WordProblem` でも学習できます。ただし、`WordProblem` では文字ごとに別の状態が必要になることがあります。`OrderedNumericProblem` はどの値にも同じ形の状態を使うため、学習するモデルの次元や問い合わせ回数が少なく済むことがあります。下の例（異なる部分列の個数）を現在の実装と既定の設定で学習した一例では、`WordProblem` が 27 次元・問い合わせ約 2 万回、`OrderedNumericProblem` が 1 次元・約 2400 回でした。

部分列の寄与を集計する形では、`OrderedNumericProblem` の次元は、値 1 つあたりの状態の数です。[学習結果を詳しく見る](#学習結果を詳しく見る)の `states` に表示される値も同じ意味です。生成コード全体の状態が 1 個になるわけではなく、現れた値ごとにこの状態を集計します。隣接比較だけで答えが決まる形では、列全体に対してこの次元の状態を保持します。

次は、英小文字からなる文字列 `S` の、異なる空でない部分列の個数を求める完全な例です。`abc` なら 7、`aaa` なら 3 です。

```cpp
#include <bits/stdc++.h>
#include <naive2dp/naive2dp.hpp>

using namespace std;

using F = naive2dp::ModInt<998244353>;

// 異なる空でない部分列の個数を、全列挙で数える
F naive(const naive2dp::NumericWord& A) {
    set<naive2dp::NumericWord> words;
    for (size_t mask = 1; mask < (size_t(1) << A.size()); ++mask) {
        naive2dp::NumericWord word;
        for (size_t i = 0; i < A.size(); ++i)
            if ((mask >> i) & 1) word.push_back(A[i]);
        words.insert(word);
    }
    return F(words.size());
}

int main() {
    naive2dp::OrderedNumericProblem<F> problem;
    problem.minimum = 0;        // 'a' を 0、'z' を 25 とする
    problem.maximum = 25;
    problem.oracle = naive;
    problem.oracle_max_length = 8;
    problem.max_length = 200000;

    // 提出コードの main：文字列 S を読み、数値列に変換して evaluate を呼ぶ
    problem.custom_main = R"cpp(
int main() {
    string S;
    cin >> S;
    vector<long long> A;
    for (char c : S) A.push_back(c - 'a');
    cout << naive2dp::evaluate(A) << '\n';
}
)cpp";

    // 愚直解の main：同じ変換をして naive を呼ぶ
    auto naive_main = [&]() -> int {
        string S;
        cin >> S;
        naive2dp::NumericWord A;
        for (char c : S) A.push_back(c - 'a');
        cout << naive(A) << '\n';
        return 0;
    };

    return naive2dp::run(problem, naive_main);
}
```

この例では、値ごとに 1 次元の状態を持つモデルが学習されます。生成コードの計算量は O(N log N) です。

### PermutationProblem

入力が `1..N` の順列である問題に使います。[`OrderedNumericProblem`](#orderednumericproblem) と同じ学習器を、順列だけの入力で動かします。

- **愚直解**：`F naive(const naive2dp::NumericWord& p)`
- **学習できる DP**：`OrderedNumericProblem` と同じ[比較の形](#orderednumericproblem)。転倒数などは学習できます。
- **学習できない例**：入力が順列でも、これらの形で表せない問題は対象外です。例えば、値と位置を比べる固定点（`p_i = i`）の個数や、132 パターンの個数です。
- **生成コード**：`evaluate(P)`

`PermutationProblem` は、学習・検証で重複する値や `1..N` の範囲外の値を愚直解に渡しません。例えば部分列 `[4, 1]` を調べる場合は、大小関係を保った順列 `[2, 1]` に直して問い合わせます。そのため、愚直解は入力が順列であることを前提に書けます。順列以外の数列も受け付ける愚直解なら、`OrderedNumericProblem` を使っても構いません。値域は順列の定義から決まるため、`minimum`・`maximum` は指定しません。

```cpp
naive2dp::PermutationProblem<F> problem;
problem.oracle = naive;
problem.oracle_max_length = 8;
problem.max_length = 200000;
```

標準の入力形式は、`N` に続く順列の N 個の値です。学習中は空の順列も問い合わせるので、その答えも定義してください。

`max_length` までのすべての順列を検証できた場合は、`Certified` になります。既定の `exhaustive_cases`（2048）では、`max_length` が 6 以下で、かつ `oracle_max_length` 以下の場合です。

### IndexedNumericProblem

数値の配列 `A` と添字 `K` を受け取る問題に使います。例えば「位置をいくつか選び、要素の和がちょうど K になる選び方の数」です。`A = [1, 2, 1]`、`K = 2` の答えは `2` です。

- **愚直解**：`F naive(const naive2dp::NumericWord& a, std::size_t k)`。空の配列では、`k == 0` のときだけ `1` を返します。
- **学習できる DP**：次の 4 種類の形だけです。`(A, K)` を受け取る一般の DP を学習する機能ではありません。

  | 各要素 `A_i` に対する選択 | 求める値 |
  |---|---|
  | 必ず `A_i` を足す | 全要素の和が K なら 1、それ以外は 0 |
  | `0` または `A_i` を足す | 部分集合の和が K になる選び方の数 |
  | `0..A_i` の整数を 1 つ足す | 合計が K になる選び方の数（有界ナップサック型） |
  | 選ばない、または重み `A_i` を掛けて選ぶ | ちょうど K 個選ぶ各部分集合の、重みの積の総和 |

- **生成コード**：`evaluate(A, K)`、O(N·(K + 1))。最後の形で法が 998244353 の場合は、畳み込みによる分割統治も使います。

```cpp
naive2dp::IndexedNumericProblem<F> problem;
problem.minimum = 0;            // 各要素の値域（非負整数）
problem.maximum = 1000000000;
problem.oracle = naive;
problem.oracle_max_length = 6;
problem.oracle_max_value = 6;
problem.oracle_max_index = 24;
```

学習中は、長さが `oracle_max_length` 以下、各要素が `minimum` 以上 `min(maximum, oracle_max_value)` 以下、添字が `0..oracle_max_index` の入力を評価します。標準の入力形式は、`N K` に続く N 個の値です。`IndexedWordProblem` の `support_bound` は不要です。

### TropicalNumericProblem

数値の配列に対して、費用や得点の最小値・最大値を求める問題に使います。例えば「隣り合う位置を同時に選ばずに、選んだ要素の和を最大にする」問題です。何も選ばなくてもよいとすると、`A = [3, 5, 4]` の答えは `3 + 4 = 7`、空の配列の答えは `0` です。

- **愚直解**：`std::optional<naive2dp::Integer> naive(const naive2dp::NumericWord& a)`
- **学習できる DP**：各要素の値に対する区分的な一次式を使い、min/max-plus で遷移する DP。数値を受け取る一般の最適化問題を扱えるわけではありません。
- **生成コード**：`evaluate(A)` が `std::optional` を返します。

```cpp
naive2dp::TropicalNumericProblem problem;
problem.minimum = -1000000000;
problem.maximum = 1000000000;
problem.oracle = naive;
problem.minimize = false;
problem.oracle_max_length = 6;
```

この型には `max_length` のメンバはありません。標準の入力形式は、`N` に続く N 個の値です。到達不能の表し方と `minimize` の意味は、`TropicalWordProblem` と同じです。

### TreeProblem

根付き木を受け取る問題に使います。例えば「隣り合う 2 頂点を同時に選ばない頂点集合（独立集合）の数」です。頂点 3 個で、根から 2 枚の葉へ辺がある木なら、答えは `5` です。

- **愚直解**：`F naive(const naive2dp::RootedTree& t)`。`t.labels[i]` は頂点 i のラベルや重み、`t.parent[i]` は頂点 i の親（0 始まり、根だけ `-1`）です。
- **学習できる DP**：各頂点の状態ベクトルを葉から求め、親の状態に子の状態を 1 つずつ結合していく DP（木オートマトン）
- **学習できない例**：一般の木の最小化・最大化。通常の木の学習器は状態の和と積で子を結合します。
- **生成コード**：Custom からは `evaluate(labels, parent)`、O(N·(d + z))（重み付きは次数にも依存）
- **既定値**：`oracle_max_nodes = 10`

```cpp
naive2dp::TreeProblem<F> problem;
problem.labels = {0};           // 学習で使うラベルの集合。木の形だけを使うなら {0}
problem.oracle = naive;
problem.oracle_max_nodes = 8;
problem.max_nodes = 200000;
```

| 頂点の情報 | 設定 |
|---|---|
| なし（木の形だけ） | `labels = {0}`（既定） |
| 有限個の色 | `labels = {0, 1}; read_labels = true;` |
| 数値の重み | `weight_range = std::pair{0LL, 1000000000LL}; read_labels = true;`。重みの多項式で葉の状態を学習する |

標準の入力形式は、`N` と `N - 1` 本の無向辺です。辺の頂点番号は 1 始まりで、頂点 1 を根とします。`read_labels = true` なら、`N` と辺の間に N 個のラベルを読みます。学習では 1 頂点の木や、鎖・星などさまざまな小さい木を問い合わせるので、それらにも答えを返してください。

### SequenceProblem

入力が非負整数 `N` だけで、答えを数列の第 N 項 `f(N)` とみなせる問題に使います。例えば「長さ N の `0`・`1` 列で、`1` が隣り合わないものの個数」です。`N = 3` なら `000`・`001`・`010`・`100`・`101` の 5 通りです。

- **愚直解**：`F naive(std::size_t n)`。この例なら、短い列を全列挙して条件を調べます。`n = 0` では空の列 1 通りなので `1` を返します。
- **学習できる DP**：有限階の線形漸化式（既定では階数 16 以下）。係数が定数のもの（フィボナッチ数など）と、係数が n の多項式のもの（カタラン数など）を学習します。
- **学習できない例**：分割数のように、定数係数・多項式係数の有限階の線形漸化式で表せない数列
- **生成コード**：`evaluate(N)`。係数が定数なら O(d² log N) で、N が 10^18 程度でも高速です。係数が n の多項式の場合は項を順に計算し、係数の次数を p とすると O(N·d·(p + 1)) かかります。この場合の `max_index` の上限は既定で 10^7 です。`max_index` を超える N では、例外 `out_of_range` を投げます。
- **既定値**：`oracle_max_index = 64`、`max_index = 1000000`

```cpp
naive2dp::SequenceProblem<F> problem;
problem.oracle = naive;
problem.oracle_max_index = 16;
problem.max_index = 1000000000;
```

入力として配列が与えられる問題には、[`NumericProblem`](#numericproblem) を使います。「長さ N の順列のうち条件を満たすものの個数」のように、愚直解の中で全列挙する問題も、答えの数列が漸化式で表せれば対象です。

### MultiSequenceProblem

入力が非負整数の組で、答えを `f(N, M)` などの多変数の数列とみなせる問題に使います。例えば、下・右へ 1 マスずつ進んで `(0, 0)` から `(N, M)` へ行く経路の数です。`N = 2`、`M = 3` なら答えは `10` です。

- **愚直解**：`F naive(const std::vector<std::size_t>& point)`。先に軸の順番を決めます。例では `point[0]` を N、`point[1]` を M とします。
- **学習できる DP**：各軸に沿った線形漸化式で、宣言した軸の順に答えを延長できるもの
- **生成コード**：`evaluate(std::vector<std::size_t>{N, M})`。評価する点の数が、各軸の大きさの積になる場合があります。複数の整数を受け取るすべての問題を高速化できるわけではありません。

```cpp
naive2dp::MultiSequenceProblem<F> problem;
problem.oracle = naive;
problem.oracle_max_indices = {8, 8};   // 学習中に評価する各軸の上限
problem.max_indices = {1000, 1000};    // 本番の各軸の上限
```

例では、学習中に `0 <= N, M <= 8` の答えを評価します。学習で評価する格子点の数（各軸の「学習上限 + 1」の積）は、既定で 4096 までです。上限は `max(Options::exhaustive_cases, 4096)` で、各軸の学習上限は本番の上限でも切り詰められます。各軸の本番の上限は `Options::max_recurrence_steps`（既定 10^7）までです。標準の入力形式は、宣言した軸の順に `N M` です。

---

## 独自の入出力 Custom

複数テストケース、追加の入力項目、`-1` などの独自の出力がある場合は、入出力の処理を自分で書きます。1 ケース分の計算は、愚直解のままにします。

| 書く場所 | 使われる場面 | 答えを求める関数 |
|---|---|---|
| `problem.custom_main` | 生成される `solver.cpp` の `main` | 学習済みの `naive2dp::evaluate(...)` |
| `run(problem, naive_main)` の第 2 引数 | `naive.sh`・`./naive` で動く入出力処理 | 自分で書いた `naive(...)` |

文字列の型（`WordProblem`・`IntegerWordProblem`・`TropicalWordProblem`）では、あわせて `problem.io = naive2dp::WordIO::Custom;` を設定します。それ以外の型では、`custom_main` に文字列を設定すると独自の形式になります。

### 例：複数テストケース

最初にテストケース数 `T` が与えられ、その後に T 組の `N S` が続く形式の例です。次の内容を `custom.cpp` に保存します。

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

`R"cpp(` から `)cpp"` までは C++ の raw 文字列リテラルです。この中のコードは `custom.cpp` では実行されず、コード生成時に `solver.cpp` へそのまま書き込まれます。一方、`naive_main` は実際の関数で、`naive.sh` でビルドした実行ファイルから呼ばれます。

```sh
./naive.sh custom.cpp        # 入力 "2 / 4 AABB / 4 ABAB" に対して 4 と 3 を出力する
./learn.sh custom.cpp
```

`custom_main` と `naive_main` は、同じ形式の入力を読み、同じ形式で出力するようにしてください。入力形式を Custom にしても、学習する関数の引数は増えません。答えが独立したパラメータにも依存する場合は、それを愚直解の引数に含め、対応する型を選びます。

### 生成コードから呼べる関数

| 型 | 呼び出し方 | 戻り値 |
|---|---|---|
| `WordProblem`・`IntegerWordProblem` | `evaluate(S)` | `V` |
| `TropicalWordProblem` | `evaluate(S)` | `std::optional<V>` |
| `ParametricWordProblem` | `evaluate(S, P)` | `V` |
| `IndexedWordProblem` | `evaluate(S, K)` | `V` |
| `NumericProblem`・`OrderedNumericProblem` | `evaluate(A)` | `V` |
| `PermutationProblem` | `evaluate(P)` | `V` |
| `IndexedNumericProblem` | `evaluate(A, K)` | `V` |
| `TropicalNumericProblem` | `evaluate(A)` | `std::optional<V>` |
| `TreeProblem` | `evaluate(labels, parent)`（`parent` は 0 始まり、根は `-1`） | `V` |
| `SequenceProblem` | `evaluate(N)` | `V` |
| `MultiSequenceProblem` | `evaluate(std::vector<std::size_t>{N, M})` | `V` |

- `S` は `std::string_view`、`A` は `std::vector<long long>` です。
- `V` は生成コードの数値型 `naive2dp::V` で、`cout << evaluate(S)` のように出力できます。
- 最小化・最大化の結果は `std::optional` なので、値の有無を調べて到達不能時の出力を書きます（例：`answer ? answer->str() : "-1"`）。
- 生成先には、愚直解 `naive`、型別名 `F`、学習用ソースに書いた補助関数は定義されません。標準ライブラリ以外のヘッダや補助関数が必要なら、それも `custom_main` の文字列に含めてください。

### 文字列型の追加機能 repeat と RangeProduct

`WordProblem` と `IntegerWordProblem` で `io = WordIO::Custom` を指定すると、生成コードで次の機能も使えます。

| 機能 | 内容 | 計算量（d は状態数） |
|---|---|---|
| `repeat(S, n)` | `S` を n 回（n は 64 ビット整数）繰り返した文字列の答え | O((\|S\| + log n)·d³) |
| `RangeProduct<Model>` | 文字列の一点更新と、部分文字列の答えを求めるクエリ | 構築 O(N·d³)、1 回の操作 O(d³ log N) |

```cpp
problem.io = naive2dp::WordIO::Custom;
problem.custom_main = R"cpp(
int main() {
    string S;
    cin >> S;
    cout << naive2dp::evaluate(S) << '\n';      // S 全体の答え
    cout << naive2dp::repeat(S, 3) << '\n';     // S を 3 回繰り返した文字列の答え
    naive2dp::RangeProduct<naive2dp::Model> range(naive2dp::make_model(), S);
    cout << range.evaluate(1, 4) << '\n';       // 部分文字列 S[1, 4) の答え
    range.set(0, 'A');                          // S[0] を 'A' に変更する
    cout << range.evaluate(0, S.size()) << '\n';
}
)cpp";
```

部分列 `AB` を数える愚直解で、入力 `BABB` に対して `2`、`15`、`2`、`4` を出力します。区間は半開区間 `[l, r)` です。

### 複数の列を 1 本の文字列にまとめる

長さの同じ文字列 `S`・`T` が与えられる問題は、各位置の文字の組を 1 文字にまとめると、1 本の文字列の問題として扱えます。

```cpp
// S, T（各文字は 'A' か 'B'）を組にして、"0123" からなる文字列 W にする
string W(N, '0');
for (int i = 0; i < N; ++i) W[i] += 2 * (S[i] == 'B') + (T[i] == 'B');
```

`alphabet = "0123"` とし、愚直解は `W` を受け取って、内部で S・T に戻して計算します。同じ変換を、`custom_main` と `naive_main` の両方に書きます。

---

## 答えの数値型

| 答えの求め方 | 指定する型 |
|---|---|
| 素数 P で割った余り | `ModInt<P>` |
| 正確な整数（多倍長） | `Integer`（`boost::multiprecision::cpp_int`）。文字列なら `IntegerWordProblem` |
| 素数でない法や、実行時に与えられる法で割った余り | `Integer` ＋ `output_modulus` または `runtime_modulus`（`IntegerWordProblem`・`NumericProblem<Integer>`） |
| 厳密な有理数 | `Rational`（`boost::multiprecision::cpp_rational`） |
| 最小値・最大値 | `std::optional<Integer>`（Tropical 系の型）。到達不能は `std::nullopt` |

`run(naive, 入力仕様)` では、愚直解の戻り値の型から決まります。`bool`、整数型（`Integer` として扱う）、`ModInt<P>`・`static_modint<P>`、`Rational`、`optional<整数型>` を返せます。

- 整数の答えの木・数列などは、学習時に有理数の演算へ昇格して計算します。
- `output_modulus` と `runtime_modulus` は 64 ビット以下の法に対応し、積は 128 ビットで計算します。
- 剰余の愚直解から学習したモデルは、その愚直解と同じ法でしか使えません。
- 生成コードは、数値型や計算内容に応じて ac-library や Boost を include します。Boost が標準の include パスにない場合は、提出コードのコンパイルにも `-I/path/to/boost/include` を追加します。

---

## 学習の設定と結果

### 予算と検証の設定

`Options` を `run` の最後の引数に渡すと、学習の予算や検証の量を変更できます。

```cpp
naive2dp::Options options;
options.time_limit = chrono::seconds(60);
options.memory_limit = 512ULL << 20;
return naive2dp::run(problem, options);   // naive_main もあれば run(problem, naive_main, options)
// 入力仕様を使う場合：return naive2dp::run(naive, naive2dp::word("AB", 1, 200000), options);
```

`run(naive, 入力仕様)` で `Options` を省略すると、`time_limit` は 10 秒（`learn.sh --deep` では 300 秒）になります。`Options` を渡した場合と `run(problem)` では、下の表の既定値を使います。

| 設定 | 既定値 | 意味 |
|---|---|---|
| `time_limit` | 300 秒 | 学習と検証を合わせた時間の上限。問い合わせの合間に確認するため、実行中の愚直解は中断しない |
| `memory_limit` | 512 MiB | メモリの上限 |
| `seed` | 固定値 | ランダム検証の乱数の種 |
| `exhaustive_cases` | 2048 | 小さい入力から順に全列挙で検証する件数の上限 |
| `random_cases` | 256 | ランダムな入力で検証する件数 |
| `max_states` | 512 | 学習する状態数の上限 |
| `max_degree` | 8 | 値・パラメータ・漸化式の係数などに使う多項式の最大次数 |
| `max_recurrence_order` | 16 | 漸化式の最大階数 |
| `max_recurrence_steps` | 10^7 | 係数が添字に依存する漸化式で、順に計算してよい項数 |
| `oracle_source` | CMake 経由では学習用ソース、それ以外では空 | 生成コードにコメントとして記録するソース |

### 学習結果を詳しく見る

`./learn.sh --explain` を付けると、学習器が報告した結果・状態数（`states`）・問い合わせ回数（`queries`）・学習に使っていない検証入力の件数（`heldout`）と、見つかった反例を表示します。文字列・整数列で候補を比較した場合は、`採用:` の行に選んだ候補が表示されます。

```text
Validated learned subsequence comparison transitions with range aggregation (states=1, queries=3062, heldout=78, seed=..., seconds=0.18)
採用: learned subsequence comparison transitions with range aggregation
```

詳細な問題型を使う場合は、C++ から `learn(problem)` を呼ぶと結果を受け取れます。

```cpp
auto result = naive2dp::learn(problem);
cerr << naive2dp::status_name(result.status)
     << " states=" << result.statistics.states
     << " oracle_calls=" << result.statistics.oracle_calls
     << " : " << result.message << '\n';
return 0;
```

このソースで `./learn.sh` を実行すると、結果が端末に表示されたあと、`提出コードが生成されませんでした` と表示されて終了します。`solver.cpp` は変わりません。確認が終わったら `return naive2dp::run(problem);` に戻してください。

`learn` の戻り値の `status` は、次のいずれかです。`run` は `Validated` または `Certified` のときにコードを生成し、それ以外は理由を標準エラー出力に表示して終了コード 1 を返します。

| 状態 | 意味 |
|---|---|
| `Certified` | 宣言した有限の入力を完全検証した、宣言した状態数の上界を仮定して検証した、または探索の式から同値変換した |
| `Validated` | 独立した反例探索を通過した。すべての入力での一致は証明されていない |
| `NotFound` | 予算内に採用できるモデルが見つからなかった |
| `OracleError` | 愚直解が失敗した、または設定に矛盾がある |

モデルを直接扱う関数として、`learn(problem, options)`、`verify(model, problem, options)`、`emit_cpp(result, problem)` もあります。

### 文字列型の追加設定

`WordProblem`（一部は `IntegerWordProblem` も）には、次の設定もあります。

| 設定 | 意味 |
|---|---|
| `boolean_output` | 答えが 0・1 であることを確認し、状態遷移表（DFA）の学習も試す |
| `empty_is_valid = false` | 空文字列を愚直解に渡さず、答えを 0 とみなす |
| `dimension_bound` | 元の関数の状態数の上界がわかっている場合に指定する。上界 D と学習した状態数 r に対し、長さ D + r − 1 までの全文字列を愚直解のサイズ上限と `exhaustive_cases` の件数内で検証できれば、その上界を仮定して `Certified` になる。観測したランクが上界を超えると `OracleError` になる |

---

## ビルドと外部プロジェクトでの利用

学習用ソースからは、そのソースと同じディレクトリにあるヘッダと、同梱の ac-library を include できます。ほかの include パスは CMake で追加します。複数のパスは `;` で区切ります。

```sh
cmake -S . -B build \
    -DNAIVE2DP_PROBLEM_INCLUDE_DIRS="/path/to/library1;/path/to/library2"
```

設定は `build/` に保存され、次回以降の `learn.sh`・`naive.sh` でも使われます。両スクリプトは `build/CMakeCache.txt` から、コンパイラ・コンパイルオプション・ツールチェーン・Boost と clang-format のパス・追加の include パス・出典 URL を読み、実行ごとの作業ディレクトリで構成し直します。

CMake プロジェクトからは、`add_subdirectory` で追加して `naive2dp::naive2dp` をリンクできます。インストールして使う場合は、次のコマンドを実行します。

```sh
cmake --install build --prefix /path/to/prefix
```

利用側では `find_package(naive2dp CONFIG REQUIRED)` と `naive2dp::naive2dp` を使います。Boost は利用側にも必要です。ac-library はインストール対象に含まれないため、生成コードのコンパイル時に別途 include パスを指定してください。

ヘッダを直接使う場合は、`-I/path/to/naive2dp/include` を指定します。コード生成に使う clang-format のパスは、環境変数 `NAIVE2DP_CLANG_FORMAT` でも設定できます。

## 生成コードに記録される情報

`solver.cpp` には、1 行目の学習結果に加えて、include 群の後に次の情報がコメントとして記録されます。

- naive2dp の出典 URL
- 生成手順の説明
- 生成に使った学習用ソース（`learn.sh` は、ビルド時点のソースを自動で取り込みます）

学習用ソースに書いたコードは、コメントとして提出ファイルに含まれます。独自のビルド方法でコードを生成する場合は、`Options::oracle_source` に記録したいソースを渡します。

出典 URL の既定値は `https://github.com/add-nine/naive2dp` です。特定のコミットなどを参照する場合は、CMake で変更できます。

```sh
cmake -S . -B build \
    -DNAIVE2DP_SOURCE_URL=https://github.com/USER/naive2dp/tree/COMMIT
```

`USER` と `COMMIT` は参照先に置き換えてください。

## 学習のしくみ

各型は、それぞれ決まった表現の DP を、愚直解への問い合わせから復元します。学習できるのは、これらの表現で小さく表せる問題です。

| 型 | 学習する表現 |
|---|---|
| 文字列の型 | 重み付きオートマトン。Hankel 行列の基底から状態と遷移を復元する |
| `NumericProblem` | 遷移の係数が値の多項式である重み付きオートマトン。共通の基底で多項式補間する |
| `OrderedNumericProblem`・`PermutationProblem` | 比較記号列の上のオートマトン。部分列の寄与を包含排除で取り出し、Fenwick 木で集計する |
| `ParametricWordProblem`・`IndexedWordProblem` | 遷移の係数がパラメータの多項式、または生成関数であるオートマトン |
| `IndexedNumericProblem` | 4 種類の決まった生成関数の形 |
| `TreeProblem` | 部分木と穴付き文脈による木オートマトン |
| Tropical 系の型 | min/max-plus オートマトン |
| `SequenceProblem`・`MultiSequenceProblem` | 定数係数または多項式係数の線形漸化式 |

検証では、学習に使っていない入力も含めて愚直解の出力と比べます。検証は愚直解との一致を調べるものなので、愚直解自体の正しさはサンプルなどで確認してください。

### 区間の状態と結合式の学習

例えば最大部分和を求める関数に `[3, -3]`、`[-3, 3]` を渡すと、いずれも答えは 3 です。末尾に `[2]` を足すと答えは 3 と 5 に分かれます。ある区間の答えを覚えただけでは、連結したときの答えは決まりません。

要素の値・比較結果・符号などを重みにし、区間全体、接頭辞、接尾辞、部分区間の和とその極値を候補にします。観測を説明する成分や成分間の式を探し、両端を固定する条件から結合に必要な成分を再帰的に求めます。左右に同じ文脈を足して答えが食い違えば、その反例を加えて探索をやり直します。区間をまたぐ和は左の接尾辞と右の接頭辞から導けるため、生成コードは要素列を再走査せずに区間を結合できます。区間内の各文字への写像も、葉の重みを置き換えることで同じ状態に作用させます。

整数列では、最後の分割の位置を全探索したときに残る費用も調べます。左右の答えの和の最小値または最大値を引き、その差が区間の長さ・和のアフィン式になるかを厳密演算で学習します。EDPC N の合体費用が一例です。この候補は三重ループで実行するため、現在は最大長 512 以下の仕様で探索します。

文字列・整数列で複数のモデルが得られた場合は、観測済みの反例を共有し、予測が分かれる入力を愚直解に問い合わせます。合格した候補を保証の有無、演算数と保持する値の個数の見積もり、学習側での評価時間の順に比較します。区間の結合式がその成分の定義に従うことと、成分から得た答えが元の愚直解に全入力で一致することは別々に検証します。

### 部分列で過去に選んだ文字を使う

ABC215 E の `naive(string_view s)` は、空でない位置の選び方を全列挙し、選んだ列で各文字がひと続きに現れるものを数えて `dp::ModInt<998244353>` で返します。例えば `ABA` では、先頭の `A` だけを選ぶ場合と末尾の `A` だけを選ぶ場合を別々に数えます。7 通りのうち条件から外れるのは 3 文字すべてを選ぶ場合だけなので、答えは 6 です。[ABC215 E 問題文](https://atcoder.jp/contests/abc215/tasks/abc215_e?lang=ja)

この学習器が覚える履歴は **選んだ文字の集合と、最後に選んだ文字** です。例えば、ここまでに選んだ列が `AB` なら、次に `C` を選ぶと「初出」、`B` なら「直前と同じ」、`A` なら「再訪」です。飛ばした位置の文字は履歴に入りません。

愚直解から学ぶのは、この 3 通りのそれぞれで「条件を満たす／満たさない」がどう変わるかです。短い文字列の個数から包除原理でその列全体の寄与（0 または 1）を取り出し、遷移を推定します。ABC215 E では一度再訪すると以後ずっと条件から外れます。「再訪した回数が奇数の部分列」を数える問題なら、再訪するたびに判定が反転します。どちらも同じ入力仕様で、変えるのは愚直解の数え方だけです。

`dp::run` は通常の `dp::word`（`dp::sized` も可）で数え上げを学習するとき、文字ごとの遷移でモデルが見つからなければこの候補を試します。対象は宣言した文字が 2〜12 種類、最小長が 0 または 1 で、長さ 3 以上まで観測できる場合です。採用には、遷移の推定に使っていない入力でも愚直解と個数が一致することが必要です。入力の長さを $N$、実際に現れる文字の種類数を $K$ とすると、生成コードの演算回数は $O(N2^K)$、保持する個数の表は $O(K2^K)$ 要素です。

文字の大小はこの履歴に含まれません。`AB` と `BA` はどちらも 2 文字目が「初出」なので、増加と減少を区別できません。整数列の単調部分列を数えるときは `dp::array(...)` に個数を返す愚直解を渡します。最長の長さを返すと、増加・減少それぞれで狭義・広義の単調部分列が最適化の候補になります。大小比較と使用済み集合を組み合わせる遷移の自動学習は未対応です。[整数列の大小比較](#orderednumericproblem)

### 研究例との対応

| 研究例に現れる形 | 通常の愚直解から生成できる範囲 | さらに必要な機構 |
|---|---|---|
| 有限文字・重み付き列・値の比較 | 文字遷移、補間、値ごとの状態、区間の合成 | 問題固有のソートや座標変換の発見 |
| 桁 DP | 一整数の 2 進・10 進展開に対する有限次元の遷移 | 複数の上限・合同条件・順位探索の自動合成 |
| 格子 DP | 各マスで上・左・左上の答えのアフィン式になる長方形 DP | 1 マスに複数の隠れた状態を持つ遷移 |
| 木・全方位木 | 部分木の結合テンソル、各頂点を根にしたときの答え | 木上の係数列、動的な木への更新、デカルト木への変換 |
| 添字付き DP | 文字列の生成関数、整数列のシフト・区間和等 | 入力に依存する複数の添字の同時学習 |
| 一意な部分列、一般のグラフ、整数の商列挙 | ARC125 D は探索と集計の API で記述可能 | 一意性を表す制約やグラフ・整数の分解そのものの発見 |

入力が同じ形でも、モデルを小さく表せるか、愚直解を予算内で十分に呼び出せるかは問題に依存します。研究例の中には、人手の前処理と自動 DP を組み合わせたものもあります。[えこってさんの技術メモ](https://scrapbox.io/ecotteaCP/%E8%87%AA%E5%8B%95_DP)

### 値ごとの状態の学習

`run(naive, dp::array(...))` は、値の名前を入れ替えても答えが変わらないとき、値ごとの状態を持つ線形モデルを試します。例えば ABC429 C では、三つの位置の組を全列挙する C++ 関数をそのまま渡せます。

列全体を表す状態を $g$、各値 $x$ の状態を $h_x$ とします。$x$ を読むとき、$(g,h_x)$ に行列を掛けて同時に更新します。他の値の状態には同じ行列 $E$ を適用し、未出現の値の状態はゼロとします。生成コードは前回の出現からの間隔に応じて $E$ のべき乗を使うため、すべての値を毎回更新する必要がありません。状態次元が一定なら、座標圧縮を含めて $O(N\log N)$ 時間です。

学習では、まず接頭辞に未出現の値だけを含む続きの答えを問い合わせます。この結果は $g$ だけで決まります。次に、続きの中の一つの値を接頭辞に出た $x$ に置き換えます。答えの差から $h_x$ を観測できます。これらの観測の独立な列を選ぶことで、二種類の状態の次元と遷移を線形代数で復元します。二つの値を独立に置換したときの混合差が非零なら、この形では表現できないと判定できます。

`equivalent_registers(a, b)` は、二つの体上のモデルを厳密に比較できます。空の続きの終端係数から始め、続きの先頭に未出現の値を追加する操作と、既出の値を追加した場合との差を使って、全体の状態と値ごとの状態に対する係数空間を閉じます。二つの空間が張る係数をすべて初期状態に適用して差がゼロなら、任意の長さ・値の種類数で出力が一致します。各段階で続きの長さを1増やして空間を広げるため、二つのモデルの状態次元の合計を $D$ とすると、出力が異なる場合は長さ $D-1$ 以下の反例があります。通常の愚直解から学習した場合は、愚直解側のモデルが与えられていないため、有限回の観測に基づく `Validated` です。

背景にある一般のモデルと同値性の研究は [Orbit-Finite-Dimensional Vector Spaces and Weighted Register Automata](https://theoretics.episciences.org/13547) を参照してください。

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
