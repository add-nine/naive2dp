# 外部ライブラリとライセンスの適用範囲

naive2dp 本体の CC0 は、外部ライブラリや利用者が与えるコードのライセンスを変更しません。

| 対象 | ライセンスと出典 |
|---|---|
| `third_party/ac-library` | [AtCoder Library](https://github.com/atcoder/ac-library)。本体は [CC0 1.0](third_party/ac-library/LICENSE)。ドキュメント用の外部ライブラリには個別の条件があり、[同梱の通知](third_party/ac-library/document_en/lib/LICENSE.md)を参照してください。submodule 内の通知とライセンスはそのまま保持します。 |
| Boost | [Boost](https://www.boost.org/) のヘッダを環境から利用します。[Boost Software License 1.0](https://www.boost.org/LICENSE_1_0.txt) が適用されます。Boost のソースはこのリポジトリには同梱しません。 |
| 任意の構文解析器 | [Tree-sitter の Python バインディング](https://github.com/tree-sitter/py-tree-sitter) と [C++ 文法](https://github.com/tree-sitter/tree-sitter-cpp) を利用者の環境から読み込みます。生成コードと配布物には同梱しません。 |
| 任意の制約ソルバー | [Z3](https://github.com/Z3Prover/z3) を利用者の環境から読み込みます。生成コードと配布物には同梱しません。 |

生成コード中の naive2dp 由来のテンプレート部分にも、本体の CC0 を適用します。ACL・Boost の `include` は、それらのライセンスを変更しません。これらのヘッダを展開して再配布する場合は、元のライセンスに従ってください。

生成コードのコメントに記録する愚直コード、利用者が追加する補助関数や独自の `main` には、それぞれの権利者の条件が適用されます。naive2dp に入力したことによって、それらが CC0 になることはありません。

手法や理論の参照元は [README の謝辞と参考資料](README.md#謝辞と参考資料)に記載しています。謝辞は参考資料のコードを再配布する許諾の代わりにはなりません。
