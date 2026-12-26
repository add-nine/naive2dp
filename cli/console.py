"""Human-readable output. Reports and --json retain the full diagnostics."""

import re
import sys
from pathlib import Path

COMMANDS = {
    "init": "problem.cpp の雛形を作る",
    "sync": "入力宣言から input.hpp を更新する",
    "naive": "愚直解をコンパイルして ./naive を作る",
    "test": "愚直解を samples/ の入出力例と照合する",
    "derive": "DP を導出し、検査を通過した solver.cpp を保存する",
    "stress": "solver.cpp と愚直解を追加の入力で比較する",
    "explain": "直近の導出結果と反例を確認する",
    "replay": "保存した反例を再実行する",
    "doctor": "コンパイラ、フォーマッタ、依存関係を確認する",
    "schema": "解釈した入力宣言を表示する",
    "emit": "検証済みの候補から solver.cpp を復元する",
    "check-source": "指定したコミットと手元の生成記録・提出ファイルを照合する",
}

# The schedule keys are stable identifiers in reports. Use the same description
# for terminal output and for the calculation method in submitted C++.
METHODS = {
    "flow-cumulative": "累積和の反復を残量の分配に変換し、二項係数で数える方法",
    "flow-threshold": "目標値を満たす各段の必要量を合計し、実現可能な境界を二分探索する方法",
    "flow-assignment": "順列の後続要素から参照する履歴と使用済み集合を保つ DP",
    "flow-ends": "交換によって重い要素から順に割り当て、左右の端を状態にする DP",
    "flow-prefix": "遷移先が連続する範囲の和を累積和で更新する DP",
    "flow-window": "遷移先の区間の両端を動かし、最適値の候補を両端キューで管理する DP",
    "flow-segment": "遷移先の値をセグメント木に入れ、必要な区間の最適値を求める DP",
    "flow-hull": "各遷移先の寄与を一次式に分け、直線の包絡線で最適値を求める DP",
    "flow-binomial": "同じ選択結果の重複度を二項係数で求め、必要な範囲を合計する方法",
    "flow-worklist": "更新が必要な点を両端キューに入れ、費用 0 の遷移を先に処理する 0-1 BFS",
    "flow-power": "移動先と得点を合成し、繰り返す回数を二進法で分解する DP",
    "flow-successor": "出現位置を二分探索し、同じ段階で最も早く到達できる位置を残す DP",
    "flow-table": "各層で参照する値だけを添字にし、同じ状態への遷移をまとめる DP",
    "flow-digits": "桁ごとの周期に分けて各数字の寄与を集計する方法",
    "flow-quotients": "次に選べる範囲が同じ値をまとめ、累積和で更新する DP",
    "flow-exchange": "操作の順序を入れ替え、実行可能な回数の範囲で最適化する方法",
    "flow-series": "増分を生成関数に変換し、畳み込みと偶奇分離で係数を求める方法",
    "flow-affine-opt": "排他的論理和の変化を基底にまとめ、目的値に影響するビットを上位から決める方法",
    "flow-affine": "終端条件を満たす集合を排他的論理和の基底で逆向きに更新する DP",
    "flow-jumps": "残る自由変数の一次式が折り返す点を走査して最適値を求める方法",
    "flow-subsets": "集合の包含順に同じ状態への経路をまとめる DP",
    "choice-convolution": "各選択の増分を多項式にし、畳み込みで合計の分布を求める DP",
    "choice-bitset": "到達できる合計をビット集合にして更新する DP",
    "choice-halves": "独立な選択を半分ずつ列挙して条件を満たす合計を探す二分探索",
    "choice-scan": "続きの判定に必要な集計値を状態にして選択をまとめる DP",
    "choice-set": "順列の条件を確定した時点で調べ、使用済み集合ごとに数える DP",
    "choice-suffix": "判定に必要な接尾辞を状態にして同じ遷移を繰り返す DP",
    # 再帰・漸化式
    "rolling-recurrence": "再帰の終端から 2 層の表を交互に更新する DP",
    "live-suffix": "再帰で参照する直近の記号だけを保持する DP",
    "conserved-sum": "総和から最後の変数を復元して次元を減らす DP",
    "additive-composition": "入力を分けて部分問題を解き、基準値からの差を加算する DP",
    "deletion-fold": "両端を削る漸化式を同じ長さの区間の走査に変換する DP",
    "window-extrema": "一定の長さの区間をずらして区間和の最小値や最大値を求める走査",
    "range-extremum": "境界を順に動かして区間の最大値や最小値をまとめて求める DP",
    "prefix-reduction": "累積和で区間内の遷移をまとめる DP",
    "equality-quotient": "座標の一致・不一致で状態をまとめる DP",
    "quotient-memo": "整数除算で到達する引数だけを記録するメモ化再帰",
    "ranked-memo": "再帰の結果に必要な引数をキーとするメモ化再帰",
    "ranked-tabulation": "残量の小さい順に表を埋める部分集合 DP",
    "branch-quotient": "遷移先が同じ選択肢をまとめる有限状態 DP",
    "layer-counts": "遷移先ごとに分岐数を掛けて各層の個数を求める DP",
    "delayed-sequence": "入力に応じて参照する項の位置が変わる線形漸化式",
    "rational-coefficient": "母関数の偶数次と奇数次を分けて指定項を求める Bostan–Mori 法",
    "linear-sequence": "直近の数項から次の項を求める定係数線形漸化式",
    "triangle": "行の長さが一つずつ増える表を埋める漸化式",
    "packing-carry": "重みごとに価値の高い順にまとめ、容量の下の桁から繰り上げる DP",
    "packing-density": "重み当たりの価値で並べ、貪欲解と入れ替える範囲を絞る DP",
    "packing-hull": "同じ重みの追加得点を直線で表し、余りごとに最大値を更新する DP",
    "packing-window": "個数制限内の最大値を重みで割った余りごとに管理する DP",
    "packing-floor": "種類別の最大値を求め、全種類で達成できる共通の下限を二分探索する DP",
    "packing-open": "種類ごとに最初の選択とそれ以降の選択を分けるナップザック DP",
    "budget-prefix": "先頭から順に、一方の消費量ごとに他方の最小消費量を更新する DP",
    "budget-selection": "選んだ個数と一方の消費量ごとに、他方の最小消費量を更新する DP",
    "budget-count": "二つの消費量の組ごとに、選べる最大個数を更新する DP",
    "balance-slopes": "残量ごとの最適値の差を小さい順に管理し、必要な差だけを更新する DP",
    "block-hull": "区切り位置ごとの費用を直線で表し、傾きと右端の順序を使って最小値を求める DP",
    "block-lines": "区切り位置ごとの費用を直線で表し、Li Chao 木で右端ごとの最小値を求める DP",
    "edge-prices": "移動費用を出発点と到着点に分け、出発点の範囲ごとに最大得点を求める DP",
    "matched-ends": "前の出口と次の入口が等しくなるように、出口ごとの最大得点を更新する DP",
    "distinct-ends": "末尾の値が異なる上位 2 通りを残して最大得点を求める DP",
    "dominance": "各座標が減らないように変換し、遷移元の得点を区間最大値で求める DP",
    "prefix-rows": "2 列の末尾で有効な遷移を調べ、必要な行だけを残す DP",
    "prefix-band": "残りの費用で終点まで進める対角線に範囲を絞る DP",
    "rolling-rows": "直前の行と現在の行だけを保持する DP",
    "cyclic-rows": "行内の循環を等比級数で解く DP",
    "predecessor": "条件を満たす遷移先があるかを添字の昇順に求める DP",
    # 選択・部分和
    "capacity": "重さの和を添字とするナップサック DP",
    "value": "価値ごとに最小重量を求めるナップサック DP",
    "bitset": "到達可能な和をビット集合で管理する部分和 DP",
    "rolling": "直前の選択と和を状態とする 2 層の DP",
    "forward": "和の昇順に更新する個数制限なしナップサック DP",
    "window": "区間和で個数制限付きの遷移をまとめる部分和 DP",
    "mixed-radix": "複数の和を上限で打ち切って添字にまとめる DP",
    "quotient-scan": "和を判定に必要な範囲や余りでまとめる DP",
    "saturated-min": "目標以上の和を一つにまとめて最小費用を求める DP",
    "projected-scan": "和の等式を線形結合で表す部分和 DP",
    "subset-product": "和や余りの条件を同じ選択で更新する部分集合 DP",
    "spaced-projection": "値の間隔を満たす接頭辞から遷移する部分和 DP",
    "sort-then-shift": "上限を決める要素を固定して組み合わせを数える部分和 DP",
    "guarded-shift": "選択前の和が上限以内のときだけ遷移する DP",
    "deadline-shift": "選択後の和の上限が小さい順に処理する DP",
    "subset-halves": "左右の部分集合の和を組み合わせる半分全列挙",
    "selection-lattice": "最終的な個数から法を決め、選んだ個数と和の余りを集計する DP",
    "selection-cover": "目標を満たすための条件をビット集合に変換し、ゼータ変換と包除原理で数える DP",
    "cost-automaton": "各位置の費用の組を選び、同じ続きを許す履歴をまとめて最適化する DP",
    "selection-cycle": "選んだ個数の余りと和ごとに部分列を数える DP",
    "selection-product": "個数による重みを分解し、同じ値をまとめた多項式を畳み込む DP",
    "selection-prediction": "次に必要な値ごとに部分列をまとめ、延長できる状態だけを更新する DP",
    "count-residue": "選んだ個数と和の余りごとに最大の和を求める DP",
    "choice-rows": "各行で一つ選び、和ごとの最適値を求める DP",
    "difference-window": "同じ差の選択肢をまとめて単調キューで最適化する DP",
    "ranked-scan": "選んだ個数を添字として選択順ごとの得点を最適化する DP",
    "linear-sort": "線形式ごとに得点をソートして指定個数を選ぶ貪欲法",
    "independent-prefix": "選択条件を満たす接頭辞まで戻って遷移する DP",
    # 集合・割り当て
    "subset": "使用済みの列をビット集合で管理する割り当て DP",
    "anchored-split": "各組の合計の二乗和を最小化する部分集合 DP",
    "anchored-partition": "先頭を含む組を固定し、組内の得点を最適化する部分集合 DP",
    "component-split": "根を含む連結成分を固定して辺の選び方を数える部分集合 DP",
    "cover": "使用済みの値をビット集合で管理する連結成分ごとの割り当て DP",
    # 履歴・文字列
    "scalar": "文字列・数列から状態遷移を復元する DP",
    "history": "選択履歴を有限状態にまとめた部分和 DP",
    "history-bitset": "選択履歴ごとに到達可能な和をビット集合で管理する DP",
    "history-value": "選択履歴と価値ごとに最小重量を求める DP",
    "history-index": "各行の操作履歴と和を状態とする DP",
    "history-score": "各行の操作履歴ごとに得点を最適化する DP",
    "vector-maps": "状態と入力記号の式から遷移先を求め、出力に共通する状態を更新する DP",
    "vector-series": "出力の各成分に共通する状態を求め、記号ごとに非零の遷移を適用する DP",
    "weighted-history": "和ごとに選択履歴の重みを遷移行列で更新する DP",
    "reverse-dfa": "末尾から入力を読む決定性有限オートマトン",
    "parallel-residual": "各文字列を独立に処理して判定結果を組み合わせる DP",
    "count-lattice": "文字ごとの使用数と累積費用を状態とする DP",
    "lexicographic": "先頭文字別に異なる部分列の個数を数え、辞書順の指定位置を復元する DP",
    "dictionary-language": "辞書との一致と分割可能な位置を状態にして異なる文字列を数える DP",
    "dictionary-fold": "末尾に一致する辞書の単語を使う文字列分割 DP",
    "lcp-stack": "単調スタックを使った共通接頭辞の長さの集計",
    "backtrack": "接頭辞の DP 表を逆にたどる最長共通部分列の復元",
    # 比較・順序
    "comparison": "隣り合う行で選んだ値を比較して数える DP",
    "stride-direct": "各位置の歩幅に従って移動先の重みを足す DP",
    "stride-buckets": "歩幅ごとに直接走査と余り別の集計を使い分ける DP",
    "rank-prefix": "末尾の順位ごとの累積和を使う順列 DP",
    "rank-fold": "末尾の値を座標圧縮し、大小関係ごとに部分列を集計する DP",
    "subset-fold": "使用済みの値の集合と有限状態を組み合わせる DP",
    "extremum-fold": "選んだ値の最小値または最大値を記録する有限状態 DP",
    "paired-register": "過去の二つの値との比較で選択を決める DP",
    "chain-flow": "強連結成分にまとめたグラフ上で最小費用流を使う経路の被覆",
    "chain-insertion": "行挿入で単調部分列の長さの和を最大化する DP",
    "chain-edits": "変更回数と末尾の位置を状態とする最長単調部分列 DP",
    "group-endpoints": "グループごとに終了位置別の最適値を更新する DP",
    "multiplicity-insert": "同じ値の出現回数から挿入位置の重みを求める DP",
    "carry-suffix": "繰り上がりの個数ごとに累積和で遷移をまとめる DP",
    # 区間・経路
    "chain-frontier": "直近の 2 要素から次に必要な条件を求め、支配される状態を削除する DP",
    "chain-point": "条件を満たした状態を座標ごとに集計し、指定位置から遷移する DP",
    "chain-range": "条件を満たした状態をセグメント木に登録し、座標の範囲で集計する DP",
    "chain-pairs": "処理順と座標の条件を満たす要素の組をたどる DP",
    "occurrence-range": "過去の出現位置から区間を決め、遅延セグメント木で分割の得点を更新する DP",
    "occurrence-scan": "値の出現回数から両端の区間の得点を求める DP",
    "cut-moments": "区間和の多項式を二項展開し、累積和のべきごとに寄与を集計する DP",
    "cut-series": "区間の統計量ごとに切れ目の寄与をまとめて更新する DP",
    "latent-cut": "区間の状態を復元し、同じ状態になる切れ目をまとめる DP",
    "path": "直前に通れる位置を列挙して経路の費用を最適化する DP",
    "li-chao": "Li Chao Tree で二次費用の遷移を最適化する DP",
    "ends": "左右どちらの端を取るかで得点差を更新する区間 DP",
    "split": "分割位置を全探索して併合費用を最適化する区間 DP",
    "interval-direct": "分割位置ごとに禁止条件を直接調べる区間 DP",
    "interval-reduction": "区間全体を消せるかと部分的に消す場合の得点を持つ区間 DP",
    "interval-product": "分割位置ごとに左右の場合の数を掛けて足す区間 DP",
    "paired-interval": "左端の相手を固定して内側と右側に分ける区間 DP",
    "interval-convolution": "移動幅ごとの寄与を区間和でまとめる DP",
    "periodic-cuts": "区間番号の周期と累積和の余りで分割を数える DP",
    "layered-cuts": "区間数と累積和の余りで分割を数える DP",
    "range-add-optimum": "最後に選んだ位置ごとの最適値を区間加算で更新する DP",
    "range-scan": "区間の直接走査による更新と集計",
    "range-lazy": "遅延セグメント木による区間更新と集計",
    # グラフ・木
    "topological": "トポロジカル順に最長経路を求める DAG 上の DP",
    "edge-scan": "各ステップで全辺をたどり、終点ごとに集計する DP",
    "semiring-power": "遷移行列の累乗で指定した長さの経路を集計する DP",
    "path-matrix-power": "部分集合 DP で求めた単純路の本数を遷移行列にした行列累乗",
    "matrix-power": "遷移行列の累乗による経路数の集計",
    "ordered-allocation": "頂点を容量順に処理し、隣接頂点を選ぶナップサック DP",
    "branch-allocation": "頂点ごとの容量内で利得の大きい枝から選ぶ木 DP",
    "postorder": "子の配置数を辺の条件に従って掛け合わせる木 DP",
    "block-shuffle": "種類ごとの個数をブロック数に変換し、挿入位置の組合せを数える DP",
    "reroot-shuffle": "部分木内の順序を保つ並べ方を二項係数で合成する全方位木 DP",
    "tree-convolution": "部分木の表を連結成分数ごとに畳み込む木 DP",
    "forest-boundary": "頂点の次数と連結成分数を状態とする木 DP",
    "neighborhood": "隣接頂点の色をまとめて頂点の寄与を数える木 DP",
    "reroot": "各辺の両方向の寄与から全頂点の答えを求める全方位木 DP",
    "branch-reroot": "隣接する枝の状態を送り先ごとにまとめる全方位木 DP",
    "path-reroot": "経路外の枝数に応じて状態を更新する全方位木 DP",
    "path-polynomial": "木の各辺の通過回数を重みとする生成関数の積",
    # 格子・桁
    "directional": "方向別の累積和を障害物で区切るグリッド DP",
    "sparse-lattice": "最初に通る禁止点ごとに経路数を引く格子 DP",
    "connectivity-frontier": "走査中の境界にある連結成分と到達可能性を保持する輪郭 DP",
    "row-automaton": "各行を一つの記号として読む有限オートマトン",
    "cell-frontier": "走査済みの領域の境界をビットで表す輪郭 DP",
    "binary-row": "隣り合う値の差分が等しい行をまとめて数える DP",
    "tight-residue": "上限との一致と桁の重みの累積和の余りを持つ桁 DP",
    "digit-product": "桁ごとの判定に必要な状態を組み合わせる桁 DP",
    # 生成関数・確率
    "total": "全要素の和と目標値の一致判定",
    "sparse-product": "部分和の個数を生成関数の係数として求める DP",
    "polynomial": "指定次数で打ち切りながら生成関数を順に掛ける DP",
    "product-tree": "分割統治と畳み込みによる生成関数の積",
    "block-product": "同じ増分が続く区間ごとに多項式を順に掛ける DP",
    "block-convolution": "区間ごとの多項式を分割統治で掛け合わせる畳み込み",
    "pair-reduction": "二者から一方を選ぶ確率を推定し、代表の確率分布を統合する DP",
    "distribution": "表が出た回数ごとに確率を更新する DP",
    "histogram": "残量ごとの個数から終了までの期待回数を求める DP",
    "bellman": "ベルマン方程式で期待費用を最小化する DP",
}

# The native solver reports the selected model separately from its shared schedule.
SCALAR_METHODS = {
    "word": "記号ごとの遷移行列を使う重み付きオートマトン",
    "dfa": "入力を先頭から読む決定性有限オートマトン",
    "segment": "隣り合う区間の状態を順に結合する DP",
    "subsequence": "使用した文字の集合と末尾の文字で部分列を数える DP",
    "monotone": "セグメント木で単調部分列の得点を最適化する DP",
    "split": "左右の費用と区間全体の費用を合わせる区間 DP",
    "register": "列全体の状態と値ごとの状態を同時に更新する DP",
    "numeric": "入力値の多項式で遷移の重みを求める DP",
    "adjacent": "隣接する値の大小関係を読む重み付きオートマトン",
    "ordered": "Fenwick 木で末尾の値ごとに部分列を集計する DP",
    "endpoints": "部分列の両端の大小関係と間隔を使う DP",
    "tropical": "遷移の重みを足して状態ごとの最適値を更新する DP",
}


def method_name(plan):
    name = plan.get("schedule")
    if name == "scalar":
        return SCALAR_METHODS.get(plan.get("scalar_method"), METHODS[name])
    return METHODS.get(name)


HINTS = {
    "MissingSpec": "入力宣言がありません。n2dp init で雛形を作るか --source でファイルを指定してください。",
    "AmbiguousSpec": "入力宣言が複数あります。--spec または --schema で指定してください。",
    "MissingBounds": "入力の各変数に上下限を指定してください。",
    "InvalidBounds": "上下限の順序と本番制約を確認してください。",
    "UnknownName": "変数名と宣言順を確認してください。配列長は配列の前に宣言します。",
    "InvalidSyntax": "入力宣言の記法を確認してください。",
    "MissingOutputContract": "戻り値の型を明記するか、@output で出力を指定してください。",
    "InvalidContract": "入力宣言と対象ファイルを確認してください。",
    "InvalidOutput": "愚直解の出力の個数、型、剰余の範囲を確認してください。",
    "CompileError": "コンパイルできませんでした。以下の診断と input.hpp の型を確認してください。",
    "OracleTimeout": "愚直解が時間切れです。計算量を減らすか --oracle-limit で 1 回の上限を調整してください。",
    "OracleError": "愚直解が異常終了しました。配列の添字やシフト幅を確認してください。",
    "OracleInconsistent": "同じ入力で答えが変わりました。初期化と乱数の使用を確認してください。",
    "OracleRangeInsufficient": "必要な入力を試せません。入力宣言と愚直解を実行できる範囲を確認してください。",
    "BudgetExceeded": "導出・検証の時間切れです。--budget で合計時間を変更できます。",
    "ProductionTooLarge": "本番制約で計算量またはメモリの予算を超えました。まず入力の上限を確認してください。",
    "InsufficientObservations": "規則の推定に使っていない検証入力が足りません。試せる入力の範囲を確認してください。",
    "GrammarExhausted": "観測と一致する規則を発見できませんでした。まず n2dp test で愚直解を確認してください。",
    "VerificationFailed": "検査で答えの不一致が見つかりました。",
    "SolverInvalidOutput": "提出コードの出力形式が宣言と一致しません。",
    "SolverTimeout": "提出コードが時間切れです。入力の上限と実行方法を確認してください。",
    "Interrupted": "処理を中断しました。",
    "MissingDependency": "実行環境を確認してください。",
    "FormatError": "生成コードを整形できませんでした。clang-format のバージョンを確認してください。",
}


def progress(stage, data):
    message = {
        "build": {
            "oracle": "愚直解をコンパイル中",
            "submission": "提出コードをコンパイル中",
            "stress": "提出コードをコンパイル中",
        }.get(data.get("target"), "検査用コードをコンパイル中"),
        "profile": "愚直解の実行範囲を測定しました",
        "refine": "反例を加えて再探索中",
        "heldout": "未使用の入力との照合が完了しました",
        "production": "本番サイズの実行が完了しました",
        "search-ranges": "規則を探索中",
        "stale": "注意  既存の solver.cpp と現在の入力または検証記録が一致しません。",
        "replay": "注意  反例の保存後に入力または検査対象が変わっています。",
    }.get(stage)
    if message:
        print(message, file=sys.stderr)


def ranges(bounds):
    def name(k):
        return re.sub(r"^n2dpLength_(.+)$", r"len(\1)", k)

    return "  ".join(f"{name(k)}={a}〜{b}" for k, (a, b) in sorted(bounds.items()))


def show_parts(model, depth=0):
    if model.get("topology") != "additive":
        return
    for part in model["parts"]:
        fields = ", ".join(part["fields"])
        sign = {1: "（正の部分）", -1: "（負の部分）", 0: ""}[part["sign"]]
        print("  " * depth + f"部分問題  {fields}{sign}  {method_name(part) or part['schedule']}")
        show_parts(part["model"], depth + 1)


def summary(r, detail=False):
    plan = r.get("plan", {})
    tests = r.get("tests", {})
    if label := method_name(plan):
        print(f"実行方法  {label}")
    if cost := plan.get("symbolic_operations"):
        print(f"計算量    {cost}")
    if memory := plan.get("peak_bytes"):
        print(f"メモリ    {memory / 2**20:.2f} MiB（推定）")
    if detail:
        if generator := r.get("generator"):
            revision = generator["revision"] or "未確認（変更あり、または Git 情報なし）"
            print("生成元   ", generator["repository"])
            print("生成時の版", revision)
        model = r.get("model", {})
        if r.get("search_flow"):
            tasks = r["search_flow"]
            children = sum(1 for t in tasks if t["depth"])
            print(
                f"探索      元の問題 {len(tasks) - children} 回、部分問題 {children} 回、反例による再探索 {len(r.get('refinements', []))} 回"
            )
        if model.get("topology") == "guarded-flow":
            print("状態     ", "、".join(model["state"]))
            if path := model.get("transforms"):
                labels = {
                    "slack": "終了条件から外れる状態の除去",
                    "periodic": "閾値以降を周期で集約",
                    "saturate": "閾値以上の状態の統合",
                    "residue": "剰余への射影",
                    "support": "遷移可能範囲の絞り込み",
                    "closure": "反復緩和の最短路への変換",
                    "commute": "独立な操作の回数への集約",
                    "prefix": "累積和の差分",
                    "reflect": "境界を越える経路を反射して除外",
                    "symmetry": "対称な割り当ての集約",
                    "binomial": "二項係数による集計",
                    "linear": "線形式への射影",
                    "dual": "目的値と添字の交換",
                    "dominance": "支配された状態の除去",
                    "index": "周期的な条件の逆引き",
                    "power": "遷移の反復合成",
                }
                print("変換     ", " → ".join(labels.get(step, step) for step in path))
            if model.get("after_projection"):
                print(
                    "集約     ",
                    len(model["live"]) - 1,
                    "変数を",
                    len(model["projection"]),
                    "個の線形式で保持",
                )
        if model.get("topology") == "choice":
            print(
                "元の探索 ",
                {
                    "permutation": "順列の列挙",
                    "binary": "位置ごとの二択",
                    "word": "文字列の列挙",
                }[model["enumeration"]],
            )
            if model["enumeration"] == "permutation":
                print("状態      使用済み集合（N! 通りの順列を 2^N 個の集合に集約）")
            if model["enumeration"] == "word":
                print(
                    "状態      禁止語の先頭と一致する最長の接尾辞（最大",
                    model["history_depth"],
                    "文字）",
                )
            if len(model["summaries"]) > 1:
                print("分解      互いに依存しない選択ごとに判定")
            for scan in model["summaries"]:
                if scan["order"]:
                    key, rev = scan["order"]
                    print("処理順   ", key, "の降順" if rev else "の昇順")
                if scan["split"]:
                    print("分割      最後に選ぶ個数を固定")
                labels = {
                    "first": "最初の選択",
                    "previous": "直前の選択",
                    "sum": "合計",
                    "minimum": "最小値",
                    "maximum": "最大値",
                    "residue": "余り",
                    "cardinality": "選択数",
                }
                print(
                    "状態     ",
                    " × ".join(f"{labels[a['kind']]}[{a['low']}〜{a['high']}]" for a in scan["axes"])
                    or "単一状態",
                )
        show_parts(model)
        if model.get("topology") == "layered-recurrence":
            print("依存順   ", model["rank"])
            for axis in model["state"]:
                if isinstance(axis, dict):
                    print(f"状態      {axis['name']}  {axis['lower']}〜{axis['upper']} ({axis['kind']})")
        trace = model.get("trace")
        if isinstance(trace, dict) and (case := trace.get("position_only_counterexample")):
            print("位置だけでは答えを区別できない入力")
            print(case.rstrip())
        if bounds := r.get("profile", {}).get("selected_ranges"):
            print("測定範囲 ", ranges(bounds))
        for bounds in r.get("search_ranges", []):
            print("探索範囲 ", ranges(bounds))
    if r["status"] == "OK":
        print(f"照合      サンプル {tests.get('samples', 0)} 件、未使用入力 {tests['heldout']} 件")
        if tests.get("production"):
            print(f"実行確認  本番サイズ {tests['production']} 件（正解との照合なし）")
    print(f"所要時間  {r['seconds']:.2f} 秒    seed {r['seed']}")


def result(args, r):
    command = args.command
    if command == "init":
        print("作成しました  " + "  ".join(r["created"]))
    elif command == "doctor":
        print(r["compiler"])
        print("全探索の構文解析  " + ("利用可能" if r.get("choice_parser") else "未導入（任意）"))
        print(f"{r['formatter']}  /  {r['platform']}  /  AC Library・Boost 確認済み")
        if r["generator_clean"]:
            print("ツールの版", r["revision"])
        else:
            print("ツールの版は未確認です。変更があるか、Git の情報がありません。")
    elif command == "sync":
        print(f"{r['header']} を更新しました。出力型は {r['output']['type']} です。")
    elif command == "naive":
        print("愚直解をコンパイルしました。./naive に入力を渡してください。")
    elif command == "test":
        t = r["tests"]
        if not t["samples"]:
            print(f"同一入力での再現性を {t['repeatability']} 件確認しました。サンプルとの照合は未実施です。")
        else:
            print(f"愚直解のサンプル照合  {t['oracle_samples']}/{t['samples']} 件一致")
            if t["skipped"]:
                print(f"範囲外の {t['skipped']} 件は未検査です。n2dp derive で生成コードと照合します。")
    elif command in ("derive", "stress", "explain"):
        if r["status"] == "OK":
            print("検証を通過しました。全入力での正しさは未証明です。")
        else:
            print(HINTS.get(r["status"], "検証が完了していません。"), r["status"])
            if r.get("message"):
                print(r["message"])
        summary(r, command == "explain")
        if r.get("stale"):
            print(
                "注意  直近の検証結果を現在の solver.cpp に適用できません。n2dp derive を再実行してください。"
            )
        elif command == "derive":
            print("保存先    solver.cpp")
        if case := r.get("counterexample"):
            print("反例     ", case)
    elif command == "emit":
        print("検証済みの候補を solver.cpp に復元しました。")
    elif command == "replay":
        print("今回は反例を再現しませんでした。")
    elif command == "check-source":
        print("生成元   ", r["repository"])
        print("コミット ", r["release"])
        print("手元のファイルと生成記録が一致しました。公開日時と大会での利用可否は確認していません。")


def failure(args, kind, message, case=None):
    print(HINTS.get(kind, "処理を完了できませんでした。"), f"({kind})", file=sys.stderr)
    if message:
        print(message, file=sys.stderr)
    if case:
        print(f"反例  {case}", file=sys.stderr)
    if args.command == "derive" and Path("solver.cpp").exists():
        print(
            "注意  solver.cpp は今回の導出結果ではありません。提出前にn2dp derive を再実行してください。",
            file=sys.stderr,
        )
