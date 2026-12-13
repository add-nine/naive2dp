"""Human-readable output. Reports and --json retain the full diagnostics."""

import re
import sys
from pathlib import Path

COMMANDS = {
    "init": "problem.cpp の雛形を作る",
    "sync": "入力宣言から input.hpp を更新する",
    "naive": "愚直解をコンパイルして ./naive を作る",
    "test": "愚直解を samples/ の入出力例と照合する",
    "learn": "規則を推定し、検証を通過した solver.cpp を保存する",
    "stress": "solver.cpp と愚直解を追加の入力で比較する",
    "explain": "直近の学習結果と反例を確認する",
    "replay": "保存した反例を再実行する",
    "doctor": "コンパイラ、フォーマッタ、依存関係を確認する",
    "schema": "解釈した入力宣言を表示する",
    "emit": "検証済みの候補から solver.cpp を復元する",
    "contest-audit": "ローカルの生成元と出力の一致を調べる",
}

METHODS = {
    "capacity": "重さごとの最大価値",
    "value": "価値ごとの最小重量",
    "range-lazy": "遅延セグメント木",
    "range-scan": "区間の直接更新",
    "component-split": "連結成分ごとの部分集合 DP",
    "interval-product": "区間 DP",
    "anchored-split": "部分集合の分割",
    "count-lattice": "文字ごとの使用数と費用の DP",
    "semiring-power": "行列累乗",
    "digit-product": "桁 DP",
    "triangle": "三角形の表を使う漸化式",
    "reroot": "全方位木 DP",
    "scalar": "文字列・数列の状態遷移",
    "bellman": "ベルマン方程式",
}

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
    "BudgetExceeded": "学習・検証の時間切れです。--budget で合計時間を変更できます。",
    "ProductionTooLarge": "本番制約で計算量またはメモリの予算を超えました。まず入力の上限を確認してください。",
    "InsufficientObservations": "学習に使っていない検証入力が足りません。試せる入力の範囲を確認してください。",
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


def summary(r, detail=False):
    plan = r.get("plan", {})
    tests = r.get("tests", {})
    if name := plan.get("schedule"):
        label = METHODS.get(name, name)
        print(f"実行方法  {label}" + (f" ({name})" if detail and label != name else ""))
    if cost := plan.get("symbolic_operations"):
        print(f"計算量    {cost}")
    if memory := plan.get("peak_bytes"):
        print(f"メモリ    {memory / 2**20:.2f} MiB（推定）")
    if detail:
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
        print(f"{r['formatter']}  /  {r['platform']}  /  AC Library・Boost 確認済み")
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
                print(f"範囲外の {t['skipped']} 件は未検査です。learn で生成コードと照合します。")
    elif command in ("learn", "stress", "explain"):
        if r["status"] == "OK":
            print("検証を通過しました。全入力での正しさは未証明です。")
        else:
            print(HINTS.get(r["status"], "検証が完了していません。"), r["status"])
            if r.get("message"):
                print(r["message"])
        summary(r, command == "explain")
        if r.get("stale"):
            print("注意  直近の検証結果を現在の solver.cpp に適用できません。再学習してください。")
        elif command == "learn":
            print("保存先    solver.cpp")
        if case := r.get("counterexample"):
            print("反例     ", case)
    elif command == "emit":
        print("検証済みの候補を solver.cpp に復元しました。")
    elif command == "replay":
        print("今回は反例を再現しませんでした。")
    elif command == "contest-audit":
        print("手元の生成元と出力を確認しました。大会での利用可否は別途確認してください。")


def failure(args, kind, message, case=None):
    print(HINTS.get(kind, "処理を完了できませんでした。"), f"({kind})", file=sys.stderr)
    if message:
        print(message, file=sys.stderr)
    if case:
        print(f"反例  {case}", file=sys.stderr)
    if args.command == "learn" and Path("solver.cpp").exists():
        print(
            "注意  solver.cpp は今回の学習結果ではありません。提出前に再学習してください。", file=sys.stderr
        )
