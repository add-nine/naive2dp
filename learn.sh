#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$project_dir/cmake/contest.sh"
problem_file=
samples=
analyze=ON
while (( $# )); do
    case "$1" in
        --deep) export NAIVE2DP_DEEP=1 ;;
        --explain) export NAIVE2DP_EXPLAIN=1 ;;
        --analyze) analyze=ON ;;
        --no-analyze) analyze=OFF ;;
        --samples)
            if (( $# < 2 )) || [[ ! -d "$2" ]]; then
                echo "--samples に入出力ファイルのディレクトリを指定してください" >&2
                exit 1
            fi
            samples=$2
            shift
            ;;
        -*)
            echo "使用法 ./learn.sh [--deep] [--explain] [--analyze] [--samples DIR] [問題.cpp]" >&2
            exit 1
            ;;
        *)
            if [[ -n "$problem_file" ]]; then
                echo "問題ファイルを一つ指定してください" >&2
                exit 1
            fi
            problem_file=$1
            ;;
    esac
    shift
done

problem_file="${problem_file:-$PWD/problem.cpp}"
if [[ "$problem_file" != /* ]]; then problem_file="$PWD/$problem_file"; fi
tmp="$(mktemp -d "$PWD/.naive2dp.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
src="$tmp/solver.cpp"
build_dir="$tmp/build"
mkdir "$tmp/replay"
touch "$src"
configure_problem "$project_dir" "$build_dir" "$problem_file" \
    -DNAIVE2DP_SOLVER_FILE="$src" -DNAIVE2DP_SOURCE_ANALYSIS="$analyze"
cmake --build "$build_dir" --target naive2dp_problem --parallel 2 >/dev/null
if [[ "$analyze" == ON ]]; then
    export NAIVE2DP_SOURCE_HINT="$build_dir/source-analysis.txt"
fi
NAIVE2DP_REPLAY_DIR="$tmp/replay" "$build_dir/naive2dp_problem" >"$src"
if [[ ! -s "$src" ]]; then
    echo "提出コードが生成されませんでした" >&2
    exit 1
fi
cmake --build "$build_dir" --target naive2dp_submission --parallel 2 >/dev/null

shopt -s nullglob
inputs=("$tmp/replay"/*.in)
if [[ -n "$samples" ]]; then
    sample_inputs=("$samples"/*.in)
    if [[ -z "${sample_inputs[0]:-}" ]]; then
        echo "サンプルの .in ファイルが見つかりません" >&2
        exit 1
    fi
    inputs+=("${sample_inputs[@]}")
fi
for in_file in ${inputs[@]+"${inputs[@]}"}; do
    expected="${in_file%.in}.out"
    if [[ ! -f "$expected" ]]; then
        printf '検証用の出力が見つかりません %s\n' "$expected" >&2
        exit 1
    fi
    if ! "$build_dir/naive2dp_submission" <"$in_file" >"$tmp/actual" ||
       ! cmp -s <(awk '{sub(/\r$/, ""); for (i=1; i<=NF; i++) print $i}' "$expected") \
                <(awk '{sub(/\r$/, ""); for (i=1; i<=NF; i++) print $i}' "$tmp/actual"); then
        printf '提出コードが検証に失敗しました %s\n' "$in_file" >&2
        cat -- "$in_file" >&2
        exit 1
    fi
done
mv -- "$src" solver.cpp
