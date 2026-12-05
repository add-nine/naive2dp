#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_dir="$project_dir/build"
problem_file="${1:-$PWD/problem.cpp}"
if [[ "$problem_file" != /* ]]; then problem_file="$PWD/$problem_file"; fi
cmake -S "$project_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
    -DNAIVE2DP_PROBLEM_FILE="$problem_file" >/dev/null
cmake --build "$build_dir" --target naive2dp_naive --parallel 2 >/dev/null
cp "$build_dir/naive2dp_naive" ./naive
exec ./naive
