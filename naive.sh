#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$project_dir/cmake/contest.sh"
problem_file="${1:-$PWD/problem.cpp}"
if [[ "$problem_file" != /* ]]; then problem_file="$PWD/$problem_file"; fi
tmp="$(mktemp -d "$PWD/.naive2dp.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
configure_problem "$project_dir" "$tmp/build" "$problem_file"
cmake --build "$tmp/build" --target naive2dp_naive --parallel 2 >/dev/null
cp -- "$tmp/build/naive2dp_naive" "$tmp/naive"
mv -- "$tmp/naive" ./naive
"$tmp/build/naive2dp_naive"
