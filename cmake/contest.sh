# Use the toolchain from the normal setup, with an independent build per invocation.
configure_problem() {
    local project=$1 build=$2 problem=$3
    shift 3
    local key value
    local -a settings=()
    if [[ -f "$project/build/CMakeCache.txt" ]]; then
        while IFS='=' read -r key value; do
            case "$key" in
                CMAKE_GENERATOR:INTERNAL) settings+=(-G "$value") ;;
                CMAKE_CXX_COMPILER:*|CMAKE_CXX_FLAGS:*|CMAKE_CXX_FLAGS_RELEASE:*|CMAKE_TOOLCHAIN_FILE:*|CMAKE_PREFIX_PATH:*|CMAKE_OSX_*:*|Boost_DIR:*|NAIVE2DP_CLANG_FORMAT:*|NAIVE2DP_SOURCE_URL:*|NAIVE2DP_PROBLEM_INCLUDE_DIRS:*)
                    settings+=("-D$key=$value")
                    ;;
            esac
        done <"$project/build/CMakeCache.txt"
    fi
    cmake -S "$project" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        ${settings[@]+"${settings[@]}"} -DNAIVE2DP_PROBLEM_FILE="$problem" "$@" >/dev/null
}
