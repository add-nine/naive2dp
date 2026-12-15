cmake_minimum_required(VERSION 3.20)
project(naive2dp VERSION 0.1.0 LANGUAGES CXX)

find_package(Boost CONFIG REQUIRED)
find_program(NAIVE2DP_CLANG_FORMAT NAMES clang-format clang-format-23 REQUIRED)

# Keep just the resolved tool paths. An installed CLI has no CMake cache.
get_target_property(boost_includes Boost::headers INTERFACE_INCLUDE_DIRECTORIES)
set(settings "${CMAKE_CURRENT_BINARY_DIR}/toolchain.txt")
file(GENERATE OUTPUT "${settings}" CONTENT
"CMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
NAIVE2DP_CLANG_FORMAT=${NAIVE2DP_CLANG_FORMAT}
NAIVE2DP_BOOST_INCLUDE_DIRS=${boost_includes}
")

# Compile the editable example through the same input reader as n2dp derive.
add_custom_target(naive ALL
  COMMAND "${CMAKE_COMMAND}" -E env
    "N2DP_TOOLCHAIN=${settings}"
    "${CMAKE_CURRENT_SOURCE_DIR}/n2dp" naive --source "${CMAKE_CURRENT_SOURCE_DIR}/problem.cpp"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/naive"
  VERBATIM)

set(datadir share/naive2dp)
install(PROGRAMS n2dp DESTINATION bin)
install(FILES "${settings}" .clang-format LICENSE THIRD_PARTY_NOTICES.md README.md problem.cpp DESTINATION ${datadir})
install(DIRECTORY cli/ DESTINATION ${datadir}/cli
  FILES_MATCHING PATTERN "*.py" PATTERN "*.hpp" PATTERN "*.in" PATTERN "*.md")
install(DIRECTORY include/ DESTINATION ${datadir}/include FILES_MATCHING PATTERN "*.hpp")
install(DIRECTORY third_party/ac-library/atcoder DESTINATION ${datadir}/third_party/ac-library)
install(FILES third_party/ac-library/LICENSE DESTINATION ${datadir}/third_party/ac-library)
install(FILES docs/getting-started.md docs/input.md docs/capabilities.md
  docs/algorithms.md docs/limitations.md DESTINATION ${datadir}/docs)
foreach(example knapsack range-updates derangements rolling)
  install(FILES examples/${example}/problem.cpp DESTINATION ${datadir}/examples/${example})
  install(FILES examples/${example}/samples/01.in examples/${example}/samples/01.out
    DESTINATION ${datadir}/examples/${example}/samples)
endforeach()

# Carry the revision only when the installed generator matches the checkout.
install(CODE "
  execute_process(
    COMMAND python3 \"${CMAKE_CURRENT_SOURCE_DIR}/cli/provenance.py\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${datadir}\"
    COMMAND_ERROR_IS_FATAL ANY)")
