cmake_minimum_required(VERSION 3.20)
project(naive2dp VERSION 0.1.0 LANGUAGES CXX)

include(CMakePackageConfigHelpers)
find_package(Boost CONFIG REQUIRED)
find_program(NAIVE2DP_CLANG_FORMAT NAMES clang-format clang-format-23 REQUIRED)
set(NAIVE2DP_SOURCE_URL "https://github.com/add-nine/naive2dp" CACHE STRING "Public source URL included in generated solvers")
set(NAIVE2DP_PROBLEM_FILE "${CMAKE_CURRENT_SOURCE_DIR}/problem.cpp" CACHE FILEPATH "Problem source used for learning")
set(NAIVE2DP_PROBLEM_INCLUDE_DIRS "" CACHE STRING "Additional include directories for the problem source")
option(NAIVE2DP_SOURCE_ANALYSIS "Use GCC data flow to order the learners" OFF)

add_library(naive2dp INTERFACE)
add_library(naive2dp::naive2dp ALIAS naive2dp)
target_compile_features(naive2dp INTERFACE cxx_std_20)
target_include_directories(naive2dp INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(naive2dp INTERFACE Boost::headers)
target_compile_definitions(naive2dp INTERFACE
  $<BUILD_INTERFACE:NAIVE2DP_CLANG_FORMAT_EXECUTABLE="${NAIVE2DP_CLANG_FORMAT}">)
if(NAIVE2DP_SOURCE_URL)
  target_compile_definitions(naive2dp INTERFACE NAIVE2DP_SOURCE_URL="${NAIVE2DP_SOURCE_URL}")
endif()

if(EXISTS "${NAIVE2DP_PROBLEM_FILE}")
  configure_file("${NAIVE2DP_PROBLEM_FILE}" ${CMAKE_CURRENT_BINARY_DIR}/oracle_source.cpp COPYONLY)
  file(READ ${CMAKE_CURRENT_BINARY_DIR}/oracle_source.cpp NAIVE2DP_ORACLE_SOURCE)
  string(SHA256 NAIVE2DP_ORACLE_HASH "${NAIVE2DP_ORACLE_SOURCE}")
  string(SUBSTRING "${NAIVE2DP_ORACLE_HASH}" 0 12 NAIVE2DP_ORACLE_HASH)
  set(NAIVE2DP_ORACLE_DELIMITER "ndp_${NAIVE2DP_ORACLE_HASH}")
  configure_file(cmake/oracle_source.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/naive2dp_oracle_source.hpp @ONLY)
  get_filename_component(NAIVE2DP_PROBLEM_DIR "${NAIVE2DP_PROBLEM_FILE}" DIRECTORY)
  foreach(target naive2dp_problem naive2dp_naive)
    add_executable(${target} "${NAIVE2DP_PROBLEM_FILE}")
    target_link_libraries(${target} PRIVATE naive2dp)
    target_compile_features(${target} PRIVATE cxx_std_23)
    target_include_directories(${target} PRIVATE
      "${NAIVE2DP_PROBLEM_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ac-library"
      ${NAIVE2DP_PROBLEM_INCLUDE_DIRS})
    target_compile_definitions(${target} PRIVATE
      NAIVE2DP_ORACLE_HEADER="${CMAKE_CURRENT_BINARY_DIR}/naive2dp_oracle_source.hpp")
  endforeach()
  target_compile_definitions(naive2dp_naive PRIVATE NAIVE2DP_NAIVE)

  if(NAIVE2DP_SOURCE_ANALYSIS AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND UNIX)
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=plugin
      OUTPUT_VARIABLE gcc_plugin_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
    find_path(NAIVE2DP_GMP_INCLUDE_DIR gmp.h)
    if(EXISTS "${gcc_plugin_dir}/include/gcc-plugin.h" AND NAIVE2DP_GMP_INCLUDE_DIR)
      add_library(naive2dp_source MODULE cmake/source_analysis.cpp)
      set_target_properties(naive2dp_source PROPERTIES PREFIX "")
      target_compile_features(naive2dp_source PRIVATE cxx_std_17)
      target_include_directories(naive2dp_source SYSTEM PRIVATE
        "${gcc_plugin_dir}/include" "${NAIVE2DP_GMP_INCLUDE_DIR}")
      target_compile_options(naive2dp_source PRIVATE -fno-rtti)
      if(APPLE)
        target_link_options(naive2dp_source PRIVATE "LINKER:-undefined,dynamic_lookup")
      endif()
      add_dependencies(naive2dp_problem naive2dp_source)
      target_compile_options(naive2dp_problem PRIVATE
        "-fplugin=$<TARGET_FILE:naive2dp_source>"
        "-fplugin-arg-naive2dp_source-output=${CMAKE_CURRENT_BINARY_DIR}/source-analysis.txt")
    endif()
  endif()
endif()

if(NAIVE2DP_SOLVER_FILE AND EXISTS "${NAIVE2DP_SOLVER_FILE}")
  add_executable(naive2dp_submission "${NAIVE2DP_SOLVER_FILE}")
  target_compile_features(naive2dp_submission PRIVATE cxx_std_23)
  target_link_libraries(naive2dp_submission PRIVATE Boost::headers)
  target_include_directories(naive2dp_submission PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ac-library" "${NAIVE2DP_PROBLEM_DIR}" ${NAIVE2DP_PROBLEM_INCLUDE_DIRS})
  set_target_properties(naive2dp_submission PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()

configure_package_config_file(cmake/naive2dpConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/naive2dpConfig.cmake
  INSTALL_DESTINATION lib/cmake/naive2dp)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/naive2dpConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(DIRECTORY include/ DESTINATION include)
install(TARGETS naive2dp EXPORT naive2dpTargets)
install(EXPORT naive2dpTargets NAMESPACE naive2dp:: DESTINATION lib/cmake/naive2dp)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/naive2dpConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/naive2dpConfigVersion.cmake DESTINATION lib/cmake/naive2dp)
install(FILES LICENSE README.md THIRD_PARTY_NOTICES.md DESTINATION share/doc/naive2dp)
install(FILES
  docs/getting-started.md docs/input.md docs/capabilities.md
  docs/algorithms.md docs/limitations.md docs/cpp-api.md
  DESTINATION share/doc/naive2dp/docs)
install(FILES cli/README.md cli/contest.md DESTINATION share/doc/naive2dp/cli)
