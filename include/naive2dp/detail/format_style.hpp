// .clang-format と同じ設定をコード生成で使用
#pragma once

#include <string_view>

namespace naive2dp::detail {

inline constexpr std::string_view cpp_format_style = R"ndp_style(BasedOnStyle: LLVM

IndentWidth: 4
ContinuationIndentWidth: 4
UseTab: Never

SortIncludes: CaseSensitive
IncludeBlocks: Preserve

ColumnLimit: 0
BreakTemplateDeclarations: Leave
SeparateDefinitionBlocks: Always
WrapNamespaceBodyWithEmptyLines: Always
ReflowComments: false

AllowShortIfStatementsOnASingleLine: AllIfsAndElse
AllowShortLoopsOnASingleLine: true
AllowShortBlocksOnASingleLine: Always
AllowShortFunctionsOnASingleLine: None
AllowShortLambdasOnASingleLine: All
AllowShortCaseLabelsOnASingleLine: true

SkipMacroDefinitionBody: true

ReferenceAlignment: Left
PackConstructorInitializers: Never
BreakConstructorInitializers: BeforeComma
)ndp_style";

} // namespace naive2dp::detail
