#pragma once

#include <string_view>

#ifdef NAIVE2DP_ORACLE_HEADER
#include NAIVE2DP_ORACLE_HEADER
#else
namespace naive2dp::detail {

inline constexpr std::string_view default_oracle_source{};

} // namespace naive2dp::detail
#endif
