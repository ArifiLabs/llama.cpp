// Split-TU AVX2 compilation unit for MSVC (/arch:AVX2), preventing VEX leakage into baseline TUs.
#define ARIFI_DF11_BUILD_AVX2_TU 1
#define ARIFI_DF11_ONLY_AVX2     1
#undef  ARIFI_DF11_HAS_SPLIT_TU
#include "df11_simd.h"
