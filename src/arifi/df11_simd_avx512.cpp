// Split-TU AVX-512 compilation unit for MSVC (/arch:AVX512), enabling EVEX VPTERNLOGD & ZMM without baseline leakage.
#define ARIFI_DF11_BUILD_AVX512_TU 1
#define ARIFI_DF11_ONLY_AVX512     1
#undef  ARIFI_DF11_HAS_SPLIT_TU
#include "df11_simd.h"
