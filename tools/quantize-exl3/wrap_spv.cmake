file(READ "${INC_FILE}" SPV_BODY)
file(WRITE "${OUT_FILE}" "#pragma once\n#include <cstdint>\nstatic const uint32_t exl3_viterbi_spv[] = ${SPV_BODY};\n")
