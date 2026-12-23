set(TARGET llama-quantize-exl3)

set(EXL3_EXTRA_DEPS "")
set(EXL3_EXTRA_INCS "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src")
set(EXL3_EXTRA_LIBS llama-common llama ggml ${CMAKE_THREAD_LIBS_INIT})
set(EXL3_EXTRA_DEFS "")

if (GGML_VULKAN)
    find_package(Vulkan QUIET)
endif()
if (GGML_VULKAN AND Vulkan_FOUND AND Vulkan_GLSLC_EXECUTABLE)
    set(EXL3_VITERBI_COMP "${CMAKE_CURRENT_SOURCE_DIR}/exl3_viterbi.comp")
    set(EXL3_VITERBI_SPV  "${CMAKE_CURRENT_BINARY_DIR}/exl3_viterbi_spv.h")
    set(EXL3_VITERBI_INC  "${CMAKE_CURRENT_BINARY_DIR}/exl3_viterbi_spv.inc")
    add_custom_command(
        OUTPUT  "${EXL3_VITERBI_SPV}"
        COMMAND "${Vulkan_GLSLC_EXECUTABLE}" -fshader-stage=compute --target-env=vulkan1.1 -O -mfmt=c "${EXL3_VITERBI_COMP}" -o "${EXL3_VITERBI_INC}"
        COMMAND "${CMAKE_COMMAND}" -DINC_FILE="${EXL3_VITERBI_INC}" -DOUT_FILE="${EXL3_VITERBI_SPV}" -P "${CMAKE_CURRENT_SOURCE_DIR}/wrap_spv.cmake"
        DEPENDS "${EXL3_VITERBI_COMP}" "${CMAKE_CURRENT_SOURCE_DIR}/wrap_spv.cmake"
        COMMENT "Compiling exl3_viterbi.comp -> SPIR-V header"
    )
    list(APPEND EXL3_EXTRA_DEPS "${EXL3_VITERBI_SPV}")
    list(APPEND EXL3_EXTRA_INCS "${CMAKE_CURRENT_BINARY_DIR}" "${Vulkan_INCLUDE_DIR}")
    list(APPEND EXL3_EXTRA_LIBS "${Vulkan_LIBRARY}")
    list(APPEND EXL3_EXTRA_DEFS "EXL3_HAS_VULKAN=1")
endif()

add_executable(${TARGET} quantize-exl3.cpp ${EXL3_EXTRA_DEPS})
target_include_directories(${TARGET} PRIVATE ${EXL3_EXTRA_INCS})
target_link_libraries(${TARGET} PRIVATE ${EXL3_EXTRA_LIBS})
if (EXL3_EXTRA_DEFS)
    target_compile_definitions(${TARGET} PRIVATE ${EXL3_EXTRA_DEFS})
endif()
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (MSVC)
    target_compile_options(${TARGET} PRIVATE /O2)
else()
    target_compile_options(${TARGET} PRIVATE -O3)
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
