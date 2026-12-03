set(TARGET arifi-mmv-width)   # lane-304 D840: per-column width-identity census tool on base-v1 (copied from lane-304/fa-pair-y)
add_executable(${TARGET} mmv-width.cpp)
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
add_executable(arifi-fa-rowcmp fa-rowcmp.cpp)   # lane-304 D891: FA row in batch vs row alone
target_link_libraries(arifi-fa-rowcmp PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(arifi-fa-rowcmp PRIVATE cxx_std_17)
add_executable(arifi-det-probe det-probe.cpp)   # lane-304 D1014: whole-graph row identity + served verify walk on base-v2
target_link_libraries(arifi-det-probe PRIVATE llama-common llama ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(arifi-det-probe PRIVATE cxx_std_17)
add_executable(arifi-fa-groupcmp fa-groupcmp.cpp)   # lane-304 D667 (timing arm for D905)
target_link_libraries(arifi-fa-groupcmp PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(arifi-fa-groupcmp PRIVATE cxx_std_17)
