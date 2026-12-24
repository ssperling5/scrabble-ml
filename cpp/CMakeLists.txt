cmake_minimum_required(VERSION 3.22)
project(scrabble_ml VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SCRABBLE_BUILD_TESTS "Build GoogleTest unit test suite" ON)
option(SCRABBLE_NATIVE_OPT "Enable -march=native in Release builds" ON)
option(SCRABBLE_X86_V3_OPT "Enable portable -march=x86-64-v3 (AVX2/FMA/BMI2) when native opt is off" OFF)
option(SCRABBLE_WITH_ONNXRUNTIME "Enable C++ ONNX Runtime neural move evaluator" ON)
set(ONNXRUNTIME_VERSION "1.32.0" CACHE STRING "ONNX Runtime C++ SDK version to fetch if ONNXRUNTIME_ROOT is unset")
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional path to a preinstalled ONNX Runtime C++ SDK directory")

find_package(Threads REQUIRED)
include(FetchContent)

# Optional ONNX Runtime C++ SDK integration (Phase 4)
if(SCRABBLE_WITH_ONNXRUNTIME)
    if(ONNXRUNTIME_ROOT STREQUAL "")
        set(ORT_ARCHIVE_NAME "onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz")
        FetchContent_Declare(
            onnxruntime_sdk
            URL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/${ORT_ARCHIVE_NAME}"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
        FetchContent_MakeAvailable(onnxruntime_sdk)
        set(ORT_ROOT_DIR "${onnxruntime_sdk_SOURCE_DIR}")
    else()
        set(ORT_ROOT_DIR "${ONNXRUNTIME_ROOT}")
    endif()

    find_library(ORT_LIBRARY
        NAMES onnxruntime
        PATHS "${ORT_ROOT_DIR}/lib" "${ORT_ROOT_DIR}/lib64"
        NO_DEFAULT_PATH
        REQUIRED
    )
    get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)

    add_library(onnxruntime::onnxruntime SHARED IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_LOCATION "${ORT_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${ORT_ROOT_DIR}/include"
    )
    message(STATUS "ONNX Runtime C++ SDK: ${ORT_ROOT_DIR} (${ORT_LIBRARY})")
endif()

# Core Scrabble C++20 library
add_library(scrabble_core STATIC
    src/board.cpp
    src/gaddag.cpp
    src/movegen.cpp
    src/game.cpp
    src/evaluator.cpp
    src/features.cpp
    src/gcg.cpp
    src/endgame_solver.cpp
    src/bayesian_inference.cpp
)

if(SCRABBLE_WITH_ONNXRUNTIME)
    target_sources(scrabble_core PRIVATE
        src/onnx_evaluator.cpp
        src/search_evaluator.cpp
    )
    target_link_libraries(scrabble_core PUBLIC onnxruntime::onnxruntime)
    target_compile_definitions(scrabble_core PUBLIC SCRABBLE_WITH_ONNXRUNTIME=1)
endif()

target_include_directories(scrabble_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(scrabble_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
    $<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3>
)

if(SCRABBLE_NATIVE_OPT AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    target_compile_options(scrabble_core PRIVATE $<$<CONFIG:Release>:-march=native>)
elseif(SCRABBLE_X86_V3_OPT AND (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang") AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"))
    target_compile_options(scrabble_core PRIVATE $<$<CONFIG:Release>:-march=x86-64-v3>)
endif()

function(scrabble_configure_runtime_rpath target_name)
    if(SCRABBLE_WITH_ONNXRUNTIME)
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "${ORT_LIB_DIR}"
            INSTALL_RPATH "${ORT_LIB_DIR}"
        )
    endif()
endfunction()

# Move generation micro-benchmark binary
add_executable(scrabble_bench benchmarks/bench_movegen.cpp)
target_link_libraries(scrabble_bench PRIVATE scrabble_core)
scrabble_configure_runtime_rpath(scrabble_bench)

# Multithreaded tournament & self-play dataset generator CLI
add_executable(scrabble_sim benchmarks/scrabble_sim.cpp)
target_link_libraries(scrabble_sim PRIVATE scrabble_core Threads::Threads)
scrabble_configure_runtime_rpath(scrabble_sim)

# Phase 4 ONNX inference latency & throughput benchmark CLI
if(SCRABBLE_WITH_ONNXRUNTIME)
    add_executable(scrabble_bench_onnx benchmarks/bench_inference.cpp)
    target_link_libraries(scrabble_bench_onnx PRIVATE scrabble_core)
    scrabble_configure_runtime_rpath(scrabble_bench_onnx)

    # Phase 5 2-ply determinized search latency benchmark CLI
    add_executable(scrabble_bench_search benchmarks/bench_search.cpp)
    target_link_libraries(scrabble_bench_search PRIVATE scrabble_core Threads::Threads)
    scrabble_configure_runtime_rpath(scrabble_bench_search)

    # Phase 6 Production C++20 POSIX HTTP/JSON Inference Server + Interactive Web UI host
    add_executable(scrabble_server apps/scrabble_server.cpp)
    target_link_libraries(scrabble_server PRIVATE scrabble_core Threads::Threads)
    scrabble_configure_runtime_rpath(scrabble_server)
endif()

# Unit tests via GoogleTest
if(SCRABBLE_BUILD_TESTS)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    add_executable(scrabble_tests
        tests/test_board.cpp
        tests/test_gaddag.cpp
        tests/test_movegen.cpp
        tests/test_game.cpp
        tests/test_features.cpp
        tests/test_gcg.cpp
        tests/test_endgame.cpp
        tests/test_bayesian.cpp
    )
    if(SCRABBLE_WITH_ONNXRUNTIME)
        target_sources(scrabble_tests PRIVATE
            tests/test_onnx.cpp
            tests/test_search.cpp
        )
    endif()
    target_link_libraries(scrabble_tests PRIVATE scrabble_core GTest::gtest_main)
    scrabble_configure_runtime_rpath(scrabble_tests)
    include(GoogleTest)
    gtest_discover_tests(scrabble_tests)
endif()
