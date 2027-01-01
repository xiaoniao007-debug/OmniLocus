cmake_minimum_required(VERSION 3.16)
project(omnilocus VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(ENABLE_CUDA "Enable optional CUDA GPU prefilter backend" OFF)

find_package(OpenMP REQUIRED)
find_package(ZLIB REQUIRED)

# Locate libhmmer and libeasel headers and libraries.
# Supported configurations:
#   1) -DPYHMMER_LIBS_DIR=/path/to/pyhmmer.libs (provides liblibhmmer + liblibeasel + include/)
#   2) -DHMMER_PREFIX=/path/to/hmmer_install (provides include/{hmmer.h,easel.h} and lib/lib{hmmer,easel}.a)
#   3) System / Homebrew / Conda search paths (including auto-detection of installed pyhmmer)
set(PYHMMER_LIBS_DIR "" CACHE PATH "Optional path to pyhmmer.libs directory containing libhmmer/libeasel")
set(HMMER_PREFIX "" CACHE PATH "Optional prefix directory for HMMER3 / Easel headers and libraries")

if(NOT PYHMMER_LIBS_DIR AND NOT HMMER_PREFIX)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import os, pyhmmer; p = os.path.join(os.path.dirname(os.path.dirname(pyhmmer.__file__)), 'pyhmmer.libs'); print(p if os.path.isdir(p) else '')"
            OUTPUT_VARIABLE _PYHMMER_AUTO_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_PYHMMER_AUTO_DIR)
            set(PYHMMER_LIBS_DIR "${_PYHMMER_AUTO_DIR}" CACHE PATH "Auto-detected pyhmmer.libs directory" FORCE)
        endif()
    endif()
endif()

set(_HMMER_INC_HINTS "")
set(_EASEL_INC_HINTS "")
set(_HMMER_LIB_HINTS "")

if(PYHMMER_LIBS_DIR)
    list(APPEND _HMMER_INC_HINTS "${PYHMMER_LIBS_DIR}/include/libhmmer" "${PYHMMER_LIBS_DIR}/include")
    list(APPEND _EASEL_INC_HINTS "${PYHMMER_LIBS_DIR}/include/libeasel" "${PYHMMER_LIBS_DIR}/include")
    list(APPEND _HMMER_LIB_HINTS "${PYHMMER_LIBS_DIR}")
endif()
if(HMMER_PREFIX)
    list(APPEND _HMMER_INC_HINTS "${HMMER_PREFIX}/include" "${HMMER_PREFIX}/include/hmmer" "${HMMER_PREFIX}/src")
    list(APPEND _EASEL_INC_HINTS "${HMMER_PREFIX}/include" "${HMMER_PREFIX}/include/easel" "${HMMER_PREFIX}/easel")
    list(APPEND _HMMER_LIB_HINTS "${HMMER_PREFIX}/lib" "${HMMER_PREFIX}/src" "${HMMER_PREFIX}/easel")
endif()

find_path(HMMER_INCLUDE_DIR
    NAMES hmmer.h
    HINTS ${_HMMER_INC_HINTS}
    PATH_SUFFIXES hmmer libhmmer
)
find_path(EASEL_INCLUDE_DIR
    NAMES easel.h
    HINTS ${_EASEL_INC_HINTS}
    PATH_SUFFIXES easel libeasel
)
find_library(HMMER_LIBRARY
    NAMES libhmmer hmmer
    HINTS ${_HMMER_LIB_HINTS}
)
find_library(EASEL_LIBRARY
    NAMES libeasel easel
    HINTS ${_HMMER_LIB_HINTS}
)

if(NOT HMMER_INCLUDE_DIR OR NOT EASEL_INCLUDE_DIR OR NOT HMMER_LIBRARY OR NOT EASEL_LIBRARY)
    message(FATAL_ERROR
        "Could not locate HMMER3 (hmmer.h / libhmmer) and Easel (easel.h / libeasel).\n"
        "  HMMER_INCLUDE_DIR = ${HMMER_INCLUDE_DIR}\n"
        "  EASEL_INCLUDE_DIR = ${EASEL_INCLUDE_DIR}\n"
        "  HMMER_LIBRARY     = ${HMMER_LIBRARY}\n"
        "  EASEL_LIBRARY     = ${EASEL_LIBRARY}\n"
        "Pass -DHMMER_PREFIX=/path/to/hmmer or -DPYHMMER_LIBS_DIR=/path/to/pyhmmer.libs."
    )
endif()

message(STATUS "Found HMMER include: ${HMMER_INCLUDE_DIR}")
message(STATUS "Found Easel include: ${EASEL_INCLUDE_DIR}")
message(STATUS "Found HMMER library: ${HMMER_LIBRARY}")
message(STATUS "Found Easel library: ${EASEL_LIBRARY}")

add_library(omnilocus_core STATIC
    src/prefilter_simd.cpp
    src/backend_factory.cpp
    src/dynamic_profile.cpp
    src/rule_engine.cpp
    src/macsyfinder_loader.cpp
    src/system_registry.cpp
    src/orf_provider.cpp
    src/hmm_scanner.cpp
    src/region_annotator.cpp
    src/output_writer.cpp
)

if(ENABLE_CUDA)
    enable_language(CUDA)
    target_compile_definitions(omnilocus_core PUBLIC OMNILOCUS_ENABLE_CUDA=1)
    target_sources(omnilocus_core PRIVATE src/prefilter_cuda.cu)
endif()

target_include_directories(omnilocus_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${HMMER_INCLUDE_DIR}
    ${EASEL_INCLUDE_DIR}
)
# Easel's ARM64 NEON C header (esl_neon.h) uses the C 'register' keyword, which Clang rejects in C++17/20 without -Wno-register
target_compile_options(omnilocus_core PUBLIC
    $<$<CXX_COMPILER_ID:Clang,AppleClang>:-Wno-register>
)
target_link_libraries(omnilocus_core PUBLIC
    OpenMP::OpenMP_CXX
    ZLIB::ZLIB
    ${HMMER_LIBRARY}
    ${EASEL_LIBRARY}
    m
)

if(PYHMMER_LIBS_DIR)
    set_target_properties(omnilocus_core PROPERTIES BUILD_RPATH "${PYHMMER_LIBS_DIR}")
endif()

add_executable(omnilocus src/main.cpp)
target_link_libraries(omnilocus PRIVATE omnilocus_core)

install(TARGETS omnilocus RUNTIME DESTINATION bin)

enable_testing()
foreach(t
    test_simd_msv
    test_rule_engine
    test_io_and_regression
    test_macsyfinder
    test_cli_config
    test_edge_io_cli
    test_edge_scanner
    test_edge_rules
    test_backend_config
    test_features)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE omnilocus_core)
    target_compile_options(${t} PRIVATE -UNDEBUG)
    add_test(NAME ${t} COMMAND ${t})
endforeach()
