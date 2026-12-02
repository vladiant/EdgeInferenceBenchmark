cmake_minimum_required(VERSION 3.20)

# Single source of truth for the release version: the top-level VERSION file.
# The PM/release process bumps this via the semver-version-publish workflow.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" EIB_VERSION LIMIT_COUNT 1)
string(STRIP "${EIB_VERSION}" EIB_VERSION)

project(EdgeInferenceBenchmark
    VERSION ${EIB_VERSION}
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(EIB_BUILD_TESTS "Build the GoogleTest suite" ON)
option(EIB_BUILD_TOOLS "Build offline setup tools (SVM trainer)" ON)
option(EIB_ENABLE_SANITIZERS "Enable ASan/UBSan on debug builds" OFF)
option(EIB_ENABLE_CLANG_TIDY "Run clang-tidy on first-party targets" ON)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(EibHelpers)

# clang-tidy wiring (design 3.5 D-5, with PM override to default ON). Degrade
# gracefully: when requested but not installed, warn and skip rather than fail.
# The .clang-tidy config is used verbatim, but the header filter is overridden
# at invocation so diagnostics stay within first-party headers only.
set(EIB_CLANG_TIDY_COMMAND "")
if(EIB_ENABLE_CLANG_TIDY)
    find_program(EIB_CLANG_TIDY_EXE NAMES clang-tidy)
    if(EIB_CLANG_TIDY_EXE)
        set(EIB_CLANG_TIDY_COMMAND
            "${EIB_CLANG_TIDY_EXE};--config-file=${CMAKE_SOURCE_DIR}/.clang-tidy;--header-filter=${CMAKE_SOURCE_DIR}/(include|src|apps|tests)/.*")
        message(STATUS "clang-tidy enabled on first-party targets: ${EIB_CLANG_TIDY_EXE}")
    else()
        message(WARNING
            "EIB_ENABLE_CLANG_TIDY is ON but clang-tidy was not found; skipping clang-tidy.")
    endif()
endif()

# HOGDescriptor lives in the objdetect module, so it is required in addition to
# the core/imgproc/ml/dnn modules named in the design.
find_package(OpenCV REQUIRED COMPONENTS core imgproc ml dnn objdetect)

set(EIB_CORE_SOURCES
    src/dataset/mnist_dataset.cpp
    src/classifier/classifier.cpp
    src/classifier/hog_features.cpp
    src/classifier/classical_classifier.cpp
    src/classifier/cnn_classifier.cpp
    src/classifier/classifier_factory.cpp
    src/benchmark/benchmark_config.cpp
    src/benchmark/thread_scope.cpp
    src/benchmark/metrics.cpp
    src/benchmark/runner.cpp
    src/report/console_reporter.cpp
    src/report/csv_reporter.cpp
    src/report/json_reporter.cpp
    src/platform/run_metadata.cpp
)

add_library(eib_core STATIC ${EIB_CORE_SOURCES})
target_include_directories(eib_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(eib_core SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(eib_core PUBLIC ${OpenCV_LIBS})
target_compile_features(eib_core PUBLIC cxx_std_17)
eib_apply_warnings(eib_core)

add_executable(edge_inference_benchmark apps/main.cpp)
target_link_libraries(edge_inference_benchmark PRIVATE eib_core)
eib_apply_warnings(edge_inference_benchmark)

if(EIB_BUILD_TOOLS)
    add_executable(eib_train_svm scripts/train_svm.cpp)
    target_link_libraries(eib_train_svm PRIVATE eib_core)
    eib_apply_warnings(eib_train_svm)
endif()

if(EIB_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Install rules (packaging inputs only: app binary + license + docs).
# Data/model artifacts are provisioned locally and intentionally NOT packaged.
# ---------------------------------------------------------------------------
include(GNUInstallDirs)

install(TARGETS edge_inference_benchmark
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
    DESTINATION ${CMAKE_INSTALL_DOCDIR})

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/docs/"
    DESTINATION ${CMAKE_INSTALL_DOCDIR})

# ---------------------------------------------------------------------------
# CPack: produce a simple, portable source-independent binary tarball (TGZ).
#   cmake --build build --target package     # or: cpack from the build tree
# ---------------------------------------------------------------------------
set(CPACK_PACKAGE_NAME "EdgeInferenceBenchmark")
set(CPACK_PACKAGE_VENDOR "EdgeInferenceBenchmark")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY
    "Edge inference benchmark harness (classical vs CNN on MNIST)")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_GENERATOR "TGZ")
set(CPACK_PACKAGE_FILE_NAME
    "${CPACK_PACKAGE_NAME}-${CPACK_PACKAGE_VERSION}-${CMAKE_SYSTEM_NAME}")
include(CPack)
