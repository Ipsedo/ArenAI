cmake_minimum_required(VERSION 3.29)

# std::format needs the macOS 13.3 libc++; must precede project()
set(CMAKE_OSX_DEPLOYMENT_TARGET "13.3" CACHE STRING "minimum macOS version")

project(arenai)

set(CMAKE_CXX_STANDARD 20)

enable_testing()

# Auto-export all symbols from our shared libraries on Windows (replaces the
# per-target WINDOWS_EXPORT_ALL_SYMBOLS property in each module).
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

# Windows has no rpath: executables only find DLLs next to themselves. One
# shared runtime directory for every target — ours and FetchContent's (RmlUi)
# alike — means no per-target DLL copying, and vcpkg's applocal deployment
# (freetype and friends next to rmlui.dll) lands where the executables live.
if (WIN32)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif ()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ArenaiRuntimeDlls)

# Self-contained release layout (Linux): the CD zips the executables with every
# bundled .so in a lib/ folder next to them (scripts/ci/package_linux.sh). The
# $ORIGIN-relative RPATH lets the relocated binaries find those libraries no
# matter where the zip is extracted. OFF by default so local dev builds keep
# their normal build-tree RPATH only.
option(ARENAI_PORTABLE_RPATH
        "Link with \$ORIGIN-relative RPATH for the packaged release layout" OFF)
if (ARENAI_PORTABLE_RPATH AND APPLE)
    # ArenAI.app layout (scripts/ci/package_macos.sh)
    set(CMAKE_BUILD_RPATH "@executable_path/../Frameworks;@loader_path")
elseif (ARENAI_PORTABLE_RPATH AND UNIX)
    # $ORIGIN/lib: executable at the zip root next to lib/
    # $ORIGIN: the bundled libraries resolving each other inside lib/
    set(CMAKE_BUILD_RPATH "$ORIGIN/lib;$ORIGIN")
endif ()

# Force golden-image tests to overwrite their reference files instead of
# comparing against them. ON disables every pixel assertion, so never turn it on
# to get a red CI green: that only hides the diff.
# The committed goldens are llvmpipe/Ubuntu-specific — regenerate them with
# scripts/goldens_docker.sh --regenerate, which runs the CI render environment.
option(ARENAI_REGENERATE_GOLDEN_IMAGES
        "Rebuild golden reference images instead of comparing against them" OFF)

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_controller")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_utils")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_view")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_model")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_core")

# Train main & lib
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_agent")

# Desktop main (game)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_desktop")

# Tests
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_view/tests")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_agent/tests")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_model/tests")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_core/tests")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/arenai_desktop/tests")

# Repository checks, usable with any generator
include(ProcessorCount)
ProcessorCount(ARENAI_JOBS)
if (ARENAI_JOBS EQUAL 0)
    set(ARENAI_JOBS 1)
endif ()
add_custom_target(format
        COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArenaiFormat.cmake"
        VERBATIM USES_TERMINAL)
add_custom_target(check
        COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ArenaiFormat.cmake"
        COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}" --config $<CONFIG>
                --parallel ${ARENAI_JOBS}
        COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${CMAKE_BINARY_DIR}" -C $<CONFIG>
                --output-on-failure
        VERBATIM USES_TERMINAL)
