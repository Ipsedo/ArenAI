# Formats the repository: whitespace of every text file, then clang-format on C and C++ sources.
# Script mode: cmake -P cmake/ArenaiFormat.cmake

include("${CMAKE_CURRENT_LIST_DIR}/ArenaiFixWhitespace.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ArenaiClangFormat.cmake")
