# Formats in place every C and C++ source git does not ignore, with the pinned clang-format major.
# Script mode: cmake -P cmake/ArenaiClangFormat.cmake

set(ARENAI_CLANG_FORMAT_MAJOR 23)

get_filename_component(ARENAI_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
find_program(ARENAI_GIT git REQUIRED)

##### pinned binary #####
find_program(ARENAI_CLANG_FORMAT NAMES clang-format-${ARENAI_CLANG_FORMAT_MAJOR} clang-format)
if (NOT ARENAI_CLANG_FORMAT)
    message(FATAL_ERROR "clang-format ${ARENAI_CLANG_FORMAT_MAJOR} is required, none found")
endif ()
execute_process(
    COMMAND "${ARENAI_CLANG_FORMAT}" --version
    OUTPUT_VARIABLE version_line
    COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCH "version ([0-9]+)" unused "${version_line}")
if (NOT CMAKE_MATCH_1 EQUAL ARENAI_CLANG_FORMAT_MAJOR)
    message(FATAL_ERROR
        "clang-format ${ARENAI_CLANG_FORMAT_MAJOR} is required, "
        "${ARENAI_CLANG_FORMAT} is version ${CMAKE_MATCH_1}")
endif ()

##### sources #####
execute_process(
    COMMAND "${ARENAI_GIT}" -c core.quotePath=false ls-files --cached --others --exclude-standard
            -- "*.h" "*.cpp" "*.c"
    WORKING_DIRECTORY "${ARENAI_REPO_ROOT}"
    OUTPUT_VARIABLE listing
    COMMAND_ERROR_IS_FATAL ANY)
string(REGEX REPLACE "\n$" "" listing "${listing}")
string(REPLACE "\n" ";" listing "${listing}")
set(sources "")
foreach (relative_path IN LISTS listing)
    # a file deleted from the working tree is still listed by the index
    if (EXISTS "${ARENAI_REPO_ROOT}/${relative_path}")
        list(APPEND sources "${relative_path}")
    endif ()
endforeach ()

##### format, 100 files per call to stay under the Windows command-line limit #####
list(LENGTH sources remaining)
while (remaining GREATER 0)
    list(SUBLIST sources 0 100 batch)
    list(REMOVE_ITEM sources ${batch})
    execute_process(
        COMMAND "${ARENAI_CLANG_FORMAT}" -i ${batch}
        WORKING_DIRECTORY "${ARENAI_REPO_ROOT}"
        COMMAND_ERROR_IS_FATAL ANY)
    list(LENGTH sources remaining)
endwhile ()
