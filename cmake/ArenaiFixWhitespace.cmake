# Strips trailing whitespace and leaves one final newline in every text file git does not ignore.
# Script mode: cmake -P cmake/ArenaiFixWhitespace.cmake

get_filename_component(ARENAI_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
find_program(ARENAI_GIT git REQUIRED)

# files of the repository git holds for text and that match <pattern>
function(arenai_text_files pattern out_var)
    execute_process(
        COMMAND "${ARENAI_GIT}" -c core.quotePath=false grep --untracked -I -l -E -e "${pattern}"
        WORKING_DIRECTORY "${ARENAI_REPO_ROOT}"
        OUTPUT_VARIABLE listing
        RESULT_VARIABLE status)
    # git grep returns 1 when nothing matches
    if (status GREATER 1)
        message(FATAL_ERROR "git grep failed in ${ARENAI_REPO_ROOT}")
    endif ()
    string(REGEX REPLACE "\n$" "" listing "${listing}")
    string(REPLACE "\n" ";" listing "${listing}")
    set(${out_var} "${listing}" PARENT_SCOPE)
endfunction()

# file(READ) drops every carriage return; a Windows host writes them back by itself
function(arenai_write_text relative_path content)
    if (NOT CMAKE_HOST_WIN32 AND relative_path IN_LIST crlf_files)
        string(REPLACE "\n" "\r\n" content "${content}")
    endif ()
    file(WRITE "${ARENAI_REPO_ROOT}/${relative_path}" "${content}")
endfunction()

arenai_text_files("\r$" crlf_files)

##### trailing whitespace #####
arenai_text_files("[ \t]+\r?$" dirty_files)
foreach (relative_path IN LISTS dirty_files)
    file(READ "${ARENAI_REPO_ROOT}/${relative_path}" content)
    string(REGEX REPLACE "[ \t]+\n" "\n" content "${content}")
    string(REGEX REPLACE "[ \t]+$" "" content "${content}")
    arenai_write_text("${relative_path}" "${content}")
    message(STATUS "trailing whitespace fixed: ${relative_path}")
endforeach ()

##### end of file #####
arenai_text_files("" text_files)
foreach (relative_path IN LISTS text_files)
    set(path "${ARENAI_REPO_ROOT}/${relative_path}")
    file(SIZE "${path}" size)
    if (size EQUAL 0)
        continue()
    endif ()
    # last 3 bytes, enough to tell "\n", "\n\n" and "\n\r\n" apart
    math(EXPR offset "${size} - 3")
    if (offset LESS 0)
        set(offset 0)
    endif ()
    file(READ "${path}" tail OFFSET ${offset} HEX)
    if (tail MATCHES "0a$" AND NOT tail MATCHES "0a(0d)?0a$" AND NOT tail MATCHES "^(0d)?0a$")
        continue()
    endif ()

    file(READ "${path}" content)
    string(REGEX REPLACE "\n+$" "" content "${content}")
    if (NOT content STREQUAL "")
        string(APPEND content "\n")
    endif ()
    arenai_write_text("${relative_path}" "${content}")
    message(STATUS "end of file fixed: ${relative_path}")
endforeach ()
