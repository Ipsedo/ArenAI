cmake_minimum_required(VERSION 3.29)

project(arenai_agent)

set(CMAKE_CXX_STANDARD 20)

include(FetchContent)

# Save to png with STB
FetchContent_Declare(
        stb
        GIT_REPOSITORY https://github.com/nothings/stb.git
        GIT_TAG 31c1ad37456438565541f4919958214b6e762fb4 # master @ 2024
)
FetchContent_MakeAvailable(stb)

# argparse
FetchContent_Declare(
        argparse
        GIT_REPOSITORY https://github.com/p-ranav/argparse.git
        GIT_TAG v3.2
)
FetchContent_MakeAvailable(argparse)

# json
FetchContent_Declare(
        json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

# libtorch
if(NOT DEFINED LIBTORCH_PATH)
    set(LIBTORCH_PATH "/opt/libtorch")
endif()
list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_PATH}/share/cmake")
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# SOIL
FetchContent_Declare(
        soil2
        GIT_REPOSITORY https://github.com/SpartanJ/SOIL2.git
        GIT_TAG af13ed898a05fb1dbd4c16306e630f9caf27a6f6 # 1.31 + fixes
)
FetchContent_MakeAvailable(soil2)
# SOIL2 calls CFBundle* on macOS without linking CoreFoundation
if(APPLE)
    target_link_libraries(soil2 INTERFACE "-framework CoreFoundation")
endif()

# ARENAI modules
set(ARENAI_AGENT_PATH "${CMAKE_CURRENT_SOURCE_DIR}/src")
file(GLOB_RECURSE ARENAI_AGENT_SRC "${ARENAI_AGENT_PATH}/*.cpp")

# Dependencies shared by the executable and the shared library
set(ARENAI_AGENT_LINK_LIBS
        arenai_model
        arenai_view
        arenai_utils
        arenai_core
        ${TORCH_LIBRARIES}
        soil2
        argparse
        nlohmann_json::nlohmann_json
)

# Executable
add_executable(arenai_agent_train ${ARENAI_AGENT_SRC})
target_link_libraries(arenai_agent_train PRIVATE ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_train PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${stb_SOURCE_DIR}")
arenai_copy_runtime_dlls(arenai_agent_train TORCH)

# Library
add_library(arenai_agent SHARED ${ARENAI_AGENT_SRC})
target_link_libraries(arenai_agent PRIVATE ${ARENAI_AGENT_LINK_LIBS} "${stb_SOURCE_DIR}")
# nlohmann::json appears in the public factory.h contract
target_link_libraries(arenai_agent PUBLIC nlohmann_json::nlohmann_json)
target_include_directories(arenai_agent PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Probe: offline inspection of a saved actor in the training environment
add_executable(arenai_agent_probe "${CMAKE_CURRENT_SOURCE_DIR}/probe/probe.cpp")
target_link_libraries(arenai_agent_probe PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_probe TORCH)

# Match: a saved agent played under the desktop game's rules
add_executable(arenai_agent_match "${CMAKE_CURRENT_SOURCE_DIR}/probe/match.cpp")
target_link_libraries(arenai_agent_match PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_match PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
arenai_copy_runtime_dlls(arenai_agent_match TORCH)

# Render bench: training-environment step time with the agents' visions
add_executable(arenai_agent_render_bench "${CMAKE_CURRENT_SOURCE_DIR}/probe/render_bench.cpp")
target_link_libraries(arenai_agent_render_bench PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_render_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_render_bench TORCH)

# Idle duel: the learner against a motionless target that never fires
add_executable(arenai_agent_idle_duel "${CMAKE_CURRENT_SOURCE_DIR}/probe/idle_duel.cpp")
target_link_libraries(arenai_agent_idle_duel PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_idle_duel PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_idle_duel TORCH)

add_executable(arenai_agent_sigma_gradients "${CMAKE_CURRENT_SOURCE_DIR}/probe/sigma_gradients.cpp")
target_link_libraries(arenai_agent_sigma_gradients PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_sigma_gradients PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_sigma_gradients TORCH)

add_executable(arenai_agent_trigger_gradients "${CMAKE_CURRENT_SOURCE_DIR}/probe/trigger_gradients.cpp")
target_link_libraries(arenai_agent_trigger_gradients PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_trigger_gradients PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_trigger_gradients TORCH)

add_executable(arenai_agent_panorama_gradients "${CMAKE_CURRENT_SOURCE_DIR}/probe/panorama_gradients.cpp")
target_link_libraries(arenai_agent_panorama_gradients PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_panorama_gradients PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_panorama_gradients TORCH)

add_executable(arenai_agent_drive_cut_replay "${CMAKE_CURRENT_SOURCE_DIR}/probe/drive_cut_replay.cpp")
target_link_libraries(arenai_agent_drive_cut_replay PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_drive_cut_replay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_drive_cut_replay TORCH)

add_executable(arenai_agent_chunk_reset_check "${CMAKE_CURRENT_SOURCE_DIR}/probe/chunk_reset_check.cpp")
target_link_libraries(arenai_agent_chunk_reset_check PRIVATE arenai_agent ${ARENAI_AGENT_LINK_LIBS})
target_include_directories(arenai_agent_chunk_reset_check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
arenai_copy_runtime_dlls(arenai_agent_chunk_reset_check TORCH)
