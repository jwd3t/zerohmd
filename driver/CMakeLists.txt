cmake_minimum_required(VERSION 3.24)
project(freehands_driver VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
endif()

include(FetchContent)
FetchContent_Declare(
    openvr
    GIT_REPOSITORY https://github.com/ValveSoftware/openvr.git
    GIT_TAG v2.5.1
    GIT_SHALLOW TRUE
)
FetchContent_Populate(openvr)

set(FH_SHARED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../shared")
set(FH_STAGE_DIR "${CMAKE_BINARY_DIR}/freehands")

# Shared IPC & kinematics static library (linked by both driver DLL and unit tests)
add_library(freehands_ipc_core STATIC
    src/shm_reader.cpp
    src/shm_reader.hpp
)
target_include_directories(freehands_ipc_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${FH_SHARED_DIR}"
)
if(WIN32)
    target_compile_definitions(freehands_ipc_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(freehands_ipc_core PUBLIC winmm)
endif()

# Native SteamVR OpenVR Driver DLL
add_library(driver_freehands SHARED
    src/driver_factory.cpp
    src/server_driver.cpp
    src/server_driver.hpp
    src/virtual_hmd.cpp
    src/virtual_hmd.hpp
    src/virtual_controller.cpp
    src/virtual_controller.hpp
)
target_include_directories(driver_freehands PRIVATE
    "${openvr_SOURCE_DIR}/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${FH_SHARED_DIR}"
)
target_link_libraries(driver_freehands PRIVATE freehands_ipc_core)
if(WIN32)
    target_compile_definitions(driver_freehands PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

set_target_properties(driver_freehands PROPERTIES
    PREFIX ""
    OUTPUT_NAME "driver_freehands"
    RUNTIME_OUTPUT_DIRECTORY "${FH_STAGE_DIR}/bin/win64"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${FH_STAGE_DIR}/bin/win64"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${FH_STAGE_DIR}/bin/win64"
)

# Stage complete SteamVR driver package directory alongside the compiled DLL
add_custom_command(TARGET driver_freehands POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${FH_STAGE_DIR}/resources/settings"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${FH_STAGE_DIR}/resources/input"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/driver.vrdrivermanifest"
        "${FH_STAGE_DIR}/driver.vrdrivermanifest"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/settings/default.vrsettings"
        "${FH_STAGE_DIR}/resources/settings/default.vrsettings"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/input/freehands_knuckles_profile.json"
        "${FH_STAGE_DIR}/resources/input/freehands_knuckles_profile.json"
)

# C++ Unit & Cross-Process Shared Memory Test Executable
add_executable(freehands_driver_tests
    tests/test_driver_core.cpp
)
target_include_directories(freehands_driver_tests PRIVATE
    "${openvr_SOURCE_DIR}/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${FH_SHARED_DIR}"
)
target_link_libraries(freehands_driver_tests PRIVATE freehands_ipc_core)
if(WIN32)
    target_compile_definitions(freehands_driver_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
