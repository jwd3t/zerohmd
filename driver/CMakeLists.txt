cmake_minimum_required(VERSION 3.24)
project(zerohmd_driver VERSION 0.1.0 LANGUAGES CXX)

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

set(ZH_SHARED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../shared")
set(ZH_STAGE_DIR "${CMAKE_BINARY_DIR}/zerohmd")

# Shared IPC & kinematics static library (linked by both driver DLL and unit tests)
add_library(zerohmd_ipc_core STATIC
    src/shm_reader.cpp
    src/shm_reader.hpp
)
target_include_directories(zerohmd_ipc_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ZH_SHARED_DIR}"
)
if(WIN32)
    target_compile_definitions(zerohmd_ipc_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(zerohmd_ipc_core PUBLIC winmm)
endif()

# Native SteamVR OpenVR Driver DLL
add_library(driver_zerohmd SHARED
    src/driver_factory.cpp
    src/server_driver.cpp
    src/server_driver.hpp
    src/virtual_hmd.cpp
    src/virtual_hmd.hpp
    src/virtual_controller.cpp
    src/virtual_controller.hpp
)
target_include_directories(driver_zerohmd PRIVATE
    "${openvr_SOURCE_DIR}/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ZH_SHARED_DIR}"
)
target_link_libraries(driver_zerohmd PRIVATE zerohmd_ipc_core)
if(WIN32)
    target_compile_definitions(driver_zerohmd PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

set_target_properties(driver_zerohmd PROPERTIES
    PREFIX ""
    OUTPUT_NAME "driver_zerohmd"
    RUNTIME_OUTPUT_DIRECTORY "${ZH_STAGE_DIR}/bin/win64"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${ZH_STAGE_DIR}/bin/win64"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${ZH_STAGE_DIR}/bin/win64"
)

# Stage complete SteamVR driver package directory alongside the compiled DLL
add_custom_command(TARGET driver_zerohmd POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${ZH_STAGE_DIR}/resources/settings"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${ZH_STAGE_DIR}/resources/input"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/driver.vrdrivermanifest"
        "${ZH_STAGE_DIR}/driver.vrdrivermanifest"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/settings/default.vrsettings"
        "${ZH_STAGE_DIR}/resources/settings/default.vrsettings"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/input/zerohmd_knuckles_profile.json"
        "${ZH_STAGE_DIR}/resources/input/zerohmd_knuckles_profile.json"
)

# C++ Unit & Cross-Process Shared Memory Test Executable
add_executable(zerohmd_driver_tests
    tests/test_driver_core.cpp
)
target_include_directories(zerohmd_driver_tests PRIVATE
    "${openvr_SOURCE_DIR}/headers"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ZH_SHARED_DIR}"
)
target_link_libraries(zerohmd_driver_tests PRIVATE zerohmd_ipc_core)
if(WIN32)
    target_compile_definitions(zerohmd_driver_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
