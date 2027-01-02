cmake_minimum_required(VERSION 3.22.1)

project(campello_jepa VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(FetchContent)

# campello_nn and campello_weights have a BUILD_TESTS option, too. Ours has
# another name, so that turning it on doesn't build theirs.
option(CAMPELLO_JEPA_BUILD_TESTS "Build unit tests" OFF)
option(CAMPELLO_JEPA_BUILD_BENCHMARKS "Build benchmarks" OFF)

FetchContent_Declare(
    campello_nn
    GIT_REPOSITORY https://github.com/rusoleal/campello_nn.git
    GIT_TAG v0.7.1
)
FetchContent_Declare(
    campello_weights
    GIT_REPOSITORY https://github.com/rusoleal/campello_weights.git
    GIT_TAG v0.1.0
)
FetchContent_MakeAvailable(campello_nn campello_weights)

add_library(campello_jepa STATIC
    src/cem_planner.cpp
    src/le_world_model.cpp
)
add_library(campello_jepa::campello_jepa ALIAS campello_jepa)
target_compile_features(campello_jepa PUBLIC cxx_std_20)
set_target_properties(campello_jepa PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(campello_jepa PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_link_libraries(campello_jepa PUBLIC
    campello_nn::campello_nn
    campello_weights::campello_weights
)

# Windows looks for DLLs beside the program: campello_gpu's, and DirectML's,
# which isn't a CMake target, so campello_nn tells where it is.
function(campello_jepa_copy_dlls target)
    if(WIN32)
        get_target_property(directml_dll campello_nn CAMPELLO_NN_DIRECTML_DLL)
        if(NOT directml_dll)
            message(FATAL_ERROR "campello_jepa: campello_nn doesn't tell where DirectML.dll is")
        endif()
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${directml_dll}"
                $<TARGET_RUNTIME_DLLS:${target}>
                $<TARGET_FILE_DIR:${target}>
            COMMAND_EXPAND_LISTS
        )
    endif()
endfunction()

if(CAMPELLO_JEPA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(CAMPELLO_JEPA_BUILD_BENCHMARKS)
    foreach(name lewm_benchmark lewm_plan_benchmark lewm_push_t)
        add_executable(${name} benchmarks/${name}.cpp)
        target_link_libraries(${name} campello_jepa)
        campello_jepa_copy_dlls(${name})
    endforeach()
endif()
