FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(campello_jepa_tests test_cem_planner.cpp test_le_world_model.cpp)
target_compile_definitions(campello_jepa_tests PRIVATE
    CAMPELLO_JEPA_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)
target_link_libraries(campello_jepa_tests campello_jepa GTest::gtest_main)
# Without a GPU backend, campello_nn computes on the CPU instead. The GPU tests
# would pass then without testing anything, so they're skipped.
get_target_property(nn_definitions campello_nn COMPILE_DEFINITIONS)
# On Windows it has one that has no shaders yet.
if("${nn_definitions}" MATCHES "CAMPELLO_NN_GPU_GENERIC_AVAILABLE" AND NOT WIN32)
    target_compile_definitions(campello_jepa_tests PRIVATE HAS_GPU_GENERIC=1)
endif()
# Before the tests are listed, which runs the program.
campello_jepa_copy_dlls(campello_jepa_tests)

include(GoogleTest)
gtest_discover_tests(campello_jepa_tests DISCOVERY_TIMEOUT 60)
