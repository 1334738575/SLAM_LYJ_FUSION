cmake_minimum_required(VERSION 3.20)
project(FUSION_LYJ VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CTest)

find_package(Eigen3 3.3 CONFIG QUIET)
if(NOT TARGET Eigen3::Eigen)
    find_package(Eigen3 REQUIRED)
endif()

add_library(FUSION_LYJ STATIC src/FusionField.cpp)
target_include_directories(FUSION_LYJ PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(FUSION_LYJ PUBLIC Eigen3::Eigen)

if(MSVC)
    target_compile_options(FUSION_LYJ PRIVATE /W4 /O2)
else()
    target_compile_options(FUSION_LYJ PRIVATE -Wall -Wextra -O2)
endif()

if(BUILD_TESTING)
    add_executable(fusion_field_test tests/fusion_field_test.cpp)
    target_link_libraries(fusion_field_test PRIVATE FUSION_LYJ)
    add_test(NAME fusion_field_test COMMAND fusion_field_test)
endif()

install(DIRECTORY include/ DESTINATION include)
install(TARGETS FUSION_LYJ ARCHIVE DESTINATION lib LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin)
