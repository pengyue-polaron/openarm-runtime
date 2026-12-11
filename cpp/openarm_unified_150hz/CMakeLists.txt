cmake_minimum_required(VERSION 3.22)
project(openarm_unified_150hz LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

find_package(OpenArmCAN REQUIRED)
find_package(orocos_kdl REQUIRED)
find_package(kdl_parser REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(urdfdom REQUIRED)
find_package(urdfdom_headers REQUIRED)
find_package(yaml-cpp REQUIRED)

if(NOT TARGET yaml-cpp::yaml-cpp AND TARGET yaml-cpp)
  add_library(yaml-cpp::yaml-cpp ALIAS yaml-cpp)
endif()
if(NOT TARGET kdl_parser::kdl_parser)
  add_library(kdl_parser::kdl_parser INTERFACE IMPORTED)
  target_link_libraries(kdl_parser::kdl_parser INTERFACE ${kdl_parser_LIBRARIES})
  target_include_directories(kdl_parser::kdl_parser INTERFACE ${kdl_parser_INCLUDE_DIRS})
endif()

add_executable(openarm_unified_150hz main.cpp)
target_compile_options(openarm_unified_150hz PRIVATE -O3 -Wall -Wextra)
target_link_libraries(
  openarm_unified_150hz
  PRIVATE
    OpenArmCAN::openarm_can
    Eigen3::Eigen
    ${orocos_kdl_LIBRARIES}
    kdl_parser::kdl_parser
    urdfdom::urdfdom_model
    yaml-cpp::yaml-cpp
)

add_executable(test_unified_safety test_unified_safety.cpp)
target_compile_options(test_unified_safety PRIVATE -O2 -Wall -Wextra)
target_link_libraries(
  test_unified_safety
  PRIVATE
    Eigen3::Eigen
    ${orocos_kdl_LIBRARIES}
    kdl_parser::kdl_parser
    urdfdom::urdfdom_model
    yaml-cpp::yaml-cpp
)

add_test(
  NAME test_unified_safety
  COMMAND test_unified_safety ${CMAKE_CURRENT_SOURCE_DIR}/../../configs/openarm/calibrated_openarm_params.json
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
  foreach(t openarm_unified_150hz test_unified_safety)
    target_link_options(${t} PRIVATE "-Wl,--disable-new-dtags")
    set_target_properties(${t} PROPERTIES
      INSTALL_RPATH "$ORIGIN/../lib;/opt/ros/humble/lib"
      INSTALL_RPATH_USE_LINK_PATH TRUE
    )
  endforeach()
endif()

install(TARGETS openarm_unified_150hz RUNTIME DESTINATION bin)
install(PROGRAMS bringup_can_150hz.sh DESTINATION bin)
