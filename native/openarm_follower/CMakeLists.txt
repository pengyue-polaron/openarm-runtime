cmake_minimum_required(VERSION 3.16)
project(vlai_l1_openarm_follower LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VLAI_L1_SAFETY_ONLY "Build only the hardware-free runtime safety tests" OFF)
option(VLAI_L1_USE_OPENARM_CAN "Build vlai_l1_automatic_follower against open-source OpenArmCAN (zero X-Air)" OFF)

add_library(vlai_l1_motor_feedback STATIC motor_feedback.cpp feedback_wire.cpp feedback_log_buffer.cpp)
target_compile_options(vlai_l1_motor_feedback PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(vlai_l1_runtime_safety STATIC runtime_safety.cpp)
target_compile_options(vlai_l1_runtime_safety PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(vlai_l1_runtime_safety PUBLIC dl pthread)

include(CTest)
if(BUILD_TESTING)
  add_executable(vlai_l1_task_session_sim task_session_sim.cpp)
  target_compile_options(vlai_l1_task_session_sim PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(vlai_l1_task_session_sim PRIVATE pthread)
  add_executable(vlai_l1_task_session_core_test task_session_core_test.cpp)
  target_compile_options(vlai_l1_task_session_core_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME vlai_l1_task_session_core COMMAND vlai_l1_task_session_core_test)
  add_executable(vlai_l1_automatic_core_test automatic_core_test.cpp)
  target_compile_options(vlai_l1_automatic_core_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME vlai_l1_automatic_core COMMAND vlai_l1_automatic_core_test)
  add_executable(vlai_l1_feedback_log_buffer_test feedback_log_buffer_test.cpp)
  target_compile_options(vlai_l1_feedback_log_buffer_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(vlai_l1_feedback_log_buffer_test PRIVATE vlai_l1_motor_feedback)
  add_test(NAME vlai_l1_feedback_log_buffer COMMAND vlai_l1_feedback_log_buffer_test)

  add_executable(vlai_l1_motor_feedback_test motor_feedback_test.cpp)
  target_compile_options(vlai_l1_motor_feedback_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(vlai_l1_motor_feedback_test PRIVATE vlai_l1_motor_feedback)
  add_test(NAME vlai_l1_motor_feedback COMMAND vlai_l1_motor_feedback_test)

  add_executable(vlai_l1_runtime_safety_test runtime_safety_test.cpp)
  target_compile_options(vlai_l1_runtime_safety_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_link_libraries(vlai_l1_runtime_safety_test PRIVATE vlai_l1_runtime_safety)
  add_test(NAME vlai_l1_runtime_safety COMMAND vlai_l1_runtime_safety_test)
endif()

if(VLAI_L1_SAFETY_ONLY)
  return()
endif()

if(VLAI_L1_USE_OPENARM_CAN)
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
  if(NOT DEFINED OPENARM_UNIFIED_INCLUDE_DIR)
    set(OPENARM_UNIFIED_INCLUDE_DIR "/home/nvidia/openarm-oss/src/openarm_unified_150hz")
  endif()

  add_executable(vlai_l1_automatic_follower automatic_main.cpp passive_feedback_log.cpp)
  target_compile_definitions(vlai_l1_automatic_follower PRIVATE VLAI_L1_USE_OPENARM_CAN=1)
  target_compile_options(vlai_l1_automatic_follower PRIVATE -O2 -Wall -Wextra -Wpedantic)
  target_include_directories(vlai_l1_automatic_follower SYSTEM PRIVATE "${OPENARM_UNIFIED_INCLUDE_DIR}")
  target_link_libraries(
    vlai_l1_automatic_follower
    PRIVATE
      vlai_l1_runtime_safety
      vlai_l1_motor_feedback
      OpenArmCAN::openarm_can
      Eigen3::Eigen
      ${orocos_kdl_LIBRARIES}
      kdl_parser::kdl_parser
      urdfdom::urdfdom_model
      yaml-cpp::yaml-cpp
  )
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(vlai_l1_automatic_follower PRIVATE "-Wl,--disable-new-dtags")
    set_target_properties(vlai_l1_automatic_follower PROPERTIES
      BUILD_RPATH "/home/nvidia/openarm-oss/install/lib;/opt/ros/humble/lib;/opt/ros/humble/lib/${CMAKE_SYSTEM_PROCESSOR}-linux-gnu"
      BUILD_RPATH_USE_ORIGIN FALSE
    )
  endif()
  return()
endif()

if(NOT DEFINED X_AIR_SDK_ROOT)
  message(FATAL_ERROR "X_AIR_SDK_ROOT must point to the pinned x_air SDK checkout")
endif()

set(XAIR_TELEOP_ROOT "${X_AIR_SDK_ROOT}/publish/modules/src/xarm_teleop")
set(XAIR_CAN_ROOT "${X_AIR_SDK_ROOT}/publish/xarm_can/package")
set(XAIR_TELEOP_LIB
    "${XAIR_TELEOP_ROOT}/prebuilt/xarm_teleop/lib/${CMAKE_SYSTEM_PROCESSOR}/libxarm_teleop_lib.so")
set(XAIR_CAN_LIB
    "${XAIR_CAN_ROOT}/lib/${CMAKE_SYSTEM_PROCESSOR}/libxarm_can_sdk.so")

foreach(required_path IN ITEMS
    "${XAIR_TELEOP_ROOT}/include/xarm_teleop_sdk.h"
    "${XAIR_TELEOP_LIB}"
    "${XAIR_CAN_LIB}")
  if(NOT EXISTS "${required_path}")
    message(FATAL_ERROR "Required x_air SDK artifact is missing: ${required_path}")
  endif()
endforeach()

add_library(xair_teleop SHARED IMPORTED)
set_target_properties(xair_teleop PROPERTIES IMPORTED_LOCATION "${XAIR_TELEOP_LIB}")
add_library(xair_can SHARED IMPORTED)
set_target_properties(xair_can PROPERTIES IMPORTED_LOCATION "${XAIR_CAN_LIB}")

add_executable(vlai_l1_automatic_follower automatic_main.cpp passive_feedback_log.cpp)
target_compile_options(vlai_l1_automatic_follower PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(vlai_l1_automatic_follower PRIVATE "${XAIR_CAN_ROOT}/include")
target_link_libraries(vlai_l1_automatic_follower PRIVATE vlai_l1_runtime_safety vlai_l1_motor_feedback xair_can)
set_target_properties(vlai_l1_automatic_follower PROPERTIES
  BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${XAIR_CAN_ROOT}/lib/${CMAKE_SYSTEM_PROCESSOR}")

# The published library declares SONAME libxarm_can_sdk.so.1 but its
# architecture directory contains only libxarm_can_sdk.so. Keep the pinned
# checkout immutable and satisfy the loader from this disposable build tree.
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E create_symlink
          "${XAIR_CAN_LIB}" "${CMAKE_CURRENT_BINARY_DIR}/libxarm_can_sdk.so.1"
  RESULT_VARIABLE XAIR_CAN_LINK_RESULT
)
if(NOT XAIR_CAN_LINK_RESULT EQUAL 0)
  message(FATAL_ERROR "Could not stage libxarm_can_sdk.so.1 in the build tree")
endif()

add_executable(vlai_l1_xair_sidecar main.cpp passive_feedback_log.cpp)
target_compile_options(vlai_l1_xair_sidecar PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(vlai_l1_xair_sidecar PRIVATE "${XAIR_TELEOP_ROOT}/include")
target_link_options(vlai_l1_xair_sidecar PRIVATE -Wl,--no-as-needed)
target_link_libraries(vlai_l1_xair_sidecar PRIVATE vlai_l1_runtime_safety vlai_l1_motor_feedback xair_teleop xair_can)
set_target_properties(vlai_l1_xair_sidecar PROPERTIES
  ENABLE_EXPORTS ON
  BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${XAIR_TELEOP_ROOT}/prebuilt/xarm_teleop/lib/${CMAKE_SYSTEM_PROCESSOR};${XAIR_CAN_ROOT}/lib/${CMAKE_SYSTEM_PROCESSOR}"
)
