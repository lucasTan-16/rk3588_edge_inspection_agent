cmake_minimum_required(VERSION 3.8)
project(vira_perception_cpp)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-O3 -Wall -Wextra -Wpedantic)

option(ENABLE_ONNXRUNTIME "Enable ONNX Runtime C++ inference backend" OFF)
set(ONNXRUNTIME_INCLUDE_DIR "" CACHE PATH "Path to directory containing onnxruntime_cxx_api.h")
set(ONNXRUNTIME_LIB "" CACHE FILEPATH "Path to libonnxruntime.so")

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
  set(ENABLE_ONNXRUNTIME ON)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(vira_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

set(COMPONENT_SRCS
  src/image_source_node.cpp
  src/yolo_detector_node.cpp
  src/compliance_control_node.cpp
)

if(ENABLE_ONNXRUNTIME)
  message(STATUS "VIRA: Enabling ONNX Runtime backend")
  message(STATUS "  ONNXRUNTIME_INCLUDE_DIR=${ONNXRUNTIME_INCLUDE_DIR}")
  message(STATUS "  ONNXRUNTIME_LIB=${ONNXRUNTIME_LIB}")
  list(APPEND COMPONENT_SRCS src/ort_yolo_backend.cpp)
else()
  message(STATUS "VIRA: ONNX Runtime backend disabled (stub backend only)")
endif()

add_library(vira_perception_components SHARED ${COMPONENT_SRCS})

target_include_directories(vira_perception_components PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)

ament_target_dependencies(vira_perception_components
  rclcpp
  rclcpp_components
  sensor_msgs
  geometry_msgs
  std_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
  vira_msgs
)

target_link_libraries(vira_perception_components ${OpenCV_LIBS})

if(ENABLE_ONNXRUNTIME)
  target_compile_definitions(vira_perception_components PUBLIC VIRA_ENABLE_ONNXRUNTIME=1)
  target_include_directories(vira_perception_components PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(vira_perception_components ${ONNXRUNTIME_LIB})
  get_filename_component(ORT_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
  set_target_properties(vira_perception_components PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}"
    INSTALL_RPATH "${ORT_LIB_DIR}"
  )
endif()

rclcpp_components_register_nodes(vira_perception_components
  "vira::ImageSourceNode"
  "vira::YoloDetectorNode"
  "vira::ComplianceControlNode"
)

add_executable(vira_pipeline_runner src/pipeline_runner.cpp)
target_link_libraries(vira_pipeline_runner vira_perception_components)
ament_target_dependencies(vira_pipeline_runner rclcpp)
if(ENABLE_ONNXRUNTIME)
  get_filename_component(ORT_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
  set_target_properties(vira_pipeline_runner PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}"
    INSTALL_RPATH "${ORT_LIB_DIR}"
  )
endif()

install(TARGETS vira_perception_components vira_pipeline_runner
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_vira_perception test/test_vira_perception.cpp)
  if(TARGET test_vira_perception)
    target_include_directories(test_vira_perception PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(test_vira_perception ${OpenCV_LIBS})
  endif()
endif()

ament_package()
