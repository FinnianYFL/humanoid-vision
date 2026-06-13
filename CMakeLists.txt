cmake_minimum_required(VERSION 3.8)
project(vision_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_python REQUIRED)
find_package(rclpy REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(nav_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "src/vision_control/ros/msg/TrackedObjects.msg"
  "src/vision_control/ros/msg/TrackedObject.msg"
  DEPENDENCIES sensor_msgs geometry_msgs std_msgs
)

ament_python_install_package(${PROJECT_NAME})

ament_export_dependencies(ament_cmake)
ament_package()
