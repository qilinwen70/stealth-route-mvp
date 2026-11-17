cmake_minimum_required(VERSION 3.10)
project(stealth_route_mvp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(stealth_route_mvp src/main.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(stealth_route_mvp PRIVATE -Wall -Wextra -O2)
endif()
