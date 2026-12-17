cmake_minimum_required(VERSION 3.22)
project(ThermaIndex)

set(CMAKE_CXX_STANDARD 17)

# Compiler flags
if(MSVC)
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} /arch:AVX2 /utf-8")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /arch:AVX2 /utf-8")
else()
    set(CMAKE_CXX_FLAGS_DEBUG "-march=native ${CMAKE_CXX_FLAGS_DEBUG}")
    set(CMAKE_CXX_FLAGS_RELEASE "-march=native ${CMAKE_CXX_FLAGS_RELEASE}")
endif()

# CPU-only training — no CUDA required
set(gpu_device torch::kCPU)
# Data directory relative to project root
set(data_father_path "\"${PROJECT_SOURCE_DIR}/data/\"")

configure_file(
        "${PROJECT_SOURCE_DIR}/include/DEFINE.h.in"
        "${PROJECT_SOURCE_DIR}/include/DEFINE.h"
)
configure_file(
        "${PROJECT_SOURCE_DIR}/index/include/Parameter.h.in"
        "${PROJECT_SOURCE_DIR}/index/include/Parameter.h"
)

# LibTorch — pass via -DCMAKE_PREFIX_PATH=<libtorch_root>
find_package(Torch REQUIRED)
find_package(Boost REQUIRED COMPONENTS fiber date_time system filesystem)

link_libraries("${TORCH_LIBRARIES}")
if(Boost_FOUND)
    link_libraries(${Boost_LIBRARIES})
    include_directories(${Boost_INCLUDE_DIRS})
endif()

# Route Agent training
add_executable(global_on_policy index/workspace/global_on_policy.cpp)
target_link_libraries(global_on_policy PUBLIC ${TORCH_LIBRARIES})

# Leaf Agent training
add_executable(train_leaf_agent index/workspace/train_leaf_agent.cpp)
target_link_libraries(train_leaf_agent PUBLIC ${TORCH_LIBRARIES})
if(Boost_FOUND)
    target_link_libraries(train_leaf_agent PUBLIC ${Boost_LIBRARIES})
endif()

# Shared library for JNA inference
add_library(thermastate_inference SHARED
    index/workspace/inference_bridge.cpp
)
target_link_libraries(thermastate_inference PUBLIC ${TORCH_LIBRARIES})
if(Boost_FOUND)
    target_link_libraries(thermastate_inference PUBLIC ${Boost_LIBRARIES})
endif()
set_target_properties(thermastate_inference PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

message(STATUS "Boost include dirs: ${Boost_INCLUDE_DIRS}")
message(STATUS "JNA inference library: thermastate_inference → build/lib/")
