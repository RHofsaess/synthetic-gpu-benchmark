cmake_minimum_required(VERSION 3.10)
project(benchmark_framework)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
find_package(nvToolsExt REQUIRED)
find_package(Thrust REQUIRED)
find_package(cufft REQUIRED)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

file(GLOB SOURCES "src/*.cpp")

add_executable(benchmark_framework ${SOURCES})

target_link_libraries(benchmark_framework PRIVATE
    CUDA::cuda_driver
    CUDA::cudart_static
    nvToolsExt
    Thrust::Thrust
    cufft
)

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -lineinfo")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")