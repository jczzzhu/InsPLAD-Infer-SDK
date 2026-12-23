cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Target CUDA architecture (Ampere sm_86)")
project(InsPLADInferSDK VERSION 1.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(INSPLAD_BUILD_SHARED "Build insplad_infer as a shared library" ON)
option(INSPLAD_ENABLE_ASAN "Enable AddressSanitizer + LeakSanitizer for memory safety checks" OFF)

set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Path to ONNX Runtime C++ SDK")

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include/x86_64-linux-gnu /usr/include /usr/local/tensorrt/include
)
find_library(TENSORRT_NVINFER nvinfer
    HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/tensorrt/lib
)
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_NVINFER)
    message(FATAL_ERROR "TensorRT headers/libraries not found!")
endif()

find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS "${ONNXRUNTIME_ROOT}/include" /usr/include/onnxruntime /usr/local/include/onnxruntime
)
find_library(ORT_LIBRARY onnxruntime
    HINTS "${ONNXRUNTIME_ROOT}/lib" /usr/lib/x86_64-linux-gnu /usr/local/lib
)
if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime C++ SDK not found! Set -DONNXRUNTIME_ROOT=<path>.")
endif()

message(STATUS "InsPLADInferSDK ${PROJECT_VERSION}")
message(STATUS "  TensorRT : ${TENSORRT_NVINFER}")
message(STATUS "  ORT      : ${ORT_LIBRARY}")
message(STATUS "  OpenCV   : ${OpenCV_VERSION}")
message(STATUS "  ASan     : ${INSPLAD_ENABLE_ASAN}")

set(SDK_LIB_TYPE STATIC)
if(INSPLAD_BUILD_SHARED)
    set(SDK_LIB_TYPE SHARED)
endif()

add_library(insplad_infer ${SDK_LIB_TYPE}
    src/preprocess.cu
    src/detector_factory.cpp
    src/tensorrt_engine.cpp
    src/ort_engine.cpp
    src/async_stream.cpp
)

target_include_directories(insplad_infer
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        ${OpenCV_INCLUDE_DIRS}
    PRIVATE
        ${TENSORRT_INCLUDE_DIR}
        ${ORT_INCLUDE_DIR}
)

target_link_libraries(insplad_infer
    PUBLIC
        ${OpenCV_LIBS}
    PRIVATE
        ${TENSORRT_NVINFER}
        ${ORT_LIBRARY}
        CUDA::cudart
        pthread
)

target_compile_options(insplad_infer PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

if(INSPLAD_ENABLE_ASAN)
    target_compile_options(insplad_infer PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address -fno-omit-frame-pointer -g>
    )
    target_link_options(insplad_infer PUBLIC -fsanitize=address)
endif()

get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)
set_target_properties(insplad_infer PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}"
    INSTALL_RPATH "${ORT_LIB_DIR}"
)

add_executable(cli_eval apps/cli_eval.cpp)
target_link_libraries(cli_eval PRIVATE insplad_infer)
target_compile_options(cli_eval PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(cli_eval PROPERTIES BUILD_RPATH "$ORIGIN:${ORT_LIB_DIR}")

add_executable(cli_stream apps/cli_stream.cpp)
target_link_libraries(cli_stream PRIVATE insplad_infer)
target_compile_options(cli_stream PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(cli_stream PROPERTIES BUILD_RPATH "$ORIGIN:${ORT_LIB_DIR}")
