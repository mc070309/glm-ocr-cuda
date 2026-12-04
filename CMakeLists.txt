cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
endif()

project(glm_ocr_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(glmocr_core STATIC
    src/arena.cu
    src/safetensors.cpp
    src/ops/fp8.cu
    src/ops/gemm.cu
    src/ops/kernels.cu
    src/ops/attention.cu
    src/model_loader.cu
    src/vision.cu
    src/decoder.cu
    src/engine.cu
)

target_include_directories(glmocr_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(glmocr_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(glmocr_core
    PUBLIC
        CUDA::cudart
        CUDA::cublasLt
)

target_compile_options(glmocr_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)

if(MSVC)
    target_compile_options(glmocr_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_library(glmocr_cuda SHARED
    src/c_api.cpp
)
target_link_libraries(glmocr_cuda PRIVATE glmocr_core)
target_compile_definitions(glmocr_cuda PRIVATE GLMOCR_BUILD_SHARED)
if(MSVC)
    target_compile_options(glmocr_cuda PRIVATE /W4 /O2 /utf-8)
endif()

add_executable(test_vision
    tests/test_vision.cu
)
target_link_libraries(test_vision PRIVATE glmocr_core)
target_compile_options(test_vision PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_vision PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(glm_ocr_cli
    tests/glm_ocr_cli.cu
)
target_link_libraries(glm_ocr_cli PRIVATE glmocr_core)
target_compile_options(glm_ocr_cli PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(glm_ocr_cli PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()
