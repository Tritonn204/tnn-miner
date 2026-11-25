# Build-only opt-in while NVIDIA qualification is limited to SM89.
# No CUDA toolkit is needed on machines running the resulting miner.
option(TNN_PEARL_CUDA_AOT "Build the qualified SM89 Pearl device modules" OFF)
if (TNN_PEARL_CUDA_AOT)
  find_program(PEARL_NVCC nvcc REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  include(FetchContent)
  FetchContent_Declare(pearl_cutlass
    GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
    GIT_TAG 5f06f5fc1a072bbe4815fae7ae8470b876ed603a
    GIT_PROGRESS TRUE
  )
  # Headers only: do not configure CUTLASS examples or its CUDA project.
  FetchContent_GetProperties(pearl_cutlass)
  if (NOT pearl_cutlass_POPULATED)
    FetchContent_Populate(pearl_cutlass)
  endif()
  set(pearl_cuda_dir "${PROJECT_SOURCE_DIR}/src/tnn_hip/crypto/pearl/nvidia")
  set(pearl_cuda_outputs)
  file(GLOB pearl_cuda_dependencies CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/tnn_hip/crypto/iris/gemm/nvidia/cutlass*.cuh"
    "${PROJECT_SOURCE_DIR}/src/tnn_hip/crypto/iris/gemm/nvidia/packed_layout.hpp"
    "${PROJECT_SOURCE_DIR}/src/tnn_hip/crypto/pearl/pearl*prepare.hip")
  foreach(module checkpoint prepare finish)
    set(output "${PROJECT_BINARY_DIR}/generated/pearl-cuda/${module}.cubin")
    add_custom_command(OUTPUT "${output}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${PROJECT_BINARY_DIR}/generated/pearl-cuda"
      COMMAND "${PEARL_NVCC}" -cubin -O3 -std=c++17 -arch=sm_89
        --expt-relaxed-constexpr -I${PROJECT_SOURCE_DIR}
        -I${pearl_cutlass_SOURCE_DIR}/include
        "${pearl_cuda_dir}/${module}.cu" -o "${output}"
      DEPENDS "${pearl_cuda_dir}/${module}.cu" ${pearl_cuda_dependencies}
        "${PROJECT_SOURCE_DIR}/src/tnn_hip/crypto/blake3-inline.hip.inc"
      VERBATIM)
    list(APPEND pearl_cuda_outputs "${output}")
  endforeach()
  set(pearl_cuda_header "${PROJECT_BINARY_DIR}/generated/pearl_cuda_aot.hpp")
  add_custom_command(OUTPUT "${pearl_cuda_header}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/embed_cuda.py"
      "${pearl_cuda_header}" ${pearl_cuda_outputs}
    DEPENDS ${pearl_cuda_outputs} "${CMAKE_CURRENT_LIST_DIR}/embed_cuda.py"
    VERBATIM)
  list(APPEND TNN_HIP_SOURCES "${pearl_cuda_header}" "${pearl_cuda_dir}/driver.cpp")
  add_compile_definitions(TNN_PEARL_CUDA_AOT=1)
endif()
