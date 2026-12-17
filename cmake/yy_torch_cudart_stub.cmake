# Placeholder for the CUDA runtime target that torch's CMake config declares.
# This build is NPU-only: nothing here links a real CUDA library.
if(NOT TARGET torch::cudart)
  add_library(torch::cudart INTERFACE IMPORTED GLOBAL)
  set_target_properties(torch::cudart PROPERTIES INTERFACE_LINK_LIBRARIES "")
  message(STATUS "vllm-ascend (torch 2.11 build): defined empty placeholder target torch::cudart")
endif()
