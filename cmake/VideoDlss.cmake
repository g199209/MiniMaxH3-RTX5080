# Only the optional module links LibTorch, DLSS-NR and the driver Optical Flow API.
FetchContent_Declare(optical_flow
    URL https://codeload.github.com/NVIDIA/NVIDIAOpticalFlowSDK/tar.gz/edb50da3cf849840d680249aa6dbef248ebce2ca
    URL_HASH SHA256=215ba11fc010cf5c7aba0617db9e04bed957b771915184f3d7c20780b5780f2e
    SOURCE_SUBDIR headers_only)
FetchContent_MakeAvailable(optical_flow)
find_path(H3_TORCH_INCLUDE ATen/ATen.h REQUIRED)
find_library(H3_NVOF NAMES nvidia-opticalflow libnvidia-opticalflow.so.1 HINTS /usr/lib/wsl/lib REQUIRED)
file(GLOB nr_extensions "${H3_DLSS_SOURCE_DIR}/dlssnr/_C_sm120*.so")
list(LENGTH nr_extensions nr_count)
if(NOT nr_count EQUAL 1)
    message(FATAL_ERROR "Expected one built dlssnr/_C_sm120*.so in H3_DLSS_SOURCE_DIR. See VIDEO.md.")
endif()

set(nr_dir "${CMAKE_CURRENT_BINARY_DIR}/dlss")
get_filename_component(nr_name "${nr_extensions}" NAME)
configure_file("${nr_extensions}" "${nr_dir}/${nr_name}" COPYONLY)
add_library(h3_dlss MODULE src/dlss/small31.cpp src/dlss/kernels.cu)
set_target_properties(h3_dlss PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${nr_dir}"
    BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")
target_include_directories(h3_dlss SYSTEM PRIVATE "${H3_TORCH_INCLUDE}" "${optical_flow_SOURCE_DIR}"
    "${H3_DLSS_SOURCE_DIR}/csrc" "${H3_DLSS_SOURCE_DIR}/csrc/include")
target_compile_options(h3_dlss PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-ffile-prefix-map=${H3_DLSS_SOURCE_DIR}=dlssnr>")
target_link_options(h3_dlss PRIVATE "LINKER:--no-as-needed")
target_link_directories(h3_dlss PRIVATE "${nr_dir}")
target_link_libraries(h3_dlss PRIVATE CUDA::cuda_driver CUDA::cudart "${H3_NVOF}" "-l:${nr_name}")
foreach(lib IN ITEMS torch_cuda torch_cpu c10_cuda c10)
    find_library(H3_${lib} NAMES ${lib} HINTS "${H3_TORCH_INCLUDE}/../lib" REQUIRED)
    target_link_libraries(h3_dlss PRIVATE "${H3_${lib}}")
endforeach()
add_dependencies(h3 h3_dlss)

if(BUILD_TESTING)
    add_executable(test_dlss tests/dlss.cpp src/dlss/kernels.cu)
    target_link_libraries(test_dlss PRIVATE h3core)
    add_test(NAME dlss_kernels COMMAND test_dlss)
endif()
