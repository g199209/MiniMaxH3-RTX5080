# Pin the public C API headers and the Linux VFX runtime separately. The wheel
# is a zip archive. We only use native shared libraries and never import Python.
FetchContent_Declare(vfx_headers
    URL https://codeload.github.com/NVIDIA-Maxine/Maxine-VFX-SDK/tar.gz/f12bd18929e9065cff4f24cb93ac5f4202dc1c4a
    URL_HASH SHA256=351f5d2d219dae650061e9c34e2376fca2263558e1b0b1156432141f4ef79db3
    SOURCE_SUBDIR headers_only)
FetchContent_Declare(vfx_runtime
    URL https://pypi.nvidia.com/nvidia-vfx/nvidia_vfx-0.2.1.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
    DOWNLOAD_NAME vfx.zip
    URL_HASH SHA256=ade6f9191d43cf9d94d9e950cc11e38c3a790788f85b4565df8ceb578baf37e8
    SOURCE_SUBDIR runtime_only)
FetchContent_MakeAvailable(vfx_headers vfx_runtime)

# Keep the wheel's cuDNN shim out of the loader path. H3 supplies cuDNN 9.
set(vfx_dir "${CMAKE_CURRENT_BINARY_DIR}/vfx")
file(MAKE_DIRECTORY "${vfx_dir}")
foreach(lib IN ITEMS VideoFX VideoFXLocal NVCVImage nvngxruntime nvVFXVideoSuperRes)
    configure_file("${vfx_runtime_SOURCE_DIR}/nvvfx/libs/lib${lib}.so" "${vfx_dir}/" COPYONLY)
endforeach()
foreach(lib IN ITEMS nppc nppial nppicc nppidei nppig)
    configure_file("${vfx_runtime_SOURCE_DIR}/nvvfx/libs/lib${lib}.so.12" "${vfx_dir}/" COPYONLY)
endforeach()
configure_file("${vfx_runtime_SOURCE_DIR}/nvvfx/libs/libnvidia-ngx-vsr.so.1.8.3" "${vfx_dir}/" COPYONLY)
configure_file("${vfx_runtime_SOURCE_DIR}/nvidia_vfx.libs/libcudart-256e6409.so.12.9.79" "${vfx_dir}/" COPYONLY)

target_include_directories(h3media SYSTEM PRIVATE "${vfx_headers_SOURCE_DIR}/nvvfx/include")
target_link_libraries(h3media PRIVATE "${vfx_dir}/libVideoFX.so" "${vfx_dir}/libNVCVImage.so")
# The SDK loads effects and their dependencies at runtime. DT_RPATH also
# covers indirect dependencies. NGX looks for libcuda.so by name on WSL.
target_link_options(h3media INTERFACE "LINKER:--disable-new-dtags" "LINKER:-rpath-link,${vfx_dir}")
if(EXISTS "/usr/lib/wsl/lib/libcuda.so")
    target_link_options(h3media INTERFACE "LINKER:-rpath,/usr/lib/wsl/lib")
endif()
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)
set_target_properties(h3 PROPERTIES BUILD_RPATH_USE_ORIGIN TRUE)
