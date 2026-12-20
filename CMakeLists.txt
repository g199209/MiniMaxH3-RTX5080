cmake_minimum_required(VERSION 3.25)
project(h3 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120-real)

find_package(CUDAToolkit 13.3 REQUIRED)
find_package(nlohmann_json 3.11 REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(Threads REQUIRED)
find_library(CUDNN cudnn REQUIRED)
get_filename_component(CUDNN_LIBDIR "${CUDNN}" DIRECTORY)
set(CMAKE_BUILD_RPATH "${CUDNN_LIBDIR};${CUDAToolkit_LIBRARY_DIR}")

include(FetchContent)
FetchContent_Declare(frontend
    URL https://codeload.github.com/NVIDIA/cudnn-frontend/tar.gz/refs/tags/v1.19.1
    URL_HASH SHA256=532724b8dad2c7a494ab30b41430b2ad4696ffb45e3785941d5dbf060468717d
    SOURCE_SUBDIR headers_only)
FetchContent_MakeAvailable(frontend)

# Keep the builder's checkout and dependency paths out of __FILE__ strings.
foreach(root IN ITEMS "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}" "${frontend_SOURCE_DIR}")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-ffile-prefix-map=${root}=.>")
endforeach()

add_library(h3fp4 OBJECT src/flash4.cu)
set_target_properties(h3fp4 PROPERTIES CUDA_ARCHITECTURES OFF)
target_compile_options(h3fp4 PRIVATE --generate-code=arch=compute_120a,code=sm_120a --use_fast_math)

add_library(h3core STATIC $<TARGET_OBJECTS:h3fp4>
    src/attention.cpp src/ops.cu src/weights.cpp src/linear.cpp
    src/noise.cpp src/text.cpp src/prompt.cpp src/dit.cpp src/decode.cu src/reference.cu src/image.cpp)
target_include_directories(h3core SYSTEM PRIVATE ${frontend_SOURCE_DIR}/include)
target_include_directories(h3core PUBLIC src)
target_link_libraries(h3core PUBLIC CUDA::nvml CUDA::nvrtc CUDA::cuda_driver CUDA::cudart
    CUDA::cublasLt CUDA::cublas ${CUDNN} nlohmann_json::nlohmann_json
    ICU::uc ICU::i18n PNG::PNG JPEG::JPEG Threads::Threads)
set_source_files_properties(src/attention.cpp PROPERTIES COMPILE_OPTIONS "-O1")

add_executable(h3 src/main.cpp)
target_link_libraries(h3 PRIVATE h3core)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_ops tests/ops.cpp)
    target_link_libraries(test_ops PRIVATE h3core)
    add_test(NAME ops COMMAND test_ops)
    add_test(NAME help COMMAND h3 --help)
    add_test(NAME invalid_count COMMAND h3 generate --prompt test --count 0)
    set_tests_properties(invalid_count PROPERTIES WILL_FAIL TRUE)
    add_executable(test_encoder EXCLUDE_FROM_ALL tests/encoder.cpp)
    target_link_libraries(test_encoder PRIVATE h3core)
    add_executable(bench_attention EXCLUDE_FROM_ALL tests/bench_attention.cu)
    target_link_libraries(bench_attention PRIVATE h3core)
endif()

option(H3_VIDEO "Build the H3 video CLI and offline NVFP4 converter" ON)
if(H3_VIDEO)
    # Use pinned static audiovisual codecs, conditioning and calibration primitives.
    # Do not build the upstream CLI, shared runtime or server.
    FetchContent_Declare(tela
        GIT_REPOSITORY https://github.com/sfumato-ai/tela.git
        GIT_TAG 181e218e45b15e0d383b516f39f5855f22948f0a
        GIT_SUBMODULES ""
        SOURCE_SUBDIR skip)
    FetchContent_MakeAvailable(tela)
    function(h3_video_dependencies)
        set(TELA_TESTS OFF)
        set(CMAKE_CUDA_ARCHITECTURES 120)
        set(src "${tela_SOURCE_DIR}/native")
        add_subdirectory("${src}" "${tela_BINARY_DIR}" EXCLUDE_FROM_ALL)
        # Ship the default calibration scales alongside h3. Never bake the
        # build machine's dependency prefix into the installed executable.
        configure_file("${src}/assets/h3-act-scales.safetensors"
                       "${CMAKE_CURRENT_BINARY_DIR}/assets/h3-act-scales.safetensors" COPYONLY)
        get_property(deps DIRECTORY "${src}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(dep IN LISTS deps)
            get_target_property(type ${dep} TYPE)
            if(type MATCHES "^(STATIC|OBJECT)_LIBRARY$")
                target_compile_options(${dep} PRIVATE
                    "$<$<COMPILE_LANGUAGE:CXX>:-ffile-prefix-map=${src}=tela>"
                    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${src}=tela>")
                get_target_property(defines ${dep} COMPILE_DEFINITIONS)
                if(defines)
                    list(FILTER defines EXCLUDE REGEX "^TELA_ASSETS_DIR=")
                    set_property(TARGET ${dep} PROPERTY COMPILE_DEFINITIONS "${defines}")
                endif()
            endif()
        endforeach()
    endfunction()
    h3_video_dependencies()
    include(cmake/VideoVae.cmake)
    h3_video_vae(tela_h3_video_vae "${tela_SOURCE_DIR}/native")
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(AV REQUIRED IMPORTED_TARGET
        libavcodec>=60 libavformat>=60 libavutil>=58 libavfilter>=9 libswscale>=7)
    add_library(h3media STATIC src/video_media.cpp src/video_color.cu)
    include(cmake/VideoVsr.cmake)
    set(H3_DLSS_SOURCE_DIR "" CACHE PATH "Optional DLSS5-Pytorch source tree with a built SM120 extension")
    if(H3_DLSS_SOURCE_DIR)
        include(cmake/VideoDlss.cmake)
    endif()
    target_link_libraries(h3media PUBLIC h3core tela_h3_pipeline PRIVATE PkgConfig::AV ${CMAKE_DL_LIBS})
    target_compile_definitions(h3media PUBLIC TELA_STATIC)
    target_compile_options(h3media PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:-ffile-prefix-map=${tela_SOURCE_DIR}/native=tela>")
    target_sources(h3 PRIVATE src/video.cpp src/video_prompt.cpp src/video_dit.cpp src/video_model.cpp)
    target_compile_definitions(h3 PRIVATE H3_VIDEO)
    target_link_libraries(h3 PRIVATE h3media)
endif()

if(H3_VIDEO AND BUILD_TESTING)
    add_executable(test_video_media tests/video_media.cpp)
    target_link_libraries(test_video_media PRIVATE h3media)
    add_test(NAME video_media COMMAND test_video_media)
    add_test(NAME video_help COMMAND h3 video --help)
    foreach(conflict IN ITEMS fast-preview no-vsr)
        add_test(NAME dlss_conflict_${conflict} COMMAND h3 video --${conflict} --dlss --prompt test)
        set_tests_properties(dlss_conflict_${conflict} PROPERTIES
            PASS_REGULAR_EXPRESSION "--dlss conflicts with --${conflict}")
    endforeach()
    add_test(NAME dlss_cpu COMMAND h3 video --dlss --encoder x264 --prompt test)
    set_tests_properties(dlss_cpu PROPERTIES PASS_REGULAR_EXPRESSION "--dlss requires NVENC")
    add_test(NAME dlss_size COMMAND h3 video --dlss --size 640x384 --prompt test)
    set_tests_properties(dlss_size PROPERTIES PASS_REGULAR_EXPRESSION "--dlss requires --size")

    add_test(NAME convert_help COMMAND h3 convert --help)
    add_test(NAME video_invalid_size COMMAND h3 video --size 512x257 --prompt test)
    add_test(NAME video_invalid_duration COMMAND h3 video --duration 0 --prompt test)
    add_test(NAME video_invalid_audio COMMAND h3 video --silent --reuse-audio example.wav --prompt test)
    set_tests_properties(video_invalid_size video_invalid_duration video_invalid_audio
                         PROPERTIES WILL_FAIL TRUE)
endif()
