# Adapt the pinned Tela decoder in the build tree. Keep its CPU path intact for
# RGB consumers, but hand completed device chunks to the NVENC path before D2H.
function(h3_video_vae target native)
    set(input "${native}/src/models/h3/video_vae.cpp")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/h3_vae")
    file(MAKE_DIRECTORY "${output}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    file(READ "${input}" source)
    set(emit "  st.ensure_out_u8();\n  const std::size_t byte_off")
    set(alloc "if (ch == 0) st.ensure_out_u8();")
    set(plan "  const DecodePlan full = make_decode_plan(t, h_lat, w_lat, false, k_max_tile_batch, k_ff_tile_slice);")
    foreach(anchor IN ITEMS "${emit}" "${alloc}" "${plan}")
        string(FIND "${source}" "${anchor}" pos)
        if(pos EQUAL -1)
            message(FATAL_ERROR "Unsupported Tela video VAE. Check the pinned decoder plan and frame export sites.")
        endif()
    endforeach()
    # A 4x6 tile grid runs faster in groups of four on SM120. Keep Tela's
    # original overlap, temporal chunks and fallback plans for other shapes.
    string(REPLACE "${plan}" [=[
  DecodePlan full = make_decode_plan(t, h_lat, w_lat, false, k_max_tile_batch, k_ff_tile_slice);
  if (precision == DecodePrecision::int8 && t > 1 &&
      ((full.nx == 6 && full.ny == 4) || (full.nx == 4 && full.ny == 6)))
    full = make_decode_plan(t, h_lat, w_lat, false, 4, k_ff_tile_slice);]=] source "${source}")
    string(REPLACE "${alloc}"
        "if (ch == 0 && (st.frames_f32 || !h3media::sink)) st.ensure_out_u8();" source "${source}")
    string(REPLACE "${emit}" [=[
  if (!st.frames_f32 && h3media::sink) {
    h3media::sink->submit(dev_out_u8.data, st.write_pos, copy_f, st.out_f, st.p.W, st.p.H, c.stream);
    st.write_pos += copy_f;
    return;
  }
  st.ensure_out_u8();
  const std::size_t byte_off]=] source "${source}")
    configure_file(src/frame_sink.hpp "${output}/frame_sink.hpp" COPYONLY)
    file(GENERATE OUTPUT "${output}/video_vae.cpp" CONTENT "#include \"frame_sink.hpp\"\n${source}")
    get_target_property(sources ${target} SOURCES)
    list(TRANSFORM sources REPLACE "^(.*[/])?src/models/h3/video_vae[.]cpp$" "${output}/video_vae.cpp")
    if(NOT "${output}/video_vae.cpp" IN_LIST sources)
        message(FATAL_ERROR "Tela video decoder missing from ${target}")
    endif()
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()
