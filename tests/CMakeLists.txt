# What a test needs to find OpenUSD's libraries and the plugin that was just built.
#   ucr_test_env(<test>... [ENV <name=value>...] [NO_PLUGIN])
# And that a test of a GPU is not one of the CPU. A backend that cannot start says so and falls back to the
# CPU, where most tests pass as well, so what it says decides:
#   optix_*                         fails without OptiX
#   ENV UCR_BACKEND=cpu, *golden_*  is a test of the CPU
#   any other                       runs on what "auto" gives. In a build with Metal that is Metal: the test has
#                                   the label metal, is skipped on a Mac without Metal 4 or ray tracing (the
#                                   virtual machines of CI), and fails where Metal should have started. Where
#                                   the environment of ctest has UCR_BACKEND=cpu it is one of the CPU.
function(ucr_test_env)
    cmake_parse_arguments(_a "NO_PLUGIN" "" "ENV" ${ARGN})
    set(_env ${_a_ENV})
    if(NOT _a_NO_PLUGIN)
        list(APPEND _env "PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR}")
    endif()
    if(WIN32)
        # DLLs are found through PATH: usd_*.dll in lib, its dependencies in bin.
        set_tests_properties(${_a_UNPARSED_ARGUMENTS} PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:${UCR_PXR_ROOT}/bin;PATH=path_list_prepend:${UCR_PXR_ROOT}/lib")
    else()
        list(APPEND _env "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib" "LD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib")
    endif()
    if(_env)
        set_tests_properties(${_a_UNPARSED_ARGUMENTS} PROPERTIES ENVIRONMENT "${_env}")
    endif()
    if(_a_NO_PLUGIN)
        return()
    endif()
    # The reasons of MetalDevice for a machine that cannot; CTest skips a test that matches both.
    set(_metal "Metal backend unavailable, using the CPU: ")
    foreach(_test IN LISTS _a_UNPARSED_ARGUMENTS)
        if(_test MATCHES "^optix_")
            set_tests_properties(${_test} PROPERTIES FAIL_REGULAR_EXPRESSION "OptiX backend unavailable")
        elseif(UCR_ENABLE_METAL AND NOT "UCR_BACKEND=cpu" IN_LIST _env AND NOT _test MATCHES "golden_")
            set_tests_properties(${_test} PROPERTIES LABELS metal
                FAIL_REGULAR_EXPRESSION "Metal backend unavailable"
                SKIP_REGULAR_EXPRESSION
                "${_metal}(no Metal device|Metal 4 requires macOS|[^\n]* does not support (Metal 4|ray tracing))")
        endif()
    endforeach()
endfunction()
if(WIN32)
    set(_vdb_defines UCR_HAS_OPENVDB=1 OPENVDB_DLL)
else()
    set(_vdb_defines UCR_HAS_OPENVDB=1)
endif()

# Material compiler tests: MaterialX stdlib coverage and folded values against hand-computed
# ones. They read the MaterialX libraries of the OpenUSD install.
add_executable(material_tests material_tests.cpp)
target_link_libraries(material_tests PRIVATE ucr_material)
add_test(NAME material_tests
         COMMAND material_tests "${UCR_PXR_ROOT}/libraries")
ucr_test_env(material_tests NO_PLUGIN)
set_target_properties(material_tests PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# What of MaterialX the compiler supports: every nodedef, every input of a shader or closure, and every
# pair of BSDFs, against lists of the known gaps.
add_executable(material_coverage_test material_coverage_test.cpp)
target_link_libraries(material_coverage_test PRIVATE ucr_material)
add_test(NAME material_coverage_test
         COMMAND material_coverage_test "${UCR_PXR_ROOT}/libraries")
ucr_test_env(material_coverage_test NO_PLUGIN)
set_target_properties(material_coverage_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Mixes, sums and layers of closures scatter what MaterialX says.
add_executable(closure_sum_test closure_sum_test.cpp)
target_link_libraries(closure_sum_test PRIVATE ucr_material ucr_kernel)
add_test(NAME closure_sum_test
         COMMAND closure_sum_test "${UCR_PXR_ROOT}/libraries")
ucr_test_env(closure_sum_test NO_PLUGIN)
set_target_properties(closure_sum_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Render stats (progress) and adaptive sampling, through UsdImagingGL with the built plugin.
add_executable(render_stats_test render_stats_test.cpp)
target_link_libraries(render_stats_test PRIVATE usdImagingGL usd)
add_dependencies(render_stats_test hdUcr)
add_test(NAME render_stats_test
         COMMAND render_stats_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes/m2_patterns.usda")
ucr_test_env(render_stats_test ENV UCR_VIEWPORT_DENOISE=0)
set_target_properties(render_stats_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The settings as usdcc lays them out (src/hydra/rendererHints.json) against those the delegate lists.
add_executable(renderer_hints_test renderer_hints_test.cpp)
target_link_libraries(renderer_hints_test PRIVATE hd js plug)
add_dependencies(renderer_hints_test hdUcr)
add_test(NAME renderer_hints_test COMMAND renderer_hints_test)
ucr_test_env(renderer_hints_test ENV UCR_BACKEND=cpu)
set_target_properties(renderer_hints_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# UsdLux lights against irradiance computed by hand, direct lighting only.
add_executable(light_test light_test.cpp)
target_link_libraries(light_test PRIVATE usdImagingGL usd)
add_dependencies(light_test hdUcr)
add_test(NAME light_test COMMAND light_test)
ucr_test_env(light_test ENV UCR_VIEWPORT_DENOISE=0)
set_target_properties(light_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The inside of materials against a walk in double precision.
add_executable(medium_test medium_test.cpp)
target_link_libraries(medium_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(medium_test hdUcr)
set_target_properties(medium_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Nested dielectrics: glass that overlaps, by priority, against a walk along the camera's ray.
add_executable(nested_test nested_test.cpp)
target_link_libraries(nested_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(nested_test hdUcr)
set_target_properties(nested_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Materials of more than one surface: mixes, a furnace, their light, and edits.
add_executable(composite_test composite_test.cpp)
target_link_libraries(composite_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(composite_test hdUcr)
set_target_properties(composite_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Emission by angle: cones, Fresnel curves and measured profiles against values worked out by hand.
add_executable(edf_test edf_test.cpp)
target_link_libraries(edf_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(edf_test hdUcr)
set_target_properties(edf_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
add_executable(primvar_string_test primvar_string_test.cpp)
target_link_libraries(primvar_string_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade hio)
add_dependencies(primvar_string_test hdUcr)
set_target_properties(primvar_string_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Interactive latencies against the budgets of docs/ARCHITECTURE.md §11.
add_executable(latency_test latency_test.cpp)
target_link_libraries(latency_test PRIVATE usdImagingGL usd usdGeom usdShade)
add_dependencies(latency_test hdUcr)
set_target_properties(latency_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Interactive frames against converged ones, and that a moved scene converges like a fresh one.
add_executable(interactive_test interactive_test.cpp)
target_link_libraries(interactive_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(interactive_test hdUcr)
set_target_properties(interactive_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The command ucr:readScene: frames of a scene that was read before, whatever has changed since.
add_executable(read_ahead_test read_ahead_test.cpp)
target_link_libraries(read_ahead_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(read_ahead_test hdUcr)
set_target_properties(read_ahead_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Prims with the same geometry share one mesh, and the image is the same as if they did not.
add_executable(mesh_sharing_test mesh_sharing_test.cpp)
target_link_libraries(mesh_sharing_test PRIVATE usdImagingGL usd usdGeom usdShade)
add_dependencies(mesh_sharing_test hdUcr)
set_target_properties(mesh_sharing_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Subdivision surfaces at the levels of an application's complexity.
add_executable(subdivision_test subdivision_test.cpp)
target_link_libraries(subdivision_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(subdivision_test hdUcr)
set_target_properties(subdivision_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Displacement, and refinement by size on screen.
add_executable(displacement_test displacement_test.cpp)
target_link_libraries(displacement_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade hio)
add_dependencies(displacement_test hdUcr)
set_target_properties(displacement_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Meshes with several materials, by GeomSubsets.
add_executable(face_groups_test face_groups_test.cpp)
target_link_libraries(face_groups_test PRIVATE usdImagingGL usd usdGeom usdShade)
add_dependencies(face_groups_test hdUcr)
set_target_properties(face_groups_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Curves and points against the shapes they stand for.
add_executable(render_pass_test render_pass_test.cpp)
target_link_libraries(render_pass_test PRIVATE usdImagingGL glf usd usdGeom usdLux usdRender usdShade)
add_dependencies(render_pass_test hdUcr)
set_target_properties(render_pass_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Tet meshes and NURBS as the shapes OpenUSD makes of them, and the normals of a skinned mesh.
add_executable(shapes_test shapes_test.cpp)
target_link_libraries(shapes_test PRIVATE usdImagingGL usd usdGeom usdSkel)
add_dependencies(shapes_test hdUcr)
set_target_properties(shapes_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# displayColor and displayOpacity of prims without a material, by face, point, curve and instance.
add_executable(display_color_test display_color_test.cpp)
target_link_libraries(display_color_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(display_color_test hdUcr)
set_target_properties(display_color_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The exposure of a camera: the image and its light path AOVs by its scale, and the same image of
# brighter lights through a camera as many stops down.
add_executable(exposure_test exposure_test.cpp)
target_link_libraries(exposure_test PRIVATE usdImagingGL usd)
add_dependencies(exposure_test hdUcr)
set_target_properties(exposure_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# A camera's back plates, against the card OpenUSD's scene index makes of one.
add_executable(back_plate_test back_plate_test.cpp)
target_link_libraries(back_plate_test PRIVATE usdImagingGL usdImaging usdGeom usd hdsi hd hio)
add_dependencies(back_plate_test hdUcr)
set_target_properties(back_plate_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

add_executable(curves_test curves_test.cpp)
target_link_libraries(curves_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(curves_test hdUcr)
set_target_properties(curves_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Motion blur against the average of still frames.
add_executable(motion_test motion_test.cpp)
target_link_libraries(motion_test PRIVATE usdImagingGL usd usdGeom usdShade usdSkel)
add_dependencies(motion_test hdUcr)
set_target_properties(motion_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

add_executable(dof_test dof_test.cpp)
target_link_libraries(dof_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(dof_test hdUcr)
set_target_properties(dof_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Volumes against what can be worked out by hand; it writes the OpenVDB files it reads.
if(UCR_OPENVDB_INCLUDE AND UCR_OPENVDB_LIBRARY)
    add_executable(volume_test volume_test.cpp)
    target_compile_definitions(volume_test PRIVATE ${_vdb_defines})
    target_include_directories(volume_test SYSTEM PRIVATE ${UCR_OPENVDB_INCLUDES})
    target_link_libraries(volume_test PRIVATE usdImagingGL usd usdGeom usdLux usdRender usdShade usdVol "${UCR_OPENVDB_LIBRARY}" TBB::tbb)
    add_dependencies(volume_test hdUcr)
    set_target_properties(volume_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
endif()

# Light path expressions, AOV names and Cryptomatte's hash by themselves.
add_executable(lpe_test lpe_test.cpp)
target_link_libraries(lpe_test PRIVATE ucr_output)
add_test(NAME lpe_test COMMAND lpe_test)
ucr_test_env(lpe_test NO_PLUGIN)

# AOVs of whole images: passes that add up, guides, Cryptomatte.
add_executable(aov_test aov_test.cpp)
target_link_libraries(aov_test PRIVATE ucr_device usdImagingGL usd kind)
add_dependencies(aov_test hdUcr)
set_target_properties(aov_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# A backend against the reference (the CPU), or the reference against golden images: full scenes,
# AOVs, curves, motion blur, DoF, textures/ACEScg, adaptive sampling, firefly re-weighting, volumes
# (when OpenVDB is present), hair, mipmaps and the hazards of hardware traversal.
add_executable(parity_test parity_test.cpp)
target_link_libraries(parity_test PRIVATE OpenEXR::OpenEXR usdImagingGL usd usdGeom usdLux usdShade hio)
if(UCR_OPENVDB_INCLUDE AND UCR_OPENVDB_LIBRARY)
    target_compile_definitions(parity_test PRIVATE ${_vdb_defines})
    target_include_directories(parity_test SYSTEM PRIVATE ${UCR_OPENVDB_INCLUDES})
    target_link_libraries(parity_test PRIVATE usdVol "${UCR_OPENVDB_LIBRARY}" TBB::tbb)
endif()
add_dependencies(parity_test hdUcr)
set_target_properties(parity_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# OpenPBR BSDF invariants, rendered white furnace, and specialization-constant invariance.
add_executable(bsdf_test bsdf_test.cpp)
target_link_libraries(bsdf_test PRIVATE ucr_kernel usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(bsdf_test hdUcr)
set_target_properties(bsdf_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Runtime shading environment: textures, address modes, UDIMs, color spaces, transforms, primvars.
add_executable(shading_env_test shading_env_test.cpp)
target_link_libraries(shading_env_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade hio)
add_dependencies(shading_env_test hdUcr)
set_target_properties(shading_env_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Materials that are edited while they render, and more of them than are compiled, against the CPU.
add_executable(material_edit_test material_edit_test.cpp)
target_link_libraries(material_edit_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(material_edit_test hdUcr)
set_target_properties(material_edit_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Samples taken many at a time against one a call, and images read late or never.
add_executable(batch_test batch_test.cpp)
target_link_libraries(batch_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(batch_test hdUcr)
set_target_properties(batch_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Phase 4 path-traced lookdev: cross-surface translations, Beer-Lambert glass, thin-film, anisotropy, coat.
add_executable(lookdev_test lookdev_test.cpp)
target_link_libraries(lookdev_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(lookdev_test hdUcr)
set_target_properties(lookdev_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The kernels' Sobol sequence against OpenQMC's; it needs no device.
add_executable(random_test random_test.cpp)
target_link_libraries(random_test PRIVATE ucr_kernel)
add_test(NAME random_test COMMAND random_test)
add_executable(bsdf_kinds_test bsdf_kinds_test.cpp
    "${PROJECT_SOURCE_DIR}/src/device/scene_tables.cpp" "${PROJECT_SOURCE_DIR}/src/core/scene.cpp")
target_link_libraries(bsdf_kinds_test PRIVATE ucr_kernel)
add_test(NAME bsdf_kinds_test COMMAND bsdf_kinds_test)
# The code OptiX compiles for a scene's materials: which it has, and which material gets which.
add_executable(material_programs_test material_programs_test.cpp
    "${PROJECT_SOURCE_DIR}/src/device/optix/material_programs.cpp")
target_link_libraries(material_programs_test PRIVATE ucr_kernel)
add_test(NAME material_programs_test COMMAND material_programs_test)
add_executable(light_sampling_test light_sampling_test.cpp "${PROJECT_SOURCE_DIR}/src/core/light_tree.cpp")
target_link_libraries(light_sampling_test PRIVATE ucr_kernel)
add_test(NAME light_sampling_test COMMAND light_sampling_test)
# What the CPU backend has written for AVX2, against the code of every target; compiled as that backend is.
add_executable(cpu_simd_test cpu_simd_test.cpp)
target_link_libraries(cpu_simd_test PRIVATE ucr_kernel)
target_compile_options(cpu_simd_test PRIVATE ${UCR_CPU_OPTIONS})
add_test(NAME cpu_simd_test COMMAND cpu_simd_test)
set_tests_properties(cpu_simd_test PROPERTIES SKIP_RETURN_CODE 77)
# The table a dome's texture is sampled by, against a search of all of it.
add_executable(dome_map_test dome_map_test.cpp "${PROJECT_SOURCE_DIR}/src/core/dome_map.cpp")
target_link_libraries(dome_map_test PRIVATE ucr_kernel)
add_test(NAME dome_map_test COMMAND dome_map_test)
# The smaller levels of textures, against means in double precision.
add_executable(mip_chain_test mip_chain_test.cpp "${PROJECT_SOURCE_DIR}/src/core/mip_chain.cpp"
    "${PROJECT_SOURCE_DIR}/src/core/scene.cpp")
target_link_libraries(mip_chain_test PRIVATE ucr_kernel TBB::tbb)
add_test(NAME mip_chain_test COMMAND mip_chain_test)
ucr_test_env(mip_chain_test NO_PLUGIN)

# The files of the command line renderer.
add_executable(exr_test exr_test.cpp)
target_link_libraries(exr_test PRIVATE OpenEXR::OpenEXR)
add_dependencies(exr_test ucr)
set_target_properties(exr_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

if(UCR_ENABLE_METAL)
    # The kernels as UCR_METAL_KERNELS=SOURCE embeds them, whichever way this build has them: nothing
    # else compiles them before a user's machine does. Needs no Metal toolchain and no Metal 4 GPU.
    add_executable(embedded_kernels_test embedded_kernels_test.mm)
    target_compile_options(embedded_kernels_test PRIVATE -fobjc-arc)
    target_include_directories(embedded_kernels_test PRIVATE "${UCR_METAL_KERNEL_SOURCE_DIR}")
    target_link_libraries(embedded_kernels_test PRIVATE "-framework Metal" "-framework Foundation")
    add_dependencies(embedded_kernels_test ucr_metal_kernel_source)
    add_test(NAME embedded_kernels_test COMMAND embedded_kernels_test)
    ucr_test_env(embedded_kernels_test NO_PLUGIN)
    set_tests_properties(embedded_kernels_test PROPERTIES LABELS metal)

    if(UCR_METAL_KERNELS STREQUAL "OFFLINE")
        # Kernels for scenes with hair that Apple's compiler crashed on.
        add_executable(hair_pipelines_test hair_pipelines_test.mm "${PROJECT_SOURCE_DIR}/src/device/metal/pipelines.mm")
        target_compile_options(hair_pipelines_test PRIVATE -fobjc-arc)
        target_link_libraries(hair_pipelines_test PRIVATE ucr_kernel "-framework Metal" "-framework Foundation")
        add_dependencies(hair_pipelines_test ucr_metallib)
        add_test(NAME hair_pipelines_test COMMAND hair_pipelines_test "${UCR_METALLIB}")
        ucr_test_env(hair_pipelines_test NO_PLUGIN)
        set_tests_properties(hair_pipelines_test PROPERTIES LABELS metal SKIP_RETURN_CODE 77)

        # Direct CPU vs Metal texture-sampler parity across all 9 formats, 4x4 address modes, and UDIMs.
        set(_tex_parity_air "${CMAKE_CURRENT_BINARY_DIR}/texture_parity_kernel.air")
        set(_tex_parity_lib "${CMAKE_CURRENT_BINARY_DIR}/texture_parity_kernel.metallib")
        add_custom_command(
            OUTPUT "${_tex_parity_air}"
            COMMAND "${UCR_METAL}" -std=metal4.0 -Wall -Werror -ffast-math
                    -I "${PROJECT_SOURCE_DIR}/src"
                    -MD -MF "${_tex_parity_air}.d"
                    -c "${CMAKE_CURRENT_SOURCE_DIR}/texture_parity_kernel.metal"
                    -o "${_tex_parity_air}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/texture_parity_kernel.metal"
                    "${PROJECT_SOURCE_DIR}/src/device/metal/metal_textures.h"
                    "${PROJECT_SOURCE_DIR}/src/kernel/scene/texture_lookup.h"
            DEPFILE "${_tex_parity_air}.d"
            COMMENT "Compiling texture_parity_test Metal kernel"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${_tex_parity_lib}"
            COMMAND "${UCR_METALLIB_TOOL}" "${_tex_parity_air}" -o "${_tex_parity_lib}"
            DEPENDS "${_tex_parity_air}"
            COMMENT "Linking texture_parity_kernel.metallib"
            VERBATIM
        )
        add_custom_target(texture_parity_kernel_metallib DEPENDS "${_tex_parity_lib}")

        add_executable(texture_parity_test texture_parity_test.mm "${PROJECT_SOURCE_DIR}/src/core/scene.cpp"
            "${PROJECT_SOURCE_DIR}/src/core/mip_chain.cpp")
        target_include_directories(texture_parity_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
        target_link_libraries(texture_parity_test PRIVATE ucr_kernel TBB::tbb "-framework Metal" "-framework Foundation")
        add_dependencies(texture_parity_test texture_parity_kernel_metallib)
        add_test(NAME texture_parity_test COMMAND texture_parity_test "${_tex_parity_lib}")
        set_tests_properties(texture_parity_test PROPERTIES LABELS metal)
    endif()
    if(UCR_METAL_KERNELS STREQUAL "OFFLINE" AND TARGET MaterialXGenMsl AND TARGET MaterialXRenderMsl)
        set(_mat_eval_air "${CMAKE_CURRENT_BINARY_DIR}/material_eval_kernel.air")
        set(_mat_eval_lib "${CMAKE_CURRENT_BINARY_DIR}/material_eval_kernel.metallib")
        add_custom_command(
            OUTPUT "${_mat_eval_air}"
            COMMAND "${UCR_METAL}" -std=metal4.0 -Wall -Werror -ffast-math
                    -I "${PROJECT_SOURCE_DIR}/src"
                    -MD -MF "${_mat_eval_air}.d"
                    -c "${CMAKE_CURRENT_SOURCE_DIR}/material_eval_kernel.metal"
                    -o "${_mat_eval_air}"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/material_eval_kernel.metal"
            DEPFILE "${_mat_eval_air}.d"
            COMMENT "Compiling material_oracle_test Metal kernel"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${_mat_eval_lib}"
            COMMAND "${UCR_METALLIB_TOOL}" "${_mat_eval_air}" -o "${_mat_eval_lib}"
            DEPENDS "${_mat_eval_air}"
            COMMENT "Linking material_eval_kernel.metallib"
            VERBATIM
        )
        add_custom_target(material_eval_kernel_metallib DEPENDS "${_mat_eval_lib}")

        add_executable(material_oracle_test material_oracle_test.mm)
        target_link_libraries(material_oracle_test PRIVATE
            ucr_material MaterialXGenMsl MaterialXRenderMsl MaterialXRender MaterialXGenShader
            "-framework Metal" "-framework Foundation")
        add_dependencies(material_oracle_test material_eval_kernel_metallib)
        set_target_properties(material_oracle_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
        add_test(NAME material_oracle_test
                 COMMAND material_oracle_test "${UCR_PXR_ROOT}/libraries" "${_mat_eval_lib}")
        ucr_test_env(material_oracle_test NO_PLUGIN)
        set_tests_properties(material_oracle_test PROPERTIES LABELS metal)

        if(EXISTS "${UCR_PXR_ROOT}/resources/Materials/TestSuite")
            add_executable(material_testsuite_test material_testsuite_test.mm)
            target_link_libraries(material_testsuite_test PRIVATE
                ucr_material MaterialXGenMsl MaterialXRenderMsl MaterialXRender MaterialXGenShader
                "-framework Metal" "-framework Foundation")
            add_dependencies(material_testsuite_test material_eval_kernel_metallib)
            set_target_properties(material_testsuite_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
            add_test(NAME material_testsuite_test
                     COMMAND material_testsuite_test "${UCR_PXR_ROOT}/libraries" "${UCR_PXR_ROOT}/resources" "${_mat_eval_lib}")
            ucr_test_env(material_testsuite_test NO_PLUGIN)
            set_tests_properties(material_testsuite_test PROPERTIES LABELS metal)
        endif()
    endif()

endif()

# Tests of whichever backend "auto" gives: Metal or OptiX where there is one, the CPU elsewhere.
set(_scenes "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
add_test(NAME exr_test COMMAND exr_test $<TARGET_FILE:ucr> "${_scenes}/m5_products.usda" "${_scenes}/render_passes.usda")
add_test(NAME aov_test COMMAND aov_test "${_scenes}")
add_test(NAME mesh_sharing_test COMMAND mesh_sharing_test)
add_test(NAME subdivision_test COMMAND subdivision_test)
add_test(NAME displacement_test COMMAND displacement_test)
add_test(NAME face_groups_test COMMAND face_groups_test)
add_test(NAME render_pass_test COMMAND render_pass_test)
add_test(NAME curves_test COMMAND curves_test)
add_test(NAME shapes_test COMMAND shapes_test)
add_test(NAME display_color_test COMMAND display_color_test)
add_test(NAME exposure_test COMMAND exposure_test)
add_test(NAME back_plate_test COMMAND back_plate_test)
add_test(NAME motion_test COMMAND motion_test)
add_test(NAME dof_test COMMAND dof_test)
add_test(NAME bsdf_test COMMAND bsdf_test)
add_test(NAME shading_env_test COMMAND shading_env_test)
add_test(NAME lookdev_test COMMAND lookdev_test)
add_test(NAME medium_test COMMAND medium_test)
add_test(NAME nested_test COMMAND nested_test)
add_test(NAME composite_test COMMAND composite_test)
add_test(NAME edf_test COMMAND edf_test)
add_test(NAME primvar_string_test COMMAND primvar_string_test)
set(_auto_tests render_pass_test exr_test aov_test mesh_sharing_test subdivision_test displacement_test face_groups_test curves_test
    shapes_test display_color_test exposure_test back_plate_test motion_test dof_test bsdf_test shading_env_test lookdev_test medium_test nested_test composite_test edf_test primvar_string_test)
if(TARGET volume_test)
    add_test(NAME volume_test COMMAND volume_test)
    list(APPEND _auto_tests volume_test)
endif()
# On Metal a scene's own pipeline has the fast BSDF, and the one for every scene, which renders until that
# is compiled, the reference one, as on OptiX: two renders of one thing differ in the odd path by when the
# pipeline was there. Here a render waits for it (UCR_BENCH_EXACT), and an image is the same every time.
set(_auto_env UCR_VIEWPORT_DENOISE=0)
if(UCR_ENABLE_METAL)
    list(APPEND _auto_env UCR_BENCH_EXACT=1)
endif()
ucr_test_env(${_auto_tests} ENV ${_auto_env})
# The image with AOVs is held to the one without, value for value. On OptiX a render starts on the kernels for
# every scene, which have the reference BSDF, and may go on with the scene's own at any sample; the fast BSDF
# rounds otherwise and sends the odd path another way. So here the scene's have the reference too, and
# optix_aov_test has the fast one, in the scene's kernels alone.
ucr_test_env(aov_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BSDF=reference)

# The reference: the CPU against images it rendered before, on Windows (tests/golden), which links
# the CPU of one platform with the CPU of another. UCR_WRITE_GOLDENS=1 ctest -R golden_test
# renders them again.
if(UCR_EMBREE_INCLUDE AND UCR_EMBREE_LIBRARY)
    add_test(NAME golden_test
             COMMAND parity_test --test golden --goldens "${CMAKE_CURRENT_SOURCE_DIR}/golden" "${_scenes}")
    ucr_test_env(golden_test ENV UCR_VIEWPORT_DENOISE=0)
    # That is with the fast BSDF, the default of ucr:bsdf, against images the reference BSDF
    # rendered. And with the reference one (UCR_BSDF sets the default).
    add_test(NAME reference_bsdf_golden_test
             COMMAND parity_test --test golden --goldens "${CMAKE_CURRENT_SOURCE_DIR}/golden" "${_scenes}")
    ucr_test_env(reference_bsdf_golden_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BSDF=reference)
endif()

# Open Image Denoise for the denoised viewport, where the build knows of one: named by
# UCR_OIDN_LIBRARY or beside OpenUSD (on macOS it is found where it is installed, at run time).
set(_oidn OFF)
if(UCR_OIDN_LIBRARY OR EXISTS "${UCR_PXR_ROOT}/bin/OpenImageDenoise.dll" OR EXISTS "${UCR_PXR_ROOT}/lib/OpenImageDenoise.dll"
   OR EXISTS "${UCR_PXR_ROOT}/lib/libOpenImageDenoise.so.2")
    set(_oidn ON)
endif()

# The same tests on the CPU backend, where "auto" can be another one, and Metal against the CPU
# (OptiX against the CPU is below).
if((UCR_ENABLE_METAL OR UCR_ENABLE_OPTIX) AND UCR_EMBREE_INCLUDE AND UCR_EMBREE_LIBRARY)
    if(UCR_ENABLE_METAL)
        add_test(NAME metal_parity_test COMMAND parity_test --test metal "${_scenes}")
        add_test(NAME metal_converged_test COMMAND parity_test --test metal --converged "${_scenes}")
        ucr_test_env(metal_parity_test metal_converged_test ENV UCR_VIEWPORT_DENOISE=0)
    endif()
    add_test(NAME cpu_render_pass_test COMMAND render_pass_test)
    add_test(NAME cpu_curves_test COMMAND curves_test)
    add_test(NAME cpu_shapes_test COMMAND shapes_test)
    add_test(NAME cpu_display_color_test COMMAND display_color_test)
    add_test(NAME cpu_exposure_test COMMAND exposure_test)
    add_test(NAME cpu_back_plate_test COMMAND back_plate_test)
    add_test(NAME cpu_face_groups_test COMMAND face_groups_test)
    add_test(NAME cpu_motion_test COMMAND motion_test)
    add_test(NAME cpu_dof_test COMMAND dof_test)
    add_test(NAME cpu_light_test COMMAND light_test)
    add_test(NAME cpu_aov_test COMMAND aov_test "${_scenes}")
    add_test(NAME cpu_batch_test COMMAND batch_test "${_scenes}")
    add_test(NAME cpu_bsdf_test COMMAND bsdf_test)
    add_test(NAME cpu_shading_env_test COMMAND shading_env_test)
    add_test(NAME cpu_lookdev_test COMMAND lookdev_test)
    add_test(NAME cpu_medium_test COMMAND medium_test)
    add_test(NAME cpu_nested_test COMMAND nested_test)
    add_test(NAME cpu_composite_test COMMAND composite_test)
    add_test(NAME cpu_edf_test COMMAND edf_test)
    add_test(NAME cpu_primvar_string_test COMMAND primvar_string_test)
    # A change shown in blocks of pixels, at a size that is no whole number of them.
    add_test(NAME cpu_interactive_blocks_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --blocks --size 322x182)
    add_test(NAME cpu_read_ahead_test COMMAND read_ahead_test)
    set(_cpu_tests cpu_read_ahead_test cpu_render_pass_test cpu_curves_test cpu_shapes_test cpu_display_color_test cpu_exposure_test cpu_back_plate_test cpu_face_groups_test cpu_motion_test cpu_dof_test cpu_light_test cpu_aov_test cpu_batch_test cpu_bsdf_test cpu_shading_env_test cpu_lookdev_test cpu_medium_test cpu_nested_test cpu_composite_test cpu_edf_test cpu_primvar_string_test cpu_interactive_blocks_test)
    if(TARGET volume_test)
        add_test(NAME cpu_volume_test COMMAND volume_test)
        list(APPEND _cpu_tests cpu_volume_test)
    endif()
    ucr_test_env(${_cpu_tests} ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=cpu)
    if(_oidn AND NOT UCR_ENABLE_METAL)
        add_test(NAME cpu_viewport_denoise_test COMMAND interactive_test "${_scenes}/m3_lights.usda" --denoised)
        ucr_test_env(cpu_viewport_denoise_test ENV UCR_BACKEND=cpu)
    endif()
endif()

# Frames while navigating, on Metal (and on OptiX below).
if(UCR_ENABLE_METAL)
    add_test(NAME latency_test COMMAND latency_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic --check)
    add_test(NAME interactive_test COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic)
    add_test(NAME interactive_lights_test COMMAND interactive_test "${_scenes}/m3_lights.usda")
    add_test(NAME interactive_cache_test COMMAND interactive_test "${_scenes}/m1_features.usda"
             --prim /World/RedPlastic --set interactiveCache=1)
    add_test(NAME interactive_instancer_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/Pebbles)
    # Without the denoised frames: the film in blocks of pixels.
    add_test(NAME interactive_blocks_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --blocks --size 322x182)
    ucr_test_env(latency_test interactive_test interactive_lights_test interactive_instancer_test
        interactive_cache_test interactive_blocks_test ENV UCR_VIEWPORT_DENOISE=0)
    add_test(NAME viewport_denoise_test COMMAND interactive_test "${_scenes}/m3_lights.usda" --denoised)
    add_test(NAME viewport_without_denoiser_test COMMAND interactive_test "${_scenes}/m3_lights.usda" --no-denoiser)
    # These two hold one render to another, so both wait for the scene's own pipeline (as _auto_env).
    ucr_test_env(viewport_denoise_test ENV UCR_BENCH_EXACT=1)
    # What a mirror shows while things move in front of it, and while the camera does. An upscaler that knows of
    # the mirror alone smears it: 0.0002 and 0.00005 where it should be 0.00002 and 0.00001.
    add_test(NAME interactive_mirror_test COMMAND interactive_test "${_scenes}/mirror_motion.usda"
             --play 0 --measure 24 --region 0,0,1,0.5 --at-most 0.00005)
    add_test(NAME interactive_mirror_camera_test COMMAND interactive_test "${_scenes}/mirror_motion.usda"
             --measure 24 --region 0,0,1,0.5 --at-most 0.00003)
    ucr_test_env(interactive_mirror_test interactive_mirror_camera_test ENV UCR_VIEWPORT_DENOISE=0)
    # Frames while navigating for an application that asks for a light path and can wait for it.
    add_test(NAME interactive_light_paths_test COMMAND interactive_test "${_scenes}/m1_features.usda" --light-paths)
    ucr_test_env(interactive_light_paths_test ENV UCR_VIEWPORT_DENOISE=0)
    add_test(NAME viewport_denoise_light_paths_test COMMAND interactive_test "${_scenes}/m1_features.usda"
             --light-paths --denoised)
    ucr_test_env(viewport_denoise_light_paths_test)
    # A library that is there but is no denoiser.
    ucr_test_env(viewport_without_denoiser_test
        ENV UCR_BENCH_EXACT=1 "UCR_OIDN_LIBRARY=${UCR_PXR_ROOT}/lib/libusd_tf.dylib")
    # It measures time: nothing may run beside it.
    set_tests_properties(latency_test PROPERTIES RUN_SERIAL TRUE)

    # The deep bounces in a dispatch of their own, against the image of one dispatch.
    add_executable(deep_pass_test deep_pass_test.cpp)
    target_link_libraries(deep_pass_test PRIVATE usdImagingGL usd usdGeom)
    add_dependencies(deep_pass_test hdUcr)
    set_target_properties(deep_pass_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
    add_test(NAME deep_pass_test COMMAND deep_pass_test "${_scenes}")
    add_test(NAME deep_pass_bands_test COMMAND deep_pass_test --bands "${_scenes}")
    add_test(NAME deep_pass_few_test COMMAND deep_pass_test --few "${_scenes}")
    add_test(NAME deep_pass_background_test COMMAND deep_pass_test --background "${_scenes}")
    ucr_test_env(deep_pass_test deep_pass_bands_test ENV UCR_VIEWPORT_DENOISE=0 UCR_PROFILE=1 UCR_DEEP_PASS_MIN=0)
    ucr_test_env(deep_pass_few_test ENV UCR_VIEWPORT_DENOISE=0 UCR_PROFILE=1)
    ucr_test_env(deep_pass_background_test ENV UCR_VIEWPORT_DENOISE=0 UCR_PROFILE=1 UCR_BENCH_EXACT=0 UCR_DEEP_PASS_MIN=0)

    # The fast BSDF against the reference one (ucr:bsdf) in the pipelines that have it on Metal: a scene's
    # own, which UCR_BENCH_EXACT renders with from the first sample (optix_bsdf_sync_test is the same below).
    add_test(NAME metal_bsdf_sync_test COMMAND bsdf_test --sync)
    ucr_test_env(metal_bsdf_sync_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=metal UCR_BENCH_EXACT=1)
endif()

# The kernels as CUDA against the CPU, function by function (docs/ARCHITECTURE.md §5). It needs an
# NVIDIA GPU, so it has the label gpu (ctest -LE gpu leaves it out) and skips without a device.
if(UCR_ENABLE_OPTIX)
    # With exact division, which tests the source, and as OptiX renders.
    set(_parity_ptx "${CMAKE_CURRENT_BINARY_DIR}/cuda_parity_kernels.ptx")
    ucr_cuda_compile("${CMAKE_CURRENT_SOURCE_DIR}/cuda_parity_kernels.cu" "${_parity_ptx}" EXACT_DIVISION
                     INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}")
    set(_approximate_ptx "${CMAKE_CURRENT_BINARY_DIR}/cuda_parity_kernels_approximate.ptx")
    ucr_cuda_compile("${CMAKE_CURRENT_SOURCE_DIR}/cuda_parity_kernels.cu" "${_approximate_ptx}"
                     INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}")
    add_custom_target(cuda_parity_kernels DEPENDS "${_parity_ptx}" "${_approximate_ptx}")
    add_executable(cuda_parity_test cuda_parity_test.cpp
        "${PROJECT_SOURCE_DIR}/src/device/optix/cuda_api.cpp" "${PROJECT_SOURCE_DIR}/src/device/optix/optix_common.cpp"
        "${PROJECT_SOURCE_DIR}/src/device/optix/texture_array.cpp" "${PROJECT_SOURCE_DIR}/src/core/scene.cpp"
        "${PROJECT_SOURCE_DIR}/src/core/mip_chain.cpp")
    target_include_directories(cuda_parity_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_include_directories(cuda_parity_test SYSTEM PRIVATE "${UCR_OPTIX_INCLUDE}" ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(cuda_parity_test PRIVATE ucr_material TBB::tbb ${CMAKE_DL_LIBS})
    add_dependencies(cuda_parity_test cuda_parity_kernels)
    add_test(NAME cuda_parity_test
             COMMAND cuda_parity_test "${UCR_PXR_ROOT}/libraries" "${_parity_ptx}")
    add_test(NAME cuda_parity_approximate_test
             COMMAND cuda_parity_test "${UCR_PXR_ROOT}/libraries" "${_approximate_ptx}" --approximate)
    ucr_test_env(cuda_parity_test cuda_parity_approximate_test NO_PLUGIN)
    set_tests_properties(cuda_parity_test cuda_parity_approximate_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
    set_target_properties(cuda_parity_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

    # That the kernels compiled for a scene have nothing on a thread's stack. It compiles them as the
    # OptiX device does, which needs no GPU, but an NVRTC for this processor.
    if(NOT UCR_NVRTC_PYTHON)
        add_executable(kernel_stack_test kernel_stack_test.cpp
            "${PROJECT_SOURCE_DIR}/src/device/optix/kernel_compiler.cpp"
            "${PROJECT_SOURCE_DIR}/src/device/optix/material_programs.cpp")
        target_include_directories(kernel_stack_test SYSTEM PRIVATE "${UCR_OPTIX_INCLUDE}" ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(kernel_stack_test PRIVATE ucr_kernel ${CMAKE_DL_LIBS})
        add_dependencies(kernel_stack_test ucr_optix_kernels)
        add_test(NAME kernel_stack_test COMMAND kernel_stack_test "${UCR_PLUGIN_DIR}/hdUcr/resources")
        set_tests_properties(kernel_stack_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # OptiX against the CPU, and the tests of each feature on OptiX by name, as on the CPU above.
    if(UCR_EMBREE_INCLUDE AND UCR_EMBREE_LIBRARY)
        add_test(NAME optix_parity_test COMMAND parity_test --test optix "${_scenes}")
        add_test(NAME optix_converged_test COMMAND parity_test --test optix --converged "${_scenes}")
        ucr_test_env(optix_parity_test optix_converged_test ENV UCR_VIEWPORT_DENOISE=0)
        set_tests_properties(optix_parity_test optix_converged_test PROPERTIES LABELS gpu)
        # The same stages with the fast BSDF (the default of ucr:bsdf) in the kernels that have it on
        # OptiX from the first sample, and with the reference BSDF on both.
        add_test(NAME optix_fast_bsdf_parity_test COMMAND parity_test --test optix "${_scenes}")
        ucr_test_env(optix_fast_bsdf_parity_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BSDF=fast UCR_OPTIX_SPECIALISE=wait)
        add_test(NAME optix_reference_bsdf_parity_test COMMAND parity_test --test optix "${_scenes}")
        ucr_test_env(optix_reference_bsdf_parity_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BSDF=reference)
        set_tests_properties(optix_fast_bsdf_parity_test optix_reference_bsdf_parity_test PROPERTIES LABELS gpu)
    endif()
    add_test(NAME optix_render_pass_test COMMAND render_pass_test)
    add_test(NAME optix_curves_test COMMAND curves_test)
    add_test(NAME optix_shapes_test COMMAND shapes_test)
    add_test(NAME optix_motion_test COMMAND motion_test)
    add_test(NAME optix_dof_test COMMAND dof_test)
    add_test(NAME optix_light_test COMMAND light_test)
    add_test(NAME optix_aov_test COMMAND aov_test "${_scenes}")
    add_test(NAME optix_bsdf_test COMMAND bsdf_test)
    add_test(NAME optix_shading_env_test COMMAND shading_env_test)
    add_test(NAME optix_lookdev_test COMMAND lookdev_test)
    add_test(NAME optix_medium_test COMMAND medium_test)
    add_test(NAME optix_nested_test COMMAND nested_test)
    add_test(NAME optix_composite_test COMMAND composite_test)
    add_test(NAME optix_edf_test COMMAND edf_test)
    add_test(NAME optix_primvar_string_test COMMAND primvar_string_test)
    add_test(NAME optix_exr_test COMMAND exr_test $<TARGET_FILE:ucr> "${_scenes}/m5_products.usda")
    add_test(NAME optix_mesh_sharing_test COMMAND mesh_sharing_test)
    add_test(NAME optix_subdivision_test COMMAND subdivision_test)
    add_test(NAME optix_displacement_test COMMAND displacement_test)
    add_test(NAME optix_face_groups_test COMMAND face_groups_test)
    add_test(NAME optix_read_ahead_test COMMAND read_ahead_test)
    set(_optix_tests optix_render_pass_test optix_curves_test optix_shapes_test optix_motion_test optix_dof_test optix_light_test optix_aov_test
        optix_bsdf_test optix_shading_env_test optix_lookdev_test optix_medium_test optix_nested_test optix_composite_test optix_edf_test optix_primvar_string_test optix_exr_test optix_mesh_sharing_test
        optix_subdivision_test optix_displacement_test optix_face_groups_test optix_read_ahead_test)
    if(TARGET volume_test)
        add_test(NAME optix_volume_test COMMAND volume_test)
        list(APPEND _optix_tests optix_volume_test)
    endif()
    ucr_test_env(${_optix_tests} ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix)
    ucr_test_env(optix_aov_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix UCR_OPTIX_SPECIALISE=wait)
    set_tests_properties(${_optix_tests} PROPERTIES LABELS gpu)
    # Domes in the kernels compiled for a scene, which leave out what no light of it needs.
    add_test(NAME optix_dome_light_test COMMAND light_test --domes)
    ucr_test_env(optix_dome_light_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix UCR_OPTIX_SPECIALISE=wait
                 UCR_OPTIX_REORDER=0)
    set_tests_properties(optix_dome_light_test PROPERTIES LABELS gpu)
    # The fast BSDF against the reference one (ucr:bsdf) in the kernels that have it on OptiX: those
    # compiled for a scene, which UCR_OPTIX_SPECIALISE=wait renders with from the first sample.
    # Without the kernels that reorder threads, which would be compiled for every material too.
    add_test(NAME optix_bsdf_sync_test COMMAND bsdf_test --sync)
    ucr_test_env(optix_bsdf_sync_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix UCR_OPTIX_SPECIALISE=wait
                 UCR_OPTIX_REORDER=0)
    set_tests_properties(optix_bsdf_sync_test PROPERTIES LABELS gpu)

    # In the kernels compiled for each edit, and in those of the scene before it and for every scene, which
    # render until then. Kernels that could not be compiled would leave their work to the last.
    add_test(NAME optix_material_edit_test COMMAND material_edit_test "${_scenes}/textures")
    ucr_test_env(optix_material_edit_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix UCR_OPTIX_SPECIALISE=wait
                 UCR_OPTIX_REORDER=0)
    add_test(NAME optix_material_edit_waiting_test COMMAND material_edit_test "${_scenes}/textures")
    ucr_test_env(optix_material_edit_waiting_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix)
    set_tests_properties(optix_material_edit_test optix_material_edit_waiting_test PROPERTIES LABELS gpu
                         FAIL_REGULAR_EXPRESSION "OptiX backend unavailable;no kernels for the scene")

    # The bits are to be the same, so nothing may choose its kernels as it goes.
    add_test(NAME optix_batch_test COMMAND batch_test "${_scenes}")
    ucr_test_env(optix_batch_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix UCR_OPTIX_SPECIALISE=wait
                 UCR_OPTIX_REORDER=0)
    # Again with five samples in each launch from the first on, whatever they take: no divisor of the
    # samples between two looks at the noise.
    add_test(NAME optix_launch_samples_test COMMAND batch_test "${_scenes}")
    ucr_test_env(optix_launch_samples_test ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix UCR_OPTIX_SPECIALISE=wait
                 UCR_OPTIX_REORDER=1 UCR_OPTIX_LAUNCH_SAMPLES=5)
    set_tests_properties(optix_batch_test optix_launch_samples_test PROPERTIES LABELS gpu)

    # Frames while navigating, with OptiX's temporal denoiser in MetalFX's place, under the same
    # budgets as on Metal but the first image's: CUDA and OptiX take 0.2-0.3 s to start, and that
    # image came in 460-520 ms on an RTX 4090.
    add_test(NAME optix_latency_test
             COMMAND latency_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic --first-image 750 --check)
    add_test(NAME optix_interactive_test COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic)
    add_test(NAME optix_interactive_lights_test COMMAND interactive_test "${_scenes}/m3_lights.usda")
    add_test(NAME optix_interactive_cache_test COMMAND interactive_test "${_scenes}/m1_features.usda"
             --prim /World/RedPlastic --set interactiveCache=1)
    add_test(NAME optix_interactive_instancer_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/Pebbles)
    # A size whose half is no whole number of the denoiser's blocks (__raygen__ucr_pad).
    add_test(NAME optix_interactive_odd_size_test
             COMMAND interactive_test "${_scenes}/m3_lights.usda" --size 600x360)
    add_test(NAME optix_interactive_light_paths_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --light-paths)
    # Without the denoised frames: the film in blocks of pixels.
    add_test(NAME optix_interactive_blocks_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --blocks --size 322x182)
    # What a mirror shows while things move in front of it, and while the camera does, to the limits of Metal.
    add_test(NAME optix_interactive_mirror_test COMMAND interactive_test "${_scenes}/mirror_motion.usda"
             --play 0 --measure 24 --region 0,0,1,0.5 --at-most 0.00005)
    add_test(NAME optix_interactive_mirror_camera_test COMMAND interactive_test "${_scenes}/mirror_motion.usda"
             --measure 24 --region 0,0,1,0.5 --at-most 0.00003)
    set(_optix_interactive optix_latency_test optix_interactive_test optix_interactive_lights_test
        optix_interactive_mirror_test optix_interactive_mirror_camera_test
        optix_interactive_cache_test optix_interactive_instancer_test optix_interactive_odd_size_test
        optix_interactive_light_paths_test optix_interactive_blocks_test)
    ucr_test_env(${_optix_interactive} ENV UCR_VIEWPORT_DENOISE=0 UCR_BACKEND=optix)
    # OIDN on its default device, which is its CUDA one beside an NVIDIA GPU.
    if(_oidn)
        add_test(NAME optix_viewport_denoise_test COMMAND interactive_test "${_scenes}/m3_lights.usda" --denoised)
        add_test(NAME optix_viewport_denoise_light_paths_test COMMAND interactive_test "${_scenes}/m1_features.usda"
                 --light-paths --denoised)
        ucr_test_env(optix_viewport_denoise_test optix_viewport_denoise_light_paths_test ENV UCR_BACKEND=optix)
        list(APPEND _optix_interactive optix_viewport_denoise_test optix_viewport_denoise_light_paths_test)
    endif()
    set_tests_properties(${_optix_interactive} PROPERTIES LABELS gpu)
    # It measures time: nothing may run beside it.
    set_tests_properties(optix_latency_test PROPERTIES RUN_SERIAL TRUE)
endif()
