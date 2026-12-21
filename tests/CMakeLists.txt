# Material compiler tests: MaterialX stdlib coverage and folded values against hand-computed
# ones. They read the MaterialX libraries of the OpenUSD install.
add_executable(material_tests material_tests.cpp)
target_link_libraries(material_tests PRIVATE ucr_material)
add_test(NAME material_tests
         COMMAND material_tests "${UCR_PXR_ROOT}/libraries")
set_tests_properties(material_tests PROPERTIES
    ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib")
set_target_properties(material_tests PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Render stats (progress) and adaptive sampling, through UsdImagingGL with the built plugin.
add_executable(render_stats_test render_stats_test.cpp)
target_link_libraries(render_stats_test PRIVATE usdImagingGL usd)
add_dependencies(render_stats_test hdUcr)
add_test(NAME render_stats_test
         COMMAND render_stats_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes/m2_patterns.usda")
set_tests_properties(render_stats_test PROPERTIES
    ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR};UCR_VIEWPORT_DENOISE=0")
set_target_properties(render_stats_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# UsdLux lights against irradiance computed by hand, direct lighting only.
add_executable(light_test light_test.cpp)
target_link_libraries(light_test PRIVATE usdImagingGL usd)
add_dependencies(light_test hdUcr)
add_test(NAME light_test COMMAND light_test)
set_tests_properties(light_test PROPERTIES
    ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR};UCR_VIEWPORT_DENOISE=0")
set_target_properties(light_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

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
target_link_libraries(displacement_test PRIVATE usdImagingGL usd usdGeom usdShade hio)
add_dependencies(displacement_test hdUcr)
set_target_properties(displacement_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Curves and points against the shapes they stand for.
add_executable(curves_test curves_test.cpp)
target_link_libraries(curves_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(curves_test hdUcr)
set_target_properties(curves_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Motion blur against the average of still frames.
add_executable(motion_test motion_test.cpp)
target_link_libraries(motion_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(motion_test hdUcr)
set_target_properties(motion_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

add_executable(dof_test dof_test.cpp)
target_link_libraries(dof_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(dof_test hdUcr)
set_target_properties(dof_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The wavefront driver against the megakernel (Metal only: the CPU backend has the megakernel alone).
add_executable(wavefront_test wavefront_test.cpp)
target_link_libraries(wavefront_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(wavefront_test hdUcr)
set_target_properties(wavefront_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Volumes against what can be worked out by hand; it writes the OpenVDB files it reads.
if(UCR_OPENVDB_INCLUDE AND UCR_OPENVDB_LIBRARY)
    add_executable(volume_test volume_test.cpp)
    target_include_directories(volume_test SYSTEM PRIVATE "${UCR_OPENVDB_INCLUDE}" "${UCR_OPENVDB_INCLUDE}/Imath")
    target_link_libraries(volume_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade usdVol "${UCR_OPENVDB_LIBRARY}" TBB::tbb)
    add_dependencies(volume_test hdUcr)
    set_target_properties(volume_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
endif()

# Light path expressions, AOV names and Cryptomatte's hash by themselves.
add_executable(lpe_test lpe_test.cpp)
target_link_libraries(lpe_test PRIVATE ucr_output)
add_test(NAME lpe_test COMMAND lpe_test)

# AOVs of whole images: passes that add up, guides, Cryptomatte.
add_executable(aov_test aov_test.cpp)
target_link_libraries(aov_test PRIVATE ucr_device usdImagingGL usd kind)
add_dependencies(aov_test hdUcr)
set_target_properties(aov_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The CPU backend against the Metal one: full scenes, AOVs, curves, motion blur, DoF, textures/ACEScg,
# adaptive sampling, firefly re-weighting, and (when OpenVDB is present) volumes.
add_executable(cpu_test cpu_test.cpp)
target_link_libraries(cpu_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade hio)
if(UCR_OPENVDB_INCLUDE AND UCR_OPENVDB_LIBRARY)
    target_compile_definitions(cpu_test PRIVATE UCR_HAS_OPENVDB=1)
    target_include_directories(cpu_test SYSTEM PRIVATE "${UCR_OPENVDB_INCLUDE}" "${UCR_OPENVDB_INCLUDE}/Imath")
    target_link_libraries(cpu_test PRIVATE usdVol "${UCR_OPENVDB_LIBRARY}" TBB::tbb)
endif()
add_dependencies(cpu_test hdUcr)
set_target_properties(cpu_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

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

# Phase 4 path-traced lookdev: cross-surface translations, Beer-Lambert glass, thin-film, anisotropy, coat.
add_executable(lookdev_test lookdev_test.cpp)
target_link_libraries(lookdev_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(lookdev_test hdUcr)
set_target_properties(lookdev_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The files of the command line renderer.
add_executable(exr_test exr_test.cpp)
target_link_libraries(exr_test PRIVATE OpenEXR::OpenEXR)
add_dependencies(exr_test ucr)
set_target_properties(exr_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

if(UCR_ENABLE_METAL)
    if(UCR_METAL_KERNELS STREQUAL "OFFLINE")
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

        add_executable(texture_parity_test texture_parity_test.mm "${PROJECT_SOURCE_DIR}/src/core/scene.cpp")
        target_include_directories(texture_parity_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
        target_link_libraries(texture_parity_test PRIVATE ucr_kernel "-framework Metal" "-framework Foundation")
        add_dependencies(texture_parity_test texture_parity_kernel_metallib)
        add_test(NAME texture_parity_test COMMAND texture_parity_test "${_tex_parity_lib}")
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
        set_tests_properties(material_oracle_test PROPERTIES
            ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib")

        if(EXISTS "${UCR_PXR_ROOT}/resources/Materials/TestSuite")
            add_executable(material_testsuite_test material_testsuite_test.mm)
            target_link_libraries(material_testsuite_test PRIVATE
                ucr_material MaterialXGenMsl MaterialXRenderMsl MaterialXRender MaterialXGenShader
                "-framework Metal" "-framework Foundation")
            add_dependencies(material_testsuite_test material_eval_kernel_metallib)
            set_target_properties(material_testsuite_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
            add_test(NAME material_testsuite_test
                     COMMAND material_testsuite_test "${UCR_PXR_ROOT}/libraries" "${UCR_PXR_ROOT}/resources" "${_mat_eval_lib}")
            set_tests_properties(material_testsuite_test PROPERTIES
                ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib")
        endif()
    endif()

    add_test(NAME exr_test COMMAND exr_test $<TARGET_FILE:ucr> "${CMAKE_CURRENT_SOURCE_DIR}/scenes/m5_products.usda")
    add_test(NAME aov_test COMMAND aov_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
    add_test(NAME mesh_sharing_test COMMAND mesh_sharing_test)
    # The CPU backend against Metal, and against what is worked out by hand.
    if(UCR_EMBREE_INCLUDE AND UCR_EMBREE_LIBRARY)
        add_test(NAME cpu_test COMMAND cpu_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
        add_test(NAME cpu_curves_test COMMAND curves_test)
        add_test(NAME cpu_motion_test COMMAND motion_test)
        add_test(NAME cpu_dof_test COMMAND dof_test)
        add_test(NAME cpu_light_test COMMAND light_test)
        add_test(NAME cpu_aov_test COMMAND aov_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
        add_test(NAME cpu_bsdf_test COMMAND bsdf_test)
        add_test(NAME cpu_shading_env_test COMMAND shading_env_test)
        add_test(NAME cpu_lookdev_test COMMAND lookdev_test)
        set(_cpu_tests cpu_curves_test cpu_motion_test cpu_dof_test cpu_light_test cpu_aov_test cpu_bsdf_test cpu_shading_env_test cpu_lookdev_test)
        if(TARGET volume_test)
            add_test(NAME cpu_volume_test COMMAND volume_test)
            list(APPEND _cpu_tests cpu_volume_test)
        endif()
        set_tests_properties(cpu_test PROPERTIES
            ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR};UCR_VIEWPORT_DENOISE=0")
        set_tests_properties(${_cpu_tests} PROPERTIES ENVIRONMENT
            "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR};UCR_VIEWPORT_DENOISE=0;UCR_BACKEND=cpu")
    endif()
    add_test(NAME subdivision_test COMMAND subdivision_test)
    add_test(NAME displacement_test COMMAND displacement_test)
    add_test(NAME curves_test COMMAND curves_test)
    add_test(NAME motion_test COMMAND motion_test)
    add_test(NAME dof_test COMMAND dof_test)
    add_test(NAME wavefront_test COMMAND wavefront_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
    add_test(NAME bsdf_test COMMAND bsdf_test)
    add_test(NAME shading_env_test COMMAND shading_env_test)
    add_test(NAME lookdev_test COMMAND lookdev_test)
    if(TARGET volume_test)
        add_test(NAME volume_test COMMAND volume_test)
        set_tests_properties(volume_test PROPERTIES
            ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR};UCR_VIEWPORT_DENOISE=0")
    endif()
    set(_scenes "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
    add_test(NAME latency_test COMMAND latency_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic --check)
    add_test(NAME interactive_test COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic)
    add_test(NAME interactive_lights_test COMMAND interactive_test "${_scenes}/m3_lights.usda")
    add_test(NAME interactive_cache_test COMMAND interactive_test "${_scenes}/m1_features.usda"
             --prim /World/RedPlastic --set interactiveCache=1)
    add_test(NAME interactive_instancer_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/Pebbles)
    set_tests_properties(exr_test aov_test mesh_sharing_test subdivision_test displacement_test curves_test motion_test dof_test wavefront_test bsdf_test shading_env_test lookdev_test latency_test interactive_test interactive_lights_test interactive_instancer_test interactive_cache_test PROPERTIES
        ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR};UCR_VIEWPORT_DENOISE=0")
    add_test(NAME viewport_denoise_test COMMAND interactive_test "${_scenes}/m3_lights.usda" --denoised)
    add_test(NAME viewport_without_denoiser_test COMMAND interactive_test "${_scenes}/m3_lights.usda" --no-denoiser)
    set(_denoise_env "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib" "PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR}")
    set_tests_properties(viewport_denoise_test PROPERTIES ENVIRONMENT "${_denoise_env}")
    # A library that is there but is no denoiser.
    set_tests_properties(viewport_without_denoiser_test PROPERTIES
        ENVIRONMENT "${_denoise_env};UCR_OIDN_LIBRARY=${UCR_PXR_ROOT}/lib/libusd_tf.dylib")
    # It measures time: nothing may run beside it.
    set_tests_properties(latency_test PROPERTIES RUN_SERIAL TRUE)
endif()
