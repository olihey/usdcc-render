# Material compiler tests: MaterialX stdlib coverage and folded values against hand-computed
# ones. They read the MaterialX libraries of the OpenUSD install.
add_executable(material_tests material_tests.cpp)
target_link_libraries(material_tests PRIVATE ucr_material)
add_test(NAME material_tests
         COMMAND material_tests "${UCR_PXR_ROOT}/libraries")
set_tests_properties(material_tests PROPERTIES
    ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib")
set_target_properties(material_tests PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")
