cmake_minimum_required(VERSION 3.21)
project(mujoco_world_plugins VERSION 0.1.0 LANGUAGES C CXX)

set(MUJOCO_ROOT "" CACHE PATH "Official MuJoCo distribution or Python package directory")
if(MUJOCO_ROOT)
  find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h PATHS "${MUJOCO_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(MUJOCO_LIBRARY NAMES mujoco libmujoco.so.4.0.1 libmujoco.4.0.1.dylib
    PATHS "${MUJOCO_ROOT}" "${MUJOCO_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  add_library(mujoco::mujoco SHARED IMPORTED)
  if(WIN32)
    set_target_properties(mujoco::mujoco PROPERTIES IMPORTED_IMPLIB "${MUJOCO_LIBRARY}"
      IMPORTED_LOCATION "${MUJOCO_ROOT}/bin/mujoco.dll")
  else()
    set_target_properties(mujoco::mujoco PROPERTIES IMPORTED_LOCATION "${MUJOCO_LIBRARY}")
  endif()
  set_target_properties(mujoco::mujoco PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_INCLUDE_DIR}")
else()
  find_package(mujoco 4.0.1 EXACT CONFIG REQUIRED)
endif()

add_library(mujoco_world_plugins SHARED controllers.cc)
target_link_libraries(mujoco_world_plugins PRIVATE mujoco::mujoco)
target_compile_features(mujoco_world_plugins PRIVATE cxx_std_17)
set_target_properties(mujoco_world_plugins PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  BUILD_WITH_INSTALL_RPATH YES)

include(CTest)
if(BUILD_TESTING)
  add_executable(native_smoke native_smoke.c)
  target_link_libraries(native_smoke PRIVATE mujoco::mujoco)
  add_test(NAME native_plugin_registration COMMAND native_smoke
    "$<TARGET_FILE:mujoco_world_plugins>" "${CMAKE_CURRENT_SOURCE_DIR}/../../../examples/controllers.xml")
endif()
