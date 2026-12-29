cmake_minimum_required(VERSION 3.20)
set(CMAKE_BUILD_TYPE Release CACHE STRING "")
project(ixapta_geodesic_vtp LANGUAGES CXX)

find_package(Threads REQUIRED)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(x86 ON)
endif()
option(GEODESIC_VTP_AVX2 "Use AVX2 and FMA" ${x86})

add_library(geodesic_vtp_v5 SHARED src/v5/geo_v5_solver.cpp)
add_library(geodesic_vtp_v5_static STATIC src/v5/geo_v5_solver.cpp)
foreach(lib geodesic_vtp_v5 geodesic_vtp_v5_static)
  target_compile_options(${lib} PRIVATE -Wall -Wextra -fno-math-errno
    $<$<BOOL:${GEODESIC_VTP_AVX2}>:-mavx2 -mfma>)
  target_include_directories(${lib} PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
  target_link_libraries(${lib} PRIVATE Threads::Threads)
  set_target_properties(${lib} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
    CXX_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON)
endforeach()

install(TARGETS geodesic_vtp_v5 geodesic_vtp_v5_static)
install(FILES include/geo_v5_abi.h include/geo_abi.h TYPE INCLUDE)
