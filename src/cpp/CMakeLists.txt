cmake_minimum_required(VERSION 3.16)
project(zprime CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Performance flags — brute-force C++, so let the compiler vectorise.
# -march=native enables AVX2 / FMA where available so libmvec's 4-wide
# exp (_ZGVdN4v_exp) is selectable; otherwise it falls back to the 2-wide
# SSE version.  Binary is therefore not portable across CPUs, which is
# fine for this single-laptop setup.
add_compile_options(
    -O3 -Wall -Wextra -Wpedantic
    -ffast-math -funroll-loops
    -march=native -fopenmp-simd
)

# OpenMP (required for parallel rep loop; the binary still builds without it).
find_package(OpenMP)

add_executable(zprime main.cpp)
target_include_directories(zprime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(genpop genpop_main.cpp)
target_include_directories(genpop PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(step_density step_density_main.cpp)
target_include_directories(step_density PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(scale_degree_density scale_degree_density_main.cpp)
target_include_directories(scale_degree_density PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Annealed-SMC population cache (genpop stage 7).
add_executable(population population_main.cpp)
target_include_directories(population PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Validation harness for the annealed-SMC core (smc.hpp); not installed.
add_executable(smc_selftest smc_selftest.cpp)
target_include_directories(smc_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(OpenMP_CXX_FOUND)
    target_link_libraries(zprime PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(genpop PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(step_density PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(scale_degree_density PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(population PRIVATE OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP enabled")
else()
    message(WARNING "OpenMP not found — building single-threaded")
endif()

install(TARGETS zprime genpop step_density scale_degree_density population RUNTIME DESTINATION bin)
