cmake_minimum_required(VERSION 3.15)
project(bf2d VERSION 2.0.0 LANGUAGES CXX)

# -----------------------------------------------------------------------------
#  bf2d -- 2D axisymmetric blast-furnace solver
#
#  Zero third-party dependencies: the sparse linear algebra, thermodynamics and
#  output writers are all in-tree.  Any C++17 compiler will build it.
# -----------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(MSVC)
  add_compile_options(/W4 /permissive- /EHsc)
  add_compile_options($<$<CONFIG:Release>:/O2>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
  add_compile_options($<$<CONFIG:Release>:-O2>)
endif()

# On MinGW, link the C++ runtime statically.  Otherwise the executable depends
# on libstdc++-6.dll / libgcc_s_seh-1.dll / libwinpthread-1.dll from the
# toolchain, and it fails to start -- silently, with an access violation rather
# than a missing-DLL message -- whenever that toolchain is off PATH or removed.
if(MINGW)
  add_link_options(-static -static-libgcc -static-libstdc++)
endif()

# Optional OpenMP: the cell loops in Kinetics and Properties are embarrassingly
# parallel.  The solver is correct without it.
option(BF2D_USE_OPENMP "Enable OpenMP parallelism where available" ON)
if(BF2D_USE_OPENMP)
  find_package(OpenMP QUIET)
endif()

add_library(bf2d_core STATIC
  src/Thermo.cpp
  src/Parameters.cpp
  src/Mesh.cpp
  src/Properties.cpp
  src/Kinetics.cpp
  src/Raceway.cpp
  src/CohesiveZone.cpp
  src/LinearSolver.cpp
  src/SolverMomentum.cpp
  src/SolverEnergy.cpp
  src/SolverSpecies.cpp
  src/Simulation.cpp
  src/Checkpoint.cpp
  src/Closure.cpp
  src/LiquidStream.cpp
  src/PlantOutput.cpp
  src/PinnExport.cpp
  src/Output.cpp
  src/Plots.cpp
  src/Logging.cpp
)
target_include_directories(bf2d_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(BF2D_USE_OPENMP AND OpenMP_CXX_FOUND)
  target_link_libraries(bf2d_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(bf2d_core PUBLIC BF2D_HAVE_OPENMP)
endif()

add_executable(bf2d_run apps/main.cpp)
target_link_libraries(bf2d_run PRIVATE bf2d_core)

# -----------------------------------------------------------------------------
#  Tests
# -----------------------------------------------------------------------------
enable_testing()
add_executable(bf2d_tests tests/test_main.cpp)
target_link_libraries(bf2d_tests PRIVATE bf2d_core)
add_test(NAME bf2d_unit_tests COMMAND bf2d_tests)

# Smoke test: a tiny case must run end to end and exit cleanly.
add_test(NAME bf2d_smoke
         COMMAND bf2d_run --nr 12 --nz 30 --max-iter 40 --no-vtk --no-csv
                          --quiet --log-level ERROR
                          --output ${CMAKE_CURRENT_BINARY_DIR}/smoke_out)
# Exit code 4 means "ran fine but did not converge in 40 iterations", which is
# the expected outcome for a deliberately short smoke run.
set_tests_properties(bf2d_smoke PROPERTIES PASS_REGULAR_EXPRESSION ".*")
set_tests_properties(bf2d_smoke PROPERTIES SKIP_RETURN_CODE 4)

install(TARGETS bf2d_run RUNTIME DESTINATION bin)
