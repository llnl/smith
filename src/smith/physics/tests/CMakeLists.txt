# Copyright (c) Lawrence Livermore National Security, LLC and
# other Smith Project Developers. See the top-level LICENSE file for
# details.
#
# SPDX-License-Identifier: (BSD-3-Clause) 

set(physics_test_headers
    physics_test_utils.hpp
    )
    
smith_add_library(
    NAME        smith_physics_test_utils
    HEADERS     ${physics_test_headers}
    )
      
set(physics_test_depends smith_physics smith_differentiable_numerics smith_physics_test_utils gtest)

set(physics_serial_test_sources
    beam_bending.cpp
    test_composable_weak_form.cpp
    test_adjoint_workflow.cpp
    fit_test.cpp
    test_mesh_wrapper.cpp
    thermal_finite_diff.cpp
    thermal_statics_patch.cpp
    thermal_dynamics_patch.cpp
    solid_finite_diff.cpp
    test_solid_axisymmetric.cpp
    solid_statics_patch.cpp
    solid_dynamics_patch.cpp
    dynamic_solid_adjoint.cpp
    quasistatic_solid_adjoint.cpp
    finite_element_vector_set_over_domain.cpp
    solid_multi_material.cpp
    test_functional_weak_form.cpp
    tet_quality.cpp
    thermomech_statics_patch.cpp
    parameterized_thermomechanics_example.cpp
    test_tabulated_solid_properties.cpp
    test_kinematic_objective.cpp
    )

if (TRIBOL_FOUND)
    set(physics_serial_tribol_test_sources 
        test_contact_constraint.cpp
        contact_solid_adjoint.cpp)
    if (ENZYME_FOUND)
        list(APPEND physics_serial_tribol_test_sources 
                    tribol_finite_diff.cpp)
    endif()

    # Do not run the following test(s) when building on tuo or similar machines, for now
    # https://github.com/llnl/smith/issues/1704
    if (ENZYME_FOUND AND NOT ENABLE_HIP)
        list(APPEND contact_finite_diff.cpp)
    endif()

    list(APPEND physics_serial_test_sources
        ${physics_serial_tribol_test_sources})
endif()

if (SMITH_USE_ENZYME)
    list(APPEND physics_serial_test_sources
                test_dfem_explicit_dynamics.cpp)
endif()

smith_add_tests(SOURCES       ${physics_serial_test_sources}
                DEPENDS_ON    ${physics_test_depends}
                NUM_MPI_TASKS 1)

# Exercise remote column stencils as well as the serial block solves.
set(composable_parallel_filter
    "--gtest_filter=ComposableWeakForm.*BlockCorrection:ComposableWeakForm.BlockAndGeneralSchurJacobiansAgree")
blt_add_test(NAME test_composable_weak_form_parallel
             COMMAND test_composable_weak_form ${composable_parallel_filter}
             NUM_MPI_TASKS 2
             NUM_OMP_THREADS 1)

if (SMITH_ENABLE_HIP OR SMITH_ENABLE_CUDA)
    # FunctionalWeakForm's DG assembly still assumes host access. Exercise the GPU
    # correction with prescribed sparse Jacobians, independently of that assembly.
    set(composable_gpu_filter "--gtest_filter=BlockInverses.*:ComposableWeakForm.*BlockCorrection")
    blt_add_test(NAME test_composable_weak_form_gpu
                 COMMAND test_composable_weak_form --gpu ${composable_gpu_filter}
                 NUM_MPI_TASKS 1
                 NUM_OMP_THREADS 1)
    blt_add_test(NAME test_composable_weak_form_gpu_parallel
                 COMMAND test_composable_weak_form --gpu ${composable_gpu_filter}
                 NUM_MPI_TASKS 2
                 NUM_OMP_THREADS 1)
endif()

# https://github.com/llnl/smith/issues/1704
# if (TRIBOL_FOUND AND ENZYME_FOUND AND ENABLE_HIP)
#     set_property(TEST contact_finite_diff APPEND PROPERTY ENVIRONMENT "MPICH_COLL_OPT_OFF=MPI_Alltoallv")
# endif()

if (SMITH_USE_ENZYME)
    # error: failed to meet occupancy target given by 'amdgpu-waves-per-eu' in ...
    # desired occupancy was 4, final occupancy is 3 [-Werror,-Wpass-failed]
    # error: Enzyme: Cannot deduce type of load  ... , assumed {[-1]:Float@double} [-Werror]
    target_compile_options(test_dfem_explicit_dynamics PRIVATE -Wno-pass-failed -Wno-error)
endif()

set(physics_parallel_test_sources
    lce_Brighenti_tensile.cpp
    lce_Bertoldi_lattice.cpp
    parameterized_thermal.cpp
    solid.cpp
    solid_periodic.cpp
    solid_shape.cpp
    solid_robin_condition.cpp
    thermal_shape.cpp
    thermal_mechanics.cpp
    thermal_robin_condition.cpp
    dynamic_thermal_adjoint.cpp
    solid_reaction_adjoint.cpp
    thermal_nonlinear_solve.cpp
    shallow_arch_buckling.cpp
    )
set(physics_parallel_tribol_test_sources
    contact_patch.cpp
    contact_patch_tied.cpp
    contact_beam.cpp
    )
if (ENZYME_FOUND)
    list(APPEND physics_parallel_tribol_test_sources
                energy_mortar_patch.cpp)
endif()
blt_list_append(TO       physics_parallel_test_sources
                ELEMENTS ${physics_parallel_tribol_test_sources}
                IF       TRIBOL_FOUND)
set(physics_parallel_tribol_amgf_test_sources
    contact_beam_amgf.cpp
    )
blt_list_append(TO       physics_parallel_test_sources
                ELEMENTS ${physics_parallel_tribol_amgf_test_sources}
                IF       TRIBOL_FOUND AND SMITH_USE_STRUMPACK)

smith_add_tests(SOURCES       ${physics_parallel_test_sources}
                DEPENDS_ON    ${physics_test_depends}
                NUM_MPI_TASKS 2)
