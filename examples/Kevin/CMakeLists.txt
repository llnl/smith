# Copyright (c) Lawrence Livermore National Security, LLC and
# other Smith Project Developers. See the top-level LICENSE file for
# details.
#
# SPDX-License-Identifier: (BSD-3-Clause)

smith_add_executable(NAME       prescribed_temperature_mechanics
                     SOURCES    prescribed_temperature_mechanics.cpp
                                thermoelastic_material.hpp
                     OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                     DEPENDS_ON smith)

smith_add_executable(NAME       dynamic_temperature_quasistatic_mechanics
                     SOURCES    dynamic_temperature_quasistatic_mechanics.cpp
                                thermoelastic_material.hpp
                     OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                     DEPENDS_ON smith)

smith_add_executable(NAME       constrained_temperature_stress
                     SOURCES    constrained_temperature_stress.cpp
                                thermoelastic_material.hpp
                     OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                     DEPENDS_ON smith)

smith_add_executable(NAME       lce_bilayer_buckling
                     SOURCES    lce_bilayer_buckling.cpp
                                thermoelastic_material.hpp
                     OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                     DEPENDS_ON smith)

smith_add_executable(NAME       lce_rotating_director_buckling
                     SOURCES    lce_rotating_director_buckling.cpp
                                thermoelastic_material.hpp
                     OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                     DEPENDS_ON smith)

smith_add_executable(NAME       lce_split_cylinder
                     SOURCES    lce_split_cylinder.cpp
                                cylinder_twist.hpp
                                thermoelastic_material.hpp
                                zhang_lce_material.hpp
                     OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                     DEPENDS_ON smith)

smith_add_executable(NAME       lce_parameter_identifiability
                     SOURCES    LCEParameterIdentifiability.cpp
                                thermoelastic_material.hpp
                     OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                     DEPENDS_ON smith)

install(
    FILES
        prescribed_temperature_mechanics.cpp
        dynamic_temperature_quasistatic_mechanics.cpp
        constrained_temperature_stress.cpp
        lce_bilayer_buckling.cpp
        lce_rotating_director_buckling.cpp
        lce_split_cylinder.cpp
        cylinder_twist.hpp
        lce_constraint.csv
        README_split_cylinder.md
        LCEParameterIdentifiability.cpp
        thermoelastic_material.hpp
        zhang_lce_material.hpp
    DESTINATION
        examples/smith/Kevin
)

if(SMITH_ENABLE_TESTS)
    add_subdirectory(tests)
    blt_add_test(NAME          lce_split_cylinder_smoke
                 COMMAND       lce_split_cylinder --steps 2 --high-temperature 301
                               --output-prefix lce_split_cylinder_smoke
                 NUM_MPI_TASKS 1)
    blt_add_test(NAME          lce_split_cylinder_zhang_smoke
                 COMMAND       lce_split_cylinder --lce-model zhang --steps 2 --high-temperature 301
                               --output-prefix lce_split_cylinder_zhang_smoke
                 NUM_MPI_TASKS 1)
    blt_add_test(NAME          prescribed_temperature_mechanics
                 COMMAND       prescribed_temperature_mechanics
                 NUM_MPI_TASKS 1)
    blt_add_test(NAME          dynamic_temperature_quasistatic_mechanics
                 COMMAND       dynamic_temperature_quasistatic_mechanics
                 NUM_MPI_TASKS 1)
    blt_add_test(NAME          constrained_temperature_stress
                 COMMAND       constrained_temperature_stress
                 NUM_MPI_TASKS 1)
    blt_add_test(NAME          lce_parameter_identifiability
                 COMMAND       lce_parameter_identifiability
                 NUM_MPI_TASKS 2)
endif()
smith_add_executable(
    NAME        material_identifiability
    SOURCES     MaterialIdentifiability.cpp
    OUTPUT_DIR  ${EXAMPLE_OUTPUT_DIRECTORY}
    DEPENDS_ON  smith
    )

smith_add_executable(
    NAME        material_identifiability_fixed_poisson
    SOURCES     MaterialIdentifiabilityFixedPoisson.cpp
    OUTPUT_DIR  ${EXAMPLE_OUTPUT_DIRECTORY}
    DEPENDS_ON  smith
    )

smith_add_executable(
    NAME        material_identifiability_fixed_poisson_50
    SOURCES     MaterialIdentifiabilityFixedPoisson50.cpp
    OUTPUT_DIR  ${EXAMPLE_OUTPUT_DIRECTORY}
    DEPENDS_ON  smith
    )

smith_add_executable(
    NAME        material_identifiability_designed_experiments
    SOURCES     MaterialIdentifiabilityDesignedExperiments.cpp
    OUTPUT_DIR  ${EXAMPLE_OUTPUT_DIRECTORY}
    DEPENDS_ON  smith
    )

smith_add_executable(
    NAME        gent_material_identifiability
    SOURCES     GentMaterialIdentifiability.cpp
    OUTPUT_DIR  ${EXAMPLE_OUTPUT_DIRECTORY}
    DEPENDS_ON  smith
    )

smith_add_example_test(
    NAME          material_identifiability
    COMMAND       material_identifiability
    NUM_MPI_TASKS 2
    )

smith_add_example_test(
    NAME          material_identifiability_fixed_poisson
    COMMAND       material_identifiability_fixed_poisson
    NUM_MPI_TASKS 2
    )

smith_add_example_test(
    NAME          material_identifiability_fixed_poisson_50
    COMMAND       material_identifiability_fixed_poisson_50
    NUM_MPI_TASKS 2
    )

smith_add_example_test(
    NAME          material_identifiability_designed_experiments
    COMMAND       material_identifiability_designed_experiments
    NUM_MPI_TASKS 2
    )

smith_add_example_test(
    NAME          gent_material_identifiability
    COMMAND       gent_material_identifiability
    NUM_MPI_TASKS 2
    )

install(
    FILES
        MaterialIdentifiability.cpp
        MaterialIdentifiabilityDesignedExperiments.cpp
        MaterialIdentifiabilityFixedPoisson.cpp
        MaterialIdentifiabilityFixedPoisson50.cpp
        GentMaterialIdentifiability.cpp
    DESTINATION
        examples/smith/Kevin
    )

install(
    DIRECTORY   ${CMAKE_CURRENT_SOURCE_DIR}/
    DESTINATION examples/smith/Kevin
    FILES_MATCHING
        PATTERN "*.g"
    )
