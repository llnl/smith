# Copyright (c) Lawrence Livermore National Security, LLC and
# other Serac Project Developers. See the top-level LICENSE file for
# details.
#
# SPDX-License-Identifier: (BSD-3-Clause)

if (TRIBOL_FOUND AND STRUMPACK_FOUND AND SMITH_ENABLE_CONTINUATION)
    smith_add_executable(NAME       two_blocks_example
                         SOURCES    two_blocks.cpp
                         OUTPUT_DIR ${EXAMPLE_OUTPUT_DIRECTORY}
                         DEPENDS_ON smith continuation_solver)
    set(two_blocks_tol 1.e-4)

    smith_add_example_test(NAME          two_blocks
                           COMMAND       two_blocks_example --tol ${two_blocks_tol}
                           NUM_MPI_TASKS 4)
    
    smith_add_example_test(NAME          two_blocks_check
                           COMMAND       two_blocks_example --check-only 1
                           NUM_MPI_TASKS 4)
    
    smith_add_example_test(NAME          two_blocks_initial_gap
                           COMMAND       two_blocks_example --initial-gap 0.01 --displacement -0.07 --tol ${two_blocks_tol}
                           NUM_MPI_TASKS 4)
    install(
        FILES
            two_blocks.cpp
        DESTINATION
            examples/smith/two_blocks
    )
endif()
