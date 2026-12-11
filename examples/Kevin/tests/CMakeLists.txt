smith_add_tests(SOURCES       test_cylinder_twist.cpp
                              test_zhang_lce_material.cpp
                DEPENDS_ON    smith gtest
                NUM_MPI_TASKS 1)
