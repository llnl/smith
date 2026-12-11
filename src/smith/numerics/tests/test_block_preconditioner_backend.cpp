#include <gtest/gtest.h>
#include <mpi.h>
#include "mfem.hpp"
#include "smith/numerics/block_preconditioner.hpp"
#include "smith/numerics/equation_solver.hpp"
#include "smith/numerics/solver_with_preconditioner.hpp"
#include "smith/infrastructure/application_manager.hpp"

using namespace mfem;
using namespace smith;

// ----------- Parameter Structs ------------
struct BlockPrecTestParams {
  enum class BlockPattern
  {
    Diagonal2x2,
    Lower2x2,
    Full2x2
  };
  enum class PrecKind
  {
    Diagonal,
    Triangular,
    Schur
  };
  enum class SolverBackend
  {
    HypreBoomerAMG,
    GMRESHypreAMG,
    Strumpack
  };

  BlockPattern pattern;
  PrecKind prec_kind;
  smith::BlockTriangularType tri_type;  // Only for triangular
  smith::BlockSchurType schur_type;     // Only for Schur
  std::string name;
  double rel_tol;
  SolverBackend backend;
};

// ----------- Test Fixture ------------

class BlockPreconditionerParamTest : public ::testing::TestWithParam<BlockPrecTestParams> {
 protected:
  MPI_Comm comm_;
  int rank_;
  void SetUp() override
  {
    comm_ = MPI_COMM_WORLD;
    MPI_Comm_rank(comm_, &rank_);
  }
};

// ----------- Test Body ------------

TEST_P(BlockPreconditionerParamTest, SolvesBlockSystem)
{
  const auto& params = GetParam();

  // Build FE problem
  const int dim = 2, order = 1;
  const int ne = params.backend == BlockPrecTestParams::SolverBackend::GMRESHypreAMG ? 8 : 2;
  Mesh mesh = Mesh::MakeCartesian2D(ne, ne, Element::QUADRILATERAL, 1, 1.0, 1.0);
  ParMesh pmesh(comm_, mesh);
  mesh.Clear();
  H1_FECollection fec(order, dim);
  ParFiniteElementSpace fes(&pmesh, &fec);

  Array<int> ess_bdr(pmesh.bdr_attributes.Max());
  ess_bdr = 0;
  ess_bdr[0] = 1;
  Array<int> ess_tdof_list;
  fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

  ConstantCoefficient one(1.0);
  ParBilinearForm a(&fes);
  a.AddDomainIntegrator(new DiffusionIntegrator(one));
  a.Assemble();
  a.Finalize();

  ParLinearForm b_(&fes);
  b_ = 0.0;
  ParGridFunction x_(&fes);
  x_ = 0.0;

  OperatorPtr A;
  Vector X, B;
  a.FormLinearSystem(ess_tdof_list, x_, b_, A, X, B);

  // Block setup
  HypreParMatrix* A_hypre = A.As<HypreParMatrix>();
  ASSERT_TRUE(A_hypre != nullptr);

  int N = A_hypre->NumRows();
  Array<int> block_offsets(3);
  block_offsets[0] = 0;
  block_offsets[1] = N;
  block_offsets[2] = 2 * N;

  BlockOperator J(block_offsets);

  J.SetBlock(0, 0, A_hypre);
  auto A11_copy = std::make_unique<HypreParMatrix>(*A_hypre);
  J.SetBlock(1, 1, A11_copy.get());

  HypreParMatrix* C = nullptr;
  if (params.pattern == BlockPrecTestParams::BlockPattern::Lower2x2) {
    // Build mass matrix for off-diagonal
    ParBilinearForm c(&fes);
    c.AddDomainIntegrator(new MassIntegrator(one));
    c.Assemble();
    c.Finalize();
    C = c.ParallelAssemble();
    J.SetBlock(1, 0, C);
  }
  if (params.pattern == BlockPrecTestParams::BlockPattern::Full2x2) {
    // Build mass matrix for off-diagonals
    ParBilinearForm c(&fes);
    c.AddDomainIntegrator(new MassIntegrator(one));
    c.Assemble();
    c.Finalize();
    C = c.ParallelAssemble();
    J.SetBlock(1, 0, C);
    J.SetBlock(0, 1, C);
  }

  // Build solver array
  std::vector<std::unique_ptr<Solver>> block_solvers;
  block_solvers.reserve(2);
  for (int i = 0; i < 2; ++i) {
    if (params.backend == BlockPrecTestParams::SolverBackend::HypreBoomerAMG) {
      auto solver = std::make_unique<mfem::HypreBoomerAMG>();
      solver->SetPrintLevel(0);
      block_solvers.push_back(std::move(solver));
    } else if (params.backend == BlockPrecTestParams::SolverBackend::GMRESHypreAMG) {
      const LinearSolverOptions inner_options{.linear_solver = LinearSolver::GMRES,
                                              .preconditioner = Preconditioner::HypreAMG,
                                              .relative_tol = 1.0e-2,
                                              .absolute_tol = 0.0,
                                              .max_iterations = 100};
      auto [solver, preconditioner] = buildLinearSolverAndPreconditioner(inner_options, comm_);
      block_solvers.push_back(std::make_unique<SolverWithPreconditioner>(std::move(solver), std::move(preconditioner)));
    } else {
#ifdef MFEM_USE_STRUMPACK
      block_solvers.push_back(std::make_unique<smith::StrumpackSolver>(0, comm_));
#else
      MFEM_ABORT("Strumpack backend requested but MFEM_USE_STRUMPACK not enabled.");
#endif
    }
  }

  // Instantiate preconditioner
  std::unique_ptr<Solver> P;
  if (params.prec_kind == BlockPrecTestParams::PrecKind::Diagonal) {
    P = std::make_unique<smith::BlockDiagonalPreconditioner>(std::move(block_solvers));
  } else if (params.prec_kind == BlockPrecTestParams::PrecKind::Triangular) {
    P = std::make_unique<smith::BlockTriangularPreconditioner>(std::move(block_solvers), params.tri_type);
  } else {
    P = std::make_unique<smith::BlockSchurPreconditioner>(std::move(block_solvers), params.schur_type,
                                                          smith::SchurApproxType::A22Only);
  }
  P->SetOperator(J);

  BlockVector r(block_offsets), x(block_offsets), b(block_offsets);
  b.Randomize(1);

  P->Mult(b, x);
  J.Mult(x, r);
  r -= b;
  double resid_err = r.Norml2();
  double rel_err = resid_err / b.Norml2();

  if (rank_ == 0) {
    std::cout << "Test " << params.name << ", rel_err = " << rel_err << std::endl;
  }
  if (params.backend == BlockPrecTestParams::SolverBackend::GMRESHypreAMG) {
    if (params.prec_kind == BlockPrecTestParams::PrecKind::Diagonal) {
      // Verify the inner solves leave an error that the outer solver must reduce.
      EXPECT_GT(rel_err, 1.0e-8);
    }

    const LinearSolverOptions options{.linear_solver = LinearSolver::FGMRES,
                                      .preconditioner = Preconditioner::None,
                                      .relative_tol = 1.0e-10,
                                      .absolute_tol = 0.0,
                                      .max_iterations = 100};
    auto [solver, preconditioner] = buildLinearSolverAndPreconditioner(options, comm_);
    auto* fgmres = dynamic_cast<mfem::FGMRESSolver*>(solver.get());
    ASSERT_NE(fgmres, nullptr);
    ASSERT_EQ(preconditioner.get(), nullptr);
    fgmres->SetPreconditioner(*P);
    fgmres->SetOperator(J);

    x = 0.0;
    fgmres->Mult(b, x);
    EXPECT_TRUE(fgmres->GetConverged());

    J.Mult(x, r);
    r -= b;
    EXPECT_LT(r.Norml2() / b.Norml2(), 1.0e-8);
  } else {
    ASSERT_LT(rel_err, params.rel_tol);
  }

  if (C) delete C;
}

// ----------- Instantiate Test Cases ------------

INSTANTIATE_TEST_SUITE_P(
    BlockPreconditionerTests, BlockPreconditionerParamTest,
    ::testing::Values(
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Diagonal2x2, BlockPrecTestParams::PrecKind::Diagonal,
                            smith::BlockTriangularType::Lower,  // unused for diagonal
                            smith::BlockSchurType::Full, "Diag_HypreBoomerAMG", 1e-1,
                            BlockPrecTestParams::SolverBackend::HypreBoomerAMG},
        // BlockTriangularPreconditioner + HypreBoomerAMG on [A 0; C A]
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Lower2x2, BlockPrecTestParams::PrecKind::Triangular,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "TriLower_HypreBoomerAMG",
                            1e-1, BlockPrecTestParams::SolverBackend::HypreBoomerAMG},
        // BlockSchurPreconditioner + HypreBoomerAMG on [A C; C A]
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Full2x2, BlockPrecTestParams::PrecKind::Schur,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "SchurFull_HypreBoomerAMG",
                            1e-1, BlockPrecTestParams::SolverBackend::HypreBoomerAMG},
        // FGMRES with tolerance-stopped GMRES + AMG sub-solvers.
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Diagonal2x2, BlockPrecTestParams::PrecKind::Diagonal,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "Diag_GMRES_HypreAMG", 1e-1,
                            BlockPrecTestParams::SolverBackend::GMRESHypreAMG},
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Lower2x2, BlockPrecTestParams::PrecKind::Triangular,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "TriLower_GMRES_HypreAMG",
                            1e-1, BlockPrecTestParams::SolverBackend::GMRESHypreAMG},
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Full2x2, BlockPrecTestParams::PrecKind::Schur,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "SchurFull_GMRES_HypreAMG",
                            1e-1, BlockPrecTestParams::SolverBackend::GMRESHypreAMG}),
    [](const ::testing::TestParamInfo<BlockPrecTestParams>& param_info) { return param_info.param.name; });

#ifdef MFEM_USE_STRUMPACK
INSTANTIATE_TEST_SUITE_P(
    BlockPreconditionerStrumpackTests, BlockPreconditionerParamTest,
    ::testing::Values(
        // BlockDiagonalPreconditioner + Strumpack on [A 0; 0 A]
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Diagonal2x2, BlockPrecTestParams::PrecKind::Diagonal,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "Diag_Strumpack", 1e-10,
                            BlockPrecTestParams::SolverBackend::Strumpack},
        // BlockTriangularPreconditioner + Strumpack on [A 0; C A]
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Lower2x2, BlockPrecTestParams::PrecKind::Triangular,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "TriLower_Strumpack", 1e-10,
                            BlockPrecTestParams::SolverBackend::Strumpack},
        // BlockSchurPreconditioner + Strumpack on [A C; C A]
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Full2x2, BlockPrecTestParams::PrecKind::Schur,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "SchurFull_Strumpack", 1e-1,
                            BlockPrecTestParams::SolverBackend::Strumpack},
        // BlockSchurPreconditioner + Strumpack on [A C; C A]
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Full2x2, BlockPrecTestParams::PrecKind::Schur,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Diagonal,
                            "SchurDiagonal_Strumpack", 0.5, BlockPrecTestParams::SolverBackend::Strumpack},
        // BlockDiagonalPreconditioner + Strumpack on [A C; C A]
        BlockPrecTestParams{BlockPrecTestParams::BlockPattern::Full2x2, BlockPrecTestParams::PrecKind::Diagonal,
                            smith::BlockTriangularType::Lower, smith::BlockSchurType::Full, "DiagFull_Strumpack", 0.5,
                            BlockPrecTestParams::SolverBackend::Strumpack}),
    [](const ::testing::TestParamInfo<BlockPrecTestParams>& param_info) { return param_info.param.name; });
#endif
// ----------- Google Test Main ------------

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager applicationManager(argc, argv);
  return RUN_ALL_TESTS();
}
