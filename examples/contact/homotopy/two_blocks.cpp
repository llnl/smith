// Adapted from Smith's examples/contact/homotopy/two_blocks.cpp.
// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for details.
// SPDX-License-Identifier: (BSD-3-Clause)
//
// Example-only implementation of frictionless unilateral contact. TiedNormal
// selects the mortar operators WITHOUT a dynamic Smith active set; the actual
// contact law is 0 <= p perpendicular to g(u) >= 0 in HomotopySolver.
// Target: Smith develop, ContinuationSolvers 602ad7e, Tribol eff0560.
// CPU / MPI_COMM_WORLD; specific to the Q1, flat two-block mesh.

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "axom/slic.hpp"
#include "mfem.hpp"
#include "continuationsolvers/problems/Problems.hpp"
#include "continuationsolvers/solvers/HomotopySolver.hpp"
#include "continuationsolvers/utilities.hpp"
#include "smith/physics/contact/contact_data.hpp"
#include "smith/smith.hpp"
#include "tribol/interface/mfem_tribol.hpp"
#include "tribol/interface/tribol.hpp"
#include "shared/mesh/MeshBuilder.hpp"

namespace {
constexpr int dim = 3;
constexpr int order = 1;
constexpr int bottom = 3;
constexpr int top = 6;
constexpr int mortar_attr = 4;
constexpr int nonmortar_attr = 5;
using State = smith::FiniteElementState;
using Material = smith::solid_mechanics::NeoHookeanWithFieldDensity;
using DisplacementSpace = smith::H1<order, dim>;
using DensitySpace = smith::L2<order - 1>;
using SolidForm =
    smith::FunctionalWeakForm<dim, DisplacementSpace,
                              smith::Parameters<DisplacementSpace, DisplacementSpace, DisplacementSpace, DensitySpace>>;

// All decisions that control a subsequent collective must be collective.
bool any(bool local)
{
  int value = local ? 1 : 0, global = 0;
  MPI_Allreduce(&value, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return global != 0;
}

bool finiteLocal(const mfem::Vector& v)
{
  const auto* data = v.HostRead();
  for (int i = 0; i < v.Size(); ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

bool finiteLocal(const mfem::SparseMatrix& a)
{
  const auto* data = a.GetData();
  for (int i = 0; i < a.NumNonZeroElems(); ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

bool finiteLocal(const mfem::HypreParMatrix& a)
{
  mfem::SparseMatrix diag, offd;
  HYPRE_BigInt* colmap = nullptr;
  a.GetDiag(diag);
  a.GetOffd(offd, colmap);
  return finiteLocal(diag) && finiteLocal(offd);
}

struct Options {
  int refinements = 3;
  double displacement = -0.06;
  double body_force = 0.0;  // omit gravity to make opening tests unambiguous
  double tol = 1.e-6;
  int max_iter = 100;
  int print_level = 1;
  double min_det = 0.05;
  double min_area = 0.05;
  double min_coverage = 0.05;
  double probe_opening = 1.e-4;
  double binning_proximity_scale = 0.0;  // zero preserves Tribol default
  int regularized_newton = 1;
  double theta0 = 1.e-4;
  int check_operators = 0;
  int check_rejection = 0;
  int check_only = 0;
  int visualize = 0;
  int write_csv = 0;
  double initial_gap = 0.0;
};

// A single-interaction, example-local adapter. This deliberately uses the
// protected ContactData helpers rather than updateGeometry(): the latter
// currently discards the return code from tribol::update(). No library edits.
// Keep all geometry/pressure registration and assembly in Smith/Tribol.
class CheckedMortar : public smith::ContactData {
 public:
  explicit CheckedMortar(const mfem::ParMesh& mesh, double proximity_scale) : smith::ContactData(mesh)
  {
    smith::ContactOptions options{.method = smith::ContactMethod::SingleMortar,
                                  .enforcement = smith::ContactEnforcement::LagrangeMultiplier,
                                  .type = smith::ContactType::TiedNormal,
                                  .jacobian = smith::ContactJacobian::Exact};
    addContactInteraction(0, std::set<int>{mortar_attr}, std::set<int>{nonmortar_attr}, options);
    if (proximity_scale > 0.0) tribol::setBinningProximityScale(0, proximity_scale);
  }

  const smith::ContactInteraction& interaction() const { return getContactInteractions().front(); }

  // Under TiedNormal, this list is structural and independent of the iterate.
  mfem::Array<int> unusedDofs() const { return interaction().inactiveDofs(); }

  // signed_pressure follows Smith's convention: compression is negative.
  // Always refresh geometry and pressure, including on a retry after failure.
  // Mirrors ContactData's update sequence, but returns Tribol's status.
  int updateChecked(const mfem::Vector& shape, const mfem::Vector& u, const mfem::Vector& signed_pressure)
  {
    setDisplacements(shape, u);
    setPressures(signed_pressure);
    interaction().evalJacobian(true);
    // Rebuild even when revisiting a point after a failed trial. This is
    // deliberately conservative and more costly than incremental redecomp.
    tribol::updateMfemParallelDecomposition(0, true);
    double dt = 0.0;  // static problem, as in the original example
    return tribol::update(0, 0.0, dt);
  }

  std::unique_ptr<mfem::HypreParMatrix> gapJacobian() const
  {
    auto blocks = interaction().jacobianContribution();
    if (!blocks || blocks->IsZeroBlock(1, 0)) return nullptr;
    const auto* g = dynamic_cast<const mfem::HypreParMatrix*>(&blocks->GetBlock(1, 0));
    return g ? std::make_unique<mfem::HypreParMatrix>(*g) : nullptr;
  }
};

// InequalityConstrainedHomotopyProblem supplies the displacement BC projectors
// and the reduced derivative blocks. We override F/Q to propagate evaluation
// errors and never rely on the solver's new_pt flag for trial-point caching.
class FrictionlessContactProblem final : public InequalityConstrainedHomotopyProblem {
 public:
  FrictionlessContactProblem(std::shared_ptr<smith::Mesh> mesh, std::shared_ptr<SolidForm> solid,
                             std::vector<smith::FieldPtr> fields, CheckedMortar& mortar, const mfem::Array<int>& fixed,
                             const mfem::Array<int>& driven, const mfem::Vector& u_dc, const Options& options)
      : InequalityConstrainedHomotopyProblem(fixed, driven, u_dc),
        mesh_(std::move(mesh)),
        solid_(std::move(solid)),
        fields_(std::move(fields)),
        mortar_(mortar),
        opts_(options),
        shape_(mesh_->newShapeDisplacement()),
        time_(0.0, 0.0, 0)
  {
    shape_ = 0.0;  // reference geometry is not a design variable in this example
    const int nu = fields_[0]->Size();
    const int np = mortar_.numPressureDofs();
    std::vector<HYPRE_Int> mask(static_cast<size_t>(np), 1);
    for (int i : mortar_.unusedDofs()) {
      MFEM_VERIFY(i >= 0 && i < np, "invalid structural pressure dof");
      mask[static_cast<size_t>(i)] = 0;
    }
    for (int i = 0; i < np; ++i) {
      if (mask[static_cast<size_t>(i)]) retained_.Append(i);
    }
    int nc = retained_.Size();
    int global_nc = 0;
    MPI_Allreduce(&nc, &global_nc, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MFEM_VERIFY(global_nc > 0, "no nonmortar pressure dofs found");

    full_pressure_offsets_.reset(offsetsFromLocalSizes(np, MPI_COMM_WORLD));
    pressure_offsets_.reset(offsetsFromLocalSizes(nc, MPI_COMM_WORLD));
    // The example has disjoint bottom/top Dirichlet boundaries.
    mfem::Array<int> essential(fixed);
    essential.Append(driven);
    essential.Sort();
    essential.Unique();
    MFEM_VERIFY(essential.Size() == fixed.Size() + driven.Size(), "overlapping essential BCs");
    std::unique_ptr<HYPRE_BigInt[]> free_offsets(offsetsFromLocalSizes(nu - essential.Size(), MPI_COMM_WORLD));
    SetSizes(free_offsets.get(), pressure_offsets_.get());
    pressure_R_.reset(GenerateProjector(pressure_offsets_.get(), full_pressure_offsets_.get(), mask.data()));
    pressure_P_.reset(pressure_R_->Transpose());

    // A vertical unit displacement on ONLY the upper contact surface probes
    // whether each retained mortar row still sees that surface. It is a useful
    // coverage diagnostic for this initially coincident, flat interface.
    auto& fes = fields_[0]->space();
    mfem::Array<int> marker(mesh_->mfemParMesh().bdr_attributes.Max());
    marker = 0;
    marker[nonmortar_attr - 1] = 1;
    mfem::Array<int> opening_tdofs;
    fes.GetEssentialTrueDofs(marker, opening_tdofs, dim - 1);
    opening_direction_.SetSize(nu);
    opening_direction_ = 0.0;
    for (int i : opening_tdofs) opening_direction_[i] = 1.0;

    // Calibrate coverage at the known matching, undeformed interface, not at
    // a pressure-dependent active set or the possibly deformed initial point.
    mfem::Vector zero(nu);
    zero = 0.0;
    MFEM_VERIFY(prepare(zero), "unable to evaluate reference mortar geometry");
    reference_coverage_.SetSize(nc);
    gap_jac_->Mult(opening_direction_, reference_coverage_);
    bool bad = !finiteLocal(reference_coverage_);
    for (int i = 0; i < nc; ++i) bad |= reference_coverage_[i] <= 1.e-14;
    MFEM_VERIFY(!any(bad), "reference mortar coverage/sign check failed; inspect gap convention and pressure mask");
    coverage_ready_ = true;
    invalidate();
    if (mfem::Mpi::Root()) {
      std::cout << "Unilateral contact: " << GetDimxGlb() << " pressure dofs, " << GetDimyGlb()
                << " free displacement dofs\n";
    }
  }

  // Full displacement reconstruction, including prescribed boundary values.
  mfem::Vector fullDisplacement(const mfem::Vector& y) const
  {
    mfem::Vector u(dimufull_);
    prolongation_->Mult(y, u);
    u += uDC_;
    return u;
  }
  mfem::Vector fullPressure(const mfem::Vector& p) const
  {
    mfem::Vector p_full(mortar_.numPressureDofs());
    pressure_P_->Mult(p, p_full);
    return p_full;
  }

  mfem::Vector displacementFromSolution(const mfem::Vector& X) const
  {
    mfem::Vector y(GetDimy());
    for (int i = 0; i < y.Size(); ++i) y[i] = X[GetDimx() + i];
    return fullDisplacement(y);
  }

  // The five base callbacks take full displacement and REDUCED multipliers.
  // The gap Jacobian returned here has only structural nonmortar rows.
  mfem::Vector residual(const mfem::Vector& u, bool) const override
  {
    MFEM_VERIFY(prepare(u), "residual requested at invalid configuration");
    return elastic_residual_;
  }

  mfem::HypreParMatrix* residualJacobian(const mfem::Vector& u, bool, bool) override
  {
    MFEM_VERIFY(prepare(u), "elastic Jacobian requested at invalid configuration");
    return elastic_jac_.get();
  }

  mfem::Vector constraint(const mfem::Vector& u, bool) const override
  {
    MFEM_VERIFY(prepare(u), "gap requested at invalid configuration");
    return gap_;
  }

  mfem::HypreParMatrix* constraintJacobian(const mfem::Vector& u, bool, bool) override
  {
    MFEM_VERIFY(prepare(u), "gap Jacobian requested at invalid configuration");
    return gap_jac_.get();
  }

  mfem::Vector constraintJacobianTvp(const mfem::Vector& u, const mfem::Vector& p, bool, bool) const override
  {
    MFEM_VERIFY(prepare(u), "gap transpose requested at invalid configuration");
    mfem::Vector result(dimufull_);
    gap_jac_->MultTranspose(p, result);
    return result;  // G^T p, NOT the signed Smith force
  }

  void F(const mfem::Vector& p, const mfem::Vector& y, mfem::Vector& f, int& eval_err, bool = true) const override
  {
    f = 0.0;  // defined finite output even on a rejected evaluation
    if (any(!finiteLocal(p) || !finiteLocal(y))) {
      eval_err = 1;
      return;
    }
    eval_err = prepare(fullDisplacement(y)) ? 0 : 1;
    if (!eval_err) f.Set(1.0, gap_);
  }

  void Q(const mfem::Vector& p, const mfem::Vector& y, mfem::Vector& q, int& eval_err, bool = true) const override
  {
    q = 0.0;
    if (any(!finiteLocal(p) || !finiteLocal(y))) {
      eval_err = 1;
      return;
    }
    // If F rejected this displacement, prepare() returns the cached FAILURE;
    // it never calls Tribol a second time for the same invalid trial.
    if (!prepare(fullDisplacement(y))) {
      eval_err = 1;
      return;
    }
    mfem::Vector force(dimufull_);
    gap_jac_->MultTranspose(p, force);
    mfem::Vector eq(elastic_residual_);
    eq.Add(-1.0, force);  // r(u) - G(u)^T p
    if (any(!finiteLocal(eq))) {
      eval_err = 1;
      return;
    }
    restriction_->Mult(eq, q);
    eval_err = any(!finiteLocal(q)) ? 1 : 0;
    if (eval_err) q = 0.0;
  }

  // Base DyF/DxQ/DyQ form reduced matrices via the callbacks above. The
  // base DyQ intentionally omits -sum p_i * Hessian(g_i). We do not claim a
  // consistent full Newton Jacobian. The base owns its reduced matrices;
  // our trial cache owns only the full-displacement callback matrices.

  bool checkOperators(double opening)
  {
    mfem::Vector u(dimufull_);
    u = 0.0;
    u.Add(opening, opening_direction_);
    if (!prepare(u)) return false;
    // Require an actually separated configuration with all gaps positive.
    bool bad = false;
    for (int i = 0; i < gap_.Size(); ++i) bad |= !(gap_[i] > 0.0);
    if (any(bad)) {
      if (mfem::Mpi::Root()) std::cerr << "Opening test did not produce positive gaps on every retained row\n";
      return false;
    }
    // Pure normal direction for this baseline test: tangential perturbations
    // could change the overlap topology at the matching outer edges.
    mfem::Vector d(opening_direction_);
    mfem::Vector gd(GetDimx());
    gap_jac_->Mult(d, gd);
    const double scale = std::max(1.e-14, mfem::GlobalLpNorm(2, gd.Norml2(), MPI_COMM_WORLD));
    double best_relative = std::numeric_limits<double>::infinity();
    if (mfem::Mpi::Root()) {
      std::cout << "Gap derivative check at an open interface:\n  h              relative central-FD error\n";
    }
    for (double h : {opening * 0.1, opening * 0.01, opening * 0.001, opening * 0.0001}) {
      mfem::Vector up(u), um(u);
      up.Add(h, d);
      um.Add(-h, d);
      if (!prepare(up)) return false;
      mfem::Vector fd(gap_);
      if (!prepare(um)) return false;
      fd -= gap_;
      fd *= 0.5 / h;
      fd -= gd;
      const double error = mfem::GlobalLpNorm(2, fd.Norml2(), MPI_COMM_WORLD) / scale;
      best_relative = std::min(best_relative, error);
      if (mfem::Mpi::Root()) std::cout << "  " << h << "    " << error << '\n';
    }
    // Check that the chosen variational force (-G^T p) agrees with Smith's
    // native signed force on a separated, deliberately noncomplementary point.
    u = 0.0;
    u.Add(-opts_.initial_gap, opening_direction_);

    if (!prepare(u)) return false;
    mfem::Vector p(GetDimx()), signed_p(mortar_.numPressureDofs()), expected(dimufull_);
    p = 1.0;
    pressure_P_->Mult(p, signed_p);
    signed_p *= -1.0;
    gap_jac_->MultTranspose(p, expected);
    expected *= -1.0;
    const double force_scale = std::max(1.e-14, mfem::GlobalLpNorm(2, expected.Norml2(), MPI_COMM_WORLD));
    bool success = stage("native force comparison", [&]() {
      const int status = mortar_.updateChecked(shape_, u, signed_p);
      return status == 0;
    });
    mfem::Vector actual;
    if (success) {
      success = stage("native force assembly", [&]() {
        auto f = mortar_.forces();
        actual = mfem::Vector(f);
        return actual.Size() == dimufull_ && finiteLocal(actual);
      });
    }
    invalidate();  // the optional test changed Tribol's pressure/geometry
    if (!success) return false;
    actual -= expected;
    double force_error = mfem::GlobalLpNorm(2, actual.Norml2(), MPI_COMM_WORLD) / force_scale;
    if (mfem::Mpi::Root()) std::cout << "Relative native force vs -G^T p error: " << force_error << '\n';
    return best_relative < 1.e-4 && force_error < 1.e-4;
  }

  // Exercise the exact same F/Q rejection path used by HomotopySolver.
  // Moving the upper block's contact nodes up by two unit lengths inverts
  // the adjacent upper elements with its top held fixed. This does not
  // intentionally send invalid geometry into Tribol.
  bool checkRejection(const mfem::Vector& p, const mfem::Vector& y)
  {
    mfem::Vector g(GetDimx()), q(GetDimy()), reduced_opening(GetDimy());
    int ef = 0, eq = 0;
    F(p, y, g, ef);
    Q(p, y, q, eq);
    if (ef || eq) return false;
    mfem::Vector g_good(g), q_good(q), y_bad(y);
    restriction_->Mult(opening_direction_, reduced_opening);
    y_bad.Add(2.0, reduced_opening);
    F(p, y_bad, g, ef);
    Q(p, y_bad, q, eq);
    const bool rejected = ef != 0 && eq != 0;
    // Even with new_pt=false, the old valid point must be reconstructed.
    F(p, y, g, ef, false);
    Q(p, y, q, eq, false);
    g -= g_good;
    q -= q_good;
    const double g_error = mfem::GlobalLpNorm(2, g.Norml2(), MPI_COMM_WORLD);
    const double q_error = mfem::GlobalLpNorm(2, q.Norml2(), MPI_COMM_WORLD);
    const bool recovered = !ef && !eq && g_error < 1.e-10 && q_error < 1.e-10;
    if (mfem::Mpi::Root())
      std::cout << "Invalid trial rejected: " << rejected << "; valid-point recovery: " << recovered
                << "; gap/residual changes = " << g_error << ", " << q_error << '\n';
    return rejected && recovered;
  }

  bool report(const mfem::Vector& p, const mfem::Vector& y, bool write_csv, double tolerance)
  {
    mfem::Vector g(GetDimx()), q(GetDimy());
    int ef = 0, eq = 0;
    F(p, y, g, ef);
    Q(p, y, q, eq);
    if (ef || eq) {
      if (mfem::Mpi::Root()) std::cerr << "Final point failed evaluation; no valid diagnostics\n";
      return false;
    }
    double gmin = std::numeric_limits<double>::infinity();
    double pmin = gmin, gmax = -gmin, pmax = -gmin;
    double comp = 0.0, natural = 0.0;
    for (int i = 0; i < p.Size(); ++i) {
      gmin = std::min(gmin, g[i]);
      gmax = std::max(gmax, g[i]);
      pmin = std::min(pmin, p[i]);
      pmax = std::max(pmax, p[i]);
      comp = std::max(comp, std::abs(p[i] * g[i]));
      natural = std::max(natural, std::abs(std::min(p[i], g[i])));
    }
    double qinf = q.Normlinf();
    MPI_Allreduce(MPI_IN_PLACE, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &pmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &pmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &qinf, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double ql2 = mfem::GlobalLpNorm(2, q.Norml2(), MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &comp, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &natural, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double gap_violation = std::max(0.0, -gmin);
    const double pressure_violation = std::max(0.0, -pmin);
    if (mfem::Mpi::Root()) {
      std::cout << std::scientific << std::setprecision(8) << "Final unscaled diagnostics (mortar-integrated gaps):\n"
                << "  ||Q||_2, ||Q||_inf      : " << ql2 << ", " << qinf << '\n'
                << "  min/max gap             : " << gmin << ", " << gmax << '\n'
                << "  min/max compression p   : " << pmin << ", " << pmax << '\n'
                << "  gap violation           : " << gap_violation << '\n'
                << "  pressure violation      : " << pressure_violation << '\n'
                << "  ||p*g||_inf             : " << comp << '\n'
                << "  ||min(p,g)||_inf        : " << natural << '\n'
                << "  rejected configurations : " << rejection_count_ << '\n';
    }
    bool io_ok = true;
    if (write_csv) {
      std::ofstream out("two_blocks_frictionless_rank" + std::to_string(mfem::Mpi::WorldRank()) + ".csv");
      out << "reduced_global_dof,smith_local_pressure_dof,compressive_pressure,smith_signed_pressure,mortar_gap\n";
      out << std::setprecision(17);
      for (int i = 0; i < p.Size(); ++i) {
        out << pressure_offsets_[0] + i << ',' << retained_[i] << ',' << p[i] << ',' << -p[i] << ',' << g[i] << '\n';
      }
      out.close();
      io_ok = bool(out);
    }
    const bool io_failed = any(!io_ok);
    // Explicit raw residual check, independent of HomotopySolver's scaled E.
    return !io_failed && qinf <= tolerance && natural <= tolerance && gap_violation <= tolerance &&
           pressure_violation <= tolerance;
  }

 private:
  std::shared_ptr<smith::Mesh> mesh_;
  std::shared_ptr<SolidForm> solid_;
  std::vector<smith::FieldPtr> fields_;
  CheckedMortar& mortar_;
  Options opts_;
  State shape_;
  smith::TimeInfo time_;
  const std::vector<double> weights_{1.0, 0.0, 0.0, 0.0};
  mfem::Array<int> retained_;
  std::unique_ptr<HYPRE_BigInt[]> full_pressure_offsets_, pressure_offsets_;
  std::unique_ptr<mfem::HypreParMatrix> pressure_R_, pressure_P_;
  mfem::Vector opening_direction_, reference_coverage_;
  bool coverage_ready_ = false;

  // A single trial cache, keyed by actual full displacement on ALL ranks.
  // Invalid trials never become valid cached values. Accepted configurations
  // are rebuilt when revisited even if the solver says new_pt=false.
  mutable bool have_cache_ = false, cache_valid_ = false;
  mutable mfem::Vector cached_u_, gap_, elastic_residual_;
  mutable std::unique_ptr<mfem::HypreParMatrix> gap_jac_, elastic_jac_;
  mutable int rejection_count_ = 0;

  void invalidate() const { have_cache_ = cache_valid_ = false; }

  bool reject(const char* why) const
  {
    cache_valid_ = false;
    ++rejection_count_;
    if (mfem::Mpi::Root() && opts_.print_level > 0) std::cerr << "[contact trial rejected] " << why << '\n';
    return false;
  }

  // This can synchronize ordinary exceptions AFTER an operation returns.
  // It cannot recover an MPI abort or an exception on one rank while other
  // ranks are still inside a collective in Smith/Tribol/MFEM.
  template <typename Function>
  bool stage(const char* name, Function&& fn) const
  {
    bool local_ok = false;
    try {
      local_ok = fn();
    } catch (const std::exception& e) {
      std::cerr << "rank " << mfem::Mpi::WorldRank() << ": " << name << ": " << e.what() << '\n';
    }
    return !any(!local_ok);
  }

  bool geometryValid(const mfem::Vector& u) const
  {
    // With shape=0, F = I + grad_X u. Sample a 3x3x3 tensor grid including
    // corners and faces of each Q1 hex. Also check the tangential area stretch
    // |F e_x cross F e_y| (reference contact faces are horizontal).
    // This is a screening test, not a proof of global mesh injectivity.
    fields_[0]->Set(1.0, u);
    auto& grid = fields_[0]->gridFunction();
    auto& mesh = mesh_->mfemParMesh();
    mfem::DenseMatrix f(dim);
    bool ok = true;
    for (int e = 0; e < mesh.GetNE(); ++e) {
      auto* trans = mesh.GetElementTransformation(e);
      for (double x : {0.0, 0.5, 1.0}) {
        for (double y : {0.0, 0.5, 1.0}) {
          for (double z : {0.0, 0.5, 1.0}) {
            mfem::IntegrationPoint ip;
            ip.Set3(x, y, z);
            trans->SetIntPoint(&ip);
            grid.GetVectorGradient(*trans, f);
            for (int k = 0; k < dim; ++k) f(k, k) += 1.0;
            const double determinant = f.Det();
            const double a = f(1, 0) * f(2, 1) - f(2, 0) * f(1, 1);
            const double b = f(2, 0) * f(0, 1) - f(0, 0) * f(2, 1);
            const double c = f(0, 0) * f(1, 1) - f(1, 0) * f(0, 1);
            const double area = std::sqrt(a * a + b * b + c * c);
            ok &= std::isfinite(determinant) && determinant > opts_.min_det && std::isfinite(area) &&
                  area > opts_.min_area;
          }
        }
      }
    }
    return ok;
  }

  bool prepare(const mfem::Vector& u) const
  {
    // Two ranks can have identical local values while another rank has changed.
    // Never make a cache decision using only a local comparison.
    bool same_u = have_cache_ && u.Size() == cached_u_.Size();
    if (same_u) {
      const auto* current = u.HostRead();
      const auto* cached = cached_u_.HostRead();
      for (int i = 0; i < u.Size(); ++i) {
        if (current[i] != cached[i]) {
          same_u = false;
          break;
        }
      }
    }
    if (!any(!have_cache_ || !same_u)) return cache_valid_;
    have_cache_ = true;
    cache_valid_ = false;
    cached_u_ = u;
    if (any(!finiteLocal(u))) return reject("nonfinite displacement");
    if (!stage("mesh geometry", [&]() { return geometryValid(u); })) {
      return reject("inverted/degenerate volume or tangential geometry");
    }

    // The gap is independent of pressure. Zero the native pressure before
    // the mortar update so a previous check/rejected trial cannot pollute it.
    mfem::Vector zero_p(mortar_.numPressureDofs());
    zero_p = 0.0;
    int update_status = 0;
    if (!stage("Tribol update", [&]() {
          update_status = mortar_.updateChecked(shape_, u, zero_p);
          if (update_status != 0) {
            std::cerr << "rank " << mfem::Mpi::WorldRank() << ": tribol::update returned " << update_status << '\n';
          }
          return update_status == 0;
        }))
      return reject("Tribol reported an update error");

    mfem::Vector raw_gap;
    if (!stage("mortar gap", [&]() {
          auto g = mortar_.interaction().gaps();
          raw_gap = mfem::Vector(g);
          return raw_gap.Size() == mortar_.numPressureDofs() && finiteLocal(raw_gap);
        }))
      return reject("invalid mortar gap");
    std::unique_ptr<mfem::HypreParMatrix> raw_jac;
    if (!stage("mortar Jacobian", [&]() {
          raw_jac = mortar_.gapJacobian();
          return raw_jac && raw_jac->Height() == raw_gap.Size() && raw_jac->Width() == dimufull_ &&
                 finiteLocal(*raw_jac);
        }))
      return reject("missing/nonfinite mortar Jacobian");

    gap_.SetSize(GetDimx());
    pressure_R_->Mult(raw_gap, gap_);
    gap_jac_.reset(mfem::ParMult(pressure_R_.get(), raw_jac.get(), true));
    if (any(!finiteLocal(gap_) || !finiteLocal(*gap_jac_))) return reject("invalid reduced mortar operators");
    if (coverage_ready_ && opts_.min_coverage > 0.0) {
      mfem::Vector coverage(GetDimx());
      gap_jac_->Mult(opening_direction_, coverage);
      bool bad = !finiteLocal(coverage);
      for (int i = 0; i < coverage.Size(); ++i) {
        bad |= coverage[i] < opts_.min_coverage * reference_coverage_[i];
      }
      if (any(bad)) return reject("loss of expected nonmortar coverage (or large normal rotation)");
    }

    // Preflight residual AND elastic tangent at trial configurations. This
    // costs a tangent assembly per distinct u, but avoids accepting a point
    // whose next linearization would fail. Optimize this later if needed.
    if (!stage("elastic residual", [&]() {
          auto value = solid_->residual(time_, &shape_, smith::getConstFieldPointers(fields_));
          elastic_residual_ = mfem::Vector(value);
          return elastic_residual_.Size() == dimufull_ && finiteLocal(elastic_residual_);
        }))
      return reject("nonfinite/failed elastic residual");
    if (!stage("elastic tangent", [&]() {
          elastic_jac_ = solid_->jacobian(time_, &shape_, smith::getConstFieldPointers(fields_), weights_);
          return elastic_jac_ && elastic_jac_->Height() == dimufull_ && elastic_jac_->Width() == dimufull_ &&
                 finiteLocal(*elastic_jac_);
        }))
      return reject("nonfinite/failed elastic tangent");
    cache_valid_ = true;
    return true;
  }
};
}  // namespace

int main(int argc, char** argv)
{
  smith::ApplicationManager application(argc, argv);
  Options opts;
  axom::CLI::App app{"Frictionless unilateral two-block contact"};

  const auto unit_interval = axom::CLI::Range(0.0, 1.0);

  const auto open_unit_interval = axom::CLI::Range(std::nextafter(0.0, 1.0), std::nextafter(1.0, 0.0));

  const auto real_range = axom::CLI::Range(std::numeric_limits<double>::lowest(), std::numeric_limits<double>::max());

  app.add_option("--refinements", opts.refinements, "Serial refinements")->check(axom::CLI::Range(0, 3));

  app.add_option("--displacement", opts.displacement, "Vertical prescribed displacement of upper block")
      ->check(real_range);

  app.add_option("--initial-gap", opts.initial_gap, "Initial vertical separation between the blocks")
      ->check(axom::CLI::NonNegativeNumber);

  app.add_option("--body-force", opts.body_force, "Signed vertical body residual density")->check(real_range);

  app.add_option("--tol", opts.tol, "Homotopy tolerance")->check(axom::CLI::PositiveNumber);

  app.add_option("--max-iter", opts.max_iter, "Maximum nonlinear iterations")->check(axom::CLI::PositiveNumber);

  app.add_option("--print-level", opts.print_level, "Homotopy and rejection logging level")
      ->check(axom::CLI::NonNegativeNumber);

  app.add_option("--theta0", opts.theta0, "Initial continuation parameter")->check(open_unit_interval);

  app.add_option("--min-det", opts.min_det, "Minimum sampled det(I+grad u)")->check(open_unit_interval);

  app.add_option("--min-area", opts.min_area, "Minimum sampled tangential area stretch")->check(open_unit_interval);

  app.add_option("--min-coverage", opts.min_coverage, "Fraction of reference mortar coverage (0 disables)")
      ->check(unit_interval);

  app.add_option("--probe-opening", opts.probe_opening, "Positive opening used in operator test")
      ->check(axom::CLI::PositiveNumber);

  app.add_option("--binning-proximity-scale", opts.binning_proximity_scale,
                 "Tribol coarse-search element length multiplier (0 preserves default)")
      ->check(axom::CLI::NonNegativeNumber);

  app.add_option("--regularized-newton", opts.regularized_newton, "Use regularized Newton instead of full homotopy")
      ->check(unit_interval);

  app.add_option("--check-operators", opts.check_operators, "Check gap derivative and native force")
      ->check(unit_interval);

  app.add_option("--check-rejection", opts.check_rejection, "Test invalid trial and cache recovery")
      ->check(unit_interval);

  app.add_option("--check-only", opts.check_only, "Run both checks and exit without solving")->check(unit_interval);

  app.add_option("--visualize", opts.visualize, "Write initial/final displacement to ParaView")->check(unit_interval);

  app.add_option("--write-csv", opts.write_csv, "Write local gap and pressure data on each MPI rank")
      ->check(unit_interval);

  app.set_help_flag("--help");

  CLI11_PARSE(app, argc, argv);

  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "two_blocks_frictionless_data");
  auto serial_mesh = smith::buildMeshFromFile(SMITH_REPO_DIR "/data/meshes/twohex_for_contact.mesh");

  // Translate the upper block to introduce an initial gap.
  for (int i = 8; i < 16; ++i) {
    serial_mesh.GetVertex(i)[dim - 1] += opts.initial_gap;
  }
  serial_mesh.GetElement(0)->SetAttribute(1);
  serial_mesh.GetElement(1)->SetAttribute(2);
  auto mesh =
      std::make_shared<smith::Mesh>(std::move(serial_mesh), "two_blocks_frictionless_mesh", opts.refinements, 0);

  // Keep state/parameter storage alive for the entire lifetime of the form.
  std::vector<State> states;
  states.reserve(3);
  states.emplace_back(smith::StateManager::newState(DisplacementSpace{}, "displacement", mesh->tag()));
  states.emplace_back(smith::StateManager::newState(DisplacementSpace{}, "velocity", mesh->tag()));
  states.emplace_back(smith::StateManager::newState(DisplacementSpace{}, "acceleration", mesh->tag()));
  for (auto& field : states) field = 0.0;
  std::vector<State> params;
  params.emplace_back(smith::StateManager::newState(DensitySpace{}, "density", mesh->tag()));
  params[0] = 1.0;

  SolidForm::SpacesT spaces = smith::getConstSpacePointers(states, params);

  auto solid = std::make_shared<SolidForm>("solid", mesh, states[0].space(), spaces);
  Material material;
  material.K = 1.0;
  material.G = 0.5;
  solid->addBodyIntegral(mesh->entireBodyName(),
                         [material](auto /*time*/, auto /*X*/, auto u, auto /*v*/, auto a, auto density) {
                           Material::State state;
                           auto stress = material.pkStress(state, smith::get<smith::DERIVATIVE>(u), density);
                           return smith::tuple{smith::get<smith::VALUE>(a) * material.density(density), stress};
                         });
  smith::tensor<double, dim> body{};
  body[dim - 1] = opts.body_force;
  solid->addBodyIntegral(mesh->entireBodyName(), [body](auto /*time*/, auto X, auto... /*fields*/) {
    return smith::tuple{body, 0.0 * smith::get<smith::DERIVATIVE>(X)};
  });

  mfem::Array<int> fixed, driven;
  mfem::Array<int> boundary_marker(states[0].space().GetParMesh()->bdr_attributes.Max());
  boundary_marker = 0;
  boundary_marker[bottom - 1] = 1;
  states[0].space().GetEssentialTrueDofs(boundary_marker, fixed);
  boundary_marker = 0;
  boundary_marker[top - 1] = 1;
  states[0].space().GetEssentialTrueDofs(boundary_marker, driven);
  states[0].setFromFieldFunction([&](smith::tensor<double, dim>) {
    smith::tensor<double, dim> u{};
    u[dim - 1] = opts.displacement;
    return u;
  });
  mfem::Vector u_dc(states[0]);
  // Base class retains only driven boundary values and zeros all others.
  states[0] = 0.0;

  CheckedMortar mortar(mesh->mfemParMesh(), opts.binning_proximity_scale);
  FrictionlessContactProblem problem(mesh, solid, smith::getFieldPointers(states, params), mortar, fixed, driven, u_dc,
                                     opts);
  auto X0 = problem.GetOptimizationVariable();  // [p; free displacement]
  auto Xf = problem.GetOptimizationVariable();
  X0 = 0.0;
  Xf = 0.0;
  X0.SyncToBlocks();
  auto& p0 = X0.GetBlock(0);
  auto& y0 = X0.GetBlock(1);

  if ((opts.check_operators || opts.check_only) && !problem.checkOperators(opts.probe_opening)) {
    if (mfem::Mpi::Root()) std::cerr << "Operator verification FAILED; not starting the solve\n";
    return 2;
  }
  if ((opts.check_rejection || opts.check_only) && !problem.checkRejection(p0, y0)) {
    if (mfem::Mpi::Root()) std::cerr << "Rejection/recovery verification FAILED; not starting the solve\n";
    return 3;
  }
  if (opts.check_only) return 0;

  // The solver requires a valid initial point. A rejected initial point is
  // NOT recoverable by reducing a trial step; report it before solver.Mult.
  mfem::Vector f0(problem.GetDimx()), q0(problem.GetDimy());
  int ef = 0, eq = 0;
  problem.F(p0, y0, f0, ef);
  problem.Q(p0, y0, q0, eq);
  if (ef || eq) {
    if (mfem::Mpi::Root()) {
      std::cerr << "Invalid initial point. Reduce prescribed displacement or improve the initial guess.\n";
    }
    return 4;
  }

  HomotopySolver solver(&problem);
  solver.SetTol(opts.tol);
  solver.SetMaxIter(opts.max_iter);
  solver.SetPrintLevel(opts.print_level);
  if (opts.regularized_newton) {
    solver.EnableRegularizedNewtonMode();
  }
  solver.SetContinuationParameter(opts.theta0);
  solver.SetEarlyTermination(false);
  solver.Mult(X0, Xf);
  const bool converged = !any(!solver.GetConverged());
  if (mfem::Mpi::Root()) std::cout << "HomotopySolver converged: " << converged << '\n';
  // GetBlock is a view into Xf (solver writes through a flat mfem::Vector view).
  // Synchronize the block view after solver.Mult for MFEM memory bookkeeping.
  Xf.SyncToBlocks();
  const bool verified = problem.report(Xf.GetBlock(0), Xf.GetBlock(1), opts.write_csv != 0, 10.0 * opts.tol);
  if (opts.visualize && verified) {
    smith::FiniteElementState pressure(mortar.interaction().pressureSpace(), "contact_pressure");

    const std::vector<const smith::FiniteElementState*> displacement_fields{&states[0]};

    const std::vector<const smith::FiniteElementState*> pressure_fields{&pressure};

    auto displacement_writer =
        smith::createParaviewWriter(mesh->mfemParMesh(), displacement_fields, "two_blocks_displacement");

    auto pressure_writer = smith::createParaviewWriter(pressure.mesh(), pressure_fields, "two_blocks_pressure");

    // Initial solution
    X0.SyncToBlocks();

    states[0].Set(1.0, problem.displacementFromSolution(X0));
    pressure.Set(1.0, problem.fullPressure(X0.GetBlock(0)));

    displacement_writer.write(0, 0.0, displacement_fields);
    pressure_writer.write(0, 0.0, pressure_fields);

    // Final solution
    states[0].Set(1.0, problem.displacementFromSolution(Xf));
    pressure.Set(1.0, problem.fullPressure(Xf.GetBlock(0)));

    displacement_writer.write(1, 1.0, displacement_fields);
    pressure_writer.write(1, 1.0, pressure_fields);
  }

  return converged && verified ? 0 : 1;
}
