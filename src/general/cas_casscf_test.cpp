/*
 *                This source code is part of
 *
 *                          HelFEM
 *                             -
 * Finite element methods for electronic structure calculations on small systems
 *
 * Written by Susi Lehtola, 2018-
 * Copyright (c) 2018- Susi Lehtola
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * See the LICENSE file at the root of this source distribution
 * for the full license text.
 */
// CASSCF on OpenTrustRegion, checked against references that do not
// go through the optimizer.
//
//   1. the Hessian-vector product in parameter space against
//      cas::hess_kappa_kappa on the full antisymmetric matrices, and its
//      symmetry;
//   2. the gradient against a central difference of the CAS energy with the
//      CI re-solved at every point -- the energy the optimizer minimizes;
//   3. CASSCF(2,1) over a frozen 1s is a closed-shell determinant, so it must
//      reach the RHF energy of a separate Roothaan iteration;
//   4. CASSCF(2,2) ends at a minimum of the CI-relaxed energy -- checked on
//      a finite-difference Hessian -- below RHF, and a perturbed restart
//      returns to it;
//   5. the one-index-transformed active Hamiltonian against central
//      differences of active_hamiltonian;
//   6. the coupled (kappa, c) gradient and Hessian against differences of the
//      energy the coupled optimizer minimizes;
//   7. coupled and two-step CASSCF(2,2) reach the same energy from the same
//      start;
//   8. equivalent blocks (the 2p of Be at lmax=1) are found, get identical
//      orbitals and tied rotations, the tied derivatives agree with the
//      energy, and the copies stay identical through the optimization;
//   9. the correlating-function guess: for Be CAS(2,4) from RHF, the
//      empty active orbitals it picks are the 2p shell, and the CASCI
//      energy there is far below that over the lowest canonical virtuals,
//      which are diffuse.

#include "cas_ci.h"
#include "cas_integrals.h"
#include "cas_optimizer.h"
#include "scf_helpers.h"
#include "trustregion_scf.h"
#include "../atomic/cas_engine.h"
#include "../atomic/basis.h"
#include <helfem/PolynomialBasis.h>
#include <helfem/ModelPotential.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

  int nfail = 0;

  void check(const char * what, double got, double ref, double tol) {
    const double diff = std::abs(got - ref);
    const bool ok = diff <= tol;
    if (!ok) nfail++;
    printf("  %-52s %s  got % .12f  ref % .12f  diff %.1e\n", what,
           ok ? "ok  " : "FAIL", got, ref, diff);
    fflush(stdout);
  }

  double dot(const std::vector<double> & a, const std::vector<double> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i];
    return s;
  }

  std::vector<double> direction(size_t n, double seed) {
    std::vector<double> x(n);
    double nrm = 0.0;
    for (size_t i = 0; i < n; i++) {
      x[i] = std::sin(seed + 1.7 * (double) i);
      nrm += x[i] * x[i];
    }
    for (double & v : x) v /= std::sqrt(nrm);
    return x;
  }

} // namespace

int main() {
  using namespace helfem;
  cas::KokkosScope kokkos;

  const int Z = 4, lmax = 0, nnodes = 6, nelem = 3;
  const double Rmax = 20.0, zexp = 2.0;
  const int igrid = 4;
  std::shared_ptr<const polynomial_basis::PolynomialBasis> poly(
      polynomial_basis::make_basis(4, nnodes));
  Eigen::VectorXi lval, mval;
  atomic::basis::angular_basis(lmax, lmax, lval, mval);
  const helfem::Vector bval = atomic::basis::form_grid(
      modelpotential::POINT_NUCLEUS, 0.0, nelem, Rmax, igrid, zexp,
      0, igrid, zexp, Z, 0, 0, 0.0);
  atomic::basis::TwoDBasis basis(Z, modelpotential::POINT_NUCLEUS, 0.0, poly,
                                 false, 5 * poly->nbf(), bval, lval, mval,
                                 0, 0, 0.0);
  basis.compute_tei(true);
  atomic::basis::AtomicCASEngine jk(basis);
  const helfem::Matrix S = basis.overlap();

  Eigen::GeneralizedSelfAdjointEigenSolver<helfem::Matrix> es(jk.hcore(), S);
  const helfem::Matrix Ccore = es.eigenvectors();
  printf("Be lmax=0, Nbf=%i, core-guess orbitals\n", (int) basis.Nbf());

  // RHF by plain Roothaan iteration, sharing nothing with the optimizer.
  helfem::Matrix Chf = Ccore;
  double Ehf = 0.0;
  for (int it = 0; it < 500; it++) {
    double E;
    const helfem::Matrix F = cas::inactive_fock(jk, Chf, 2, E);
    Eigen::GeneralizedSelfAdjointEigenSolver<helfem::Matrix> f(F, S);
    Chf = f.eigenvectors();
    if (std::abs(E - Ehf) < 1e-13) break;
    Ehf = E;
  }
  printf("RHF by Roothaan iteration: %.12f\n", Ehf);

  cas::CASSCFOptions opt;
  // An energy of 15 Eh resolves gradients down to sqrt(eps |E|) ~ 5e-8 and
  // no further: below that a trust-region step cannot be validated.
  opt.otr.conv_tol = 1e-7;

  printf("\n1  Hessian-vector product, CAS(2,2) at the core guess\n");
  {
    cas::CASCI ci(2, 1, 1);
    cas::CASSCF cs(jk, S, ci, Ccore, 1, 2);
    const size_t n = cs.nparam();
    const std::vector<double> x = direction(n, 0.3), y = direction(n, 2.1);
    const std::vector<double> Hx = cs.hessian_vector(x), Hy = cs.hessian_vector(y);
    const std::vector<cas::Rotation> pairs = cas::rotation_pairs(Ccore.cols(), 1, 2, {});
    auto K = [&](const std::vector<double> & v) {
      helfem::Matrix M = helfem::Matrix::Zero(Ccore.cols(), Ccore.cols());
      for (size_t k = 0; k < n; k++) {
        M(pairs[k][0].p, pairs[k][0].q) = v[k];
        M(pairs[k][0].q, pairs[k][0].p) = -v[k];
      }
      return M;
    };
    cas::CASCI ci0(2, 1, 1);
    ci0.set_hamiltonian(cas::active_hamiltonian(jk, Ccore, 1, 2));
    std::vector<double> c;
    ci0.solve_ground(c);
    const cas::RDMs r = ci0.rdms(c, c);
    const double ref = cas::hess_kappa_kappa(jk, Ccore, 1, 2, r.D, r.d, K(y), K(x));
    printf("  %zu parameters\n", n);
    check("y . H x against hess_kappa_kappa", dot(y, Hx), ref, 1e-10 * std::abs(ref));
    check("y . H x = x . H y", dot(y, Hx), dot(x, Hy), 1e-10 * std::abs(ref));

    printf("\n2  gradient against the CI-relaxed energy\n");
    const std::vector<double> g = cs.gradient();
    auto Eat = [&](double t) {
      std::vector<double> v(x);
      for (double & e : v) e *= t;
      return cs.energy(v);
    };
    const double h = 1e-3;
    const double d1 = (Eat(h) - Eat(-h)) / (2 * h);
    const double d2 = (Eat(0.5 * h) - Eat(-0.5 * h)) / h;
    check("x . g (Richardson)", d2 + (d2 - d1) / 3.0, dot(x, g), 1e-9);
  }

  printf("\n3  CASSCF(2,1) is RHF\n");
  {
    cas::CASCI ci(1, 1, 1);
    cas::CASSCF cs(jk, S, ci, Ccore, 1, 1);
    const cas::CASSCFResult res = cs.run(opt);
    check("energy against Roothaan RHF", res.energy, Ehf, 1e-9);
  }

  printf("\n4  CASSCF(2,2): a minimum, and a perturbed restart returns to it\n");
  {
    // Be has more than one CAS(2,2) minimum over s orbitals -- the second
    // active orbital can correlate the 2s or stay a diffuse 3s -- so two
    // unrelated starts need not agree, and here they do not (by 11 mEh,
    // both ends positive definite). The checks are therefore that the
    // endpoint IS a minimum of the energy the optimizer minimizes, and that
    // a perturbation of it comes back.
    cas::CASCI ci(2, 1, 1);
    cas::CASSCF a(jk, S, ci, Ccore, 1, 2);
    const cas::CASSCFResult ra = a.run(opt);
    check("RMS gradient at the end", ra.grad_rms, 0.0, opt.otr.conv_tol);
    check("below RHF", ra.energy < Ehf - 1e-6 ? 1.0 : 0.0, 1.0, 0.0);

    // CI-relaxed Hessian by central differences of the gradient. Each
    // gradient is in its own rotated frame, which differs from the
    // reference one by O(h g) -- nothing at a stationary point.
    const size_t n = a.nparam();
    const std::vector<cas::Rotation> pairs = cas::rotation_pairs(Ccore.cols(), 1, 2, {});
    helfem::Matrix H(n, n);
    const double h = 1e-4;
    for (size_t k = 0; k < n; k++) {
      helfem::Matrix K = helfem::Matrix::Zero(Ccore.cols(), Ccore.cols());
      K(pairs[k][0].p, pairs[k][0].q) = h;
      K(pairs[k][0].q, pairs[k][0].p) = -h;
      cas::CASSCF up(jk, S, ci, a.orbitals() * trscf::expm_skew(K), 1, 2);
      cas::CASSCF dn(jk, S, ci, a.orbitals() * trscf::expm_skew(-K), 1, 2);
      const std::vector<double> gu = up.gradient(), gd = dn.gradient();
      for (size_t l = 0; l < n; l++) H(l, k) = (gu[l] - gd[l]) / (2 * h);
    }
    Eigen::SelfAdjointEigenSolver<helfem::Matrix> eh(0.5 * (H + H.transpose()));
    printf("  lowest CI-relaxed Hessian eigenvalue %.4e\n", eh.eigenvalues()(0));
    check("the endpoint is a minimum", eh.eigenvalues()(0) > 1e-3 ? 1.0 : 0.0, 1.0, 0.0);

    const std::vector<double> x = direction(n, 0.7);
    helfem::Matrix K = helfem::Matrix::Zero(Ccore.cols(), Ccore.cols());
    for (size_t k = 0; k < n; k++) {
      K(pairs[k][0].p, pairs[k][0].q) = 0.05 * x[k];
      K(pairs[k][0].q, pairs[k][0].p) = -0.05 * x[k];
    }
    cas::CASSCF b(jk, S, ci, a.orbitals() * trscf::expm_skew(K), 1, 2);
    const cas::CASSCFResult rb = b.run(opt);
    check("a perturbed restart returns", rb.energy, ra.energy, 1e-9);
  }

  printf("\n5  one-index-transformed Hamiltonian against central differences\n");
  {
    const Eigen::Index nb = Ccore.cols();
    helfem::Matrix K = helfem::Matrix::Zero(nb, nb);
    for (Eigen::Index p = 0; p < nb; p++)
      for (Eigen::Index q = 0; q < p; q++) {
        K(p, q) = std::sin(0.5 + 1.3 * (double) p - 0.7 * (double) q);
        K(q, p) = -K(p, q);
      }
    K /= K.norm();
    const double h = 1e-4;
    const cas::ActiveHamiltonian an = cas::active_hamiltonian_response(jk, Ccore, 1, 3, K);
    const cas::ActiveHamiltonian up = cas::active_hamiltonian(jk, Ccore * trscf::expm_skew(h * K), 1, 3);
    const cas::ActiveHamiltonian dn = cas::active_hamiltonian(jk, Ccore * trscf::expm_skew(-h * K), 1, 3);
    double de = 0.0;
    for (size_t i = 0; i < an.eri.size(); i++)
      de = std::max(de, std::abs((up.eri[i] - dn.eri[i]) / (2 * h) - an.eri[i]));
    check("E_inactive'", an.E_inactive, (up.E_inactive - dn.E_inactive) / (2 * h), 1e-6);
    check("h_eff' (max deviation)",
          ((up.h_eff - dn.h_eff) / (2 * h) - an.h_eff).cwiseAbs().maxCoeff(), 0.0, 1e-6);
    check("eri' (max deviation)", de, 0.0, 1e-6);
  }

  printf("\n6  coupled Hessian against four-point differences of the energy\n");
  {
    cas::CASCI ci(2, 1, 1);
    cas::CASSCF cs(jk, S, ci, Ccore, 1, 2, {}, {}, cas::Coupling::Coupled);
    const size_t n = cs.nparam();
    printf("  %zu rotations, %zu CI coefficients\n", cs.nrot(), n - cs.nrot());
    const std::vector<double> x = direction(n, 0.3), y = direction(n, 2.1);
    const std::vector<double> g = cs.gradient(), Hx = cs.hessian_vector(x),
                              Hy = cs.hessian_vector(y);
    auto Eat = [&](double s1, double s2) {
      std::vector<double> v(n);
      for (size_t i = 0; i < n; i++) v[i] = s1 * x[i] + s2 * y[i];
      return cs.energy(v);
    };
    const double h = 1e-3;
    const double d1 = (Eat(h, 0) - Eat(-h, 0)) / (2 * h);
    const double d2 = (Eat(0.5 * h, 0) - Eat(-0.5 * h, 0)) / h;
    check("x . g (Richardson)", d2 + (d2 - d1) / 3.0, dot(x, g), 1e-9);
    // Four-point differences, Richardson-extrapolated: the h^2 truncation
    // is ~1e-4 here, far above what the formula has to be checked to.
    auto fxy = [&](double e) {
      return (Eat(e, e) - Eat(e, -e) - Eat(-e, e) + Eat(-e, -e)) / (4 * e * e);
    };
    auto fxx = [&](double e) { return (Eat(e, 0) - 2 * Eat(0, 0) + Eat(-e, 0)) / (e * e); };
    const double hh = 2e-3;
    const double rxy = fxy(0.5 * hh) + (fxy(0.5 * hh) - fxy(hh)) / 3.0;
    const double rxx = fxx(0.5 * hh) + (fxx(0.5 * hh) - fxx(hh)) / 3.0;
    check("y . H x (Richardson)", dot(y, Hx), rxy, 1e-7 * std::max(1.0, std::abs(rxy)));
    check("x . H x (Richardson)", dot(x, Hx), rxx, 1e-7 * std::max(1.0, std::abs(rxx)));
    check("y . H x = x . H y", dot(y, Hx), dot(x, Hy), 1e-10 * std::max(1.0, std::abs(rxy)));
  }

  printf("\n7  coupled CASSCF(2,2) against two-step, from common starts\n");
  {
    // Each start lies in the basin of one of the two minima, so both
    // optimizers must agree on it.
    cas::CASCI ci(2, 1, 1);
    cas::CASSCF ref(jk, S, ci, Ccore, 1, 2);
    ref.run(opt);
    const std::vector<cas::Rotation> pairs = cas::rotation_pairs(Ccore.cols(), 1, 2, {});
    const std::vector<double> x = direction(pairs.size(), 0.7);
    helfem::Matrix K = helfem::Matrix::Zero(Ccore.cols(), Ccore.cols());
    for (size_t k = 0; k < pairs.size(); k++) {
      K(pairs[k][0].p, pairs[k][0].q) = 0.05 * x[k];
      K(pairs[k][0].q, pairs[k][0].p) = -0.05 * x[k];
    }
    const helfem::Matrix Cpert = ref.orbitals() * trscf::expm_skew(K);
    for (const helfem::Matrix * C0 : {&Cpert, static_cast<const helfem::Matrix *>(&Chf)}) {
      const char * what = C0 == &Cpert ? "perturbed minimum" : "RHF orbitals";
      cas::CASSCF two(jk, S, ci, *C0, 1, 2);
      const cas::CASSCFResult r2 = two.run(opt);
      cas::CASSCF one(jk, S, ci, *C0, 1, 2, {}, {}, cas::Coupling::Coupled);
      const cas::CASSCFResult r1 = one.run(opt);
      printf("  from the %s: Hessian-vector products coupled %zu, two-step %zu\n",
             what, r1.n_hessian, r2.n_hessian);
      check("  same energy", r1.energy, r2.energy, 1e-9);
    }
  }

  printf("\n8  equivalent orbitals: Be at lmax=1, per-(l,m) blocks, CAS(2,4)\n");
  {
    // The three 2p blocks are equivalent, so canonical_orbitals must find
    // them, give them identical orbitals, and tie their rotations. The
    // tied gradient and Hessian are checked against the energy, and the
    // orbitals must still be copies of one another after a tied step.
    Eigen::VectorXi lval1, mval1;
    atomic::basis::angular_basis(1, 1, lval1, mval1);
    atomic::basis::TwoDBasis basis1(Z, modelpotential::POINT_NUCLEUS, 0.0, poly,
                                    false, 5 * poly->nbf(), bval, lval1, mval1,
                                    0, 0, 0.0);
    basis1.compute_tei(true);
    atomic::basis::AtomicCASEngine jk1(basis1);
    const helfem::Matrix S1 = basis1.overlap();
    const std::vector<std::vector<Eigen::Index>> dsym = basis1.sym_idx(2);
    std::vector<helfem::Matrix> Sinvh;
    for (const auto & idx : dsym) Sinvh.push_back(scf::form_Sinvh(helfem::Matrix(S1(idx, idx)), false));

    helfem::Matrix C;
    helfem::Vector e;
    std::vector<int> label, shell;
    const helfem::Matrix P0 = helfem::Matrix::Zero(S1.rows(), S1.cols());
    cas::canonical_orbitals(jk1, S1, P0, dsym, Sinvh, C, e, label, shell);
    // The lowest five orbitals are 1s, 2s and the 2p shell's three copies,
    // in some order: with P = 0 the operator is hydrogenic, and 2s and 2p
    // are degenerate.
    std::vector<int> copies;
    for (size_t i = 0; i < 5; i++) {
      int nc = 0;
      for (size_t j = 0; j < shell.size(); j++) nc += shell[j] == shell[i];
      copies.push_back(nc);
    }
    std::sort(copies.begin(), copies.end());
    check("1s, 2s and one 2p shell of three copies",
          copies == std::vector<int>{1, 1, 3, 3, 3} ? 1.0 : 0.0, 1.0, 0.0);

    cas::CASCI ci(4, 1, 1);
    cas::CASSCF cs(jk1, S1, ci, C, 1, 4, label, shell, cas::Coupling::Coupled);
    const size_t n = cs.nparam();
    const size_t nuntied = cas::rotation_pairs(C.cols(), 1, 4, label).size();
    printf("  %zu tied rotations (%zu untied), %zu CI coefficients\n",
           cs.nrot(), nuntied, n - cs.nrot());
    const std::vector<double> x = direction(n, 0.9), y = direction(n, 1.4);
    const std::vector<double> g = cs.gradient(), Hx = cs.hessian_vector(x);
    auto Eat = [&](double s1, double s2) {
      std::vector<double> v(n);
      for (size_t i = 0; i < n; i++) v[i] = s1 * x[i] + s2 * y[i];
      return cs.energy(v);
    };
    const double h = 1e-3;
    const double d1 = (Eat(h, 0) - Eat(-h, 0)) / (2 * h);
    const double d2 = (Eat(0.5 * h, 0) - Eat(-0.5 * h, 0)) / h;
    check("x . g (Richardson)", d2 + (d2 - d1) / 3.0, dot(x, g), 1e-9);
    auto fxy = [&](double t) {
      return (Eat(t, t) - Eat(t, -t) - Eat(-t, t) + Eat(-t, -t)) / (4 * t * t);
    };
    const double hh = 2e-3;
    const double rxy = fxy(0.5 * hh) + (fxy(0.5 * hh) - fxy(hh)) / 3.0;
    check("y . H x (Richardson)", dot(y, Hx), rxy, 1e-7 * std::max(1.0, std::abs(rxy)));

    const cas::CASSCFResult r = cs.run(opt);
    // Copies of a shell: identical coefficients on their own blocks.
    double dev = 0.0;
    for (size_t i = 0; i < shell.size(); i++)
      for (size_t j = i + 1; j < shell.size(); j++)
        if (shell[i] == shell[j]) {
          const helfem::Vector ci_ = cs.orbitals().col((Eigen::Index) i)(dsym[(size_t) label[i]]);
          const helfem::Vector cj_ = cs.orbitals().col((Eigen::Index) j)(dsym[(size_t) label[j]]);
          dev = std::max(dev, (ci_ - cj_).cwiseAbs().maxCoeff());
        }
    check("copies stay identical through the optimization", dev, 0.0, 1e-10);
    check("RMS gradient at the end", r.grad_rms, 0.0, opt.otr.conv_tol);
  }

  printf("\n9  correlating-function guess: Be CAS(2,4) from RHF at lmax=1\n");
  {
    Eigen::VectorXi lval1, mval1;
    atomic::basis::angular_basis(1, 1, lval1, mval1);
    atomic::basis::TwoDBasis basis1(Z, modelpotential::POINT_NUCLEUS, 0.0, poly,
                                    false, 5 * poly->nbf(), bval, lval1, mval1,
                                    0, 0, 0.0);
    basis1.compute_tei(true);
    atomic::basis::AtomicCASEngine jk1(basis1);
    const helfem::Matrix S1 = basis1.overlap();
    const std::vector<std::vector<Eigen::Index>> dsym = basis1.sym_idx(2);
    std::vector<helfem::Matrix> Sinvh;
    for (const auto & idx : dsym) Sinvh.push_back(scf::form_Sinvh(helfem::Matrix(S1(idx, idx)), false));

    // RHF 1s2 2s2 by plain Roothaan iteration over the blocks.
    // canonical_orbitals cannot do it: it keeps P's occupied space by design.
    // The first pass, at P = 0, is hydrogenic with 2s and 2p degenerate, so
    // it occupies the s block; after that 2s is below 2p.
    helfem::Matrix P = helfem::Matrix::Zero(S1.rows(), S1.cols());
    double dP = 1.0;
    for (int it = 0; it < 100 && dP > 1e-11; it++) {
      const helfem::Matrix F = jk1.hcore() + cas::closed_shell_veff(jk1, P);
      std::vector<std::pair<double, helfem::Vector>> orb;
      for (size_t k = 0; k < dsym.size(); k++) {
        Eigen::SelfAdjointEigenSolver<helfem::Matrix> es(
            Sinvh[k].transpose() * F(dsym[k], dsym[k]) * Sinvh[k]);
        for (Eigen::Index i = 0; i < es.eigenvalues().size(); i++) {
          helfem::Vector c = helfem::Vector::Zero(S1.rows());
          c(dsym[k]) = Sinvh[k] * es.eigenvectors().col(i);
          // Only the s block (k = 0) on the first pass.
          if (it > 0 || k == 0)
            orb.push_back({es.eigenvalues()(i), c});
        }
      }
      std::stable_sort(orb.begin(), orb.end(),
                       [](const auto & a, const auto & b) { return a.first < b.first; });
      helfem::Matrix Pn = 2.0 * (orb[0].second * orb[0].second.transpose()
                                 + orb[1].second * orb[1].second.transpose());
      dP = (Pn - P).cwiseAbs().maxCoeff();
      P = Pn;
    }
    check("RHF density converged", dP, 0.0, 1e-10);
    helfem::Matrix C;
    helfem::Vector e;
    std::vector<int> label, shell;
    cas::canonical_orbitals(jk1, S1, P, dsym, Sinvh, C, e, label, shell);

    helfem::Matrix Cc = C;
    helfem::Vector ec = e;
    std::vector<int> lc = label, sc = shell;
    std::vector<double> w;
    cas::correlating_virtuals(jk1, S1, P, 1, 4, Cc, ec, lc, sc, w);
    check("occupied orbitals untouched", (Cc.leftCols(2) - C.leftCols(2)).cwiseAbs().maxCoeff(),
          0.0, 0.0);
    check("orbitals still orthonormal",
          (Cc.transpose() * S1 * Cc - helfem::Matrix::Identity(Cc.cols(), Cc.cols()))
              .cwiseAbs().maxCoeff(), 0.0, 1e-10);
    check("the three empty active orbitals are one shell of three copies (2p)",
          (sc[2] == sc[3] && sc[3] == sc[4] && lc[2] != lc[3] && lc[3] != lc[4]
           && lc[2] != lc[4]) ? 1.0 : 0.0, 1.0, 0.0);
    {
      // Beyond the active space the virtuals are canonical again.
      const helfem::Matrix Fv = Cc.rightCols(Cc.cols() - 5).transpose()
                                * (jk1.hcore() + cas::closed_shell_veff(jk1, P))
                                * Cc.rightCols(Cc.cols() - 5);
      helfem::Matrix off = Fv;
      off.diagonal().setZero();
      check("Fock matrix diagonal over the virtuals outside the active space",
            off.cwiseAbs().maxCoeff(), 0.0, 1e-10);
    }
    printf("  leading correlating weight %.4e; lowest canonical virtual energies"
           " %.6f %.6f %.6f\n", w[2], e(2), e(3), e(4));

    cas::CASCI ci(4, 1, 1);
    std::vector<double> c;
    ci.set_hamiltonian(cas::active_hamiltonian(jk1, C, 1, 4));
    const double Ecan = ci.solve_ground(c);
    ci.set_hamiltonian(cas::active_hamiltonian(jk1, Cc, 1, 4));
    const double Ecor = ci.solve_ground(c);
    printf("  CASCI over canonical virtuals % .10f, over correlating functions % .10f\n",
           Ecan, Ecor);
    check("correlating functions lower the CASCI energy by more than 10 mEh",
          Ecan - Ecor > 1e-2 ? 1.0 : 0.0, 1.0, 0.0);
  }

  printf("\n10 state-averaged CASSCF(2,3) over two singlet roots, weights 0.7 and 0.3\n");
  {
    // Unequal weights, so that a gradient taken at the wrong average, or at
    // one root's RDMs, cannot pass.
    const std::vector<double> w = {0.7, 0.3};
    cas::CASCI ci(3, 1, 1);
    cas::CASSCF cs(jk, S, ci, Ccore, 1, 3, {}, {}, cas::Coupling::TwoStep, w);

    // Energy: the weighted sum of two roots of an independent CASCI.
    cas::CASCI ci0(3, 1, 1);
    ci0.set_hamiltonian(cas::active_hamiltonian(jk, Ccore, 1, 3));
    std::vector<std::vector<double>> c;
    const std::vector<double> E = ci0.solve(2, c);
    const size_t n = cs.nparam();
    check("energy is the weighted sum of the CASCI roots",
          cs.energy(std::vector<double>(n, 0.0)), w[0] * E[0] + w[1] * E[1], 1e-10);

    // Gradient: against the state-averaged energy with the CI re-solved.
    const std::vector<double> x = direction(n, 0.4), g = cs.gradient();
    auto Eat = [&](double t) {
      std::vector<double> v(x);
      for (double & e : v) e *= t;
      return cs.energy(v);
    };
    const double h = 1e-3;
    const double d1 = (Eat(h) - Eat(-h)) / (2 * h);
    const double d2 = (Eat(0.5 * h) - Eat(-0.5 * h)) / h;
    check("x . g (Richardson)", d2 + (d2 - d1) / 3.0, dot(x, g), 1e-9);

    // A run converges, and the roots are the singlets they must be.
    const cas::CASSCFResult r = cs.run(opt);
    check("RMS gradient at the end", r.grad_rms, 0.0, opt.otr.conv_tol);
    check("energy is the weighted average of the roots", r.energy,
          w[0] * r.state_energies[0] + w[1] * r.state_energies[1], 1e-12);
    for (size_t k = 0; k < 2; k++)
      check("<S^2> of a singlet root", r.state_spin2[k], 0.0, 1e-10);

    bool threw = false;
    try {
      cas::CASSCF bad(jk, S, ci, Ccore, 1, 3, {}, {}, cas::Coupling::Coupled, w);
    } catch (const std::logic_error &) {
      threw = true;
    }
    check("coupled state averaging is refused", threw ? 1.0 : 0.0, 1.0, 0.0);
  }

  printf("\n11 a parallel B field: Be 1s2 2p+1^2 at M_L = 2, CAS(2,2) over 2p+-1\n");
  {
    // As atomic/main.cpp sets it up: the diamagnetic part of the field in
    // the one-electron operator, per-m blocks, +m and -m tied. The tied
    // derivatives must agree with the energy, and the Hessian be symmetric.
    const double B = 0.5;
    Eigen::VectorXi lval1, mval1;
    atomic::basis::angular_basis(2, 1, lval1, mval1);
    atomic::basis::TwoDBasis basis1(Z, modelpotential::POINT_NUCLEUS, 0.0, poly,
                                    false, 5 * poly->nbf(), bval, lval1, mval1,
                                    0, 0, 0.0);
    basis1.compute_tei(true);
    const helfem::Matrix Vdia = 0.5 * (basis1.Bz_field(B) + basis1.Bz_field(-B));
    atomic::basis::AtomicCASEngine jk1(basis1, basis1.kinetic() + basis1.nuclear() + Vdia);
    const helfem::Matrix S1 = basis1.overlap();
    const std::vector<std::vector<Eigen::Index>> dsym = basis1.sym_idx(1);
    const std::vector<int> bm = basis1.sym_m(1);
    std::vector<helfem::Matrix> Sinvh;
    for (const auto & idx : dsym) Sinvh.push_back(scf::form_Sinvh(helfem::Matrix(S1(idx, idx)), false));

    helfem::Matrix C0;
    helfem::Vector e;
    std::vector<int> label0, shell0;
    const helfem::Matrix P0 = helfem::Matrix::Zero(S1.rows(), S1.cols());
    cas::canonical_orbitals(jk1, S1, P0, dsym, Sinvh, C0, e, label0, shell0);
    // 1s inactive; active the lowest m = +1 orbital and its m = -1 copy,
    // the empty -1 first: the image a tied parameter is represented by.
    Eigen::Index i1s = -1, ip = -1, im = -1;
    for (Eigen::Index i = 0; i < C0.cols(); i++) {
      const int m = bm[(size_t) label0[(size_t) i]];
      if (m == 0 && i1s < 0) i1s = i;
      if (m == 1 && ip < 0) ip = i;
    }
    for (Eigen::Index i = 0; i < C0.cols(); i++)
      if (shell0[(size_t) i] == shell0[(size_t) ip] && bm[(size_t) label0[(size_t) i]] == -1) im = i;
    std::vector<Eigen::Index> order = {i1s, im, ip};
    for (Eigen::Index i = 0; i < C0.cols(); i++)
      if (i != i1s && i != ip && i != im) order.push_back(i);
    helfem::Matrix C(C0.rows(), C0.cols());
    std::vector<int> label, shell;
    for (size_t k = 0; k < order.size(); k++) {
      C.col((Eigen::Index) k) = C0.col(order[k]);
      label.push_back(label0[(size_t) order[k]]);
      shell.push_back(shell0[(size_t) order[k]]);
    }

    cas::CASCI ci(2, 1, 1, {-1, 1}, 2);
    cas::CASSCF cs(jk1, S1, ci, C, 1, 2, label, shell, cas::Coupling::Coupled);
    const size_t n = cs.nparam();
    printf("  %zu tied rotations, %zu CI coefficients\n", cs.nrot(), n - cs.nrot());
    const std::vector<double> x = direction(n, 0.9), y = direction(n, 1.4);
    const std::vector<double> g = cs.gradient(), Hx = cs.hessian_vector(x),
                              Hy = cs.hessian_vector(y);
    auto Eat = [&](double s1, double s2) {
      std::vector<double> v(n);
      for (size_t i = 0; i < n; i++) v[i] = s1 * x[i] + s2 * y[i];
      return cs.energy(v);
    };
    const double h = 1e-3;
    const double d1 = (Eat(h, 0) - Eat(-h, 0)) / (2 * h);
    const double d2 = (Eat(0.5 * h, 0) - Eat(-0.5 * h, 0)) / h;
    check("x . g (Richardson)", d2 + (d2 - d1) / 3.0, dot(x, g), 1e-9);
    auto fxy = [&](double t) {
      return (Eat(t, t) - Eat(t, -t) - Eat(-t, t) + Eat(-t, -t)) / (4 * t * t);
    };
    auto fxx = [&](double t) { return (Eat(t, 0) - 2 * Eat(0, 0) + Eat(-t, 0)) / (t * t); };
    const double hh = 2e-3;
    const double rxy = fxy(0.5 * hh) + (fxy(0.5 * hh) - fxy(hh)) / 3.0;
    const double rxx = fxx(0.5 * hh) + (fxx(0.5 * hh) - fxx(hh)) / 3.0;
    check("y . H x (Richardson)", dot(y, Hx), rxy, 1e-7 * std::max(1.0, std::abs(rxy)));
    check("x . H x (Richardson)", dot(x, Hx), rxx, 1e-7 * std::max(1.0, std::abs(rxx)));
    check("Hessian symmetric: y . H x == x . H y", dot(y, Hx), dot(x, Hy), 1e-10);
    // The preconditioner's diagonal against the true one. It is a Fock-
    // matrix estimate, not exact, but summed over the images it must have
    // the right size: taken from the empty image alone it was the 1e-4
    // floor against a true curvature of up to 1e6, and the optimizer
    // crawled.
    {
      const std::vector<double> hd = cs.hessian_diagonal();
      double lo = 1e300, hi = 0.0;
      for (size_t k = 0; k < cs.nrot(); k++) {
        std::vector<double> ek(n, 0.0);
        ek[k] = 1.0;
        const double Hkk = cs.hessian_vector(ek)[k];
        if (Hkk > 1.0) {
          lo = std::min(lo, hd[k] / Hkk);
          hi = std::max(hi, hd[k] / Hkk);
        }
      }
      printf("  preconditioner diagonal / true diagonal: %.3f .. %.3f\n", lo, hi);
      check("preconditioner diagonal within 3x of the true one", lo > 1.0 / 3.0 && hi < 3.0 ? 1.0 : 0.0, 1.0, 0.0);
    }

    const cas::CASSCFResult r = cs.run(opt);
    check("RMS gradient at the end", r.grad_rms, 0.0, opt.otr.conv_tol);

    // A restart at the minimum: OpenTrustRegion runs its stability check
    // straight away, which is where the driver's near-converged starts got
    // stuck.
    cas::CASCI ci2(2, 1, 1, {-1, 1}, 2);
    cas::CASSCF again(jk1, S1, ci2, cs.orbitals(), 1, 2, label, shell, cas::Coupling::Coupled);
    cas::CASSCFOptions sopt = opt;
    sopt.otr.stability = true;
    bool ok = true;
    try {
      const cas::CASSCFResult r2 = again.run(sopt);
      check("restart at the minimum stays there", r2.energy, r.energy, 1e-10);
    } catch (const std::exception & ex) {
      printf("  restart threw: %s", ex.what());
      ok = false;
    }
    check("restart at the minimum passes the stability check", ok ? 1.0 : 0.0, 1.0, 0.0);
  }

  printf("\n%s\n", nfail ? "CASSCF TEST FAILED" : "CASSCF TEST PASSED");
  return nfail ? 1 : 0;
}
