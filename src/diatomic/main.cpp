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

// Diatomic driver using OpenOrbitalOptimizer. Supports:
//   - Restricted (closed-shell) DFT: one particle type, per-symmetry blocks,
//     max_occupation = 2 per orbital.
//   - Unrestricted DFT: two particle types (alpha, beta) each split into the
//     same symmetry blocks; max_occupation = 1 per orbital.
//
// Symmetry decomposition uses basis.sym_idx(--symmetry) with 0/1/2 for
// none / per-m / per-(m, parity). Per-block Sinvh_k is the symmetric
// orthonormalization of S restricted to that block. Fock builder assembles
// the AO Fock matrix once, then extracts and orthonormalizes per block.
//
// nela/nelb are derived from --Q and --M (spin multiplicity, 2S+1) via
// scf::parse_nela_nelb, matching the bespoke diatomic driver's CLI.
//
// HF (x_func == 0 && c_func == 0) is deferred; picking any HF method throws.

#include "../general/cmdline.h"
#include "../general/atomdb.h"
#include "../general/constants.h"
#include "../general/dftfuncs.h"
#include "../general/elements.h"
#include "../general/scf_helpers.h"
#include "../general/scf_driver_common.h"
#include "../general/trustregion_scf.h"
#include "../general/otr_solver.h"
#include "../general/cas_options.h"
#include "cas_engine.h"
#include "../general/timer.h"
#include "../general/checkpoint.h"
#include "../general/eigen_io.h"

#include "openorbitaloptimizer/scfsolver.hpp"

#include "utils.h"
#include "basis.h"
#include "dftgrid.h"
#include "dftgrid_purem.h"
#include "twodquadrature.h"
#include "../atomic/basis.h"
#include <Eigen/Eigenvalues>
#include <limits>
#include <cfloat>
#include <climits>
#include <sstream>

using namespace helfem;

int main(int argc, char **argv) {
  cmdline::parser parser;

  parser.add<std::string>("Z1", 0, "first nuclear charge", true);
  parser.add<std::string>("Z2", 0, "second nuclear charge", true);
  parser.add<double>("Rbond", 0, "internuclear distance", true);
  parser.add<bool>("angstrom", 0, "input Rbond in angstrom instead of bohr", false, false);
  parser.add<int>("Q", 0, "charge state", false, 0);
  parser.add<int>("M", 0, "spin multiplicity (2S+1); mutually exclusive with nela/nelb", false, 0);
  parser.add<int>("nela", 0, "number of alpha electrons (leave 0 to derive from Q/M)", false, 0);
  parser.add<int>("nelb", 0, "number of beta electrons (leave 0 to derive from Q/M)", false, 0);
  parser.add<std::string>("lmax", 0, "maximum l quantum number (single int if mmax given, else comma list)", true, "");
  parser.add<int>("mmax", 0, "maximum m quantum number", false, -1);
  parser.add<double>("Rmax", 0, "practical infinity in au", false, 40.0);
  parser.add<int>("grid", 0, "type of grid: 1 linear, 2 quadratic, 3 polynomial, 4 exponential", false, 4);
  parser.add<double>("zexp", 0, "parameter in radial grid", false, 1.0);
  parser.add<int>("nelem", 0, "number of elements", true);
  parser.add<int>("nnodes", 0, "number of nodes per element", false, 8);
  parser.add<int>("nquad", 0, "radial quadrature points: DFT grid + auto-convergence seed (no longer sets integral accuracy, which now converges automatically)", false, 0);
  parser.add<std::string>("method", 0, "DFT method to use", false, "lda_x");
  parser.add<int>("ldft", 0, "theta rule for dft quadrature (0 for auto)", false, 0);
  parser.add<int>("mdft", 0, "phi rule for dft quadrature (0 for auto; unused by the pure-m path)", false, 0);
  parser.add<int>("purem", 0, "pure-m XC fast path (analytic phi): -1 auto (on when symmetry>=1), 0 off, 1 force on", false, -1);
  parser.add<double>("dftthr", 0, "density threshold for dft", false, 1e-12);
  parser.add<bool>("current", 0, "evaluate tau-dependent meta-GGAs at the gauge-invariant, current-corrected tau - j_p^2/(2 rho)", false, false);
  parser.add<int>("primbas", 0, "primitive radial basis", false, 5);
  parser.add<int>("finitenuc", 0, "finite nuclear model: 0 point, 1 Gaussian, 2 spherical, 3 hollow, 4 regularized", false, 0);
  parser.add<double>("Rrms1", 0, "nucleus 1 size parameter: rms radius for models 1-3, regularization parameter a for model 4", false, 0.0);
  parser.add<double>("Rrms2", 0, "nucleus 2 size parameter: rms radius for models 1-3, regularization parameter a for model 4", false, 0.0);
  parser.add<int>("restricted", 0, "spin-restricted: 1 restricted, 0 unrestricted, -1 auto from nela/nelb", false, -1);
  parser.add<int>("symmetry", 0, "orbital symmetry: 0 none, 1 per-m, 2 per-(m,parity) (homonuclear only), 3 per-|m| (imposes the +|m|/-|m| degeneracy on the occupations too)", false, 1);
  parser.add<int>("verbosity", 0, "output detail: 0 silent, 1 setup and energies, 5 also per-iteration Fock timings; also passed to the SCF solver", false, 5);
  parser.add<std::string>("x_pars", 0, "file for parameters for exchange functional", false, "");
  parser.add<std::string>("c_pars", 0, "file for parameters for correlation functional", false, "");

  // External static fields (parity with bespoke diatomic driver).
  parser.add<double>("Ez",  0, "electric dipole field",     false, 0.0);
  parser.add<double>("Qzz", 0, "electric quadrupole field", false, 0.0);
  parser.add<double>("Bz",  0, "magnetic dipole field",     false, 0.0);

  // Fock symmetry averaging over m values (parity with bespoke diatomic).

  // Frozen per-block occupations from occs.dat (parity with bespoke
  // diatomic's --readocc, but a bool since OOO's fixed-per-block
  // occupations apply for the whole SCF, not just N Fock builds).
  parser.add<bool>("readocc", 0, "read frozen per-block occupations from occs.dat", false, false);

  // Initial guess model potential (parity with bespoke diatomic). SAP
  // is the default because it typically converges materially faster
  // than the bare core-Hamiltonian guess. Ignored when --load supplies
  // orbitals from a checkpoint.
  parser.add<int>("iguess", 0, "initial guess: 0 core Hamiltonian, 1 GSZ, 2 SAP (tabulated), 3 Thomas-Fermi, 4 SAP (from the tabulated wave function), 5 SAD (tabulated wave functions projected onto the diatomic basis)", false, 2);

  // Load orbital guess from a checkpoint written by an earlier run.
  parser.add<std::string>("load", 0, "load orbital guess from checkpoint file", false, "");
  // Save basis + AO densities + Rhalf/Z1/Z2/electron counts to a
  // checkpoint (for --load and for the diatomic_dline / diatomic_dgrid
  // / diatomic_cpl analysis tools).
  parser.add<std::string>("save", 0, "save results to checkpoint file", false, "");
  // SCF convergence algorithms handed to OOO's state machine: a '+'
  // separated subset of DIIS, ODA, CG and LBFGS. OOO switches between
  // whichever are enabled and collapses gracefully on a subset.
  parser.add<std::string>("scfmethods", 0, "SCF convergence methods: '+' separated subset of DIIS, ODA, CG, LBFGS", false, "DIIS + ODA + CG");
  parser.add<bool>("secondorder", 0, "follow the first-order SCF with second-order trust-region optimization of the orbitals and the fractional occupations", false, false);
  parser.add<int>("preiter", 0, "first-order iterations to run before switching to the second-order optimizer", false, 100);
  parser.add<double>("soconvthr", 0, "RMS gradient the second-order optimizer converges to", false, 1e-8);
  parser.add<int>("somacro", 0, "second-order macroiteration cap", false, 150);
  parser.add<int>("somicro", 0, "second-order microiteration cap", false, 50);
  parser.add<int>("somaxhess", 0, "ceiling on Hessian-vector products per macroiteration; 0 for the default", false, 0);
  parser.add<double>("soredfac", 0, "second-order residual-reduction factor", false, 3e-1);
  parser.add<std::string>("sosolver", 0, "second-order microiteration solver: davidson_ah, davidson_ls, jacobi-davidson_ah, jacobi-davidson_ls or tcg", false, "davidson_ah");
  parser.add<bool>("soprecond", 0, "use the exact occupation-block preconditioner", false, true);
  parser.add<bool>("fractionaloccupations", 0, "optimize fractional occupations in the second-order phase: the block fillings become parameters, and charge moves between degenerate shells; off keeps every orbital full or empty", false, false);
  parser.add<bool>("stabilityanalysis", 0, "run OpenTrustRegion's stability analysis when the second-order phase converges, and follow a negative Hessian eigenvalue if one is found", false, false);
  parser.add<double>("sotest", 0, "instead of optimizing, check the analytic gradient and Hessian against finite differences with this step size", false, 0.0);
  helfem::cas::add_options(parser);

  parser.parse_check(argc, argv);

  // Gates every non-warning printout below; see the option help.
  const int    verbosity = parser.get<int>("verbosity");
  // The shared basis/grid/functional code reports through this flag.
  helfem::set_verbosity(verbosity >= 1);

  const int Z1        = element_Z(parser.get<std::string>("Z1"));
  const int Z2        = element_Z(parser.get<std::string>("Z2"));
        double Rbond  = parser.get<double>("Rbond");
  if (parser.get<bool>("angstrom")) {
    if (verbosity >= 1)
      printf("Converting Rbond from %g angstrom to %g bohr.\n", Rbond, Rbond * ANGSTROMINBOHR);
    Rbond *= ANGSTROMINBOHR;
  }
        int Q         = parser.get<int>("Q");
        int M         = parser.get<int>("M");
        int nela      = parser.get<int>("nela");
        int nelb      = parser.get<int>("nelb");
  const std::string lmax_str = parser.get<std::string>("lmax");
        int mmax      = parser.get<int>("mmax");
  const double Rmax   = parser.get<double>("Rmax");
  const int igrid     = parser.get<int>("grid");
  const double zexp   = parser.get<double>("zexp");
  const int Nelem     = parser.get<int>("nelem");
  const int Nnodes    = parser.get<int>("nnodes");
        int Nquad     = parser.get<int>("nquad");
  const std::string method = parser.get<std::string>("method");
  const int ldft_arg  = parser.get<int>("ldft");
  const int mdft_arg  = parser.get<int>("mdft");
  const int purem_arg = parser.get<int>("purem");
  const double dftthr = parser.get<double>("dftthr");
  const bool current = parser.get<bool>("current");
  const int primbas   = parser.get<int>("primbas");
  const int finitenuc = parser.get<int>("finitenuc");
  const double Rrms1  = parser.get<double>("Rrms1");
  const double Rrms2  = parser.get<double>("Rrms2");
        int restr     = parser.get<int>("restricted");
        int symm      = parser.get<int>("symmetry");
  const std::string xparf = parser.get<std::string>("x_pars");
  const std::string cparf = parser.get<std::string>("c_pars");
  const double Ez     = parser.get<double>("Ez");
  const double Qzz    = parser.get<double>("Qzz");
  const double Bz     = parser.get<double>("Bz");
  const bool   readocc  = parser.get<bool>("readocc");
  const int    iguess       = parser.get<int>("iguess");
  const std::string loadfile = parser.get<std::string>("load");
  const std::string savefile = parser.get<std::string>("save");

  // Derive nela/nelb from Q, M -- same convention as the bespoke diatomic
  // driver. Total nuclear charge is Z1 + Z2.
  bool restricted;
  int Ntot;
  helfem::scf_driver::derive_nela_nelb_restricted(
      nela, nelb, restr, Q, M, Z1 + Z2, restricted, Ntot);

  helfem::Vector x_pars, c_pars;
  if (xparf.size()) x_pars = scf::parse_xc_params(xparf);
  if (cparf.size()) c_pars = scf::parse_xc_params(cparf);

  int x_func, c_func;
  ::parse_xc_func(x_func, c_func, method);
  ::print_info(x_func, c_func);
  if (!is_supported(x_func) || !is_supported(c_func))
    throw std::logic_error("The specified functional is not supported in HelFEM.\n");

  double kfrac, kshort, omega;
  range_separation(x_func, omega, kfrac, kshort);
  const bool have_exx = (kfrac != 0.0 || kshort != 0.0);
  const bool have_xc  = (x_func != 0 || c_func != 0);
  if (have_exx && kshort != 0.0)
    throw std::logic_error("Range-separated hybrids not yet supported in diatomic_ooo (needs omega wiring).\n");

  auto poly = std::shared_ptr<const polynomial_basis::PolynomialBasis>(
      polynomial_basis::make_basis(primbas, Nnodes));
  if (Nquad == 0) Nquad = 5 * poly->nbf();
  else if (Nquad < 2 * poly->nbf())
    throw std::logic_error("Insufficient radial quadrature.\n");

  Eigen::VectorXi lmmax;
  if (mmax >= 0) {
    lmmax = Eigen::VectorXi::Constant(mmax + 1, std::atoi(lmax_str.c_str()));
  } else {
    std::vector<int> lmmaxv;
    std::stringstream ss(lmax_str);
    std::string tok;
    while (std::getline(ss, tok, ','))
      lmmaxv.push_back(std::atoi(tok.c_str()));
    lmmax = Eigen::Map<const Eigen::VectorXi>(lmmaxv.data(),
                                              static_cast<Eigen::Index>(lmmaxv.size()));
    mmax = static_cast<int>(lmmaxv.size()) - 1;
  }

  Eigen::VectorXi lval, mval;
  diatomic::basis::lm_to_l_m(lmmax, lval, mval);

  const double Rhalf = 0.5 * Rbond;
  const double mumax = utils::arcosh(Rmax / Rhalf);
  const helfem::Vector bval = atomic::basis::normal_grid(Nelem, mumax, igrid, zexp);

  // Homonuclear g/u symmetry is not a valid decomposition for a
  // heteronuclear molecule -- sym_idx(2) still splits by (m, l%2)
  // but the SCF then sees an artificially restricted trial space and
  // converges to a WRONG energy (silent in the bespoke driver too
  // until relaxation to symm=1). Match the bespoke driver's warn +
  // relax.
  if (symm == 2 && Z1 != Z2) {
    printf("Warning - asked for homonuclear symmetry for heteronuclear molecule. Relaxing to symmetry=1.\n");
    symm = 1;
  }
  // symm=2 (per-(m, parity)) also breaks in the presence of an external
  // electric or magnetic field along z -- the field mixes parity or m
  // sectors. Match the bespoke diatomic driver's relaxation to symm=1.
  if (symm == 2 && (Ez != 0.0 || Qzz != 0.0)) {
    printf("Warning - asked for full orbital symmetry in presence of electric field. Relaxing restriction.\n");
    symm = 1;
  }
  if (symm == 2 && Bz != 0.0) {
    printf("Warning - asked for full orbital symmetry in presence of magnetic field. Relaxing restriction.\n");
    symm = 1;
  }

  diatomic::basis::TwoDBasis basis(Z1, Z2, Rhalf, poly, Nquad, bval, lval, mval);
  const size_t Nbf = basis.Nbf();
  if (verbosity >= 1)
    printf("Basis set: %i angular shells x %i radial = %i basis functions\n",
          (int) basis.Nang(), (int) basis.Nrad(), (int) Nbf);
  if (verbosity >= 1)
    printf("Mode: %s, symmetry=%d, nela=%d nelb=%d\n",
          restricted ? "restricted" : "unrestricted", symm, nela, nelb);

  // Diatomic chemistry-layer methods now return Eigen (helfem::Matrix).
  const helfem::Matrix S    = basis.overlap();
  const helfem::Matrix T    = basis.kinetic();
  // Nuclear attraction. Point nuclei use the exact analytic
  // prolate-spheroidal matrix; a finite nuclear model is evaluated on
  // the two-dimensional quadrature grid (same path the SAP guess uses),
  // one modelpotential::ModelPotential per nucleus. finitenuc indexes
  // modelpotential::nuclear_model_t directly (0 == point), matching the
  // atomic driver's convention.
  helfem::Matrix Vnuc;
  if (finitenuc == 0) {
    Vnuc = basis.nuclear();
  } else {
    modelpotential::ModelPotential *pot1 =
        modelpotential::nuclear_model((modelpotential::nuclear_model_t) finitenuc, Z1, Rrms1);
    modelpotential::ModelPotential *pot2 =
        modelpotential::nuclear_model((modelpotential::nuclear_model_t) finitenuc, Z2, Rrms2);
    const int lquad = 4 * lmmax.maxCoeff() + 12;
    helfem::diatomic::twodquad::TwoDGrid qgrid(&basis, lquad);
    Vnuc = qgrid.model_potential(pot1, pot2);
    delete pot1;
    delete pot2;
    if (verbosity >= 1)
      printf("Using finite nuclear model %d (Rrms1=%g, Rrms2=%g)\n", finitenuc, Rrms1, Rrms2);
  }

  // External static-field one-electron matrices. Diatomic has two
  // nuclei at (0, 0, +/- Rhalf); nuclear dipole/quadrupole moments are
  // non-zero and add a constant scalar Enucfield to the total energy.
  //   nucdip  = (Z2 - Z1) * Rhalf       (points along +z from Z1->Z2)
  //   nucquad = (Z1 + Z2) * Rhalf^2
  //   Enucfield = -Ez * nucdip - Qzz * nucquad / 3
  // Vel/Vmag are the electron-side matrix contributions folded into H0.
  const helfem::Matrix dip  = basis.dipole_z();
  const helfem::Matrix quad = basis.quadrupole_zz();
  const helfem::Matrix Vel  = Ez * dip + Qzz * quad / 3.0;
  const helfem::Matrix Vmag = basis.Bz_field(Bz);
  const double nucdip  = (Z2 - Z1) * Rhalf;
  const double nucquad = (Z1 + Z2) * Rhalf * Rhalf;
  const double Enucfield = -Ez * nucdip - Qzz * nucquad / 3.0;
  const bool have_efield = (Ez != 0.0 || Qzz != 0.0);
  const bool have_bfield = (Bz != 0.0);


  // Symmetry decomposition.
  std::vector<std::vector<Eigen::Index>> dsym;
  if (symm == 0) {
    std::vector<Eigen::Index> all(Nbf);
    for (size_t i = 0; i < Nbf; ++i) all[i] = static_cast<Eigen::Index>(i);
    dsym.push_back(all);
  } else {
    dsym = basis.sym_idx(symm);
  }
  const size_t nsym = dsym.size();
  // Under --symmetry=3 each |m|>0 block also carries its -|m| partner:
  // same radial problem, so it is mirrored rather than solved twice.
  const std::vector<std::vector<Eigen::Index>> dmirror =
      basis.sym_mirror_idx(symm);
  std::vector<int> block_degeneracy(nsym, 1);
  for (size_t k = 0; k < nsym; ++k)
    if (!dmirror[k].empty()) block_degeneracy[k] = 2;

  // Per-block Sinvh_k.
  const std::vector<helfem::Matrix> Sinvh =
      helfem::scf_driver::build_per_block_Sinvh(S, dsym);

  const int lang = ldft_arg > 0 ? ldft_arg : 4 * lval.maxCoeff() + 12;
  const int mang = mdft_arg > 0 ? mdft_arg : 4 * mmax + 12;

  // Pure-m fast path. With --symmetry >= 1 the orbitals cannot mix m, so every
  // orbital is a pure-m function and |e^{i m phi}| = 1 makes the density
  // phi-independent. The phi integral of a matrix element is then analytic,
  // 2 pi delta(m_i, m_j): V_xc is m-block diagonal and each block carries a
  // factor 2 pi. The XC quadrature therefore runs over the (mu, nu) plane
  // only, in REAL arithmetic, with no phi grid at all. The m-mixing case
  // (--symmetry=0) keeps the general 3D complex grid.
  const bool purem_xc = (purem_arg < 0) ? (symm >= 1) : (purem_arg != 0);
  if (purem_xc && symm < 1)
    throw std::logic_error("The pure-m XC path requires --symmetry >= 1: with symmetry=0 the orbitals may mix m and the density is no longer phi-independent.\n");
  auto grid   = helfem::diatomic::dftgrid::DFTGrid(&basis, lang, mang);
  auto pmgrid = helfem::diatomic::dftgrid_purem::PureMDFTGrid(&basis, lang);
  grid.set_current(current);
  pmgrid.set_current(current);
  // --symmetry=3 makes every density +-m symmetric by construction, so
  // exchange() may build only the m >= 0 output blocks and mirror.
  basis.set_absm_symmetric(symm == 3);
  const int casact = parser.get<int>("casact");
  // A CAS wave function needs exchange whatever the SCF functional is.
  basis.compute_tei(have_exx || casact > 0);

  const double Enucr = Z1 * Z2 / Rbond;

  using OOO_Real = double;
  const size_t nparttype = restricted ? 1 : 2;
  OpenOrbitalOptimizer::IndexVector number_of_blocks_per_particle_type;
  Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1> maximum_occupation;
  Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1> number_of_particles;
  std::vector<std::string> block_descriptions;
  helfem::scf_driver::build_ooo_block_metadata<OOO_Real>(
      nsym, nparttype, restricted, Ntot, nela, nelb,
      basis.sym_labels(symm), block_degeneracy,
      number_of_blocks_per_particle_type, maximum_occupation,
      number_of_particles, block_descriptions);

  // Accumulate a per-block density into the full-Nbf density matrix
  // P_full through the block's basis-function scatter index dsym[k].
  auto accumulate_density = [&](helfem::Matrix & P_full, size_t k,
                                 const helfem::Matrix & orb_e,
                                 const helfem::Vector & occ_e) {
    helfem::scf_driver::accumulate_density_block<OOO_Real>(
        P_full, dsym, k, Sinvh, orb_e, occ_e, &dmirror[k]);
  };

  auto orthonormalize_block =
      [&](OpenOrbitalOptimizer::FockMatrix<OOO_Real> & fock, size_t b,
          const helfem::Matrix & F_full, size_t k) {
    helfem::scf_driver::orthonormalize_fock_block<OOO_Real>(
        fock, b, dsym, k, Sinvh, F_full);
  };

  // Per-component wall clock for the Fock build, plus the time spent
  // outside it in the SCF solver. See helfem::scf_driver::FockTimer.
  helfem::scf_driver::FockTimer ftimer;

  // Diatomic exchange kernel: pure Coulomb K (no RS split yet). Hoisted
  // out of the Fock build so the response shares it -- exchange is linear
  // in the density, so the response of K is the same contraction applied
  // to the perturbation, and the two must not drift apart.
  auto exchange_kernel = [&](const helfem::Matrix & Pin) {
    return helfem::Matrix(kfrac * basis.exchange(Pin));
  };

  // Per-block FEM densities of an OpenOrbitalOptimizer solution: block k
  // is the density restricted to that symmetry block's basis-function
  // subset dsym[k]. A mirrored +m / -m block stands for two degenerate
  // spatial orbitals, so its occupation is shared equally between them --
  // the same convention accumulate_density_block uses.
  auto blocked_density = [&](const OpenOrbitalOptimizer::DensityMatrix<OOO_Real, OOO_Real> & dm) {
    const auto & orbitals    = dm.first;
    const auto & occupations = dm.second;
    helfem::Cube P(nsym * nparttype);
    for (size_t b = 0; b < nsym * nparttype; ++b) {
      const size_t k = b % nsym;
      const helfem::Matrix C_k = Sinvh[k] * orbitals[b];
      // Full occupation here: the halving a mirrored block needs belongs
      // in scatter_block, which is the one point BOTH this path and the
      // trust-region optimizer's own density build go through.
      P[b] = C_k * occupations[b].asDiagonal() * C_k.transpose();
    }
    return P;
  };

  // Scatter one block density back into the full basis, into both index
  // sets when the block is mirrored.
  auto scatter_block = [&](helfem::Matrix & dest, const helfem::Cube & blocks, size_t b) {
    const size_t k = b % nsym;
    const std::vector<Eigen::Index> & idx = dsym[k];
    if (idx.empty()) return;
    // A mirrored block stands for two degenerate spatial orbitals (+m and
    // -m), and its maximum occupation counts both, so its density is
    // shared equally between them -- the cylindrically averaged density,
    // and the same convention accumulate_density_block uses.
    //
    // This MUST live here rather than in blocked_density: the
    // trust-region optimizer builds its own densities from the same
    // per-block occupations and never goes through blocked_density, so a
    // halving applied there would leave the optimizer double-counting
    // every mirrored block.
    if (dmirror[k].empty()) {
      dest(idx, idx) += blocks[b];
    } else {
      dest(idx, idx) += 0.5 * blocks[b];
      dest(dmirror[k], dmirror[k]) += 0.5 * blocks[b];
    }
  };

  // Energy and per-block AO Fock matrices from the per-block FEM
  // densities. The whole energy expression, lifted out of the
  // OpenOrbitalOptimizer builder below so the second-order optimizer --
  // which works from densities rather than orbitals and occupations --
  // shares it instead of restating it.
  auto fock_fem = [&](const helfem::Cube & P_blocks, helfem::Cube & F_blocks,
                      bool report) -> double {
    if (P_blocks.size() != nsym * nparttype)
      throw std::logic_error("Density has an unexpected number of blocks.\n");
    helfem::scf_driver::FockTimer::Components tcomps;

    helfem::Matrix P = helfem::Matrix::Zero(Nbf, Nbf);
    helfem::Matrix Pa, Pb;
    double Exc = 0.0;
    double nelnum = 0.0, ekin_grid = 0.0;
    helfem::Matrix XCa, XCb;

    Timer tcomp;
    if (restricted) {
      for (size_t k = 0; k < nsym; ++k) scatter_block(P, P_blocks, k);
      tcomps.density += tcomp.get();
      if (have_xc) {
        tcomp.set();
        if (purem_xc)
          pmgrid.eval_Fxc(x_func, x_pars, c_func, c_pars, P, XCa,
                           Exc, nelnum, ekin_grid, dftthr);
        else
          grid.eval_Fxc(x_func, x_pars, c_func, c_pars, P, XCa,
                         Exc, nelnum, ekin_grid, dftthr);
        tcomps.xc += tcomp.get();
      }
      if (have_exx) Pa = 0.5 * P;
    } else {
      Pa = helfem::Matrix::Zero(Nbf, Nbf);
      Pb = helfem::Matrix::Zero(Nbf, Nbf);
      for (size_t k = 0; k < nsym; ++k) {
        scatter_block(Pa, P_blocks, k);
        scatter_block(Pb, P_blocks, nsym + k);
      }
      P = Pa + Pb;
      tcomps.density += tcomp.get();
      if (have_xc) {
        tcomp.set();
        if (purem_xc)
          pmgrid.eval_Fxc(x_func, x_pars, c_func, c_pars, Pa, Pb,
                           XCa, XCb, Exc, nelnum, ekin_grid, nelb > 0, dftthr);
        else
          grid.eval_Fxc(x_func, x_pars, c_func, c_pars, Pa, Pb,
                         XCa, XCb, Exc, nelnum, ekin_grid, nelb > 0, dftthr);
        tcomps.xc += tcomp.get();
      }
    }

    const double Ekin = (P * T).trace();
    const double Enuc = (P * Vnuc).trace();
    // External-field trace contributions. Vel/Vmag are zero when their
    // coupling is off; Enucfield is a scalar independent of the density.
    const double Eefield = have_efield ? (P * Vel).trace() + Enucfield : 0.0;
    const double Emfield = have_bfield
        ? (P * Vmag).trace() - 0.5 * Bz * (nela - nelb) : 0.0;

    tcomp.set();
    const helfem::Matrix J = basis.coulomb(P);
    const double Ecoul = 0.5 * (P * J).trace();
    tcomps.coulomb += tcomp.get();

    helfem::Matrix Ka, Kb;
    double Exx = 0.0;
    tcomp.set();
    helfem::scf_driver::assemble_hf_exchange(
        Ka, Kb, Exx, Pa, Pb, restricted, have_exx, exchange_kernel);
    tcomps.exchange += tcomp.get();

    const double Etot = Ekin + Enuc + Eefield + Emfield
                       + Ecoul + Exc + Exx + Enucr;
    if (report && verbosity >= 1) {
      printf("kinetic %.10f nuclear %.10f Enucr %.10f Coulomb %.10f XC %.10f Exx %.10f",
              Ekin, Enuc, Enucr, Ecoul, Exc, Exx);
      if (have_efield) printf(" Eefield %.10f", Eefield);
      if (have_bfield) printf(" Emfield %.10f", Emfield);
      printf("  total %.10f  (nel err %.3e)\n",
              Etot, nelnum - static_cast<double>(Ntot));
    }
    tcomps.total = ftimer.build_elapsed();
    ftimer.add_build(tcomps);
    // Timings roughly double the per-iteration volume, so they sit one
    // rung above the energies rather than alongside them.
    if (report && verbosity >= 5) ftimer.print_build(have_xc, have_exx);
    fflush(stdout);

    // Fock assembly. Restricted: one AO Fock matrix. Unrestricted:
    // separate alpha/beta AO Fock matrices.
    // Pre-assembled 1-electron core. Vel/Vmag are zero matrices when
    // their coupling is off so this matches T + Vnuc + J exactly in the
    // no-field case.
    const helfem::Matrix H1 = T + Vnuc + Vel + Vmag;
    helfem::Matrix Fa_ao = H1 + J;
    if (have_xc)  Fa_ao += XCa;
    if (have_exx) Fa_ao += Ka;
    helfem::Matrix Fb_ao;
    if (!restricted) {
      Fb_ao = H1 + J;
      if (have_xc)  Fb_ao += XCb;
      if (have_exx) Fb_ao += Kb;
      // Spin-Zeeman: alpha <- -Bz/2 * S, beta <- +Bz/2 * S.
      if (have_bfield) {
        Fa_ao -= 0.5 * Bz * S;
        Fb_ao += 0.5 * Bz * S;
      }
    }

    // Gather each block's own sub-block. A mirrored block's two index
    // sets are related by symmetry and carry the same Fock sub-block, so
    // taking one of them is right: the density scatter above put half the
    // block's density into each, which makes dE/dP_block exactly this.
    F_blocks.assign(nsym * nparttype, helfem::Matrix());
    for (size_t b = 0; b < nsym * nparttype; ++b) {
      const std::vector<Eigen::Index> & idx = dsym[b % nsym];
      const helfem::Matrix & F_ao = (b < nsym) ? Fa_ao : Fb_ao;
      F_blocks[b] = idx.empty() ? helfem::Matrix()
                                : helfem::Matrix(F_ao(idx, idx));
    }
    return Etot;
  };

  // The same build in the form OpenOrbitalOptimizer wants.
  OpenOrbitalOptimizer::FockBuilder<OOO_Real, OOO_Real> fock_builder =
      [&](const OpenOrbitalOptimizer::DensityMatrix<OOO_Real, OOO_Real> & dm) {
    ftimer.enter();
    helfem::Cube F_blocks;
    const double Etot = fock_fem(blocked_density(dm), F_blocks, true);
    OpenOrbitalOptimizer::FockMatrix<OOO_Real> fock(nsym * nparttype);
    for (size_t b = 0; b < nsym * nparttype; ++b) {
      const size_t k = b % nsym;
      fock[b] = F_blocks[b].size()
                    ? helfem::Matrix(Sinvh[k].transpose() * F_blocks[b] * Sinvh[k])
                    : helfem::Matrix();
    }
    ftimer.leave();
    return std::make_pair(Etot, fock);
  };

  // Linear response of those Fock matrices to a batch of density
  // perturbations. The one-electron terms are density-independent and
  // drop out; Coulomb and exchange are linear so their response is the
  // same contraction applied to the perturbation; the XC half goes
  // through the grid's response kernel.
  auto response_fem = [&](const helfem::Cube & P_blocks,
                          const std::vector<helfem::Cube> & dP_blocks,
                          std::vector<helfem::Cube> & dF_blocks) {
    const size_t nt = dP_blocks.size();
    dF_blocks.assign(nt, helfem::Cube());
    if (!nt) return;

    helfem::Matrix P = helfem::Matrix::Zero(Nbf, Nbf), Pa, Pb;
    if (restricted) {
      for (size_t k = 0; k < nsym; ++k) scatter_block(P, P_blocks, k);
      Pa = 0.5 * P;
    } else {
      Pa = helfem::Matrix::Zero(Nbf, Nbf);
      Pb = helfem::Matrix::Zero(Nbf, Nbf);
      for (size_t k = 0; k < nsym; ++k) {
        scatter_block(Pa, P_blocks, k);
        scatter_block(Pb, P_blocks, nsym + k);
      }
      P = Pa + Pb;
    }

    std::vector<helfem::Matrix> dP(nt), dPa(nt), dPb(nt);
    for (size_t it = 0; it < nt; ++it) {
      dP[it] = helfem::Matrix::Zero(Nbf, Nbf);
      if (restricted) {
        for (size_t k = 0; k < nsym; ++k) scatter_block(dP[it], dP_blocks[it], k);
        dPa[it] = 0.5 * dP[it];
      } else {
        dPa[it] = helfem::Matrix::Zero(Nbf, Nbf);
        dPb[it] = helfem::Matrix::Zero(Nbf, Nbf);
        for (size_t k = 0; k < nsym; ++k) {
          scatter_block(dPa[it], dP_blocks[it], k);
          scatter_block(dPb[it], dP_blocks[it], nsym + k);
        }
        dP[it] = dPa[it] + dPb[it];
      }
    }

    std::vector<helfem::Matrix> dXCa, dXCb;
    if (have_xc) {
      // The same grid the energy used: purem_xc picks the analytic-phi
      // fast path, which is what --symmetry >= 1 runs by default.
      if (restricted) {
        if (purem_xc)
          pmgrid.eval_Fxc_response(x_func, x_pars, c_func, c_pars, P, dP, dXCa, dftthr);
        else
          grid.eval_Fxc_response(x_func, x_pars, c_func, c_pars, P, dP, dXCa, dftthr);
      } else {
        if (purem_xc)
          pmgrid.eval_Fxc_response(x_func, x_pars, c_func, c_pars, Pa, Pb,
                                    dPa, dPb, dXCa, dXCb, dftthr);
        else
          grid.eval_Fxc_response(x_func, x_pars, c_func, c_pars, Pa, Pb,
                                  dPa, dPb, dXCa, dXCb, dftthr);
      }
    }

    for (size_t it = 0; it < nt; ++it) {
      const helfem::Matrix dJ = basis.coulomb(dP[it]);
      helfem::Matrix dKa, dKb;
      if (have_exx) {
        dKa = exchange_kernel(dPa[it]);
        if (!restricted) dKb = exchange_kernel(dPb[it]);
      }
      helfem::Matrix dFa = dJ, dFb;
      if (have_xc)  dFa += dXCa[it];
      if (have_exx) dFa += dKa;
      if (!restricted) {
        dFb = dJ;
        if (have_xc)  dFb += dXCb[it];
        if (have_exx) dFb += dKb;
      }
      dF_blocks[it].assign(nsym * nparttype, helfem::Matrix());
      for (size_t b = 0; b < nsym * nparttype; ++b) {
        const std::vector<Eigen::Index> & idx = dsym[b % nsym];
        const helfem::Matrix & dF = (b < nsym) ? dFa : dFb;
        dF_blocks[it][b] = idx.empty() ? helfem::Matrix()
                                       : helfem::Matrix(dF(idx, idx));
      }
    }
  };

  // Initial-guess Hamiltonian per block per particle type. Fold in the
  // external-field 1e matrices so the very first Fock reflects the
  // perturbing potential. iguess selects the electron-nuclear channel:
  //   0 core Hamiltonian: bare Vnuc
  //   1..3 model potential (GSZ / SAP / Thomas-Fermi) on each centre
  //     instead of Vnuc. Matches the bespoke-diatomic guess menu; SAP
  //     is the default because it typically converges materially
  //     faster than core-H.
  helfem::Matrix Vguess;
  if (iguess == 5) {
    // SAD: superpose the tabulated ATOMIC DENSITIES, obtained by
    // projecting the database's orbitals onto this basis, and use the
    // mean field they generate. The SAP options above approximate that
    // mean field by a fitted local potential; here it is built from the
    // density itself, so no fit is involved.
    if (verbosity >= 1)
      printf("Guess orbitals from the tabulated atomic wave functions, "
             "projected onto the diatomic basis\n");
    const int lquad = 4 * lmmax.maxCoeff() + 12;
    helfem::diatomic::twodquad::TwoDGrid qgrid(&basis, lquad);
    // Whole-basis orthonormalization: the guess density is assembled in
    // the AO basis and only afterwards split into symmetry blocks.
    const helfem::Matrix Sinvh_full = basis.Sinvh(false, 0);
    const Eigen::VectorXi basis_m = basis.mval();
    const int mlo = basis_m.minCoeff(), mhi = basis_m.maxCoeff();

    helfem::Matrix Psad = helfem::Matrix::Zero(Nbf, Nbf);
    auto add_centre = [&](int Z, helfem::diatomic::twodquad::probe_t probe) {
      if (Z <= 0)
        return;   // a dummy centre carries no electrons
      for (int l = 0; l <= helfem::atomdb::lmax(); l++) {
        const int norb = helfem::atomdb::norb(Z, l);
        if (norb <= 0)
          continue;
        const helfem::Vector occ = helfem::atomdb::occupations(Z, l);
        for (int m = -l; m <= l; m++) {
          if (m < mlo || m > mhi)
            continue;   // this m is not in the basis at all
          const helfem::Matrix proj = qgrid.atomdb_projection(Z, l, m, probe);
          // proj holds <psi_a|chi_i>, so the AO coefficients are
          // C = S^-1 proj^T, which Sinvh gives as Sinvh (proj Sinvh)^T.
          const helfem::Matrix C = Sinvh_full * (proj * Sinvh_full).transpose();
          for (int a = 0; a < norb; a++) {
            // The stored occupation is summed over the 2l+1 components,
            // and the atom is spherical, so each m carries its share.
            const double w = occ(a) / (2.0 * l + 1.0);
            if (w <= 0.0)
              continue;
            Psad += w * (C.col(a) * C.col(a).transpose());
          }
        }
      }
    };
    add_centre(Z1, helfem::diatomic::twodquad::PROBE_LEFT);
    add_centre(Z2, helfem::diatomic::twodquad::PROBE_RIGHT);

    // The mean field of that density, in the same channels the SCF uses.
    Vguess = Vnuc + basis.coulomb(Psad);
    if (have_xc) {
      helfem::Matrix XCg;
      double Excg = 0.0, nelg = 0.0, eking = 0.0;
      if (purem_xc)
        pmgrid.eval_Fxc(x_func, x_pars, c_func, c_pars, Psad, XCg,
                        Excg, nelg, eking, dftthr);
      else
        grid.eval_Fxc(x_func, x_pars, c_func, c_pars, Psad, XCg,
                      Excg, nelg, eking, dftthr);
      Vguess += XCg;
      if (verbosity >= 1)
        printf("SAD guess density carries %.6f electrons (nuclear total %i)\n",
               nelg, Z1 + Z2);
    }
    if (have_exx)
      Vguess += kfrac * basis.exchange(0.5 * Psad);
  } else if (iguess == 0) {
    if (verbosity >= 1)
      printf("Guess orbitals from core Hamiltonian\n");
    Vguess = Vnuc;
  } else {
    modelpotential::ModelPotential *p1 = nullptr, *p2 = nullptr;
    switch (iguess) {
    case 1:
      if (verbosity >= 1)
        printf("Guess orbitals from GSZ screened nuclei\n");
      p1 = new modelpotential::GSZAtom(Z1);
      p2 = new modelpotential::GSZAtom(Z2);
      break;
    case 2:
      if (verbosity >= 1)
        printf("Guess orbitals from SAP screened nuclei\n");
      p1 = new modelpotential::SAPAtom(Z1);
      p2 = new modelpotential::SAPAtom(Z2);
      break;
    case 3:
      if (verbosity >= 1)
        printf("Guess orbitals from Thomas-Fermi screened nuclei\n");
      p1 = new modelpotential::TFAtom(Z1);
      p2 = new modelpotential::TFAtom(Z2);
      break;
    case 4:
      if (verbosity >= 1)
        printf("Guess orbitals from SAP screened nuclei, evaluated from the tabulated wave functions\n");
      p1 = new modelpotential::SAPFEAtom(Z1);
      p2 = new modelpotential::SAPFEAtom(Z2);
      break;
    default:
      throw std::logic_error("Unsupported iguess value (expected 0..5).\n");
    }
    const int lquad = 4 * lmmax.maxCoeff() + 12;
    helfem::diatomic::twodquad::TwoDGrid qgrid(&basis, lquad);
    Vguess = qgrid.model_potential(p1, p2);
    delete p1;
    delete p2;
  }
  const helfem::Matrix H0 = T + Vguess + Vel + Vmag;
  const OpenOrbitalOptimizer::FockMatrix<OOO_Real> CoreH =
      helfem::scf_driver::build_coreH_from_H0<OOO_Real>(
          H0, S, dsym, Sinvh, nparttype, have_bfield, Bz);

  OpenOrbitalOptimizer::SCFSolver<OOO_Real, OOO_Real> scfsolver(
      number_of_blocks_per_particle_type, maximum_occupation,
      number_of_particles, fock_builder, block_descriptions);
  // Before any Fock evaluation: initialize_with_fock builds one,
  // and it would otherwise report at the default level.
  scfsolver.set("verbosity", verbosity);

  // --readocc: parse occs.dat and hand OOO a fixed per-block particle
  // count. Bespoke diatomic reads (nocca, noccb, m) rows for both
  // hetero- and homonuclear cases (symm=0/1), and adds a fourth
  // `parity in {+1,-1}` column when symm=2 (homonuclear g/u split).
  //
  // Same bool-vs-int semantic difference as atomic_ooo: OOO's frozen
  // per-block particles cannot be released mid-SCF, so we freeze for
  // the entire run instead of the first N Fock builds only.
  if (readocc) {
    if (symm == 0)
      throw std::logic_error("--readocc requires --symmetry>=1 (need per-block index).");
    const Eigen::MatrixXi occs = helfem::io::read_raw_ascii_imat("occs.dat");
    if (Z1 != Z2 && occs.cols() != 3)
      throw std::logic_error("occs.dat: heteronuclear molecule requires 3 columns (nocca, noccb, m).");
    if (Z1 == Z2 && occs.cols() != 3 && occs.cols() != 4)
      throw std::logic_error("occs.dat: homonuclear molecule requires 3 or 4 columns.");
    if (occs.cols() == 4 && symm != 2)
      throw std::logic_error("occs.dat: 4-column form (with parity) requires --symmetry=2.");

    Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1> fixed_particles =
        Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1>::Zero(nsym * nparttype);
    int total_a = 0, total_b = 0;
    for (Eigen::Index i = 0; i < occs.rows(); ++i) {
      const int nocca_i = static_cast<int>(occs(i, 0));
      const int noccb_i = static_cast<int>(occs(i, 1));
      std::vector<Eigen::Index> row_idx;
      if (occs.cols() == 3) {
        row_idx = basis.m_indices(occs(i, 2));
      } else {
        if (occs(i, 3) != 1 && occs(i, 3) != -1)
          throw std::logic_error("occs.dat: parity column must be +1 or -1.");
        row_idx = basis.m_indices(occs(i, 2), (occs(i, 3) == -1));
      }
      if (row_idx.empty())
        throw std::logic_error("occs.dat: row references a symmetry block with no basis functions.");
      int matched_block = -1;
      for (size_t k = 0; k < nsym; ++k) {
        if (dsym[k] == row_idx) { matched_block = static_cast<int>(k); break; }
      }
      if (matched_block < 0)
        throw std::logic_error("occs.dat: row does not match any current symmetry block.");
      total_a += nocca_i;
      total_b += noccb_i;
      if (restricted) {
        if (nocca_i != noccb_i)
          throw std::logic_error("occs.dat: nocca != noccb on a row is incompatible with restricted mode.");
        fixed_particles(matched_block) = static_cast<OOO_Real>(nocca_i + noccb_i);
      } else {
        fixed_particles(matched_block)         = static_cast<OOO_Real>(nocca_i);
        fixed_particles(nsym + matched_block)  = static_cast<OOO_Real>(noccb_i);
      }
    }
    if (total_a != nela)
      throw std::logic_error("occs.dat: sum of nocca does not match --nela.");
    if (total_b != nelb)
      throw std::logic_error("occs.dat: sum of noccb does not match --nelb.");
    scfsolver.fixed_number_of_particles_per_block(fixed_particles);
  }

  // --load: project a saved AO density from an old basis into the
  // current basis. Same semantics as the atomic --load path.
  if (loadfile.size()) {
    Checkpoint loadchk(loadfile, /*writemode=*/false);
    diatomic::basis::TwoDBasis oldbasis;
    loadchk.read(oldbasis);
    // Densities read straight into Eigen via the checkpoint's helfem::Matrix overloads.
    helfem::Matrix Pa_old, Pb_old;
    loadchk.read("Pa", Pa_old);
    loadchk.read("Pb", Pb_old);
    int nela_old = 0, nelb_old = 0;
    loadchk.read("nela", nela_old);
    loadchk.read("nelb", nelb_old);
    if (nela_old != nela || nelb_old != nelb)
      throw std::logic_error("--load: checkpoint nela/nelb do not match current run.");

    const helfem::Matrix S12         = basis.overlap(oldbasis);
    const helfem::Matrix Sinvh_full  = basis.Sinvh(/*chol*/false, /*sym*/0);
    const helfem::Matrix Pproj       = Sinvh_full * Sinvh_full.transpose() * S12;

    helfem::Matrix Pa_new = Pproj * Pa_old * Pproj.transpose();
    helfem::Matrix Pb_new = Pproj * Pb_old * Pproj.transpose();
    const double na = (Pa_new * S).trace();
    const double nb = (Pb_new * S).trace();
    if (na > 0 && nela > 0) Pa_new *= static_cast<double>(nela) / na;
    if (nb > 0 && nelb > 0) Pb_new *= static_cast<double>(nelb) / nb;

    OpenOrbitalOptimizer::Orbitals<OOO_Real>            loaded_orbs(nsym * nparttype);
    OpenOrbitalOptimizer::OrbitalOccupations<OOO_Real>  loaded_occs(nsym * nparttype);
    double seed_dev_a = 0.0, seed_dev_b = 0.0;
    const double max_occ_restr = 2.0;
    const double max_occ_open  = 1.0;
    if (restricted) {
      const helfem::Matrix P_total = Pa_new + Pb_new;
      for (size_t k = 0; k < nsym; ++k)
        seed_dev_a = std::max(seed_dev_a, helfem::scf_driver::fill_block_from_density(
            k, loaded_orbs, loaded_occs, P_total, S, dsym[k], Sinvh[k], max_occ_restr,
            block_degeneracy[k]));
    } else {
      for (size_t k = 0; k < nsym; ++k) {
        seed_dev_a = std::max(seed_dev_a, helfem::scf_driver::fill_block_from_density(
            k, loaded_orbs, loaded_occs, Pa_new, S, dsym[k], Sinvh[k], max_occ_open,
            block_degeneracy[k]));
        seed_dev_b = std::max(seed_dev_b, helfem::scf_driver::fill_block_from_density(
            nsym + k, loaded_orbs, loaded_occs, Pb_new, S, dsym[k], Sinvh[k], max_occ_open,
            block_degeneracy[k]));
      }
    }
    if (restricted) {
      double nel = 0.0;
      for (size_t k = 0; k < nsym; ++k) nel += loaded_occs[k].sum();
      helfem::scf_driver::check_seeded_density(seed_dev_a, nel, "total", verbosity);
    } else {
      double nela_got = 0.0, nelb_got = 0.0;
      for (size_t k = 0; k < nsym; ++k) {
        nela_got += loaded_occs[k].sum();
        nelb_got += loaded_occs[nsym + k].sum();
      }
      helfem::scf_driver::check_seeded_density(seed_dev_a, nela_got, "alpha", verbosity);
      helfem::scf_driver::check_seeded_density(seed_dev_b, nelb_got, "beta", verbosity);
    }
    scfsolver.initialize_with_orbitals(loaded_orbs, loaded_occs);
  } else {
    scfsolver.initialize_with_fock(CoreH);
  }

  bool secondorder = parser.get<bool>("secondorder");
  const double sotest = parser.get<double>("sotest");
  if (sotest > 0.0) secondorder = true;
  if (secondorder && !helfem::otr::available())
    throw std::logic_error("This HelFEM was built without OpenTrustRegion, so "
                           "--secondorder is unavailable. Configure with "
                           "-DHELFEM_OPENTRUSTREGION=ON.\n");

  scfsolver.set("methods", parser.get<std::string>("scfmethods"));
  // This driver exposes no iteration cap of its own -- it uses
  // OpenOrbitalOptimizer's default -- so --preiter simply becomes the cap.
  if (secondorder)
    scfsolver.set("maximum_iterations", parser.get<int>("preiter"));
  scfsolver.print_citation();
  scfsolver.run();

  if (secondorder) {
    std::vector<double> maxocc((size_t) maximum_occupation.size());
    for (Eigen::Index i = 0; i < maximum_occupation.size(); ++i)
      maxocc[(size_t) i] = maximum_occupation(i);

    helfem::trscf::FockBuilder so_fock =
        [&](const helfem::Cube & P, helfem::Cube & F) {
      return fock_fem(P, F, false);
    };
    helfem::trscf::ResponseBuilder so_response =
        [&](const helfem::Cube & P, const std::vector<helfem::Cube> & dP,
            std::vector<helfem::Cube> & dF) { response_fem(P, dP, dF); };

    // One orthonormalizer per BLOCK: unrestricted has alpha and beta
    // copies of the same nsym symmetry blocks.
    std::vector<helfem::Matrix> Sinvh_blocks;
    Sinvh_blocks.reserve(nsym * nparttype);
    for (size_t t = 0; t < nparttype; ++t)
      Sinvh_blocks.insert(Sinvh_blocks.end(), Sinvh.begin(), Sinvh.end());

    helfem::trscf::Optimizer opt(Sinvh_blocks, maxocc,
                                  std::vector<size_t>(nparttype, nsym),
                                  so_fock, so_response);
    opt.set_reference(scfsolver.get_orbitals(),
                      scfsolver.get_orbital_occupations());

    if (sotest > 0.0) {
      // Derivative check only: nothing downstream can tell a wrong
      // Hessian from a hard problem.
      bool xg=false, xt=false, xl=false, cg=false, ct=false, cl=false;
      if (x_func > 0) ::is_gga_mgga(x_func, xg, xt, xl);
      if (c_func > 0) ::is_gga_mgga(c_func, cg, ct, cl);
      // The gradient and tau channels of the kernel ARE assembled now,
      // so the Hessian is exact for a GGA and a tau-meta-GGA as well --
      // HELFEM_CHECK_DFOCK puts the response Fock matrix within 2.5e-6
      // of a central difference of the ground-state one for TPSS, the
      // same floor the exact LDA kernel reaches.
      //
      // The gate stays on the rung anyway, because what cannot resolve
      // that on THESE grids is the finite-difference reference itself.
      // The four-point energy polarization has its own truncation, and
      // the three-dimensional workers evaluate tau from genuine
      // theta/phi derivatives, which carry 1/(r sin theta) and reach
      // 1e15 near the axis; the higher energy derivatives of a GGA or a
      // meta-GGA there are large enough that the probe lands at 1e-5
      // (PBE) to 3e-3 (TPSS) however exact the Hessian is. Making those
      // rows pass/fail would fail every GGA run for a reason that is not
      // the Hessian. sadatom's radial grid has no such term, which is
      // why gensap/aij can and does gate on !(xl||cl) instead.
      const bool exact_kernel = !(xg||xt||xl||cg||ct||cl);
      if (!opt.verify(sotest, 1e-4, verbosity, exact_kernel))
        throw std::runtime_error("The analytic derivatives disagree with "
                                 "finite differences.\n");
      return 0;
    }

    helfem::trscf::Options sopt;
    sopt.otr.conv_tol = parser.get<double>("soconvthr");
    sopt.otr.n_macro = parser.get<int>("somacro");
    sopt.otr.n_micro = parser.get<int>("somicro");
    sopt.max_hessian = parser.get<int>("somaxhess");
    sopt.otr.global_red_factor = parser.get<double>("soredfac");
    sopt.otr.local_red_factor = 0.1 * sopt.otr.global_red_factor;
    sopt.otr.subsystem_solver = parser.get<std::string>("sosolver");
    // OpenTrustRegion prints its iteration table at level 3.
    sopt.otr.verbose = (verbosity >= 1) ? std::max(3, verbosity) : 0;
    sopt.exact_precond = parser.get<bool>("soprecond");
    sopt.fractional = parser.get<bool>("fractionaloccupations");
    sopt.otr.stability = parser.get<bool>("stabilityanalysis");
    sopt.verbosity = verbosity;

    const helfem::trscf::Result res = opt.run(sopt);
    scfsolver.initialize_with_orbitals(opt.orbitals(), opt.occupations());

    if (res.converged)
      printf("Converged to energy %.10f!\n", res.energy);
    if (verbosity >= 1) {
      printf("\nSecond-order optimization reached energy %.10f with RMS "
             "gradient %.3e\n", res.energy, res.grad_rms);
      printf("  %i reference updates, %i objective evaluations, %i "
             "Hessian-vector products in %i response builds\n",
             (int) res.n_update, (int) res.n_objective,
             (int) res.n_hessian, (int) res.n_response);
      fflush(stdout);
    }

    // The final density's energy decomposition, printed: the optimizer's
    // own Fock builds are silent, so without this the last decomposition
    // in the output would be the first-order one.
    helfem::Cube P, F;
    opt.density(P);
    fock_fem(P, F, true);
    if (verbosity >= 1) {
      // Aufbau, checked independently of the optimizer's own bookkeeping:
      // the Fock matrix of the final density from the driver's energy
      // expression, diagonalized block by block, with each block's
      // electrons filled in eigenvalue order. The solution is aufbau if,
      // within each particle type, no occupied orbital lies above an
      // orbital that is not full.
      const auto & f = opt.occupations();
      for (size_t t = 0; t < nparttype; t++) {
        double eocc = -std::numeric_limits<double>::infinity();
        double eopen = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < nsym; k++) {
          const size_t b = t * nsym + k;
          const helfem::Matrix Fo = Sinvh_blocks[b].transpose() * F[b] * Sinvh_blocks[b];
          Eigen::SelfAdjointEigenSolver<helfem::Matrix> es(Fo);
          double q = f[b].sum();
          for (Eigen::Index i = 0; i < es.eigenvalues().size(); i++) {
            const double occ = std::min(std::max(q, 0.0), maxocc[b]);
            q -= occ;
            if (occ > 1e-8) eocc = std::max(eocc, es.eigenvalues()(i));
            if (occ < maxocc[b] - 1e-8) eopen = std::min(eopen, es.eigenvalues()(i));
          }
        }
        printf("Aufbau check from the final Fock matrix, particle type %i: "
               "highest occupied % .8f, lowest not full % .8f: %s\n",
               (int) t, eocc, eopen,
               eocc <= eopen + 1e-6 ? "aufbau" : "NOT AUFBAU");
        // The pattern itself, so that it can be compared to other codes.
        printf("  electrons per block:");
        for (size_t k = 0; k < nsym; k++) {
          const size_t b = t * nsym + k;
          if (f[b].sum() > 1e-8)
            printf(" %s %.6f", block_descriptions[b].c_str(), f[b].sum());
        }
        printf("\n");
      }
      fflush(stdout);
    }
  }
  if (verbosity >= 5) ftimer.print_summary(have_xc, have_exx);

  if (savefile.size()) {
    Checkpoint savechk(savefile, /*writemode=*/true);
    savechk.write(basis);
    const auto final_orbs = scfsolver.get_orbitals();
    const auto final_occs = scfsolver.get_orbital_occupations();
    helfem::Matrix Pa_final, Pb_final;
    std::tie(Pa_final, Pb_final) = helfem::scf_driver::assemble_final_density<OOO_Real>(
        Nbf, restricted, dsym, Sinvh, final_orbs, final_occs, dmirror);
    // Densities written straight through the checkpoint's helfem::Matrix overloads.
    savechk.write("Pa", Pa_final);
    savechk.write("Pb", Pb_final);
    // The AO-basis orbitals, occupied columns first: what diatomic_cpl
    // projects the probe AOs against.
    helfem::Matrix Ca_final, Cb_final;
    helfem::Vector occa_final, occb_final;
    helfem::scf_driver::assemble_final_orbitals<OOO_Real>(
        Nbf, restricted, dsym, Sinvh, final_orbs, final_occs,
        Ca_final, occa_final, Cb_final, occb_final, dmirror);
    savechk.write("Ca", Ca_final);
    savechk.write("Cb", Cb_final);
    savechk.write("occa", occa_final);
    savechk.write("occb", occb_final);
    savechk.write("nela", nela);
    savechk.write("nelb", nelb);
    // Extra parameters needed by density_line / density_grid / completeness.
    savechk.write("Rhalf", Rhalf);
    savechk.write("Z1", Z1);
    savechk.write("Z2", Z2);
    if (verbosity >= 1)
      printf("Saved results to %s\n", savefile.c_str());
  }

  if (casact > 0) {
#ifdef HELFEM_HAVE_RECI
    // After --save, so that a CASSCF that fails or is killed still leaves
    // the SCF to restart from.
    // Start from the SCF density, whatever produced it; the accumulation
    // is the SCF's own, so a --symmetry=3 mirror block contributes both
    // of its m partners.
    helfem::Matrix P_scf = helfem::Matrix::Zero(Nbf, Nbf);
    {
      const auto orbs = scfsolver.get_orbitals();
      const auto occs = scfsolver.get_orbital_occupations();
      for (size_t b = 0; b < orbs.size(); b++)
        accumulate_density(P_scf, b % nsym, orbs[b], occs[b]);
    }
    // The CAS itself needs one block per spatial orbital, i.e. signed m:
    // a --symmetry=3 block stands for two orbitals the CI must be free to
    // occupy differently. Their equivalence is kept by tying the +m and -m
    // rotations instead (see cas::canonical_orbitals), and for M_L = 0 by
    // symmetrizing the RDMs, whatever symmetry the SCF was run in: the
    // exact solution has it, and imposing it keeps every density the CAS
    // builds m-mirror symmetric, which exchange() detects and exploits.
    // A homonuclear molecule without an electric field (a magnetic one
    // along the axis keeps it) has inversion symmetry as
    // well, and the basis functions definite parity, so the blocks are then
    // per (m, parity): orbital parity stays exact, and the CI is solved in
    // one parity (--casparity), half the determinants of the M_L sector.
    const int csymm = (Z1 == Z2 && Ez == 0.0 && Qzz == 0.0) ? 2 : 1;
    const std::vector<std::vector<Eigen::Index>> cdsym =
        (csymm == symm) ? dsym : basis.sym_idx(csymm);
    const std::vector<helfem::Matrix> cSinvh =
        (csymm == symm) ? Sinvh : helfem::scf_driver::build_per_block_Sinvh(S, cdsym);
    basis.set_absm_symmetric(false);
    // A field along the axis keeps M_L, and the magnetic one splits into
    // a diamagnetic part, even in Bz, and a paramagnetic part, odd in Bz,
    // which within each m block is exactly -(Bz/2) m S (cas_diatomic_test
    // checks this). In the CI's M_L sector the paramagnetic part is
    // therefore the constant -(Bz/2) M_L whatever the orbitals, and the
    // spin Zeeman term the constant -(Bz/2)(nalpha - nbeta) = -(Bz/2) 2S at
    // the CI's M_S = S. Only the diamagnetic part goes into the one-electron
    // operator: with the paramagnetic one in it too, the +m and -m blocks
    // would no longer be equivalent, and the CAS would silently lose the
    // +m/-m images it ties and the reflection it imposes.
    const helfem::Matrix Vdia = have_bfield
        ? helfem::Matrix(0.5 * (Vmag + basis.Bz_field(-Bz)))
        : helfem::Matrix::Zero(Nbf, Nbf);
    const helfem::diatomic::basis::DiatomicCASEngine jk(basis, T + Vnuc + Vel + Vdia);
    helfem::cas::KokkosScope kokkos;
    const helfem::cas::CASRequest creq = helfem::cas::request(parser, verbosity);
    const double Ezeeman = -0.5 * Bz * (creq.ML + creq.twoS);
    const double Efield = (have_efield ? Enucfield : 0.0) + Ezeeman;
    if (have_efield || have_bfield) {
      printf("Field constants added to the CASSCF energy: nuclear-field %.10f, "
             "Zeeman -(Bz/2)(M_L + 2 M_S) %.10f\n",
             have_efield ? Enucfield : 0.0, Ezeeman);
      fflush(stdout);
    }
    const helfem::cas::CASSCFResult cres = helfem::cas::casscf_from_scf(
        jk, S, P_scf, cdsym, cSinvh, basis.sym_labels(csymm), basis.sym_m(csymm),
        basis.sym_parity(csymm), Ntot, creq);
    helfem::cas::print_total_energies(cres, Enucr + Efield);
#else
    throw std::logic_error("This HelFEM was built without reci, so --casact is "
                           "unavailable. Configure with -DHELFEM_WITH_RECI=ON.\n");
#endif
  }

  return 0;
}
