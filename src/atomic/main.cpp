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

// Atomic (2D angular+radial) driver using OpenOrbitalOptimizer.
// Supports:
//   - Restricted (closed-shell) DFT: single particle type, per-symmetry blocks,
//     max_occupation = 2 per orbital, total P used for J + XC.
//   - Unrestricted DFT: two particle types (alpha, beta) each split into the
//     same symmetry blocks, max_occupation = 1 per orbital, Pa+Pb used for J,
//     (Pa, Pb) used for the spin-polarized XC path.
//
// The per-symmetry decomposition (--symmetry=0/1/2) is a first-class use of
// OOO's per-block Aufbau + occupation logic, not an afterthought. Each block
// has its own Sinvh_k = symmetric orthonormalization of S restricted to that
// block's basis functions; the Fock builder assembles the AO Fock matrix
// once, then extracts and orthonormalizes per block.
//
// HF (x_func == 0 && c_func == 0) is still deferred (needs basis.exchange()
// bridge -- same status as sadatom_ooo / diatomic_ooo).

#include "../general/cmdline.h"
#include "../general/constants.h"
#include "../general/dftfuncs.h"
#include "../general/elements.h"
#include "../general/scf_helpers.h"
#include "../general/scf_driver_common.h"
#include "../general/trustregion_scf.h"
#include "../general/otr_solver.h"
#ifdef HELFEM_HAVE_RECI
#include "../general/cas_optimizer.h"
#include "cas_engine.h"
#endif
#include "../general/checkpoint.h"
#include "../general/eigen_io.h"

#include "openorbitaloptimizer/scfsolver.hpp"

#include "basis.h"
#include "dftgrid.h"
#include <cfloat>

using namespace helfem;

int main(int argc, char **argv) {
  cmdline::parser parser;

  parser.add<std::string>("Z", 0, "nuclear charge", true);
  parser.add<int>("Q", 0, "charge state", false, 0);
  parser.add<int>("M", 0, "spin multiplicity (2S+1); mutually exclusive with nela/nelb", false, 0);
  parser.add<int>("nela", 0, "number of alpha electrons (leave 0 to derive from Q/M)", false, 0);
  parser.add<int>("nelb", 0, "number of beta electrons (leave 0 to derive from Q/M)", false, 0);
  parser.add<int>("lmax", 0, "maximum l quantum number", true);
  parser.add<int>("mmax", 0, "maximum m quantum number", true);
  parser.add<double>("Rmax", 0, "practical infinity in au", false, 40.0);
  parser.add<int>("grid", 0, "type of grid: 1 for linear, 2 for quadratic, 3 for polynomial, 4 for exponential", false, 4);
  parser.add<int>("grid0", 0, "type of grid: 1 for linear, 2 for quadratic, 3 for polynomial, 4 for exponential", false, 4);
  parser.add<double>("zexp", 0, "parameter in radial grid", false, 2.0);
  parser.add<double>("zexp0", 0, "parameter in radial grid", false, 2.0);
  parser.add<int>("nelem", 0, "number of elements", true);
  parser.add<int>("nelem0", 0, "number of elements between center and off-center nuclei", false, 0);
  parser.add<int>("nnodes", 0, "number of nodes per element", false, 8);
  parser.add<int>("nquad", 0, "radial quadrature points: DFT grid + auto-convergence seed (no longer sets HF/2e integral accuracy, which now converges automatically; still sets the erfc/range-separated rule)", false, 0);
  parser.add<std::string>("method", 0, "DFT method to use", false, "lda_x");
  parser.add<int>("ldft", 0, "theta rule for dft quadrature (0 for auto)", false, 0);
  parser.add<int>("mdft", 0, "phi rule for dft quadrature (0 for auto)", false, 0);
  parser.add<double>("dftthr", 0, "density threshold for dft", false, 1e-12);
  parser.add<bool>("current", 0, "evaluate tau-dependent meta-GGAs at the gauge-invariant, current-corrected tau - j_p^2/(2 rho)", false, false);
  parser.add<int>("primbas", 0, "primitive radial basis", false, 5);
  parser.add<int>("finitenuc", 0, "finite nuclear model: 0 point, 1 Gaussian, 2 spherical, 3 hollow, 4 regularized", false, 0);
  parser.add<double>("Rrms", 0, "nuclear size parameter: rms radius for models 1-3, regularization parameter a for model 4", false, 0.0);
  parser.add<int>("restricted", 0, "spin-restricted: 1 restricted, 0 unrestricted, -1 auto from nela/nelb", false, -1);
  parser.add<int>("symmetry", 0, "orbital symmetry: 0 none, 1 per-m, 2 per-(l,m)", false, 1);
  parser.add<int>("verbosity", 0, "output detail: 0 silent, 1 setup and energies, 5 also per-iteration Fock timings; also passed to the SCF solver", false, 5);
  // Off-centre point charges on the z-axis at +/- Rmid (parity with the
  // bespoke atomic driver): an atom of charge Z at the origin embedded
  // between two extra nuclei Zl, Zr. Breaks spherical (l) symmetry but
  // conserves m, so symmetry=2 is relaxed to per-m below.
  parser.add<std::string>("Zl", 0, "left-hand off-centre nuclear charge (element symbol or Z)", false, "");
  parser.add<std::string>("Zr", 0, "right-hand off-centre nuclear charge (element symbol or Z)", false, "");
  parser.add<double>("Rmid", 0, "distance of the off-centre nuclei from the origin", false, 0.0);
  parser.add<bool>("angstrom", 0, "input Rmid in angstrom instead of bohr", false, false);
  parser.add<std::string>("x_pars", 0, "file for parameters for exchange functional", false, "");
  parser.add<std::string>("c_pars", 0, "file for parameters for correlation functional", false, "");
  parser.add<bool>("zeroder", 0, "zero derivative at Rmax?", false, false);

  // External static fields (parity with bespoke atomic driver).
  parser.add<double>("Ez",  0, "electric dipole field",     false, 0.0);
  parser.add<double>("Qzz", 0, "electric quadrupole field", false, 0.0);
  parser.add<double>("Bz",  0, "magnetic dipole field",     false, 0.0);

  // Confinement potential (parity with bespoke atomic driver).
  parser.add<int>   ("iconf",        0, "Confinement potential: 1 polynomial, 2 exponential, 3 barrier, 4 Junquera et al.", false, 0);
  parser.add<int>   ("conf_N",       0, "Exponent in confinement potential",   false, 0);
  parser.add<double>("conf_R",       0, "Confinement radius",                  false, 0.0);
  parser.add<double>("conf_barrier", 0, "Confinement barrier height",          false, 0.0);
  parser.add<double>("shift_conf",   0, "Where does confinement start?",       false, 0.0);
  parser.add<bool>  ("add_conf",     0, "Add element boundary at shifted confinement radius?", false, true);


  // Frozen per-block occupations read from occs.dat (parity with bespoke
  // atomic's --readocc, but as a bool since OOO's fixed-per-block
  // occupation API applies for the whole SCF, not for the first N
  // Fock builds only).
  parser.add<bool>("readocc", 0, "read frozen per-block occupations from occs.dat", false, false);

  // Initial guess model potential. Bespoke atomic defaulted to iguess=2
  // (SAP); we keep that here since SAP typically converges materially
  // faster than the bare core-Hamiltonian guess. Ignored when --load
  // supplies orbitals from a checkpoint.
  parser.add<int>("iguess", 0, "initial guess: 0 core Hamiltonian, 1 GSZ, 2 SAP (tabulated), 3 Thomas-Fermi, 4 SAP (from the tabulated wave function)", false, 2);

  // Load orbital guess from a checkpoint written by an earlier run.
  // The old basis + AO densities Pa, Pb are read; densities are
  // projected into the current basis via P_new = P_proj * P_old *
  // P_proj^T with P_proj = S_new^-1 * S12, and used to seed OOO's
  // initial orbitals + occupations.
  parser.add<std::string>("load", 0, "load orbital guess from checkpoint file", false, "");
  // Save basis + final AO densities + electron counts to a checkpoint
  // for downstream reuse (--load, density_line, etc.).
  parser.add<std::string>("save", 0, "save results to checkpoint file", false, "");
  // SCF convergence algorithms handed to OOO's state machine: a '+'
  // separated subset of DIIS, ODA, CG and LBFGS. OOO switches between
  // whichever are enabled and collapses gracefully on a subset.
  parser.add<std::string>("scfmethods", 0, "SCF convergence methods: '+' separated subset of DIIS, ODA, CG, LBFGS", false, "DIIS + ODA + CG");
  parser.add<bool>("secondorder", 0, "follow the first-order SCF with second-order trust-region optimization of the orbitals and the occupations", false, false);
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
  parser.add<int>("casact", 0, "CASSCF after the SCF: number of active orbitals (0 for none)", false, 0);
  parser.add<int>("casinact", 0, "CASSCF: number of doubly occupied inactive orbitals", false, 0);
  parser.add<int>("casM", 0, "CASSCF: spin multiplicity of the target state", false, 1);
  parser.add<bool>("cascoupled", 0, "CASSCF: optimize orbitals and CI coefficients together (else re-solve the CI at every orbital step)", false, true);
  parser.add<double>("casconvthr", 0, "CASSCF: RMS gradient to converge to", false, 1e-6);

  parser.parse_check(argc, argv);

  // Gates every non-warning printout below; see the option help.
  const int    verbosity  = parser.get<int>("verbosity");
  // The shared basis/grid/functional code reports through this flag.
  helfem::set_verbosity(verbosity >= 1);

  const int    Z          = element_Z(parser.get<std::string>("Z"));
        int    Q          = parser.get<int>("Q");
        int    M          = parser.get<int>("M");
        int    nela       = parser.get<int>("nela");
        int    nelb       = parser.get<int>("nelb");
  const int    lmax       = parser.get<int>("lmax");
  const int    mmax       = parser.get<int>("mmax");
  const double Rmax       = parser.get<double>("Rmax");
  const int    igrid      = parser.get<int>("grid");
  const int    igrid0     = parser.get<int>("grid0");
  const double zexp       = parser.get<double>("zexp");
  const double zexp0      = parser.get<double>("zexp0");
  const int    Nelem      = parser.get<int>("nelem");
  const int    Nelem0     = parser.get<int>("nelem0");
  const int    Nnodes     = parser.get<int>("nnodes");
        int    Nquad      = parser.get<int>("nquad");
  const std::string method = parser.get<std::string>("method");
  const int    ldft_arg   = parser.get<int>("ldft");
  const int    mdft_arg   = parser.get<int>("mdft");
  const double dftthr     = parser.get<double>("dftthr");
  const bool   current    = parser.get<bool>("current");
  const int    primbas    = parser.get<int>("primbas");
  const int    finitenuc  = parser.get<int>("finitenuc");
  const double Rrms       = parser.get<double>("Rrms");
        int    restr      = parser.get<int>("restricted");
  const int    symm       = parser.get<int>("symmetry");
  const int    Zl         = element_Z(parser.get<std::string>("Zl"));
  const int    Zr         = element_Z(parser.get<std::string>("Zr"));
        double Rhalf      = parser.get<double>("Rmid");
  if (parser.get<bool>("angstrom") && Rhalf != 0.0) {
    if (verbosity >= 1)
      printf("Converting Rmid from %g angstrom to %g bohr.\n", Rhalf, Rhalf * ANGSTROMINBOHR);
    Rhalf *= ANGSTROMINBOHR;
  }
  const std::string xparf = parser.get<std::string>("x_pars");
  const std::string cparf = parser.get<std::string>("c_pars");
  const bool   zeroder    = parser.get<bool>("zeroder");

  const double Ez           = parser.get<double>("Ez");
  const double Qzz          = parser.get<double>("Qzz");
  const double Bz           = parser.get<double>("Bz");
  const int    iconf        = parser.get<int>("iconf");
  const int    conf_N       = parser.get<int>("conf_N");
  const double conf_R       = parser.get<double>("conf_R");
  const double conf_barrier = parser.get<double>("conf_barrier");
  const double shift_conf   = parser.get<double>("shift_conf");
  const bool   add_conf     = parser.get<bool>("add_conf");
  const bool   readocc      = parser.get<bool>("readocc");
  const int    iguess       = parser.get<int>("iguess");
  const std::string loadfile = parser.get<std::string>("load");
  const std::string savefile = parser.get<std::string>("save");

  // Derive nela/nelb from Q, M -- same convention as the bespoke atomic
  // driver, so --M is the natural way to specify open-shell states.
  bool restricted;
  int Ntot;
  helfem::scf_driver::derive_nela_nelb_restricted(
      nela, nelb, restr, Q, M, Z, restricted, Ntot);

  // symm=2 (per-(l,m)) breaks in the presence of an external electric or
  // magnetic field -- the field mixes l or m sectors respectively, so the
  // per-(l,m) block-diagonal Fock ansatz is no longer valid. Fall back to
  // symm=1 (per-m only). Matches src/atomic/main.cpp lines 280..288.
  int symm_eff = symm;
  if (symm_eff == 2 && (Ez != 0.0 || Qzz != 0.0)) {
    printf("Warning - asked for full orbital symmetry in presence of electric field. Relaxing restriction.\n");
    symm_eff = 1;
  }
  if (symm_eff == 2 && Bz != 0.0) {
    printf("Warning - asked for full orbital symmetry in presence of magnetic field. Relaxing restriction.\n");
    symm_eff = 1;
  }
  // Off-centre charges mix l sectors (they conserve m), so the per-(l,m)
  // block-diagonal Fock ansatz would silently drop the l-coupling in
  // basis.nuclear(). Relax to per-m, exactly as for an electric field.
  if (symm_eff == 2 && (Zl != 0 || Zr != 0)) {
    printf("Warning - asked for full orbital symmetry with off-centre charges. Relaxing to per-m.\n");
    symm_eff = 1;
  }

  helfem::Vector x_pars, c_pars;
  if (xparf.size()) x_pars = scf::parse_xc_params(xparf);
  if (cparf.size()) c_pars = scf::parse_xc_params(cparf);

  int x_func, c_func;
  ::parse_xc_func(x_func, c_func, method);
  ::print_info(x_func, c_func);
  if (!is_supported(x_func) || !is_supported(c_func))
    throw std::logic_error("The specified functional is not supported in HelFEM.\n");

  // Range-separation parameters. Following libxc/HelFEM naming:
  //   kfrac  = full-range HF exchange fraction   (alpha in CAM)
  //   kshort = short-range HF exchange fraction  (beta in CAM)
  //   omega  = range-separation parameter        (mu in erfc, lambda in Yukawa)
  // For pure DFT: kfrac = kshort = 0. For pure HF: kfrac = 1, kshort = 0.
  // For hybrids (B3LYP, PBE0): kfrac in (0,1), kshort = 0.
  // For range-separated hybrids (CAM-B3LYP, LC-BLYP, wB97X): kfrac + kshort
  // nonzero and omega > 0, with basis.rs_exchange(P) giving the SR piece
  // using either erfc or Yukawa kernel (functional-dependent, discovered
  // via is_range_separated).
  double kfrac, kshort, omega;
  range_separation(x_func, omega, kfrac, kshort);
  const bool have_exx = (kfrac != 0.0 || kshort != 0.0);
  const bool have_xc  = (x_func != 0 || c_func != 0);
  bool rs_erfc = false, rs_yukawa = false;
  if (kshort != 0.0)
    is_range_separated(x_func, rs_erfc, rs_yukawa);

  auto poly = std::shared_ptr<const polynomial_basis::PolynomialBasis>(
      polynomial_basis::make_basis(primbas, Nnodes));
  if (Nquad == 0) Nquad = 5 * poly->nbf();
  else if (Nquad < 2 * poly->nbf())
    throw std::logic_error("Insufficient radial quadrature.\n");

  // Nuclear-nuclear repulsion from the off-centre charges: Z(centre)<->Zl,
  // Z<->Zr (both at distance Rhalf) plus Zl<->Zr (distance 2*Rhalf).
  const double Enucr = (Rhalf > 0.0)
      ? Z * (Zl + Zr) / Rhalf + Zl * Zr / (2.0 * Rhalf)
      : 0.0;
  if (Zl != 0 || Zr != 0) {
    if (verbosity >= 1)
      printf("Off-centre charges Zl=%i Zr=%i at distance %.6f bohr from the origin.\n", Zl, Zr, Rhalf);
    if (verbosity >= 1)
      printf("Nuclear repulsion energy is %.10e\n", Enucr);
    if (Rhalf <= 0.0)
      throw std::logic_error("Off-centre charges require --Rmid > 0.\n");
    if (Nelem0 < 1)
      throw std::logic_error("Off-centre charges require --nelem0 >= 1 (radial elements between the origin and the off-centre nuclei).\n");
  }

  Eigen::VectorXi lval, mval;
  atomic::basis::angular_basis(lmax, mmax, lval, mval);
  const helfem::Vector bval = atomic::basis::form_grid(
      (modelpotential::nuclear_model_t) finitenuc, Rrms, Nelem, Rmax,
      igrid, zexp, Nelem0, igrid0, zexp0, Z, Zl, Zr, Rhalf,
      iconf ? add_conf : false, shift_conf);

  atomic::basis::TwoDBasis basis(Z, (modelpotential::nuclear_model_t) finitenuc,
                                  Rrms, poly, zeroder, Nquad,
                                  bval,
                                  lval,
                                  mval,
                                  Zl, Zr, Rhalf);
  const size_t Nbf = basis.Nbf();
  if (verbosity >= 1)
    printf("Basis set: %i angular shells x %i radial = %i basis functions\n",
          (int) basis.Nang(), (int) basis.Nrad(), (int) Nbf);
  if (verbosity >= 1)
    printf("Mode: %s, symmetry=%d, nela=%d nelb=%d\n",
          restricted ? "restricted" : "unrestricted", symm, nela, nelb);

  // --- One-electron + overlap (basis returns helfem::Matrix directly).
  const helfem::Matrix S    = basis.overlap();
  const helfem::Matrix T    = basis.kinetic();
  const helfem::Matrix Vnuc = basis.nuclear();

  // --- External static-field one-electron matrices. All four are added
  //     into H0 (and hence into every Fock build), and their trace
  //     contribution is broken out in the energy print for parity with
  //     the bespoke atomic driver. Left as zeros when the corresponding
  //     coupling is off, so the additions cost nothing but a trace pass.
  helfem::Matrix Vconf = helfem::Matrix::Zero(Nbf, Nbf);
  if (iconf) {
    if (verbosity >= 1)
      printf("Computing confinement potential\n");
    Vconf = basis.confinement(conf_N, conf_R, iconf, conf_barrier, shift_conf);
  }
  const helfem::Matrix dip  = basis.dipole_z();
  const helfem::Matrix quad = basis.quadrupole_zz();
  const helfem::Matrix Vel  = Ez * dip + Qzz * quad / 3.0;
  const helfem::Matrix Vmag = basis.Bz_field(Bz);
  const bool have_efield = (Ez != 0.0 || Qzz != 0.0);
  const bool have_bfield = (Bz != 0.0);
  const bool have_conf   = (iconf != 0);


  // --- Symmetry decomposition. symm==0 collapses to one block containing
  //     all basis functions.
  std::vector<std::vector<Eigen::Index>> dsym;
  if (symm_eff == 0) {
    std::vector<Eigen::Index> all(Nbf);
    for (size_t i = 0; i < Nbf; ++i) all[i] = static_cast<Eigen::Index>(i);
    dsym.push_back(all);
  } else {
    dsym = basis.sym_idx(symm_eff);
  }
  const size_t nsym = dsym.size();

  // Per-block Sinvh_k = symmetric orthonormalization of S(dsym[k], dsym[k]).
  const std::vector<helfem::Matrix> Sinvh =
      helfem::scf_driver::build_per_block_Sinvh(S, dsym);

  const int ldft = ldft_arg > 0 ? ldft_arg : 4 * lmax + 12;
  const int mdft = mdft_arg > 0 ? mdft_arg : 4 * mmax + 12;
  auto grid = helfem::atomic::dftgrid::DFTGrid(&basis, ldft, mdft);
  grid.set_current(current);
  const int casact = parser.get<int>("casact");
  // A CAS wave function needs exchange whatever the SCF functional is.
  basis.compute_tei(have_exx || casact > 0);
  // Precompute the range-separated exchange kernel if the functional uses
  // one. Yukawa (screened Coulomb) and erfc (complementary error-function)
  // are the two kernels libxc's CAM functionals ask for.
  if (rs_yukawa) basis.compute_yukawa(omega);
  else if (rs_erfc) basis.compute_erfc(omega);

  // --- OOO block layout.
  using OOO_Real = double;
  const size_t nparttype = restricted ? 1 : 2;
  OpenOrbitalOptimizer::IndexVector number_of_blocks_per_particle_type;
  Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1> maximum_occupation;
  Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1> number_of_particles;
  std::vector<std::string> block_descriptions;
  helfem::scf_driver::build_ooo_block_metadata<OOO_Real>(
      nsym, nparttype, restricted, Ntot, nela, nelb,
      basis.sym_labels(symm_eff), std::vector<int>(nsym, 1),
      number_of_blocks_per_particle_type, maximum_occupation,
      number_of_particles, block_descriptions);

  // Accumulate a per-block density (C_k * diag(occ_k) * C_k^T) into the
  // full-Nbf density matrix P_full through the block's basis-function
  // scatter index dsym[k].
  auto accumulate_density = [&](helfem::Matrix & P_full, size_t k,
                                 const helfem::Matrix & orb_e,
                                 const helfem::Vector & occ_e) {
    helfem::scf_driver::accumulate_density_block<OOO_Real>(
        P_full, dsym, k, Sinvh, orb_e, occ_e);
  };

  auto orthonormalize_block =
      [&](OpenOrbitalOptimizer::FockMatrix<OOO_Real> & fock, size_t b,
          const helfem::Matrix & F_full, size_t k) {
    helfem::scf_driver::orthonormalize_fock_block<OOO_Real>(
        fock, b, dsym, k, Sinvh, F_full);
  };

  // Atomic exchange kernel: kfrac * K + kshort * K_rs. Empty branches
  // contribute zero, so RS hybrids and plain hybrids all flow through the
  // same builder. The sign convention is baked into basis.exchange, which
  // returns the signed contribution that gets ADDED to the Fock matrix.
  //
  // Hoisted out of the Fock build so the response shares it: exchange is
  // linear in the density, so the response of K is the same contraction
  // applied to the perturbation, and the two must not drift apart.
  auto exchange_kernel = [&](const helfem::Matrix & Pin) {
    helfem::Matrix K = helfem::Matrix::Zero(Nbf, Nbf);
    if (kfrac  != 0.0) K += kfrac  * basis.exchange(Pin);
    if (kshort != 0.0) K += kshort * basis.rs_exchange(Pin);
    return K;
  };

  // Per-block FEM densities of an OpenOrbitalOptimizer solution: block k
  // is the density restricted to that symmetry block's own basis-function
  // subset dsym[k]. Restricted has one channel of nsym blocks; unrestricted
  // has alpha then beta.
  auto blocked_density = [&](const OpenOrbitalOptimizer::DensityMatrix<OOO_Real, OOO_Real> & dm) {
    const auto & orbitals    = dm.first;
    const auto & occupations = dm.second;
    helfem::Cube P(nsym * nparttype);
    for (size_t b = 0; b < nsym * nparttype; ++b) {
      const size_t k = b % nsym;
      const helfem::Matrix C_k = Sinvh[k] * orbitals[b];
      P[b] = C_k * occupations[b].asDiagonal() * C_k.transpose();
    }
    return P;
  };

  // Energy and per-block AO Fock matrices from the per-block FEM
  // densities. This is the whole energy expression, lifted out of the
  // OpenOrbitalOptimizer builder below so that the second-order optimizer
  // -- which works from densities rather than from orbitals and
  // occupations -- shares it instead of restating it. F is returned in
  // the FEM basis of each block; the OOO wrapper orthonormalizes, the
  // trust-region one does not.
  auto fock_fem = [&](const helfem::Cube & P_blocks, helfem::Cube & F_blocks,
                      bool report) -> double {
    if (P_blocks.size() != nsym * nparttype)
      throw std::logic_error("Density has an unexpected number of blocks.\n");

    helfem::Matrix P = helfem::Matrix::Zero(Nbf, Nbf);
    // Spin-density buffers used for both the XC branch and the HF
    // exchange branch; for restricted the alpha density is 0.5 * P.
    helfem::Matrix Pa, Pb;
    double Exc = 0.0;
    double nelnum = 0.0, ekin_grid = 0.0;
    helfem::Matrix XCa, XCb;

    // Scatter each block back into the full basis through its index set.
    auto scatter = [&](helfem::Matrix & dest, size_t b) {
      const std::vector<Eigen::Index> & idx = dsym[b % nsym];
      if (!idx.empty()) dest(idx, idx) += P_blocks[b];
    };

    if (restricted) {
      for (size_t k = 0; k < nsym; ++k) scatter(P, k);
      if (have_xc) {
        grid.eval_Fxc(x_func, x_pars, c_func, c_pars, P, XCa,
                       Exc, nelnum, ekin_grid, dftthr);
      }
      if (have_exx) Pa = 0.5 * P;
    } else {
      Pa = helfem::Matrix::Zero(Nbf, Nbf);
      Pb = helfem::Matrix::Zero(Nbf, Nbf);
      for (size_t k = 0; k < nsym; ++k) { scatter(Pa, k); scatter(Pb, nsym + k); }
      P = Pa + Pb;
      if (have_xc) {
        grid.eval_Fxc(x_func, x_pars, c_func, c_pars, Pa, Pb,
                       XCa, XCb, Exc, nelnum, ekin_grid, nelb > 0, dftthr);
      }
    }

    const double Ekin = (P * T).trace();
    const double Enuc = (P * Vnuc).trace();
    // External-field contributions. Vel/Vmag/Vconf are zero matrices when
    // the corresponding coupling is disabled, so the traces cost O(Nbf).
    // The -Bz/2 * (nela-nelb) piece is the Ms.Bz spin-Zeeman term:
    // restricted mode has nela == nelb so it vanishes there.
    const double Eefield = have_efield ? (P * Vel).trace()  : 0.0;
    const double Emfield = have_bfield
        ? (P * Vmag).trace() - 0.5 * Bz * (nela - nelb) : 0.0;
    const double Econf   = have_conf   ? (P * Vconf).trace() : 0.0;

    const helfem::Matrix J = basis.coulomb(P);
    const double Ecoul = 0.5 * (P * J).trace();

    // --- HF exchange: K = kfrac * basis.exchange(P) + kshort * basis.rs_exchange(P).
    //     Sign convention is baked into basis.exchange (it returns the
    //     signed contribution that gets ADDED to the Fock matrix), so
    //     Exx = 0.5 * trace(P_spin * K_spin) per channel with a +
    //     sign matches the bespoke atomic driver's line 754.
    //     For RS hybrids, rs_exchange uses the erfc or Yukawa kernel
    //     precomputed above.
    // Atomic exchange kernel: kfrac * K + kshort * K_rs. Empty
    // branches contribute zero, so RS hybrids and plain hybrids all
    // flow through the same builder.
    helfem::Matrix Ka, Kb;
    double Exx = 0.0;
    helfem::scf_driver::assemble_hf_exchange(
        Ka, Kb, Exx, Pa, Pb, restricted, have_exx, exchange_kernel);

    const double Etot = Ekin + Enuc + Eefield + Emfield + Econf
                       + Ecoul + Exc + Exx + Enucr;
    if (report && verbosity >= 1) {
      printf("kinetic %.10f nuclear %.10f Coulomb %.10f XC %.10f Exx %.10f",
              Ekin, Enuc, Ecoul, Exc, Exx);
      if (have_efield) printf(" Eefield %.10f", Eefield);
      if (have_bfield) printf(" Emfield %.10f", Emfield);
      if (have_conf)   printf(" Econf %.10f",   Econf);
      if (Enucr != 0.0) printf(" Enucr %.10f",  Enucr);
      printf("  total %.10f  (nel err %.3e)\n",
              Etot, nelnum - static_cast<double>(Ntot));
    }
    fflush(stdout);

    // --- Fock assembly. Restricted: one AO Fock. Unrestricted: separate
    //     Fa/Fb AO Fock matrices for the two channels.
    // Pre-assembled 1-electron core matrix. Vel/Vmag/Vconf are zero when
    // their coupling is off so this is unchanged from H0 = T + Vnuc in
    // the no-field case.
    const helfem::Matrix H1 = T + Vnuc + Vel + Vmag + Vconf;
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

    F_blocks.assign(nsym * nparttype, helfem::Matrix());
    for (size_t b = 0; b < nsym * nparttype; ++b) {
      const size_t k = b % nsym;
      const std::vector<Eigen::Index> & idx = dsym[k];
      const helfem::Matrix & F_ao = (b < nsym) ? Fa_ao : Fb_ao;
      F_blocks[b] = idx.empty() ? helfem::Matrix()
                                : helfem::Matrix(F_ao(idx, idx));
    }
    return Etot;
  };

  // The same build in the form OpenOrbitalOptimizer wants: a density
  // matrix in, energy and orthonormal-basis Fock out.
  OpenOrbitalOptimizer::FockBuilder<OOO_Real, OOO_Real> fock_builder =
      [&](const OpenOrbitalOptimizer::DensityMatrix<OOO_Real, OOO_Real> & dm) {
    helfem::Cube F_blocks;
    const double Etot = fock_fem(blocked_density(dm), F_blocks, true);
    OpenOrbitalOptimizer::FockMatrix<OOO_Real> fock(nsym * nparttype);
    for (size_t b = 0; b < nsym * nparttype; ++b) {
      const size_t k = b % nsym;
      fock[b] = F_blocks[b].size()
                    ? helfem::Matrix(Sinvh[k].transpose() * F_blocks[b] * Sinvh[k])
                    : helfem::Matrix();
    }
    return std::make_pair(Etot, fock);
  };

  // Linear response of those Fock matrices to a batch of density
  // perturbations, at the reference density. The one-electron terms are
  // density-independent and drop out; the Coulomb and exchange halves
  // are linear, so their response is exact and costs one more build of
  // each; the XC half goes through the grid's response kernel.
  auto response_fem = [&](const helfem::Cube & P_blocks,
                          const std::vector<helfem::Cube> & dP_blocks,
                          std::vector<helfem::Cube> & dF_blocks) {
    const size_t nt = dP_blocks.size();
    dF_blocks.assign(nt, helfem::Cube());
    if (!nt) return;

    auto scatter = [&](helfem::Matrix & dest, const helfem::Cube & blocks, size_t b) {
      const std::vector<Eigen::Index> & idx = dsym[b % nsym];
      if (!idx.empty()) dest(idx, idx) += blocks[b];
    };

    // Reference densities, in the same layout fock_fem builds them.
    helfem::Matrix P = helfem::Matrix::Zero(Nbf, Nbf), Pa, Pb;
    if (restricted) {
      for (size_t k = 0; k < nsym; ++k) scatter(P, P_blocks, k);
      Pa = 0.5 * P;
    } else {
      Pa = helfem::Matrix::Zero(Nbf, Nbf);
      Pb = helfem::Matrix::Zero(Nbf, Nbf);
      for (size_t k = 0; k < nsym; ++k) { scatter(Pa, P_blocks, k); scatter(Pb, P_blocks, nsym + k); }
      P = Pa + Pb;
    }

    // Perturbation densities, likewise.
    std::vector<helfem::Matrix> dP(nt), dPa(nt), dPb(nt);
    for (size_t it = 0; it < nt; ++it) {
      dP[it] = helfem::Matrix::Zero(Nbf, Nbf);
      if (restricted) {
        for (size_t k = 0; k < nsym; ++k) scatter(dP[it], dP_blocks[it], k);
        dPa[it] = 0.5 * dP[it];
      } else {
        dPa[it] = helfem::Matrix::Zero(Nbf, Nbf);
        dPb[it] = helfem::Matrix::Zero(Nbf, Nbf);
        for (size_t k = 0; k < nsym; ++k) {
          scatter(dPa[it], dP_blocks[it], k);
          scatter(dPb[it], dP_blocks[it], nsym + k);
        }
        dP[it] = dPa[it] + dPb[it];
      }
    }

    std::vector<helfem::Matrix> dXCa, dXCb;
    if (have_xc) {
      if (restricted)
        grid.eval_Fxc_response(x_func, x_pars, c_func, c_pars, P, dP, dXCa, dftthr);
      else
        grid.eval_Fxc_response(x_func, x_pars, c_func, c_pars, Pa, Pb,
                                dPa, dPb, dXCa, dXCb, dftthr);
    }

    for (size_t it = 0; it < nt; ++it) {
      const helfem::Matrix dJ = basis.coulomb(dP[it]);
      // Exchange is linear in the density, so its response is the same
      // contraction applied to the perturbation.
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

  // Initial-guess Hamiltonian per block per particle type. Include the
  // external-field 1e matrices so the guess feels the perturbing
  // potential from the start. iguess selects the electron-nuclear
  // channel:
  //   0 core Hamiltonian: bare Vnuc
  //   1..3 model potential (GSZ / SAP / Thomas-Fermi) instead of Vnuc.
  //     Restores the bespoke-atomic guess menu; SAP is the default
  //     because it typically converges materially faster than core-H.
  helfem::Matrix Vguess;
  if (iguess == 0) {
    if (verbosity >= 1)
      printf("Guess orbitals from core Hamiltonian\n");
    Vguess = Vnuc;
  } else {
    modelpotential::ModelPotential * model = nullptr;
    switch (iguess) {
    case 1:
      if (verbosity >= 1)
        printf("Guess orbitals from GSZ screened nucleus\n");
      model = new modelpotential::GSZAtom(Z);
      break;
    case 2:
      if (verbosity >= 1)
        printf("Guess orbitals from SAP screened nucleus\n");
      model = new modelpotential::SAPAtom(Z);
      break;
    case 3:
      if (verbosity >= 1)
        printf("Guess orbitals from Thomas-Fermi screened nucleus\n");
      model = new modelpotential::TFAtom(Z);
      break;
    case 4:
      if (verbosity >= 1)
        printf("Guess orbitals from SAP screened nucleus, evaluated from the tabulated wave function\n");
      model = new modelpotential::SAPFEAtom(Z);
      break;
    default:
      throw std::logic_error("Unsupported iguess value (expected 0..4).\n");
    }
    Vguess = basis.model_potential(model);
    delete model;
  }
  const helfem::Matrix H0 = T + Vguess + Vel + Vmag + Vconf;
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
  // count, bypassing Aufbau for the whole SCF. Bespoke atomic reads
  // three columns (nocca, noccb, m) under symm=1 and four columns
  // (nocca, noccb, l, m) under symm=2 (symm=0 is not supported since
  // there is no per-block index to key on).
  //
  // Semantic difference from bespoke: this is a bool -- OOO's
  // fixed_number_of_particles_per_block API cannot be released
  // mid-SCF, so we freeze for the entire run instead of the first N
  // Fock builds only. In practice readocc is nearly always used to
  // pin a specific configuration for the whole SCF so this matches
  // the common case exactly.
  if (readocc) {
    if (symm_eff == 0)
      throw std::logic_error("--readocc requires --symmetry=1 or 2 (need per-block index).");
    const Eigen::MatrixXi occs = helfem::io::read_raw_ascii_imat("occs.dat");
    if (symm_eff == 1 && occs.cols() != 3)
      throw std::logic_error("occs.dat: expected 3 columns (nocca, noccb, m) for symmetry=1.");
    if (symm_eff == 2 && occs.cols() != 4)
      throw std::logic_error("occs.dat: expected 4 columns (nocca, noccb, l, m) for symmetry=2.");

    // Match each occs row to a dsym block by comparing BF-index sets.
    // The dsym[k] arrays come from basis.sym_idx(symm), so an m-key
    // row hits basis.m_indices(m) which is exactly one of the dsym entries.
    Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1> fixed_particles =
        Eigen::Matrix<OOO_Real, Eigen::Dynamic, 1>::Zero(nsym * nparttype);
    int total_a = 0, total_b = 0;
    for (Eigen::Index i = 0; i < occs.rows(); ++i) {
      const int nocca_i = static_cast<int>(occs(i, 0));
      const int noccb_i = static_cast<int>(occs(i, 1));
      std::vector<Eigen::Index> row_idx;
      if (symm_eff == 1)
        row_idx = basis.m_indices(occs(i, 2));
      else
        row_idx = basis.lm_indices(occs(i, 2), occs(i, 3));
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
  // current basis and initialise OOO with per-block orbitals derived
  // from the projected density's eigenvectors. If no file was given
  // OOO is seeded with the core Hamiltonian as before.
  if (loadfile.size()) {
    Checkpoint loadchk(loadfile, /*writemode=*/false);
    atomic::basis::TwoDBasis oldbasis;
    loadchk.read(oldbasis);
    helfem::Matrix Pa_old, Pb_old;
    loadchk.read("Pa", Pa_old);
    loadchk.read("Pb", Pb_old);
    int nela_old = 0, nelb_old = 0;
    loadchk.read("nela", nela_old);
    loadchk.read("nelb", nelb_old);
    if (nela_old != nela || nelb_old != nelb)
      throw std::logic_error("--load: checkpoint nela/nelb do not match current run.");

    // Cross-basis overlap S12 = <this | oldbasis>, shape (Nbf, Nbf_old).
    const helfem::Matrix S12         = basis.overlap(oldbasis);
    // Full-basis Sinvh (symmetric orthonormalisation, no per-symmetry
    // block). S^-1 = Sinvh * Sinvh^T since Sinvh = S^{-1/2}.
    const helfem::Matrix Sinvh_full  = basis.Sinvh(/*chol*/false, /*sym*/0);
    const helfem::Matrix Pproj       = Sinvh_full * Sinvh_full.transpose() * S12;

    // Project the old AO densities to the current basis, then rescale
    // so the total trace P*S recovers the exact electron count (the
    // projection itself is not particle-conserving when the two bases
    // do not span the same subspace). Pa_old/Pb_old are read straight
    // into Eigen via the checkpoint's helfem::Matrix overloads.
    helfem::Matrix Pa_new = Pproj * Pa_old * Pproj.transpose();
    helfem::Matrix Pb_new = Pproj * Pb_old * Pproj.transpose();
    const double na = (Pa_new * S).trace();
    const double nb = (Pb_new * S).trace();
    if (na > 0 && nela > 0) Pa_new *= static_cast<double>(nela) / na;
    if (nb > 0 && nelb > 0) Pb_new *= static_cast<double>(nelb) / nb;

    // Build per-block (orbitals, occupations) for OOO from the
    // projected density. For a block k with basis-function index set
    // dsym[k] and orthonormaliser Sinvh_k, we diagonalise
    //   P_orth = Sinvh_k^T . P_spin(dsym[k], dsym[k]) . Sinvh_k
    // and hand OOO the eigenvectors (orthonormal orbitals in the
    // block basis) and eigenvalues (per-orbital occupations, sorted
    // largest first for Aufbau semantics).
    OpenOrbitalOptimizer::Orbitals<OOO_Real>            loaded_orbs(nsym * nparttype);
    OpenOrbitalOptimizer::OrbitalOccupations<OOO_Real>  loaded_occs(nsym * nparttype);
    double seed_dev_a = 0.0, seed_dev_b = 0.0;
    const double max_occ_restr = 2.0;
    const double max_occ_open  = 1.0;
    if (restricted) {
      // Single channel: eigenvalues of total P should be in [0, 2].
      const helfem::Matrix P_total = Pa_new + Pb_new;
      for (size_t k = 0; k < nsym; ++k)
        seed_dev_a = std::max(seed_dev_a, helfem::scf_driver::fill_block_from_density(
            k, loaded_orbs, loaded_occs, P_total, S, dsym[k], Sinvh[k], max_occ_restr));
    } else {
      for (size_t k = 0; k < nsym; ++k) {
        seed_dev_a = std::max(seed_dev_a, helfem::scf_driver::fill_block_from_density(
            k, loaded_orbs, loaded_occs, Pa_new, S, dsym[k], Sinvh[k], max_occ_open));
        seed_dev_b = std::max(seed_dev_b, helfem::scf_driver::fill_block_from_density(
            nsym + k, loaded_orbs, loaded_occs, Pb_new, S, dsym[k], Sinvh[k], max_occ_open));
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
  // With a second-order phase to follow, the first-order one only has to
  // get close enough for a quadratic model to mean something.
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
      // No reporting: the trust-region solver prints its own iteration
      // table, and a microiteration sweep makes many objective
      // evaluations that are not iterations.
      return fock_fem(P, F, false);
    };
    helfem::trscf::ResponseBuilder so_response =
        [&](const helfem::Cube & P, const std::vector<helfem::Cube> & dP,
            std::vector<helfem::Cube> & dF) { response_fem(P, dP, dF); };

    // One orthonormalizer per BLOCK: unrestricted has alpha and beta
    // copies of the same nsym symmetry blocks, and both channels
    // orthonormalize over the same basis-function subsets.
    std::vector<helfem::Matrix> Sinvh_blocks;
    Sinvh_blocks.reserve(nsym * nparttype);
    for (size_t t = 0; t < nparttype; ++t)
      Sinvh_blocks.insert(Sinvh_blocks.end(), Sinvh.begin(), Sinvh.end());

    helfem::trscf::Optimizer opt(Sinvh_blocks, maxocc,
                                  std::vector<size_t>(nparttype, nsym),
                                  so_fock, so_response);
    auto orbitals    = scfsolver.get_orbitals();
    auto occupations = scfsolver.get_orbital_occupations();
    opt.set_reference(orbitals, occupations);

    if (sotest > 0.0) {
      // Derivative check only: the analytic gradient and Hessian are the
      // whole content of the second-order method, and nothing downstream
      // can tell a wrong Hessian from a hard problem.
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
    {
      // The final density's energy decomposition, printed: the optimizer's
      // own Fock builds are silent, so without this the last decomposition
      // in the output would be the first-order one.
      helfem::Cube P, F;
      opt.density(P);
      fock_fem(P, F, true);
    }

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
  }

  if (casact > 0) {
#ifdef HELFEM_HAVE_RECI
    if (Bz != 0.0)
      throw std::logic_error("CASSCF with a magnetic field is not implemented.\n");
    const int ninact = parser.get<int>("casinact");
    const int twoS = parser.get<int>("casM") - 1;
    const int nactel = Ntot - 2 * ninact;
    if (twoS < 0 || nactel < 0 || nactel > 2 * casact || twoS > nactel
        || (nactel - twoS) % 2 != 0 || twoS > 2 * casact - nactel)
      throw std::logic_error("CASSCF: " + std::to_string(nactel) + " active electrons "
                             "cannot form multiplicity " + std::to_string(twoS + 1)
                             + " in " + std::to_string(casact) + " orbitals.\n");

    // Start from the SCF density, whatever produced it.
    const auto scf_orbs = scfsolver.get_orbitals();
    const auto scf_occs = scfsolver.get_orbital_occupations();
    helfem::Matrix Pa_scf, Pb_scf;
    std::tie(Pa_scf, Pb_scf) = helfem::scf_driver::assemble_final_density<OOO_Real>(
        Nbf, restricted, dsym, Sinvh, scf_orbs, scf_occs);
    const helfem::atomic::basis::AtomicCASEngine jk(basis, T + Vnuc + Vel + Vconf);
    helfem::Matrix C;
    helfem::Vector eorb;
    std::vector<int> label;
    helfem::cas::canonical_orbitals(jk, Pa_scf + Pb_scf, dsym, Sinvh, C, eorb, label);
    if (ninact + casact > C.cols())
      throw std::logic_error("CASSCF: more inactive and active orbitals than the basis has.\n");
    if (verbosity >= 1) {
      printf("\nCASSCF(%i,%i), multiplicity %i, %i inactive orbitals; starting "
             "orbital energies:\n", nactel, casact, twoS + 1, ninact);
      for (int i = 0; i < ninact + casact; i++)
        printf("  %3i %-10s % .8f %s\n", i, block_descriptions[(size_t) label[(size_t) i]].c_str(),
               eorb(i), i < ninact ? "inactive" : "active");
      fflush(stdout);
    }

    helfem::cas::KokkosScope kokkos;
    helfem::cas::CASCI ci(casact, (nactel + twoS) / 2, (nactel - twoS) / 2);
    helfem::cas::CASSCF cas(jk, S, ci, C, ninact, casact, label,
                            parser.get<bool>("cascoupled") ? helfem::cas::Coupling::Coupled
                                                           : helfem::cas::Coupling::TwoStep);
    helfem::cas::CASSCFOptions copt;
    copt.otr.conv_tol = parser.get<double>("casconvthr");
    copt.otr.n_macro = parser.get<int>("somacro");
    copt.otr.n_micro = parser.get<int>("somicro");
    copt.otr.global_red_factor = parser.get<double>("soredfac");
    copt.otr.local_red_factor = 0.1 * copt.otr.global_red_factor;
    copt.otr.subsystem_solver = parser.get<std::string>("sosolver");
    copt.verbosity = verbosity;
    const helfem::cas::CASSCFResult cres = cas.run(copt);
    printf("CASSCF total energy %.10f\n", cres.energy + Enucr);
    fflush(stdout);
#else
    throw std::logic_error("This HelFEM was built without reci, so --casact is "
                           "unavailable. Configure with -DHELFEM_WITH_RECI=ON.\n");
#endif
  }

  // --save: reconstruct the AO densities from the converged per-block
  // orbitals + occupations and write them plus the basis to a
  // checkpoint. Layout matches --load's expectation and is what
  // density_line / density_grid read.
  if (savefile.size()) {
    Checkpoint savechk(savefile, /*writemode=*/true);
    savechk.write(basis);
    const auto final_orbs = scfsolver.get_orbitals();
    const auto final_occs = scfsolver.get_orbital_occupations();
    helfem::Matrix Pa_final, Pb_final;
    std::tie(Pa_final, Pb_final) = helfem::scf_driver::assemble_final_density<OOO_Real>(
        Nbf, restricted, dsym, Sinvh, final_orbs, final_occs);
    // Densities written straight through the checkpoint's helfem::Matrix overloads.
    savechk.write("Pa", Pa_final);
    savechk.write("Pb", Pb_final);
    // The AO-basis orbitals, occupied columns first (same layout as the
    // diatomic checkpoint; used by the analysis tools).
    helfem::Matrix Ca_final, Cb_final;
    helfem::Vector occa_final, occb_final;
    helfem::scf_driver::assemble_final_orbitals<OOO_Real>(
        Nbf, restricted, dsym, Sinvh, final_orbs, final_occs,
        Ca_final, occa_final, Cb_final, occb_final);
    savechk.write("Ca", Ca_final);
    savechk.write("Cb", Cb_final);
    savechk.write("occa", occa_final);
    savechk.write("occb", occb_final);
    savechk.write("nela", nela);
    savechk.write("nelb", nelb);
    if (verbosity >= 1)
      printf("Saved results to %s\n", savefile.c_str());
  }

  return 0;
}
