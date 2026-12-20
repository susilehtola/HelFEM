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
#ifndef HELFEM_DFTGRID_COMMON_H
#define HELFEM_DFTGRID_COMMON_H

// Shared DFT-grid worker plumbing: libxc dispatch, xc buffer
// allocation, gradient/tau/lapl need detection, energy accumulation.
// Extracted from three near-identical copies in src/atomic/dftgrid.cpp,
// src/sadatom/dftgrid.cpp, src/diatomic/dftgrid.cpp. The
// geometry-specific bits (compute_bf, update_density, eval_Fxc,
// compute_Nel, etc.) stay in the derived classes.

#include <helfem/Matrix.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <memory>
#include <vector>
#include <sstream>
#include <stdexcept>

/// libxc's functional handle. Forward declared -- exactly as libxc's own
/// header does -- so that <xc.h> stays out of every consumer of this one.
struct xc_func_type;

namespace helfem {
  namespace dftgrid_common {
    /// Base class holding the shared XC state and libxc-facing
    /// plumbing for the three DFTGridWorker variants. Geometry-specific
    /// derived classes inherit and add their own basis-function buffers,
    /// density update, and Fxc reassembly.
    class DFTGridWorkerBase {
    protected:
      /// Total quadrature weights on the current element's grid (Npts)
      helfem::Vector wtot;

      /// Is gradient needed?
      bool do_grad;
      /// Is kinetic energy density needed?
      bool do_tau;
      /// Is laplacian needed?
      bool do_lapl;
      /// Spin-polarized calculation?
      bool polarized;

      /// GGA functional used? (Set in compute_xc, only affects eval_Fxc)
      bool do_gga;
      /// Meta-GGA tau used? (Set in compute_xc, only affects eval_Fxc)
      bool do_mgga_t;
      /// Meta-GGA lapl used? (Set in compute_xc, only affects eval_Fxc)
      bool do_mgga_l;

      // LDA
      /// Density, Nrho x Npts
      helfem::Matrix rho;
      /// Energy density, Npts
      helfem::Vector exc;
      /// Functional derivative wrt density
      helfem::Matrix vxc;

      // GGA
      /// Dot products of density gradient
      helfem::Matrix sigma;
      /// Functional derivative wrt density gradient
      helfem::Matrix vsigma;

      // Meta-GGA
      /// Laplacian of density
      helfem::Matrix lapl;
      /// Kinetic energy density
      helfem::Matrix tau;
      /// Functional derivative wrt laplacian
      helfem::Matrix vlapl;
      /// Functional derivative wrt kinetic energy density
      helfem::Matrix vtau;

      /// Evaluate tau-dependent functionals at the current-corrected
      /// kinetic energy density tau~ = tau - |j_p|^2 / (2 rho), per spin?
      ///
      /// HelFEM's basis functions are complex, chi = f exp(i m phi), and
      /// its density matrices real, so an open shell with unequal +m and
      /// -m occupations carries a paramagnetic current
      ///   j_p = sum_uv P_uv Im(chi_u^* grad chi_v).
      /// Plain tau is not gauge invariant and rises with |j_p|, so a
      /// tau-meta-GGA sees two degenerate M_L components of one term as
      /// different densities; tau~ removes exactly that (Dobson; Becke;
      /// Tao and Perdew). Opt-in, and only meaningful when do_tau.
      bool do_current = false;
      /// Paramagnetic current density, (ncur x Nrho) x Npts, alpha rows
      /// first. ncur is the worker's business: three physical components
      /// for the 3D workers, one (phi) for the pure-m worker.
      helfem::Matrix jp;
      /// tau~, the kinetic energy density libxc is evaluated at when
      /// do_current; tau itself stays the true one, since the kinetic
      /// energy is read from it.
      helfem::Matrix tau_xc;
      /// Coefficient of the pair's current density Im(chi_u^* d_c chi_v),
      /// symmetrized; same layout as jp.
      helfem::Matrix vcur;
      /// The ground-state vtau, kept for the response:
      /// set_response_potential overwrites vtau with the response's own
      /// tau channel, but the current channels of the kernel need the
      /// ground-state one.
      helfem::Matrix vtau0;
      /// Assemble the current term? Set by build_vcurrent and by
      /// set_response_potential, cleared by init_xc.
      bool do_cur = false;
      /// The density threshold the functionals were last evaluated with.
      /// Below it a spin channel's current is dropped -- from tau~, the
      /// potential and the kernel alike, so that the energy and its
      /// derivatives stay consistent -- since j / rho there is 0 / 0 for
      /// an empty channel such as the beta one of a hydrogen atom.
      double cur_thr = 0.0;

      /// Form tau~ for the density threshold thr; called by compute_xc
      /// and compute_vxc_fxc, which hand it to libxc instead of tau.
      helfem::Matrix & current_tau(double thr);
      /// Set the current-density response channels; the tail of
      /// set_response_potential when needs_current().
      void set_response_current(const helfem::Matrix & drho,
                                const helfem::Matrix & grho,
                                const helfem::Matrix & dgrad_rho,
                                const helfem::Matrix & dtau,
                                const helfem::Matrix & djp);

      /// Coefficient of the basis-function gradient pair, i.e. the
      /// vector V of  K = sum_g w [ u chi chi + V . grad(chi chi) ].
      /// 3 x Npts unpolarized, 6 x Npts polarized (alpha rows first).
      /// The ground state fills it from vsigma via build_vgrad; a
      /// response fills it from the kernel chain rule, where V is a
      /// combination of grad(rho) AND grad(drho) and so cannot be
      /// written as a scalar times grad(rho).
      helfem::Matrix vgrad;

      // Response kernel (second derivatives), in libxc's own packed
      // layout: 1 / 3 rows unpolarized / polarized for the rho-rho type
      // blocks, 6 rows for the ones carrying a sigma index.
      /// d^2 e_xc / d rho^2
      helfem::Matrix v2rho2;
      /// GGA blocks
      helfem::Matrix v2rhosigma, v2sigma2;
      /// meta-GGA (kinetic energy density) blocks
      helfem::Matrix v2rhotau, v2sigmatau, v2tau2;

      /// One initialized libxc functional, together with the answers to
      /// the constant questions HelFEM asks about it.
      ///
      /// None of this changes over a run, but all of it used to be
      /// rebuilt constantly: compute_xc and compute_vxc_fxc did their own
      /// xc_func_init / xc_func_end on every element, is_gga_mgga did
      /// another pair on every call, and has_exc -- which does one too --
      /// sat inside the NaN guard's loop over QUADRATURE POINTS, so a
      /// libxc functional was constructed and destroyed once per grid
      /// point per element per functional to answer a question whose
      /// answer never changed.
      struct Functional {
        int id = 0;
        int nspin = 0;
        double thr = 0.0;
        helfem::Vector params;
        bool gga = false, mgga_t = false, mgga_l = false, have_exc = false;
        /// The deleter carries the xc_func_end call, so it is bound in
        /// the .cpp and <xc.h> is not needed here.
        std::shared_ptr<xc_func_type> func;
      };
      /// A deque rather than a vector: functional() hands out references
      /// into this, and a deque never invalidates them when it grows.
      std::deque<Functional> funcs;

      /// The initialized functional and its properties for this id, spin
      /// channel, density threshold and parameter set, built on first use
      /// and kept for the lifetime of the worker. Workers are per-thread,
      /// so this needs no locking.
      const Functional & functional(int func_id, const helfem::Vector & params,
                                    double thr);

    public:
      DFTGridWorkerBase();
      virtual ~DFTGridWorkerBase();

      /// Check necessity of computing gradient / tau / laplacian for the
      /// given exchange + correlation functional ids.
      void check_grad_tau_lapl(int x_func, int c_func);
      /// Explicit override of the do_grad / do_tau / do_lapl flags
      void set_grad_tau_lapl(bool grad, bool tau, bool lapl);

      /// Validate exchange and correlation functionals before entering an
      /// OpenMP parallel region: checks unknown ids, external parameter
      /// counts, unsupported laplacians, and (when response is true)
      /// XC_FLAGS_HAVE_FXC so errors throw on the calling thread instead of
      /// calling std::terminate inside a parallel region.
      void validate_functionals(int x_func, const helfem::Vector & x_pars,
                                int c_func, const helfem::Vector & c_pars,
                                bool polarized_in, double thr,
                                bool response, bool allow_laplacian = true);

      /// Which orders of the basis functions the current functional
      /// actually needs. Lets a caller prime a basis-value cache for the
      /// right orders before entering the parallel grid loop, instead of
      /// guessing or computing derivatives an LDA will never look at.
      bool needs_grad() const { return do_grad; }
      bool needs_lapl() const { return do_lapl; }

      /// Switch the current-corrected tau~ on or off; see do_current.
      void set_current(bool current) { do_current = current; }
      /// Does the functional actually see the current? Only a
      /// tau-dependent one does.
      bool needs_current() const { return do_current && do_tau; }

      /// Initialise vxc / vsigma / vtau / vlapl buffers with the
      /// correct shape and zero exc.
      void init_xc();

      /// Evaluate int wtot * exc * rho_total
      double eval_Exc() const;

      /// Integrate the (total) electron density over the current
      /// element grid: int wtot * rho. Geometry-independent -- reads
      /// only the shared wtot / rho / polarized state.
      double compute_Nel() const;

      /// Compute libxc functional contribution and add to exc / vxc /
      /// vsigma / vtau / vlapl. pot=true also computes potentials.
      void compute_xc(int func_id, const helfem::Vector & params, double thr, bool pot = true);

      /// Initialise the kernel buffer. Call before compute_vxc_fxc,
      /// the same way init_xc precedes compute_xc.
      void init_fxc();

      /// Combined first- and second-derivative evaluation in a single
      /// libxc call (xc_{lda,gga,mgga}_vxc_fxc), skipping exc. Call after
      /// init_xc() and init_fxc(); populates both the first-derivative
      /// buffers (vxc, vsigma, vlapl, vtau, plus vtau0 when needs_current())
      /// and the second-derivative kernel buffers, and sets the
      /// do_gga / do_mgga_t / do_mgga_l flags.
      void compute_vxc_fxc(int func_id, const helfem::Vector & params, double thr);

      /// Store the paramagnetic current of the density update_density
      /// just evaluated, and form tau~ from it. Workers call this at the
      /// end of update_density whenever needs_current().
      void set_current_density(const helfem::Matrix & jp);

      /// Turn the tau-meta-GGA potential into the current-corrected one:
      /// vrho is replaced by u = vrho + vtau |j|^2 / (2 rho^2) and the
      /// current channel y = -vtau j / rho is formed (per spin). Call
      /// after compute_xc, alongside build_vgrad; a no-op unless
      /// needs_current().
      void build_vcurrent();

      /// Build the ground-state gradient coefficient V from vsigma and
      /// the density gradient, so that every assembly site contracts a
      /// general vector field rather than reconstructing it from vsigma.
      void build_vgrad(const helfem::Matrix & grho);

      /// Overwrite the potential buffers with the response potential
      /// f_xc . drho, so that the derived worker's eval_Fxc assembles the
      /// linear response of the XC matrix instead of the XC matrix
      /// itself -- the assembly is the same integral either way, and
      /// this is what lets the response reuse it verbatim.
      ///
      /// drho, dgrad_rho and dtau carry the perturbation's density,
      /// density gradient and kinetic energy density in the same layouts
      /// as rho, grho and tau; grho is the REFERENCE gradient, which the
      /// gradient channel needs alongside the perturbed one. Pass empty
      /// matrices for the channels a given functional does not use.
      ///
      /// djp is the perturbed paramagnetic current, in the layout of jp;
      /// it is required when needs_current(), since a real symmetric
      /// perturbation of a complex basis moves the current.
      ///
      /// The chain rule assembled here is exact for every rung: the
      /// gradient channel is
      ///   V = 2 vsigma grad(drho)
      ///       + [4 v2sigma2 (grad rho . grad drho) + 2 v2rhosigma drho
      ///          + 2 v2sigmatau dtau] grad(rho),
      /// which is why V must be stored as a vector (vgrad) rather than
      /// as a scalar multiplying the reference gradient.
      void set_response_potential(const helfem::Matrix & drho,
                                  const helfem::Matrix & grho,
                                  const helfem::Matrix & dgrad_rho,
                                  const helfem::Matrix & dtau,
                                  const helfem::Matrix & djp = helfem::Matrix());
    };

    /// Validate functionals outside an OpenMP parallel region, reusing the
    /// worker pool's cached libxc handles when not nested.
    template<typename Worker>
    inline void validate_grid_functionals(std::vector<Worker> & workers, bool nested,
                                          int x_func, const helfem::Vector & x_pars,
                                          int c_func, const helfem::Vector & c_pars,
                                          bool polarized, double thr,
                                          bool response, bool allow_laplacian = true) {
      if (!nested && !workers.empty()) {
        workers[0].validate_functionals(x_func, x_pars, c_func, c_pars,
                                        polarized, thr, response, allow_laplacian);
      } else {
        DFTGridWorkerBase validator;
        validator.validate_functionals(x_func, x_pars, c_func, c_pars,
                                       polarized, thr, response, allow_laplacian);
      }
    }

    /// Worst deviation of an analytic field from its central
    /// difference, normalised by the LARGEST value the channel takes
    /// anywhere on the element rather than pointwise.
    ///
    /// sadatom can afford a pointwise relative measure: its only
    /// gradient component is radial and the spherical metric leaves
    /// h_r = 1, so every value it compares is of the same order. The
    /// three-dimensional workers cannot. Their theta and phi components
    /// carry 1/r and 1/(r sin theta), which run over many orders of
    /// magnitude across one element, and a pointwise relative deviation
    /// on a component passing through zero reports the
    /// finite-difference noise floor -- O(1) -- while a genuinely
    /// dropped metric factor on the large components stays invisible
    /// next to it. Normalising per channel measures the error against
    /// the size of the thing being checked.
    inline void report_dfields(const char * what,
                               const helfem::Matrix & analytic,
                               const helfem::Matrix & fd) {
      double worst = 0.0, scale = 0.0;
      for(Eigen::Index c=0;c<analytic.rows();c++)
        for(Eigen::Index i=0;i<analytic.cols();i++) {
          worst = std::max(worst, std::abs(analytic(c,i)-fd(c,i)));
          scale = std::max(scale, std::abs(fd(c,i)));
        }
      fprintf(stderr, "DFIELDS %-5s worst dev %.3e  scale %.3e  rel %.3e\n",
              what, worst, scale, worst/std::max(scale, 1e-300));
    }

    /// Same as increment_lda below, but for a basis whose real and
    /// imaginary parts have already been split.
    ///
    /// H is real, so for complex f the imaginary half of f diag(v) f^H is
    /// built and thrown away. With f = a + i b,
    ///     Re( f diag(v) f^H ) = a diag(v) a^T + b diag(v) b^T,
    /// two real products instead of one complex one -- half the multiplies,
    /// on the better-optimised real kernels.
    ///
    /// Taking a and b as arguments rather than splitting f here is the
    /// point: extracting .real()/.imag() per call costs about what the
    /// halved flops save, so the split has to be hoisted to where the
    /// basis is built.
    inline void increment_lda_split(helfem::Matrix & H, const helfem::Vector & vxc,
                                    const helfem::Matrix & a, const helfem::Matrix & b) {
      if(a.cols() != vxc.size() || b.cols() != vxc.size()) {
        std::ostringstream oss;
        oss << "Number of functions " << a.cols() << " and potential values " << vxc.size() << " do not match!\n";
        throw std::runtime_error(oss.str());
      }
      helfem::Matrix av(a), bv(b);
      for(Eigen::Index j=0;j<av.cols();j++) {
        av.col(j) *= vxc(j);
        bv.col(j) *= vxc(j);
      }
      H.noalias() += av * a.transpose();
      H.noalias() += bv * b.transpose();
    }

    /// BLAS routine for LDA-type quadrature: accumulate
    /// H += Re( (f .* vxc) * f^T ), i.e. the weighted outer product of
    /// the basis-function values f (Nbf x Npts) against themselves with
    /// per-point potential weights vxc (1 x Npts). Geometry-independent
    /// -- shared verbatim by all three DFTGridWorker variants (real f
    /// for sadatom, complex f for atomic/diatomic).
    template<typename T> void increment_lda(helfem::Matrix & H, const helfem::Vector & vxc,
                                             const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> & f) {
      if(f.cols() != vxc.size()) {
        std::ostringstream oss;
        oss << "Number of functions " << f.cols() << " and potential values " << vxc.size() << " do not match!\n";
        throw std::runtime_error(oss.str());
      }
      if(H.rows() != f.rows() || H.cols() != f.rows()) {
        std::ostringstream oss;
        oss << "Size of basis function (" << f.rows() << "," << f.cols() << ") and Fock matrix (" << H.rows() << "," << H.cols() << ") doesn't match!\n";
        throw std::runtime_error(oss.str());
      }

      // Weighted helper: fhlp(:,j) = f(:,j) * vxc(j). Then
      // H += Re( fhlp * f^H ). The conjugate transpose of a complex
      // matrix is .adjoint() (== .transpose() for the real, sadatom,
      // instantiation).
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> fhlp = f;
      for(Eigen::Index j=0;j<fhlp.cols();j++)
        fhlp.col(j) *= vxc(j);
      H += (fhlp * f.adjoint()).real();
    }

    /// Paramagnetic current density of a real symmetric density matrix P
    /// in a complex basis f = a + i b:
    ///   j_c = sum_uv P_uv Im(f_u^* d_c f_v) / h_c
    ///       = [ (P a) . gb_c - (P b) . ga_c ] / h_c   per point,
    /// with PvA = P a and PvB = P b the helpers the density build already
    /// forms, ga/gb the real and imaginary parts of the component
    /// derivatives and h the scale factors. ncomp x Npts.
    inline helfem::Matrix current_density_split(const helfem::Matrix & PvA, const helfem::Matrix & PvB,
                                                const std::vector<const helfem::Matrix *> & ga,
                                                const std::vector<const helfem::Matrix *> & gb,
                                                const std::vector<const helfem::Vector *> & scale) {
      if(gb.size() != ga.size() || scale.size() != ga.size())
        throw std::logic_error("Current density: component counts do not match.\n");
      helfem::Matrix j(ga.size(), PvA.cols());
      for(size_t c=0;c<ga.size();c++)
        for(Eigen::Index ip=0;ip<PvA.cols();ip++)
          j((Eigen::Index) c,ip)=(PvA.col(ip).dot(gb[c]->col(ip))-PvB.col(ip).dot(ga[c]->col(ip)))/(*scale[c])(ip);
      return j;
    }

    /// Current-density accumulation for a complex basis f = a + i b with
    /// component derivatives g_c = ga_c + i gb_c:
    ///   H += sum_g y_c Im(f_u^* g_c,v), symmetrized over (u, v),
    /// the derivative of sum_g y . j_p with respect to a real symmetric
    /// P. Im(f_u^* g_v) = a_u gb_v - b_u ga_v, so with yn (npts x ncomp)
    /// holding the weights,
    ///   X = a (sum_c yn_c gb_c)^T - b (sum_c yn_c ga_c)^T,
    ///   H += (X + X^T) / 2.
    inline void increment_current_split(helfem::Matrix & H, const helfem::Matrix & yn,
                                        const helfem::Matrix & a, const helfem::Matrix & b,
                                        const std::vector<const helfem::Matrix *> & ga,
                                        const std::vector<const helfem::Matrix *> & gb) {
      if(yn.cols() != (Eigen::Index) ga.size() || gb.size() != ga.size())
        throw std::runtime_error("Current weights and basis derivative components do not match!\n");
      if(H.rows() != a.rows() || H.cols() != a.rows())
        throw std::runtime_error("Sizes of basis function and Fock matrices doesn't match!\n");

      helfem::Matrix GA(helfem::Matrix::Zero(a.rows(), a.cols()));
      helfem::Matrix GB(helfem::Matrix::Zero(a.rows(), a.cols()));
      for(size_t c=0;c<ga.size();c++)
        for(Eigen::Index j=0;j<GA.cols();j++) {
          GA.col(j) += yn(j,(Eigen::Index) c) * ga[c]->col(j);
          GB.col(j) += yn(j,(Eigen::Index) c) * gb[c]->col(j);
        }
      helfem::Matrix X(a * GB.transpose());
      X.noalias() -= b * GA.transpose();
      H += 0.5 * X;
      H += 0.5 * X.transpose();
    }

    /// GGA accumulation, shared by all three geometries.
    ///
    /// gn is (npts x ncomp): one column of gradient weights per spatial
    /// component -- one for the spherically averaged atom (radial only),
    /// three for the atomic and diatomic grids. ga/gb hold the matching
    /// component derivatives of the basis, split into real and imaginary
    /// parts; pass gb empty for a real basis, where the imaginary work
    /// drops out entirely.
    ///
    /// With f = a + i b and the gradient-weighted helper gamma likewise
    /// split, Re( gamma f^H + f gamma^H ) = X + X^T with
    ///     X = Re(gamma) a^T + Im(gamma) b^T,
    /// so the two complex products of the old formulation collapse to two
    /// real ones plus a symmetrisation -- the symmetry was being computed
    /// and half-discarded along with the imaginary part.
    inline void increment_gga_split(helfem::Matrix & H, const helfem::Matrix & gn,
                                    const helfem::Matrix & a, const helfem::Matrix & b,
                                    const std::vector<const helfem::Matrix *> & ga,
                                    const std::vector<const helfem::Matrix *> & gb) {
      const bool complex_basis = !gb.empty();
      if(gn.cols() != (Eigen::Index) ga.size()) {
        std::ostringstream oss;
        oss << "Grad rho has " << gn.cols() << " columns but " << ga.size()
            << " gradient components were given!\n";
        throw std::runtime_error(oss.str());
      }
      if(complex_basis && gb.size() != ga.size())
        throw std::runtime_error("Real and imaginary gradient component counts differ!\n");
      if(H.rows() != a.rows() || H.cols() != a.rows())
        throw std::runtime_error("Sizes of basis function and Fock matrices doesn't match!\n");

      helfem::Matrix gre(helfem::Matrix::Zero(a.rows(), a.cols()));
      helfem::Matrix gim;
      if(complex_basis) gim = helfem::Matrix::Zero(a.rows(), a.cols());
      for(size_t c=0;c<ga.size();c++)
        for(Eigen::Index j=0;j<gre.cols();j++) {
          gre.col(j) += gn(j,(Eigen::Index) c) * ga[c]->col(j);
          if(complex_basis) gim.col(j) += gn(j,(Eigen::Index) c) * gb[c]->col(j);
        }

      helfem::Matrix X(gre * a.transpose());
      if(complex_basis) X.noalias() += gim * b.transpose();
      H += X;
      H += X.transpose();
    }

    /// Laplacian meta-GGA accumulation for an already-split basis.
    ///
    /// H is real, so with f = a + i b and l = c + i d,
    ///     Re( f diag(v) l^H + l diag(v) f^H ) = X + X^T,
    ///     X = a diag(v) c^T + b diag(v) d^T,
    /// i.e. two real products and a symmetrisation, against two complex
    /// products (eight real ones) before.
    inline void increment_mgga_lapl_split(helfem::Matrix & H, const helfem::Vector & vlapl,
                                          const helfem::Matrix & a, const helfem::Matrix & b,
                                          const helfem::Matrix & c, const helfem::Matrix & d) {
      if(a.cols() != vlapl.size()) {
        std::ostringstream oss;
        oss << "Number of functions " << a.cols() << " and potential values " << vlapl.size() << " do not match!\n";
        throw std::runtime_error(oss.str());
      }
      helfem::Matrix av(a), bv(b);
      for(Eigen::Index j=0;j<av.cols();j++) {
        av.col(j) *= vlapl(j);
        bv.col(j) *= vlapl(j);
      }
      helfem::Matrix X(av * c.transpose());
      X.noalias() += bv * d.transpose();
      H += X;
      H += X.transpose();
    }

    /// BLAS routine for the Laplacian part of meta-GGA quadrature:
    ///   H += f diag(w vlapl) l^dagger + l diag(w vlapl) f^dagger
    template<typename T> void increment_mgga_lapl(helfem::Matrix & H, const helfem::Vector & vlapl, const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> & f, const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> & l) {
      if(f.cols() != vlapl.size()) {
        std::ostringstream oss;
        oss << "Number of functions " << f.cols() << " and potential values " << vlapl.size() << " do not match!\n";
        throw std::runtime_error(oss.str());
      }
      if(H.rows() != f.rows() || H.cols() != f.rows()) {
        std::ostringstream oss;
        oss << "Size of basis function (" << f.rows() << "," << f.cols() << ") and Fock matrix (" << H.rows() << "," << H.cols() << ") doesn't match!\n";
        throw std::runtime_error(oss.str());
      }
      if(l.rows() != f.rows() || l.cols() != f.cols()) {
        std::ostringstream oss;
        oss << "Size of basis function (" << f.rows() << "," << f.cols() << ") and Laplacian matrix (" << l.rows() << "," << l.cols() << ") doesn't match!\n";
        throw std::runtime_error(oss.str());
      }

      // Form helper matrix
      Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> fhlp = f;
      for(Eigen::Index j=0;j<fhlp.cols();j++)
        fhlp.col(j) *= vlapl(j);
      H += (fhlp*l.adjoint() + l*fhlp.adjoint()).real();
    }
  }
}

#endif
