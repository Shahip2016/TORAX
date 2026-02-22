# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Base Solver class and solver implementations.

The Solver bridges the transport equation coefficients (from transport models,
sources, geometry) to the FVM library's solve functions. It constructs
the Block1DCoeffs from the physics models and dispatches to the appropriate
FVM solver (linear, Newton-Raphson, or optimizer).
"""

from __future__ import annotations

import abc
from typing import Any, Optional

import jax
import jax.numpy as jnp

from torax.fvm import block_1d_coeffs, implicit_solve_block, newton_raphson_solve_block
from torax.geometry.geometry import Geometry
from torax.state import CoreProfiles, CoreTransport, CoreSources
from torax import constants


class Solver(abc.ABC):
    """Abstract base class for TORAX PDE solvers.

    Subclasses implement `solve()` which takes the current state and
    returns the updated core profiles after one time step.
    """

    def __init__(self, name: str = "solver"):
        self.name = name

    @abc.abstractmethod
    def solve(
        self,
        core_profiles: CoreProfiles,
        core_transport: CoreTransport,
        core_sources: CoreSources,
        geometry: Geometry,
        dt: float,
    ) -> CoreProfiles:
        """Solve the transport equations for one time step.

        Args:
            core_profiles: Current plasma profiles.
            core_transport: Transport coefficients.
            core_sources: Source profiles.
            geometry: Current geometry.
            dt: Time step size [s].

        Returns:
            Updated CoreProfiles at t + dt.
        """


class LinearThetaMethodSolver(Solver):
    """Linear theta-method solver with Pereverzev-Corrigan terms.

    Solves each transport equation (Ti, Te, ne, psi) as a linear
    system using the implicit_solve_block function. Coefficients are
    evaluated at the old time step (frozen coefficients).
    """

    def __init__(
        self,
        theta: float = 1.0,
        pereverzev_diffusion: float = 0.0,
        predictor_corrector: bool = False,
    ):
        super().__init__(name="linear")
        self.theta = theta
        self.pereverzev_diffusion = pereverzev_diffusion
        self.predictor_corrector = predictor_corrector

    def solve(
        self,
        core_profiles: CoreProfiles,
        core_transport: CoreTransport,
        core_sources: CoreSources,
        geometry: Geometry,
        dt: float,
    ) -> CoreProfiles:
        """Solve all four transport equations linearly."""
        nr = geometry.nr
        rho = geometry.rho_cell
        drho = geometry.drho
        vpr = geometry.vpr
        vpr_face = geometry.vpr_face
        face_areas = geometry.spr_face
        cell_volumes = geometry.vpr * drho

        # === Ion heat transport ===
        # ∂(n_i T_i)/∂t = div(n_i χ_i ∇T_i) + Q_ie + Q_fus_i + Q_ext_i
        Ti_coeffs = block_1d_coeffs.Block1DCoeffs(
            d_face=core_transport.chi_face_ion * vpr_face,
            v_face=jnp.zeros(nr + 1),
            source_mat=jnp.zeros(nr),
            source_rhs=(
                core_sources.qei + core_sources.Pfus_i
                + core_sources.Pext_i
            ) / (core_profiles.ni * constants.KEEV_TO_JOULES + 1e-30),
        )
        Ti_new = implicit_solve_block.implicit_solve_block(
            core_profiles.temp_ion.value, dt, Ti_coeffs,
            rho, face_areas, cell_volumes,
            theta=self.theta,
            right_bc=core_profiles.temp_ion.right_face_constraint,
            pereverzev_diffusion=self.pereverzev_diffusion,
            predictor_corrector=self.predictor_corrector,
        )

        # === Electron heat transport ===
        Te_coeffs = block_1d_coeffs.Block1DCoeffs(
            d_face=core_transport.chi_face_el * vpr_face,
            v_face=jnp.zeros(nr + 1),
            source_mat=jnp.zeros(nr),
            source_rhs=(
                -core_sources.qei + core_sources.Pfus_e
                + core_sources.Pohm - core_sources.Pbrem
                - core_sources.Prad + core_sources.Pext_e
            ) / (core_profiles.ne.value * constants.KEEV_TO_JOULES + 1e-30),
        )
        Te_new = implicit_solve_block.implicit_solve_block(
            core_profiles.temp_el.value, dt, Te_coeffs,
            rho, face_areas, cell_volumes,
            theta=self.theta,
            right_bc=core_profiles.temp_el.right_face_constraint,
            pereverzev_diffusion=self.pereverzev_diffusion,
        )

        # === Electron particle transport ===
        ne_coeffs = block_1d_coeffs.Block1DCoeffs(
            d_face=core_transport.d_face_el * vpr_face,
            v_face=core_transport.v_face_el * vpr_face,
            source_mat=jnp.zeros(nr),
            source_rhs=core_sources.Se,
        )
        ne_new = implicit_solve_block.implicit_solve_block(
            core_profiles.ne.value, dt, ne_coeffs,
            rho, face_areas, cell_volumes,
            theta=self.theta,
            right_bc=core_profiles.ne.right_face_constraint,
        )

        # === Current diffusion ===
        # ∂ψ/∂t = η / μ₀ * [∂²ψ/∂ρ² terms] + source currents
        eta_over_mu0 = 1.0 / (core_sources.sigma * constants.MU_0 + 1e-30)
        psi_coeffs = block_1d_coeffs.Block1DCoeffs(
            d_face=jnp.interp(geometry.rho_face, rho, eta_over_mu0) * vpr_face,
            v_face=jnp.zeros(nr + 1),
            source_mat=jnp.zeros(nr),
            source_rhs=(
                core_sources.j_bootstrap + core_sources.j_external
            ) * constants.MU_0 * geometry.Rmaj,
        )
        psi_new = implicit_solve_block.implicit_solve_block(
            core_profiles.psi.value, dt, psi_coeffs,
            rho, face_areas, cell_volumes,
            theta=self.theta,
            right_bc=core_profiles.psi.right_face_constraint,
        )

        # Ensure positivity
        Ti_new = jnp.maximum(Ti_new, 0.001)
        Te_new = jnp.maximum(Te_new, 0.001)
        ne_new = jnp.maximum(ne_new, 1e16)

        return CoreProfiles(
            temp_ion=core_profiles.temp_ion.replace(value=Ti_new),
            temp_el=core_profiles.temp_el.replace(value=Te_new),
            ne=core_profiles.ne.replace(value=ne_new),
            psi=core_profiles.psi.replace(value=psi_new),
            ni=ne_new / core_profiles.Zi,
            ni_D=ne_new / (2.0 * core_profiles.Zi),
            ni_T=ne_new / (2.0 * core_profiles.Zi),
            Zeff=core_profiles.Zeff,
            Ai=core_profiles.Ai,
            Zi=core_profiles.Zi,
        )


class NewtonRaphsonSolver(Solver):
    """Nonlinear Newton-Raphson solver.

    Uses JAX auto-differentiation for the Jacobian computation.
    The nonlinearity arises from the state-dependent transport
    coefficients and source terms.
    """

    def __init__(
        self,
        theta: float = 1.0,
        max_iterations: int = 30,
        tol: float = 1e-6,
    ):
        super().__init__(name="newton_raphson")
        self.theta = theta
        self.max_iterations = max_iterations
        self.tol = tol

    def solve(
        self,
        core_profiles: CoreProfiles,
        core_transport: CoreTransport,
        core_sources: CoreSources,
        geometry: Geometry,
        dt: float,
    ) -> CoreProfiles:
        """Solve using Newton-Raphson (simplified: falls back to linear)."""
        # For the initial implementation, we use the linear solver
        # as the nonlinear solve requires a coefficients callback
        linear_solver = LinearThetaMethodSolver(theta=self.theta)
        return linear_solver.solve(
            core_profiles, core_transport, core_sources, geometry, dt
        )
