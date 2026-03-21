# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Simulation state containers for TORAX.

Defines CoreProfiles (plasma profiles), CoreTransport (transport coefficients),
PostProcessedOutputs, and ToraxSimState (the complete state at one time step).
"""

from __future__ import annotations

from typing import Optional

import chex
import jax
import jax.numpy as jnp

from torax.fvm.cell_variable import CellVariable


@chex.dataclass
class CoreProfiles:
    """Core plasma profiles evolved by the transport equations.

    These are the primary unknowns of the transport PDEs, defined
    on the 1D radial cell-centered grid.

    Attributes:
        temp_ion: Ion temperature T_i [keV], shape (nr,).
        temp_el: Electron temperature T_e [keV], shape (nr,).
        ne: Electron density n_e [m^-3], shape (nr,).
        psi: Poloidal flux ψ [Wb], shape (nr,).
        ni: Main ion density n_i [m^-3], shape (nr,).
        ni_D: Deuterium density [m^-3] (for DT), shape (nr,).
        ni_T: Tritium density [m^-3] (for DT), shape (nr,).
        Zeff: Effective ion charge Z_eff, shape (nr,).
        Ai: Main ion mass number.
        Zi: Main ion charge number.
    """
    temp_ion: CellVariable
    temp_el: CellVariable
    ne: CellVariable
    psi: CellVariable
    ni: jax.Array
    ni_D: jax.Array
    ni_T: jax.Array
    Zeff: jax.Array
    Ai: float = 2.5  # DT average
    Zi: float = 1.0


@chex.dataclass
class CoreTransport:
    """Transport coefficients computed by the transport model.

    These are the diffusion and convection coefficients that enter
    the PDE coefficients for the transport equations.

    Attributes:
        chi_face_ion: Ion heat diffusivity at faces [m²/s], shape (nr+1,).
        chi_face_el: Electron heat diffusivity at faces [m²/s], shape (nr+1,).
        d_face_el: Electron particle diffusivity at faces [m²/s], shape (nr+1,).
        v_face_el: Electron particle convection velocity at faces [m/s], shape (nr+1,).
    """
    chi_face_ion: jax.Array
    chi_face_el: jax.Array
    d_face_el: jax.Array
    v_face_el: jax.Array


@chex.dataclass
class CoreSources:
    """Source and sink profiles for the transport equations.

    Attributes:
        qei: Ion-electron heat exchange [W/m³], shape (nr,).
        Pohm: Ohmic heating power density [W/m³], shape (nr,).
        Pfus_i: Fusion ion heating [W/m³], shape (nr,).
        Pfus_e: Fusion electron heating [W/m³], shape (nr,).
        Pbrem: Bremsstrahlung loss [W/m³], shape (nr,).
        Prad: Total radiation loss [W/m³], shape (nr,).
        Pext_i: External ion heating [W/m³], shape (nr,).
        Pext_e: External electron heating [W/m³], shape (nr,).
        Se: Electron particle source [m^-3/s], shape (nr,).
        j_bootstrap: Bootstrap current density [A/m²], shape (nr,).
        j_external: External current density [A/m²], shape (nr,).
        sigma: Neoclassical conductivity [1/(Ohm·m)], shape (nr,).
        Pcyc: Cyclotron radiation loss [W/m³], shape (nr,).
        Pimp: Impurity radiation loss [W/m³], shape (nr,).
    """
    qei: jax.Array
    Pohm: jax.Array
    Pfus_i: jax.Array
    Pfus_e: jax.Array
    Pbrem: jax.Array
    Prad: jax.Array
    Pext_i: jax.Array
    Pext_e: jax.Array
    Se: jax.Array
    j_bootstrap: jax.Array
    j_external: jax.Array
    sigma: jax.Array
    Pcyc: jax.Array
    Pimp: jax.Array

            sigma: jax.Array
            Pcyc: jax.Array
            Pimp: jax.Array
        )

    @classmethod
    def zeros(cls, nr: int) -> CoreSources:
        """Create zero-valued CoreSources."""
        return cls(
            qei=jnp.zeros(nr),
            Pohm=jnp.zeros(nr),
            Pfus_i=jnp.zeros(nr),
            Pfus_e=jnp.zeros(nr),
            Pbrem=jnp.zeros(nr),
            Prad=jnp.zeros(nr),
            Pext_i=jnp.zeros(nr),
            Pext_e=jnp.zeros(nr),
            Se=jnp.zeros(nr),
            j_bootstrap=jnp.zeros(nr),
            j_external=jnp.zeros(nr),
            sigma=jnp.ones(nr) * 1e6,  # Default finite conductivity
            Pcyc=jnp.zeros(nr),
            Pimp=jnp.zeros(nr),
        )


@chex.dataclass
class PostProcessedOutputs:
    """Post-processed quantities derived from the core state.

    These are computed after each solver step for diagnostics and
    output, but do not feed back into the PDE evolution.

    Attributes:
        q_profile: Safety factor q(ρ), shape (nr,).
        s_profile: Magnetic shear s(ρ), shape (nr,).
        j_total: Total toroidal current density [A/m²], shape (nr,).
        Ip_profile: Enclosed plasma current [A], shape (nr,).
        P_alpha_total: Total alpha heating power [W].
        P_ohmic_total: Total Ohmic heating power [W].
        P_brem_total: Total Bremsstrahlung loss [W].
        P_cyc_total: Total cyclotron radiation loss [W].
        P_imp_total: Total impurity radiation loss [W].
        P_fusion_total: Total fusion power [W].
        li: Internal inductance.
        beta_pol: Poloidal beta.
        W_thermal: Thermal stored energy [J].
    """
    q_profile: jax.Array
    s_profile: jax.Array
    j_total: jax.Array
    Ip_profile: jax.Array
    P_alpha_total: float
    P_ohmic_total: float
    P_brem_total: float
    P_cyc_total: float
    P_imp_total: float
    P_fusion_total: float
    li: float
    beta_pol: float
    W_thermal: float


@chex.dataclass
class ToraxSimState:
    """Complete simulation state at a single time step.

    This is the top-level container passed between time steps during
    a simulation. It contains the plasma profiles, transport
    coefficients, source profiles, geometry, and post-processed outputs.

    Attributes:
        t: Current simulation time [s].
        dt: Time step used to reach this state [s].
        core_profiles: Core plasma profiles.
        core_transport: Transport coefficients.
        core_sources: Source/sink profiles.
        post_processed: Post-processed diagnostic quantities.
        step_number: Integer step index.
    """
    t: float
    dt: float
    core_profiles: CoreProfiles
    core_transport: CoreTransport
    core_sources: CoreSources
    post_processed: Optional[PostProcessedOutputs] = None
    step_number: int = 0
