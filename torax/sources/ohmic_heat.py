# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Ohmic heating source: P_oh = η · j²_parallel."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry
from torax import physics


class OhmicHeatSource(Source):
    """Ohmic heating power density from resistive dissipation.

    P_ohm(ρ) = η(ρ) · j_parallel(ρ)²

    where η is the neoclassical resistivity and j_parallel is the
    parallel current density.
    """

    def __init__(self):
        super().__init__(name="ohmic_heat")

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute Ohmic heating profile.

        Args:
            core_profiles: Must have temp_el, ne, Zeff, psi attributes.
            geometry: Tokamak geometry.

        Returns:
            Ohmic heating power density [W/m³], shape (nr,).
        """
        Te_keV = core_profiles.temp_el.value
        ne = core_profiles.ne.value
        Zeff = core_profiles.Zeff

        # Compute resistivity
        trapped_fraction = geometry.trapped_fraction
        eta = physics.neoclassical_resistivity(Te_keV, ne, Zeff, trapped_fraction)

        # Current density from poloidal flux
        # j_parallel ≈ -1/(μ₀R) * d²ψ/dρ² (simplified)
        psi = core_profiles.psi.value
        rho = geometry.rho_cell
        dr = geometry.drho

        # First derivative of psi
        dpsi_drho = jnp.gradient(psi, rho)
        # Approximate j from Ampere's law in 1D
        j_parallel = dpsi_drho / (geometry.Rmaj * geometry.Rmin + 1e-30)

        return physics.ohmic_power_density(j_parallel, eta)
