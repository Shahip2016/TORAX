# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Bootstrap current source using the Sauter model coefficients."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry
from torax import constants


class BootstrapCurrentSource(Source):
    """Bootstrap current density from neoclassical transport.

    Implements the Sauter model for bootstrap current:
        j_bs = -p_e' * L_31 + p_i' * L_32 + ...

    Simplified to the dominant term:
        j_bs ≈ -C_bs * sqrt(ε) * (dp/dρ) / B_pol

    where C_bs involves Sauter coefficients and ε is the inverse
    aspect ratio.
    """

    def __init__(self):
        super().__init__(name="bootstrap_current")

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute bootstrap current density profile.

        Args:
            core_profiles: Must have temp_el, temp_ion, ne, Zeff attributes.
            geometry: Tokamak geometry.

        Returns:
            Bootstrap current density [A/m²], shape (nr,).
        """
        Te_keV = core_profiles.temp_el.value
        Ti_keV = core_profiles.temp_ion.value
        ne = core_profiles.ne.value
        rho = geometry.rho_cell
        eps = geometry.inverse_aspect_ratio

        # Pressure profile: p = ne * (Te + Ti) in Pa
        p_total = ne * (Te_keV + Ti_keV) * constants.KEEV_TO_JOULES

        # Pressure gradient dp/dρ
        dp_drho = jnp.gradient(p_total, rho)

        # Trapped particle fraction
        ft = 1.46 * jnp.sqrt(eps + 1e-30)

        # Sauter L_31 coefficient (simplified)
        # L_31 ≈ (1 + 1.4/(Z+1)) * ft / (1 + (1-0.1*ft)*sqrt(nu_e*) + 0.5*delta_e*nu_e*)
        # Simplified: L_31 ≈ ft
        L_31 = ft

        # Bootstrap current: j_bs = -L_31 * ft * dp/dρ / (B_pol * R)
        # j_bs ≈ -sqrt(ε) * dp/dρ / (B_p * R₀)
        B_pol = jnp.abs(core_profiles.psi.value) / (
            geometry.Rmaj * geometry.Rmin * rho + 1e-30
        )
        B_pol = jnp.maximum(B_pol, 1e-6)

        j_bs = -L_31 * dp_drho / (B_pol * geometry.Rmaj + 1e-30)

        return j_bs
