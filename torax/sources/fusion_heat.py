# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""DT fusion heating source with alpha particle energy split."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry
from torax import physics, constants


class FusionHeatSource(Source):
    """DT fusion power with alpha heating split between ions and electrons.

    Computes the DT fusion reaction rate using the Bosch-Hale
    parametrization and distributes the 3.5 MeV alpha energy between
    ions and electrons according to the critical slowing-down energy.

    The ion fraction is approximately:
        f_i ≈ T_crit / (T_e + T_crit) with T_crit ≈ 33 * T_e / A_i^(2/3)

    For simplicity, we use an approximate 50/50 split that can be refined.
    """

    def __init__(self, frac_ion: float = 0.5):
        super().__init__(name="fusion_heat")
        self.frac_ion = frac_ion

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute fusion heating profiles.

        Returns the total alpha power density. The ion/electron split
        is handled externally using self.frac_ion.

        Args:
            core_profiles: Must have temp_ion, ni_D, ni_T attributes.
            geometry: Tokamak geometry.

        Returns:
            Alpha heating power density [W/m³], shape (nr,).
        """
        Ti_keV = core_profiles.temp_ion.value
        ni_D = core_profiles.ni_D
        ni_T = core_profiles.ni_T
        return physics.alpha_power_density(ni_D, ni_T, Ti_keV)

    def get_ion_fraction(self, Te_keV: jax.Array, Ai: float = 2.5) -> jax.Array:
        """Compute the fraction of alpha power deposited to ions.

        Uses the critical energy formula:
            E_crit = 14.8 * T_e * A_alpha^(2/3) * (sum_j n_j Z_j² / (n_e A_j))^(1/3)

        Simplified to a parametric fit.

        Args:
            Te_keV: Electron temperature [keV].
            Ai: Main ion mass number.

        Returns:
            Ion fraction of alpha heating.
        """
        # Simplified Stix formula result
        T_crit = 33.05 * Te_keV  # keV, for DT
        E_alpha = 3500.0  # keV

        # Fraction to ions decreases with Te
        ratio = (T_crit / (E_alpha + 1e-30)) ** (2.0 / 3.0)
        f_ion = ratio / (1.0 + ratio + 1e-30)
        return jnp.clip(f_ion, 0.0, 1.0)
