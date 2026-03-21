# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Impurity radiation loss source."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry


class ImpurityRadiationSource(Source):
    """Impurity radiation power loss.

    Simplified formula:
    P_imp = n_e * n_z * L_z(T_e)

    where n_z is the impurity density and L_z is the cooling rate.
    We assume a fixed impurity fraction f_z and a simple power-law
    fit for the cooling rate L_z(T_e).
    """

    def __init__(self, impurity_fraction: float = 0.01, Z_imp: float = 6.0):
        super().__init__(name="impurity")
        self.fz = impurity_fraction
        self.Zz = Z_imp

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute impurity radiation loss profile.

        Args:
            core_profiles: Must have temp_el and ne attributes.
            geometry: Tokamak geometry.

        Returns:
            Impurity power density [W/m³], shape (nr,).
            Positive = loss from electrons.
        """
        Te_keV = core_profiles.temp_el.value
        ne = core_profiles.ne.value
        nz = ne * self.fz
        
        # Simple cooling rate model [W*m^3]
        # Lz peaks at low T and decreases.
        # Below is a very simplified placeholder for Lz(Te).
        Lz = 1e-32 * (Te_keV + 0.1)**-0.5
        
        return ne * nz * Lz
