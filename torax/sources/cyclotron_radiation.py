# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Cyclotron radiation loss source."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry


class CyclotronRadiationSource(Source):
    """Cyclotron radiation power loss.

    Simplified formula:
    P_cyc = C_cyc * n_e * T_e * B^2

    where C_cyc is a constant (~6.2e-20 W*m^3/(keV*T^2)).
    This is a power loss from the electron channel.
    """

    def __init__(self):
        super().__init__(name="cyclotron")

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute cyclotron radiation loss profile.

        Args:
            core_profiles: Must have temp_el and ne attributes.
            geometry: Tokamak geometry (B0).

        Returns:
            Cyclotron power density [W/m³], shape (nr,).
            Positive = loss from electrons.
        """
        Te_keV = core_profiles.temp_el.value
        ne = core_profiles.ne.value
        # Use local magnetic field if available, otherwise vacuum B0
        B = geometry.B0  
        
        C_cyc = 6.213e-20  # W*m^3/(keV*T^2)
        
        return C_cyc * ne * Te_keV * B**2
