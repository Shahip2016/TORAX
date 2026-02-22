# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Bremsstrahlung radiation loss source."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry
from torax import physics


class BremsstrahlungSource(Source):
    """Bremsstrahlung radiation power loss.

    P_brem = C_brem · n_e² · Z_eff · √T_e

    This is always a power sink (loss) from the electron channel.
    """

    def __init__(self):
        super().__init__(name="bremsstrahlung")

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute Bremsstrahlung radiation loss profile.

        Args:
            core_profiles: Must have temp_el, ne, Zeff attributes.
            geometry: Tokamak geometry.

        Returns:
            Bremsstrahlung power density [W/m³], shape (nr,).
            Positive = loss from electrons.
        """
        Te_keV = core_profiles.temp_el.value
        ne = core_profiles.ne.value
        Zeff = core_profiles.Zeff
        return physics.bremsstrahlung_power_density(ne, Te_keV, Zeff)
