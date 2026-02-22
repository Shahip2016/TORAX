# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Ion-electron collisional heat exchange source."""

from __future__ import annotations

import jax

from torax.sources.source import Source
from torax.geometry.geometry import Geometry
from torax import physics


class IonElectronHeatExchangeSource(Source):
    """Collisional heat exchange between ions and electrons.

    Q_ie ∝ n_e · (T_e - T_i) / τ_eq

    Positive = heating ions (from hotter electrons).
    Negative = cooling ions (from hotter ions).
    """

    def __init__(self):
        super().__init__(name="ion_electron_exchange")

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute heat exchange profile.

        Args:
            core_profiles: Must have temp_ion, temp_el, ne, ni, Ai, Zeff.
            geometry: Tokamak geometry.

        Returns:
            Power density [W/m³] transferred TO ions, shape (nr,).
        """
        return physics.ion_electron_heat_exchange(
            Ti_keV=core_profiles.temp_ion.value,
            Te_keV=core_profiles.temp_el.value,
            ne=core_profiles.ne.value,
            ni=core_profiles.ni,
            Ai=core_profiles.Ai,
            Zeff=core_profiles.Zeff,
        )
