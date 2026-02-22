# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Generic prescribed external current source (NBI, ECCD, etc.)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry


class GenericCurrentSource(Source):
    """Prescribed external current drive with Gaussian profile.

    j_ext(ρ) = j_0 * exp(-(ρ - ρ_center)² / (2σ²))

    where j_0 is the peak current density, ρ_center is the deposition
    location, and σ controls the width.

    Attributes:
        amplitude: Peak current density [A/m²].
        center: Deposition center in normalized ρ.
        width: Gaussian width in ρ.
    """

    def __init__(
        self,
        amplitude: float = 1e6,
        center: float = 0.35,
        width: float = 0.25,
    ):
        super().__init__(name="generic_current")
        self.amplitude = amplitude
        self.center = center
        self.width = width

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute the external current density profile.

        Args:
            core_profiles: Plasma profiles (not used, included for interface).
            geometry: Tokamak geometry.

        Returns:
            External current density [A/m²], shape (nr,).
        """
        rho = geometry.rho_cell
        sigma = self.width
        j_ext = self.amplitude * jnp.exp(
            -0.5 * ((rho - self.center) / (sigma + 1e-30))**2
        )
        return j_ext
