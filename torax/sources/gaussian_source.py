# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Gaussian source model."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry


class GaussianSource(Source):
    """Gaussian source model for localized energy or particle deposition.
    
    Formula: S(rho) = amplitude * exp(-(rho - center)**2 / (2 * sigma**2))
    """

    def __init__(
        self,
        amplitude: float = 1.0e6,
        center: float = 0.5,
        sigma: float = 0.1,
        name: str = "gaussian_source",
    ):
        super().__init__(name=name)
        self.amplitude = amplitude
        self.center = center
        self.sigma = sigma

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute the Gaussian source profile.
        
        Args:
            core_profiles: Current plasma profiles (ignored).
            geometry: Tokamak geometry to get radial grid coordinates.
            **kwargs: Additional parameters.

        Returns:
            Source profile on cell centers, shape (nr,).
        """
        rho = geometry.rho_cell
        return self.amplitude * jnp.exp(-((rho - self.center) ** 2) / (2 * self.sigma**2))
