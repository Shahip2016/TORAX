# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Constant source model."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.sources.source import Source
from torax.geometry.geometry import Geometry


class ConstantSource(Source):
    """Constant source model.
    
    Provides a uniform source profile across the radial grid.
    Useful for testing and simple benchmarks.
    """

    def __init__(self, value: float = 1.0e6, name: str = "constant_source"):
        super().__init__(name=name)
        self.value = value

    def compute(self, core_profiles, geometry: Geometry, **kwargs) -> jax.Array:
        """Compute the constant source profile.
        
        Args:
            core_profiles: Current plasma profiles (ignored).
            geometry: Tokamak geometry to get number of radial cells.
            **kwargs: Additional parameters.

        Returns:
            Source profile on cell centers, shape (nr,).
        """
        return jnp.full((geometry.nr,), self.value)
