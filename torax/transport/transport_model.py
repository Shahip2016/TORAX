# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Abstract TransportModel base class.

A TransportModel computes heat and particle turbulent transport
coefficients (diffusivities and convection velocities) given the
current plasma profiles and geometry.
"""

from __future__ import annotations

import abc
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from torax.geometry.geometry import Geometry


class TransportCoefficients(NamedTuple):
    """Transport coefficients computed by a transport model.

    All arrays are defined at cell faces, shape (nr+1,).
    """
    chi_face_ion: jax.Array   # Ion heat diffusivity [m²/s]
    chi_face_el: jax.Array    # Electron heat diffusivity [m²/s]
    d_face_el: jax.Array      # Electron particle diffusivity [m²/s]
    v_face_el: jax.Array      # Electron particle convection [m/s]


class TransportModel(abc.ABC):
    """Abstract base class for transport models.

    Subclasses implement `compute_transport()` to return the
    turbulent transport coefficients at face centers.
    """

    def __init__(self, name: str = "transport"):
        self.name = name

    @abc.abstractmethod
    def compute_transport(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> TransportCoefficients:
        """Compute transport coefficients.

        Args:
            core_profiles: Current plasma profiles.
            geometry: Current geometry.

        Returns:
            TransportCoefficients at cell faces.
        """
