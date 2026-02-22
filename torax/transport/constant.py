# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Constant transport model for testing and verification."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from torax.transport.transport_model import TransportModel, TransportCoefficients
from torax.geometry.geometry import Geometry


class ConstantTransportModel(TransportModel):
    """Constant (spatially uniform) transport coefficients.

    Useful for testing, debugging, and verification studies.

    Attributes:
        chi_i: Constant ion heat diffusivity [m²/s].
        chi_e: Constant electron heat diffusivity [m²/s].
        De: Constant electron particle diffusivity [m²/s].
        Ve: Constant electron particle convection [m/s].
    """

    def __init__(
        self,
        chi_i: float = 1.0,
        chi_e: float = 1.0,
        De: float = 1.0,
        Ve: float = 0.0,
    ):
        super().__init__(name="constant")
        self.chi_i = chi_i
        self.chi_e = chi_e
        self.De = De
        self.Ve = Ve

    def compute_transport(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> TransportCoefficients:
        """Return constant transport coefficients."""
        nfaces = geometry.nr + 1
        return TransportCoefficients(
            chi_face_ion=jnp.ones(nfaces) * self.chi_i,
            chi_face_el=jnp.ones(nfaces) * self.chi_e,
            d_face_el=jnp.ones(nfaces) * self.De,
            v_face_el=jnp.ones(nfaces) * self.Ve,
        )
