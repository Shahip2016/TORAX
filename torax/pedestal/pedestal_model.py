# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Base PedestalModel and set-value pedestal implementation.

A PedestalModel imposes plasma temperature and density at a desired
internal location (pedestal top) to model H-mode edge transport barriers.
"""

from __future__ import annotations

import abc
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp

from torax.geometry.geometry import Geometry


class PedestalConditions(NamedTuple):
    """Pedestal top values and location."""
    T_ped_ion: float    # Ion temperature at pedestal top [keV]
    T_ped_el: float     # Electron temperature at pedestal top [keV]
    n_ped: float        # Density at pedestal top [m^-3]
    rho_ped: float      # Normalized radius of pedestal top


class PedestalModel(abc.ABC):
    """Abstract base class for pedestal models."""

    def __init__(self, name: str = "pedestal"):
        self.name = name

    @abc.abstractmethod
    def compute_pedestal(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> PedestalConditions:
        """Compute pedestal conditions."""


class SetValuePedestal(PedestalModel):
    """Simple pedestal model that sets fixed values at the pedestal top.

    The temperature and density at ρ_ped are set to prescribed values.
    Inside the pedestal, profiles are evolved by the transport equations.
    Outside, a linear interpolation to the boundary condition is applied.

    Attributes:
        T_ped_ion: Prescribed ion temperature at pedestal top [keV].
        T_ped_el: Prescribed electron temperature at pedestal top [keV].
        n_ped: Prescribed density at pedestal top [m^-3].
        rho_ped: Location of pedestal top in normalized ρ.
    """

    def __init__(
        self,
        T_ped_ion: float = 5.0,
        T_ped_el: float = 5.0,
        n_ped: float = 0.7e20,
        rho_ped: float = 0.91,
    ):
        super().__init__(name="set_value_pedestal")
        self.T_ped_ion = T_ped_ion
        self.T_ped_el = T_ped_el
        self.n_ped = n_ped
        self.rho_ped = rho_ped

    def compute_pedestal(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> PedestalConditions:
        """Return the prescribed pedestal conditions."""
        return PedestalConditions(
            T_ped_ion=self.T_ped_ion,
            T_ped_el=self.T_ped_el,
            n_ped=self.n_ped,
            rho_ped=self.rho_ped,
        )

    @staticmethod
    def apply_pedestal(
        profile: jax.Array,
        rho: jax.Array,
        rho_ped: float,
        value_ped: float,
        value_boundary: float,
    ) -> jax.Array:
        """Apply pedestal constraint to a profile.

        For ρ <= ρ_ped: keep the evolved profile unchanged.
        For ρ > ρ_ped: linearly interpolate from value_ped to value_boundary.

        Args:
            profile: Original profile, shape (nr,).
            rho: Normalized radius, shape (nr,).
            rho_ped: Pedestal location.
            value_ped: Value at pedestal top.
            value_boundary: Value at ρ=1 boundary.

        Returns:
            Modified profile with pedestal applied.
        """
        alpha = (rho - rho_ped) / (1.0 - rho_ped + 1e-30)
        alpha = jnp.clip(alpha, 0.0, 1.0)
        pedestal_region = value_ped * (1.0 - alpha) + value_boundary * alpha

        return jnp.where(rho <= rho_ped, profile, pedestal_region)
