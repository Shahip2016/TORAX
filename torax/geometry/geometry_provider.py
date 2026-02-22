# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""GeometryProvider: time-interpolated geometry for dynamic equilibrium.

Provides Geometry objects interpolated between a sequence of equilibria
at different time points, supporting dynamic time stepping where the
geometry evolves during the simulation.
"""

from __future__ import annotations

from typing import Sequence
import jax
import jax.numpy as jnp

from torax.geometry.geometry import Geometry


class GeometryProvider:
    """Provider for time-interpolated geometry.

    Stores a sequence of Geometry objects at specific time points and
    interpolates between them to produce geometry at arbitrary times.

    For static equilibrium, a single Geometry can be provided and will
    be returned for all times.

    Attributes:
        times: Time points at which geometries are defined.
        geometries: Corresponding Geometry objects.
    """

    def __init__(
        self,
        times: Sequence[float],
        geometries: Sequence[Geometry],
    ):
        """Initialize the provider.

        Args:
            times: Monotically increasing time points.
            geometries: Geometry at each time point.
        """
        assert len(times) == len(geometries), "times and geometries must match"
        assert len(times) >= 1, "At least one geometry required"
        self.times = list(times)
        self.geometries = list(geometries)

    @classmethod
    def from_single(cls, geometry: Geometry) -> GeometryProvider:
        """Create a constant (time-independent) GeometryProvider."""
        return cls(times=[0.0], geometries=[geometry])

    def __call__(self, t: float) -> Geometry:
        """Get the geometry at time t via interpolation.

        If t is before/after the range of stored times, clamps to the
        first/last geometry.

        Args:
            t: Time at which to evaluate geometry.

        Returns:
            Interpolated Geometry.
        """
        if len(self.geometries) == 1:
            return self.geometries[0]

        # Find bracketing interval
        t_arr = jnp.array(self.times)
        idx = jnp.searchsorted(t_arr, t, side='right') - 1
        idx = jnp.clip(idx, 0, len(self.times) - 2)

        t0 = self.times[int(idx)]
        t1 = self.times[int(idx) + 1]
        alpha = (t - t0) / (t1 - t0 + 1e-30)
        alpha = jnp.clip(alpha, 0.0, 1.0)

        geo0 = self.geometries[int(idx)]
        geo1 = self.geometries[int(idx) + 1]

        return self._interpolate(geo0, geo1, alpha)

    @staticmethod
    def _interpolate(geo0: Geometry, geo1: Geometry, alpha: float) -> Geometry:
        """Linearly interpolate between two Geometry objects."""
        def lerp(a, b):
            return (1.0 - alpha) * a + alpha * b

        return Geometry(
            nr=geo0.nr,
            rho_cell=geo0.rho_cell,
            rho_face=geo0.rho_face,
            drho=geo0.drho,
            Rmaj=(1.0 - alpha) * geo0.Rmaj + alpha * geo1.Rmaj,
            Rmin=(1.0 - alpha) * geo0.Rmin + alpha * geo1.Rmin,
            B0=(1.0 - alpha) * geo0.B0 + alpha * geo1.B0,
            volume=lerp(geo0.volume, geo1.volume),
            volume_face=lerp(geo0.volume_face, geo1.volume_face),
            area=lerp(geo0.area, geo1.area),
            area_face=lerp(geo0.area_face, geo1.area_face),
            vpr=lerp(geo0.vpr, geo1.vpr),
            vpr_face=lerp(geo0.vpr_face, geo1.vpr_face),
            spr=lerp(geo0.spr, geo1.spr),
            spr_face=lerp(geo0.spr_face, geo1.spr_face),
            g0=lerp(geo0.g0, geo1.g0),
            g1=lerp(geo0.g1, geo1.g1),
            g2=lerp(geo0.g2, geo1.g2),
            g3=lerp(geo0.g3, geo1.g3),
            g2g3_over_rhon=lerp(geo0.g2g3_over_rhon, geo1.g2g3_over_rhon),
            F=lerp(geo0.F, geo1.F),
            F_face=lerp(geo0.F_face, geo1.F_face),
            Phi=lerp(geo0.Phi, geo1.Phi),
            Phi_face=lerp(geo0.Phi_face, geo1.Phi_face),
            Rin=lerp(geo0.Rin, geo1.Rin),
            Rout=lerp(geo0.Rout, geo1.Rout),
            elongation=lerp(geo0.elongation, geo1.elongation),
            triangularity_upper=lerp(geo0.triangularity_upper, geo1.triangularity_upper),
            triangularity_lower=lerp(geo0.triangularity_lower, geo1.triangularity_lower),
            shafranov_shift=lerp(geo0.shafranov_shift, geo1.shafranov_shift),
        )
