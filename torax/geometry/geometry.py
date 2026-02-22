# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Geometry base class for tokamak flux-surface-averaged quantities.

The Geometry class encapsulates all geometric information needed by the
transport solver: volumes, areas, metric coefficients, and toroidal
geometry parameters. All quantities are defined on the 1D radial grid
(normalized toroidal flux coordinate ρ).
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp


@chex.dataclass
class Geometry:
    """Flux-surface-averaged geometric quantities for the transport equations.

    TORAX operates on a 1D radial grid parameterized by the normalized
    toroidal flux coordinate ρ (rho_norm). The Geometry object stores
    all the metric and geometric quantities that appear in the
    flux-surface-averaged transport equations.

    Attributes:
        nr: Number of radial cells.
        rho_cell: Normalized toroidal flux coordinate at cell centers, shape (nr,).
        rho_face: Normalized toroidal flux coordinate at faces, shape (nr+1,).
        drho: Cell widths in ρ, shape (nr,).
        Rmaj: Major radius [m].
        Rmin: Minor radius [m].
        B0: On-axis toroidal magnetic field [T].
        volume: Cell volumes (flux-surface volume elements) [m³], shape (nr,).
        volume_face: Volume at faces [m³], shape (nr+1,).
        area: Flux surface area elements [m²], shape (nr,).
        area_face: Area at faces [m²], shape (nr+1,).
        vpr: dV/dρ (volume derivative), shape (nr,).
        vpr_face: dV/dρ at faces, shape (nr+1,).
        spr: dS/dρ (surface derivative), shape (nr,).
        spr_face: dS/dρ at faces, shape (nr+1,).
        g0: <1/R²> flux-surface average, shape (nr,).
        g1: <|∇ρ|²/R²> flux-surface average, shape (nr,).
        g2: <|∇ρ|²> flux-surface average, shape (nr,).
        g3: <1> = 1 flux-surface average, shape (nr,).
        g2g3_over_rhon: g2*g3/(ρ*area_face), metric term, shape (nr+1,).
        F: R*B_phi, poloidal current function [T·m], shape (nr,).
        F_face: F at faces, shape (nr+1,).
        Phi: Toroidal magnetic flux [Wb], shape (nr,).
        Phi_face: Toroidal flux at faces [Wb], shape (nr+1,).
        Rin: Inner radius of flux surface [m], shape (nr,).
        Rout: Outer radius of flux surface [m], shape (nr,).
        elongation: Plasma elongation κ, shape (nr,).
        triangularity_upper: Upper triangularity δ_u, shape (nr,).
        triangularity_lower: Lower triangularity δ_l, shape (nr,).
        shafranov_shift: Shafranov shift Δ [m], shape (nr,).
    """
    # Grid
    nr: int
    rho_cell: jax.Array
    rho_face: jax.Array
    drho: jax.Array

    # Machine parameters
    Rmaj: float
    Rmin: float
    B0: float

    # Volume and area elements
    volume: jax.Array
    volume_face: jax.Array
    area: jax.Array
    area_face: jax.Array
    vpr: jax.Array
    vpr_face: jax.Array
    spr: jax.Array
    spr_face: jax.Array

    # Metric coefficients (flux-surface averages)
    g0: jax.Array  # <1/R²>
    g1: jax.Array  # <|∇ρ|²/R²>
    g2: jax.Array  # <|∇ρ|²>
    g3: jax.Array  # <1>

    g2g3_over_rhon: jax.Array  # g2*g3/(ρ*area_face) at faces

    # Poloidal current function and toroidal flux
    F: jax.Array
    F_face: jax.Array
    Phi: jax.Array
    Phi_face: jax.Array

    # Flux surface geometry
    Rin: jax.Array
    Rout: jax.Array
    elongation: jax.Array
    triangularity_upper: jax.Array
    triangularity_lower: jax.Array
    shafranov_shift: jax.Array

    @property
    def rho_b(self) -> float:
        """Boundary value of the unnormalized ρ coordinate."""
        return self.Rmin

    @property
    def psi_norm_face(self) -> jax.Array:
        """Normalized poloidal flux at faces."""
        return self.rho_face**2

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio R/a."""
        return self.Rmaj / (self.Rmin + 1e-30)

    @property
    def inverse_aspect_ratio(self) -> jax.Array:
        """Local inverse aspect ratio ε = r/R at cell centers."""
        return self.rho_cell * self.Rmin / self.Rmaj

    @property
    def trapped_fraction(self) -> jax.Array:
        """Approximate trapped particle fraction.

        Uses the simple estimate: f_t ≈ 1.46 * sqrt(ε) for large aspect ratio.
        """
        eps = self.inverse_aspect_ratio
        return 1.46 * jnp.sqrt(eps + 1e-30)
