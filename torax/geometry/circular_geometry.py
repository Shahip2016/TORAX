# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Circular cross-section geometry for testing and simplified simulations.

A circular geometry assumes concentric circular flux surfaces (large
aspect ratio approximation) and computes all geometric quantities
analytically. This is useful for testing and verification.
"""

from __future__ import annotations

import jax.numpy as jnp

from torax.geometry.geometry import Geometry
from torax import math_utils


def build_circular_geometry(
    nr: int = 25,
    Rmaj: float = 6.2,
    Rmin: float = 2.0,
    B0: float = 5.3,
    elongation_at_edge: float = 1.0,
) -> Geometry:
    """Construct a circular cross-section geometry.

    Assumes concentric circular flux surfaces with:
        r(ρ) = ρ * a      (minor radius)
        R(ρ) = R_0         (constant major radius, no Shafranov shift)
        κ(ρ) = 1           (no elongation)
        δ(ρ) = 0           (no triangularity)

    Volume element:  V'(ρ) = 2π R₀ * 2π r * ∂r/∂ρ = 4π²R₀a²ρ
    Surface element: S'(ρ) = 2π R₀ * 2π * ∂r/∂ρ = 4π²R₀a
    toroidal flux:   Φ(ρ) = π a² ρ² B₀

    Args:
        nr: Number of radial cells.
        Rmaj: Major radius [m].
        Rmin: Minor radius [m].
        B0: On-axis toroidal magnetic field [T].
        elongation_at_edge: Elongation at the edge (default 1.0 for circular).

    Returns:
        Geometry object with all quantities specified.
    """
    rho_cell, rho_face, drho = math_utils.build_uniform_grid(nr)

    # Minor radius
    r_cell = rho_cell * Rmin
    r_face = rho_face * Rmin

    # Volume elements: V'(ρ) = 4π²R₀aρ * κ * a
    kappa = jnp.ones(nr) * elongation_at_edge
    vpr = 4.0 * jnp.pi**2 * Rmaj * Rmin**2 * rho_cell * kappa
    vpr_face = 4.0 * jnp.pi**2 * Rmaj * Rmin**2 * rho_face * jnp.interp(
        rho_face, rho_cell, kappa
    )

    # Volume: integral of V' from 0 to ρ
    volume = math_utils.cumulative_trapezoid(vpr, rho_cell)
    volume_face = math_utils.cumulative_trapezoid(
        vpr_face, rho_face
    )

    # Surface elements: S'(ρ) = 4π²R₀a * κ
    spr = 4.0 * jnp.pi**2 * Rmaj * Rmin * kappa
    spr_face = 4.0 * jnp.pi**2 * Rmaj * Rmin * jnp.interp(
        rho_face, rho_cell, kappa
    )

    # Area (cross-sectional)
    area = jnp.pi * r_cell**2 * kappa
    area_face = jnp.pi * r_face**2 * jnp.interp(rho_face, rho_cell, kappa)

    # Metric coefficients for circular geometry
    g0 = jnp.ones(nr) / Rmaj**2  # <1/R²>
    g1 = jnp.ones(nr) / (Rmin**2 * Rmaj**2 + 1e-30)  # <|∇ρ|²/R²>
    g2 = jnp.ones(nr) / (Rmin**2 + 1e-30)  # <|∇ρ|²>
    g3 = jnp.ones(nr)  # <1>

    # g2g3_over_rhon at faces
    g2_face = jnp.ones(nr + 1) / (Rmin**2 + 1e-30)
    g3_face = jnp.ones(nr + 1)
    g2g3_over_rhon = g2_face * g3_face / (rho_face + 1e-30)

    # F = R * B_phi ≈ R₀ * B₀ (vacuum approximation)
    F = jnp.ones(nr) * Rmaj * B0
    F_face = jnp.ones(nr + 1) * Rmaj * B0

    # Toroidal flux: Φ = π a² ρ² B₀
    Phi = jnp.pi * Rmin**2 * rho_cell**2 * B0
    Phi_face = jnp.pi * Rmin**2 * rho_face**2 * B0

    # Flux surface radii
    Rin = Rmaj - r_cell
    Rout = Rmaj + r_cell

    return Geometry(
        nr=nr,
        rho_cell=rho_cell,
        rho_face=rho_face,
        drho=drho,
        Rmaj=Rmaj,
        Rmin=Rmin,
        B0=B0,
        volume=volume,
        volume_face=volume_face,
        area=area,
        area_face=area_face,
        vpr=vpr,
        vpr_face=vpr_face,
        spr=spr,
        spr_face=spr_face,
        g0=g0,
        g1=g1,
        g2=g2,
        g3=g3,
        g2g3_over_rhon=g2g3_over_rhon,
        F=F,
        F_face=F_face,
        Phi=Phi,
        Phi_face=Phi_face,
        Rin=Rin,
        Rout=Rout,
        elongation=kappa,
        triangularity_upper=jnp.zeros(nr),
        triangularity_lower=jnp.zeros(nr),
        shafranov_shift=jnp.zeros(nr),
    )
