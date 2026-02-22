# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Standard geometry from CHEASE/EQDSK equilibrium data.

Constructs a Geometry object from MHD equilibrium output provided by
CHEASE, FBT, or EQDSK format files. Interpolates all geometric quantities
onto the TORAX radial grid.
"""

from __future__ import annotations

from typing import Optional
import numpy as np

import jax.numpy as jnp

from torax.geometry.geometry import Geometry
from torax import math_utils


def build_standard_geometry_from_arrays(
    nr: int,
    Rmaj: float,
    Rmin: float,
    B0: float,
    rho_in: np.ndarray,
    vpr_in: np.ndarray,
    spr_in: np.ndarray,
    F_in: np.ndarray,
    Phi_in: np.ndarray,
    Rin_in: np.ndarray,
    Rout_in: np.ndarray,
    elongation_in: np.ndarray,
    triangularity_upper_in: np.ndarray,
    triangularity_lower_in: np.ndarray,
    shafranov_shift_in: np.ndarray,
    g0_in: Optional[np.ndarray] = None,
    g1_in: Optional[np.ndarray] = None,
    g2_in: Optional[np.ndarray] = None,
    g3_in: Optional[np.ndarray] = None,
) -> Geometry:
    """Build a standard geometry from equilibrium arrays.

    All input arrays are on the equilibrium grid (rho_in). They are
    interpolated onto the TORAX grid defined by nr cells.

    Args:
        nr: Number of radial cells.
        Rmaj: Major radius [m].
        Rmin: Minor radius [m].
        B0: Toroidal field [T].
        rho_in: Input normalized rho grid.
        vpr_in: dV/dρ values.
        spr_in: dS/dρ values.
        F_in: R*B_phi values.
        Phi_in: Toroidal flux values.
        Rin_in: Inner flux surface R values.
        Rout_in: Outer flux surface R values.
        elongation_in: Elongation values.
        triangularity_upper_in: Upper triangularity values.
        triangularity_lower_in: Lower triangularity values.
        shafranov_shift_in: Shafranov shift values.
        g0_in: Optional <1/R²> metric coefficient.
        g1_in: Optional <|∇ρ|²/R²> metric coefficient.
        g2_in: Optional <|∇ρ|²> metric coefficient.
        g3_in: Optional <1> metric coefficient.

    Returns:
        Geometry object on the TORAX grid.
    """
    rho_cell, rho_face, drho = math_utils.build_uniform_grid(nr)

    # Interpolate all quantities onto TORAX grid
    def interp_cell(arr):
        return jnp.interp(rho_cell, jnp.array(rho_in), jnp.array(arr))

    def interp_face(arr):
        return jnp.interp(rho_face, jnp.array(rho_in), jnp.array(arr))

    vpr = interp_cell(vpr_in)
    vpr_face = interp_face(vpr_in)
    spr = interp_cell(spr_in)
    spr_face = interp_face(spr_in)
    F = interp_cell(F_in)
    F_face = interp_face(F_in)
    Phi = interp_cell(Phi_in)
    Phi_face = interp_face(Phi_in)
    Rin = interp_cell(Rin_in)
    Rout = interp_cell(Rout_in)
    elongation = interp_cell(elongation_in)
    tri_upper = interp_cell(triangularity_upper_in)
    tri_lower = interp_cell(triangularity_lower_in)
    shafranov = interp_cell(shafranov_shift_in)

    # Volume and area via integration of V' and cross-sectional area
    volume = math_utils.cumulative_trapezoid(vpr, rho_cell)
    volume_face = math_utils.cumulative_trapezoid(vpr_face, rho_face)
    r_cell = rho_cell * Rmin
    area = jnp.pi * r_cell**2 * elongation
    area_face = jnp.pi * (rho_face * Rmin)**2 * interp_face(elongation_in)

    # Metric coefficients
    if g0_in is not None:
        g0 = interp_cell(g0_in)
    else:
        g0 = jnp.ones(nr) / Rmaj**2

    if g1_in is not None:
        g1 = interp_cell(g1_in)
    else:
        g1 = jnp.ones(nr) / (Rmin**2 * Rmaj**2 + 1e-30)

    if g2_in is not None:
        g2 = interp_cell(g2_in)
    else:
        g2 = jnp.ones(nr) / (Rmin**2 + 1e-30)

    if g3_in is not None:
        g3 = interp_cell(g3_in)
    else:
        g3 = jnp.ones(nr)

    # g2g3_over_rhon at faces
    g2_face_val = jnp.ones(nr + 1) / (Rmin**2 + 1e-30) if g2_in is None else interp_face(g2_in)
    g3_face_val = jnp.ones(nr + 1) if g3_in is None else interp_face(g3_in)
    g2g3_over_rhon = g2_face_val * g3_face_val / (rho_face + 1e-30)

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
        elongation=elongation,
        triangularity_upper=tri_upper,
        triangularity_lower=tri_lower,
        shafranov_shift=shafranov,
    )
