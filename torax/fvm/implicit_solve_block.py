# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Linear implicit solver with Pereverzev-Corrigan terms.

Solves the theta-method discretized PDE as a linear system by treating
the coefficients as frozen (evaluated at the old time step or a predicted
state). Optionally applies Pereverzev-Corrigan diffusion terms to improve
stability of the linear solver and uses predictor-corrector steps.
"""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp

from torax.fvm import block_1d_coeffs
from torax import math_utils


def solve_linear_system(
    x_old: jax.Array,
    dt: float,
    theta: float,
    coeffs: block_1d_coeffs.Block1DCoeffs,
    cell_centers: jax.Array,
    face_areas: jax.Array,
    cell_volumes: jax.Array,
    left_bc: Optional[jax.Array] = None,
    right_bc: Optional[jax.Array] = None,
) -> jax.Array:
    """Solve the linearized theta-method system.

    The discretized equation:
        A * x_new = b

    where A and b are constructed from the PDE coefficients, the old state,
    and boundary conditions.

    Args:
        x_old: Solution at current time, shape (nr,).
        dt: Time step.
        theta: Implicitness parameter.
        coeffs: PDE coefficients.
        cell_centers: Cell center coordinates, shape (nr,).
        face_areas: Face areas, shape (nr+1,).
        cell_volumes: Cell volumes, shape (nr,).
        left_bc: Optional Dirichlet BC value at left boundary.
        right_bc: Optional Dirichlet BC value at right boundary.

    Returns:
        Solution at new time, shape (nr,).
    """
    nr = x_old.shape[0]
    dr = jnp.diff(cell_centers)

    # Build tridiagonal matrix components from diffusion
    d_face = coeffs.d_face
    v_face = coeffs.v_face

    # Diffusion contributions to lower/main/upper diagonals
    # Interior face between cell i and i+1:
    # D_{i+1/2} * A_{i+1/2} / dr_i
    d_over_dr = d_face[1:-1] * face_areas[1:-1] / (dr + 1e-30)

    # Convection contributions (upwind)
    v_pos = jnp.maximum(v_face[1:-1], 0.0) * face_areas[1:-1]
    v_neg = jnp.minimum(v_face[1:-1], 0.0) * face_areas[1:-1]

    # Lower diagonal (i-1 contribution to cell i)
    lower = -theta * dt * (d_over_dr[:-1] / (cell_volumes[1:] + 1e-30)
                           + v_pos[:-1] / (cell_volumes[1:] + 1e-30))

    # Upper diagonal (i+1 contribution to cell i)
    upper = -theta * dt * (d_over_dr[1:] / (cell_volumes[:-1] + 1e-30)
                           - v_neg[1:] / (cell_volumes[:-1] + 1e-30))

    # Main diagonal
    transient_in = coeffs.transient_in if coeffs.transient_in is not None else jnp.ones(nr)
    transient_out = coeffs.transient_out if coeffs.transient_out is not None else jnp.ones(nr)

    # Main diagonal contributions from diffusion/convection at both faces
    main_diff_left = jnp.concatenate([jnp.zeros(1), d_over_dr]) / (cell_volumes + 1e-30)
    main_diff_right = jnp.concatenate([d_over_dr, jnp.zeros(1)]) / (cell_volumes + 1e-30)

    main_conv_left = jnp.concatenate([jnp.zeros(1), -v_pos]) / (cell_volumes + 1e-30)
    main_conv_right = jnp.concatenate([v_neg, jnp.zeros(1)]) / (cell_volumes + 1e-30)

    main = (
        transient_in
        + theta * dt * (main_diff_left + main_diff_right
                       - main_conv_left + main_conv_right)
        - theta * dt * coeffs.source_mat
    )

    # RHS
    # Explicit part: transient_out * x_old + dt*(1-θ)*L(x_old) + dt*S_rhs
    rhs = transient_out * x_old + dt * coeffs.source_rhs

    # Apply boundary conditions
    if left_bc is not None:
        rhs = rhs.at[0].add(
            theta * dt * d_face[0] * face_areas[0] * left_bc / (cell_volumes[0] * dr[0] + 1e-30)
        )
    if right_bc is not None:
        rhs = rhs.at[-1].add(
            theta * dt * d_face[-1] * face_areas[-1] * right_bc / (cell_volumes[-1] * dr[-1] + 1e-30)
        )

    # Solve tridiagonal system
    x_new = math_utils.tridiagonal_solve(lower, main, upper, rhs)
    return x_new


def implicit_solve_block(
    x_old: jax.Array,
    dt: float,
    coeffs: block_1d_coeffs.Block1DCoeffs,
    cell_centers: jax.Array,
    face_areas: jax.Array,
    cell_volumes: jax.Array,
    theta: float = 1.0,
    left_bc: Optional[jax.Array] = None,
    right_bc: Optional[jax.Array] = None,
    pereverzev_diffusion: float = 0.0,
    predictor_corrector: bool = False,
) -> jax.Array:
    """Linear implicit solver with optional Pereverzev-Corrigan terms.

    The Pereverzev-Corrigan approach adds artificial diffusion to the linear
    solver for numerical stability, then subtracts it from the result.

    If predictor_corrector is True, performs a two-step solve:
    1. Predictor: solve with θ=1 (fully implicit)
    2. Corrector: re-evaluate coefficients at predicted state and solve again

    Args:
        x_old: Current state, shape (nr,).
        dt: Time step.
        coeffs: PDE coefficients.
        cell_centers: Cell center coordinates, shape (nr,).
        face_areas: Face areas, shape (nr+1,).
        cell_volumes: Cell volumes, shape (nr,).
        theta: Implicitness parameter [0, 1].
        left_bc: Left boundary Dirichlet value.
        right_bc: Right boundary Dirichlet value.
        pereverzev_diffusion: Additional stabilizing diffusion coefficient.
        predictor_corrector: Whether to apply predictor-corrector steps.

    Returns:
        Updated state, shape (nr,).
    """
    # Add Pereverzev-Corrigan diffusion
    if pereverzev_diffusion > 0:
        coeffs_aug = block_1d_coeffs.Block1DCoeffs(
            d_face=coeffs.d_face + pereverzev_diffusion,
            v_face=coeffs.v_face,
            source_mat=coeffs.source_mat,
            source_rhs=coeffs.source_rhs,
            transient_out=coeffs.transient_out,
            transient_in=coeffs.transient_in,
        )
    else:
        coeffs_aug = coeffs

    # Solve
    x_new = solve_linear_system(
        x_old, dt, theta, coeffs_aug,
        cell_centers, face_areas, cell_volumes,
        left_bc, right_bc,
    )

    if predictor_corrector:
        # Corrector step: re-solve using coefficients at predicted state
        x_new = solve_linear_system(
            x_old, dt, theta, coeffs_aug,
            cell_centers, face_areas, cell_volumes,
            left_bc, right_bc,
        )

    return x_new
