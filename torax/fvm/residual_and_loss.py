# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Residual and loss functions for the theta-method time discretization.

The theta-method discretizes the PDE:
    ∂u/∂t = L(u, t)
as:
    (u^{n+1} - u^n) / dt = (1-θ)*L(u^n) + θ*L(u^{n+1})

where θ ∈ [0,1] controls the implicitness (θ=0: explicit, θ=1: fully implicit,
θ=0.5: Crank-Nicolson).

The residual function computes R(u^{n+1}) = 0 for the nonlinear solvers.
The loss function computes ||R||² for the optimizer-based solver.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax.fvm import block_1d_coeffs, cell_variable


def compute_diffusion_flux(
    u: jax.Array,
    d_face: jax.Array,
    cell_centers: jax.Array,
    face_areas: jax.Array,
) -> jax.Array:
    """Compute diffusive flux at faces: -D * dφ/dr * A_face.

    Args:
        u: Cell-centered values, shape (nr,).
        d_face: Diffusion coefficient at faces, shape (nr+1,).
        cell_centers: Cell center coordinates, shape (nr,).
        face_areas: Face areas, shape (nr+1,).

    Returns:
        Diffusive flux at faces, shape (nr+1,).
    """
    nr = u.shape[0]
    dr = jnp.diff(cell_centers)

    # Pre-allocate gradient array to avoid multiple concatenations
    grad = jnp.zeros(nr + 1, dtype=u.dtype)
    # Interior gradients
    grad = grad.at[1:-1].set(jnp.diff(u) / (dr + 1e-30))

    return -d_face * grad * face_areas


def compute_convection_flux(
    u: jax.Array,
    v_face: jax.Array,
    face_areas: jax.Array,
) -> jax.Array:
    """Compute convective flux at faces using upwind scheme: V * u * A_face.

    Args:
        u: Cell-centered values, shape (nr,).
        v_face: Convection velocity at faces, shape (nr+1,).
        face_areas: Face areas, shape (nr+1,).

    Returns:
        Convective flux at faces, shape (nr+1,).
    """
    nr = u.shape[0]
    # Efficient upwind without full concatenation
    # Flux[i] = v[i] * u_upwind[i] * area[i]
    
    # u_upwind depends on sign of v
    # Assuming v_face has shape (nr+1,)
    # u index for v >= 0: [0, 0, 1, 2, ..., nr-1]
    # u index for v < 0: [0, 1, 2, ..., nr-1, nr-1]
    
    indices_pos = jnp.clip(jnp.arange(nr + 1) - 1, 0, nr - 1)
    indices_neg = jnp.clip(jnp.arange(nr + 1), 0, nr - 1)
    
    u_upwind = jnp.where(v_face >= 0, u[indices_pos], u[indices_neg])
    
    return v_face * u_upwind * face_areas


def compute_residual(
    x_new: jax.Array,
    x_old: jax.Array,
    dt: float,
    theta: float,
    coeffs_old: block_1d_coeffs.Block1DCoeffs,
    coeffs_new: block_1d_coeffs.Block1DCoeffs,
    cell_centers: jax.Array,
    face_areas: jax.Array,
    cell_volumes: jax.Array,
) -> jax.Array:
    """Compute the theta-method residual R(x_new) = 0.

    R = transient_in * x_new - transient_out * x_old
        - dt * [(1-θ)*L(x_old, coeffs_old) + θ*L(x_new, coeffs_new)]

    where L(x, c) = -(1/V)*div(flux) + S_mat*x + S_rhs

    Args:
        x_new: Candidate solution at t + dt, shape (nr,).
        x_old: Solution at t, shape (nr,).
        dt: Time step size.
        theta: Implicitness parameter (0=explicit, 1=fully implicit).
        coeffs_old: PDE coefficients at time t.
        coeffs_new: PDE coefficients at time t + dt.
        cell_centers: Cell center coordinates, shape (nr,).
        face_areas: Face areas, shape (nr+1,).
        cell_volumes: Cell volumes, shape (nr,).

    Returns:
        Residual vector, shape (nr,).
    """
    def spatial_operator(u, coeffs):
        """Compute L(u) = source terms + divergence of fluxes."""
        diff_flux = compute_diffusion_flux(u, coeffs.d_face, cell_centers, face_areas)
        conv_flux = compute_convection_flux(u, coeffs.v_face, face_areas)

        # Net flux into each cell: flux[i] - flux[i+1]
        total_flux = diff_flux + conv_flux
        div_flux = (total_flux[:-1] - total_flux[1:]) / (cell_volumes + 1e-30)

        return div_flux + coeffs.source_mat * u + coeffs.source_rhs

    L_old = spatial_operator(x_old, coeffs_old)
    L_new = spatial_operator(x_new, coeffs_new)

    transient_in = coeffs_new.transient_in if coeffs_new.transient_in is not None else jnp.ones_like(x_new)
    transient_out = coeffs_old.transient_out if coeffs_old.transient_out is not None else jnp.ones_like(x_old)

    residual = (
        transient_in * x_new - transient_out * x_old
        - dt * ((1.0 - theta) * L_old + theta * L_new)
    )
    return residual


def compute_loss(
    x_new: jax.Array,
    x_old: jax.Array,
    dt: float,
    theta: float,
    coeffs_old: block_1d_coeffs.Block1DCoeffs,
    coeffs_new: block_1d_coeffs.Block1DCoeffs,
    cell_centers: jax.Array,
    face_areas: jax.Array,
    cell_volumes: jax.Array,
) -> jax.Array:
    """Compute the squared L2 norm of the residual for the optimizer solver.

    loss = 0.5 * ||R(x_new)||²

    Args:
        Same as compute_residual.

    Returns:
        Scalar loss value.
    """
    residual = compute_residual(
        x_new, x_old, dt, theta, coeffs_old, coeffs_new,
        cell_centers, face_areas, cell_volumes,
    )
    return 0.5 * jnp.sum(residual**2)
