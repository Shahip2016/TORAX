# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JAX-compatible math utility functions for TORAX.

Provides tridiagonal solvers, interpolation routines, and cell/face
averaging functions used by the finite-volume method library.
"""

from __future__ import annotations

import functools
from typing import Optional

import jax
import jax.numpy as jnp


def tridiagonal_solve(
    lower: jax.Array,
    main: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
) -> jax.Array:
    """Solve a tridiagonal linear system using the Thomas algorithm.

    Solves Ax = rhs where A is a tridiagonal matrix defined by its
    lower, main, and upper diagonals.

    This is a JAX-compatible, JIT-compilable implementation using
    `jax.lax.scan` for the forward and backward sweeps.

    Args:
        lower: Sub-diagonal elements, length n-1.
        main: Main diagonal elements, length n.
        upper: Super-diagonal elements, length n-1.
        rhs: Right-hand side vector, length n.

    Returns:
        Solution vector x, length n.
    """
    n = main.shape[0]

    # Pad lower and upper to length n for uniform indexing
    lower_pad = jnp.concatenate([jnp.array([0.0]), lower])
    upper_pad = jnp.concatenate([upper, jnp.array([0.0])])

    # Forward elimination
    def forward_step(carry, i):
        c_prev, d_prev, main_mod = carry
        w = lower_pad[i] / (main_mod + 1e-30)
        main_new = main[i] - w * c_prev
        d_new = rhs[i] - w * d_prev
        c_new = upper_pad[i]
        return (c_new, d_new, main_new), (main_new, d_new)

    init_carry = (upper_pad[0], rhs[0], main[0])
    indices = jnp.arange(1, n)
    _, (mains_mod, ds_mod) = jax.lax.scan(forward_step, init_carry, indices)

    # Prepend the initial values
    all_mains = jnp.concatenate([main[0:1], mains_mod])
    all_ds = jnp.concatenate([rhs[0:1], ds_mod])

    # Backward substitution
    x_last = all_ds[-1] / (all_mains[-1] + 1e-30)

    def backward_step(x_next, i):
        x_i = (all_ds[i] - upper_pad[i] * x_next) / (all_mains[i] + 1e-30)
        return x_i, x_i

    indices_rev = jnp.arange(n - 2, -1, -1)
    _, x_rev = jax.lax.scan(backward_step, x_last, indices_rev)

    x = jnp.concatenate([jnp.flip(x_rev), jnp.array([x_last])])
    return x


def block_tridiagonal_solve(
    lower_blocks: jax.Array,
    main_blocks: jax.Array,
    upper_blocks: jax.Array,
    rhs_blocks: jax.Array,
) -> jax.Array:
    """Solve a block tridiagonal system for coupled PDEs.

    Each block is an (m x m) matrix where m is the number of coupled
    equations. The system has n block rows.

    Args:
        lower_blocks: Shape (n-1, m, m) sub-diagonal blocks.
        main_blocks: Shape (n, m, m) main diagonal blocks.
        upper_blocks: Shape (n-1, m, m) super-diagonal blocks.
        rhs_blocks: Shape (n, m) right-hand side.

    Returns:
        Solution shape (n, m).
    """
    n, m = rhs_blocks.shape

    # Forward elimination with block operations
    def forward_step(carry, i):
        U_prev, d_prev, M_prev = carry
        # W = L_i * M_prev^{-1}
        W = lower_blocks[i - 1] @ jnp.linalg.inv(M_prev + 1e-30 * jnp.eye(m))
        M_new = main_blocks[i] - W @ U_prev
        d_new = rhs_blocks[i] - W @ d_prev
        U_new = jnp.where(i < n - 1, upper_blocks[jnp.minimum(i, n - 2)], jnp.zeros((m, m)))
        return (U_new, d_new, M_new), (M_new, d_new)

    init_U = jnp.where(n > 1, upper_blocks[0], jnp.zeros((m, m)))
    init_carry = (init_U, rhs_blocks[0], main_blocks[0])
    indices = jnp.arange(1, n)
    _, (all_M, all_d) = jax.lax.scan(forward_step, init_carry, indices)

    all_M = jnp.concatenate([main_blocks[0:1], all_M], axis=0)
    all_d = jnp.concatenate([rhs_blocks[0:1], all_d], axis=0)

    # Backward substitution
    x_last = jnp.linalg.solve(all_M[-1] + 1e-30 * jnp.eye(m), all_d[-1])

    def backward_step(x_next, i):
        rhs_i = all_d[i] - upper_blocks[i] @ x_next
        x_i = jnp.linalg.solve(all_M[i] + 1e-30 * jnp.eye(m), rhs_i)
        return x_i, x_i

    indices_rev = jnp.arange(n - 2, -1, -1)
    _, x_rev = jax.lax.scan(backward_step, x_last, indices_rev)

    x = jnp.concatenate([jnp.flip(x_rev, axis=0), x_last[None, :]], axis=0)
    return x


def cell_to_face(
    cell_values: jax.Array,
    method: str = "arithmetic",
) -> jax.Array:
    """Interpolate cell-centered values to face-centered values.

    For n cells, produces n+1 face values (including boundaries).

    Args:
        cell_values: Values at cell centers, shape (n,).
        method: Interpolation method, one of "arithmetic" or "harmonic".

    Returns:
        Values at cell faces, shape (n+1,).
    """
    if method == "harmonic":
        interior = 2.0 * cell_values[:-1] * cell_values[1:] / (
            cell_values[:-1] + cell_values[1:] + 1e-30
        )
    else:  # arithmetic
        interior = 0.5 * (cell_values[:-1] + cell_values[1:])

    # Boundary faces: extrapolate
    left = cell_values[0:1]
    right = cell_values[-1:]
    return jnp.concatenate([left, interior, right])


def face_to_cell(face_values: jax.Array) -> jax.Array:
    """Average face-centered values to cell centers.

    Args:
        face_values: Values at faces, shape (n+1,).

    Returns:
        Values at cell centers, shape (n,).
    """
    return 0.5 * (face_values[:-1] + face_values[1:])


def gradient_on_faces(
    cell_values: jax.Array,
    cell_centers: jax.Array,
) -> jax.Array:
    """Compute the gradient at cell faces from cell-centered values.

    Uses centered differences at interior faces. Shape: (n+1,) from (n,) inputs.

    Args:
        cell_values: Values at cell centers, shape (n,).
        cell_centers: Cell center coordinates, shape (n,).

    Returns:
        Gradient at faces, shape (n+1,).
    """
    dr = jnp.diff(cell_centers)
    interior_grad = jnp.diff(cell_values) / (dr + 1e-30)

    # Boundary gradients: zero-gradient (Neumann default)
    left_grad = jnp.array([0.0])
    right_grad = jnp.array([0.0])
    return jnp.concatenate([left_grad, interior_grad, right_grad])


def linear_interpolation(
    x: jax.Array,
    xp: jax.Array,
    fp: jax.Array,
) -> jax.Array:
    """JAX-compatible linear interpolation (like numpy.interp).

    Args:
        x: Points at which to evaluate, shape (m,).
        xp: Known x (abscissa), sorted ascending, shape (n,).
        fp: Known f(x) values, shape (n,).

    Returns:
        Interpolated values, shape (m,).
    """
    return jnp.interp(x, xp, fp)


def cumulative_trapezoid(
    y: jax.Array,
    x: jax.Array,
) -> jax.Array:
    """Cumulative trapezoidal integration.

    Args:
        y: Integrand values, shape (n,).
        x: Abscissa, shape (n,).

    Returns:
        Cumulative integral, shape (n,), starting from 0.
    """
    dx = jnp.diff(x)
    increments = 0.5 * (y[:-1] + y[1:]) * dx
    result = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(increments)])
    return result


def build_uniform_grid(nr: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build a uniform 1D radial grid.

    Args:
        nr: Number of radial cells.

    Returns:
        Tuple of (cell_centers, face_centers, cell_widths).
        cell_centers: shape (nr,), face_centers: shape (nr+1,),
        cell_widths: shape (nr,).
    """
    face_centers = jnp.linspace(0.0, 1.0, nr + 1)
    cell_centers = 0.5 * (face_centers[:-1] + face_centers[1:])
    cell_widths = jnp.diff(face_centers)
    return cell_centers, face_centers, cell_widths
