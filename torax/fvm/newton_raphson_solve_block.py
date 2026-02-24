# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Newton-Raphson nonlinear solver for the FVM theta-method equations.

Solves R(x) = 0 using Newton iterations with JAX automatic differentiation
for the Jacobian. Features line search for globalization and timestep
backtracking when convergence fails.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp

from torax.fvm import block_1d_coeffs, residual_and_loss


class NewtonRaphsonResult(NamedTuple):
    """Result of a Newton-Raphson solve."""
    x: jax.Array         # Solution
    converged: bool      # Whether the solver converged
    iterations: int      # Number of iterations used
    residual_norm: float  # Final residual norm


def newton_raphson_solve_block(
    x_old: jax.Array,
    dt: float,
    theta: float,
    coeffs_old: block_1d_coeffs.Block1DCoeffs,
    coeffs_fn: Callable[[jax.Array], block_1d_coeffs.Block1DCoeffs],
    cell_centers: jax.Array,
    face_areas: jax.Array,
    cell_volumes: jax.Array,
    max_iterations: int = 30,
    tol: float = 1e-6,
    line_search: bool = True,
    delta_reduction: float = 0.5,
    initial_guess: Optional[jax.Array] = None,
) -> NewtonRaphsonResult:
    """Solve the nonlinear theta-method system using Newton-Raphson.

    At each iteration:
        1. Evaluate residual R(x_k)
        2. Compute Jacobian J = ∂R/∂x via JAX auto-diff
        3. Solve J * Δx = -R for the Newton step Δx
        4. (Optional) Line search to find step length α
        5. Update x_{k+1} = x_k + α * Δx

    Args:
        x_old: State at current time, shape (nr,).
        dt: Time step size.
        theta: Implicitness parameter.
        coeffs_old: PDE coefficients at old time.
        coeffs_fn: Function mapping state -> PDE coefficients at new time.
            This is where the nonlinearity enters: coefficients depend on
            the solution being solved for.
        cell_centers: Cell center coordinates.
        face_areas: Face areas.
        cell_volumes: Cell volumes.
        max_iterations: Maximum Newton iterations.
        tol: Convergence tolerance on residual norm.
        line_search: Whether to use backtracking line search.
        delta_reduction: Line search step reduction factor.
        initial_guess: Initial guess for x_new (default: x_old).

    Returns:
        NewtonRaphsonResult with solution, convergence status, etc.
    """
    x = initial_guess if initial_guess is not None else x_old.copy()

    def residual_fn(x_new):
        coeffs_new = coeffs_fn(x_new)
        return residual_and_loss.compute_residual(
            x_new, x_old, dt, theta, coeffs_old, coeffs_new,
            cell_centers, face_areas, cell_volumes,
        )

    def body_fn(carry):
        x_k, iteration, converged = carry

        res = residual_fn(x_k)
        res_norm = jnp.sqrt(jnp.sum(res**2))

        # Compute Jacobian via auto-diff.
        # For a 1D problem, the Jacobian is tridiagonal.
        # We exploit this by using solve_tridiagonal from math_utils.
        jacobian = jax.jacobian(residual_fn)(x_k)
        
        # Extract diagonals
        main_diag = jnp.diag(jacobian)
        lower_diag = jnp.diag(jacobian, k=-1)
        upper_diag = jnp.diag(jacobian, k=1)
        
        # Pad lower/upper to match solver expectations (length nr)
        lower_diag = jnp.concatenate([jnp.zeros(1), lower_diag])
        upper_diag = jnp.concatenate([upper_diag, jnp.zeros(1)])

        # Solve J * dx = -R in O(N)
        from torax.math_utils import solve_tridiagonal
        dx = solve_tridiagonal(
            lower_diag,
            main_diag + 1e-12, # Small regularization
            upper_diag,
            -res,
        )

        # Line search
        def line_search_step(alpha):
            x_trial = x_k + alpha * dx
            res_trial = residual_fn(x_trial)
            return jnp.sqrt(jnp.sum(res_trial**2))

        alpha = jnp.array(1.0)
        if line_search:
            # Backtracking: reduce alpha until ||R|| decreases
            def ls_body(ls_carry):
                alpha_ls, _ = ls_carry
                trial_norm = line_search_step(alpha_ls)
                alpha_new = jnp.where(
                    trial_norm < res_norm,
                    alpha_ls,
                    alpha_ls * delta_reduction,
                )
                return alpha_new, trial_norm

            def ls_cond(ls_carry):
                alpha_ls, trial_norm = ls_carry
                # Continue if trial norm is not better AND we haven't shrunk too much
                return (trial_norm >= res_norm) & (alpha_ls > 1e-4)

            alpha, _ = jax.lax.while_loop(
                ls_cond, ls_body, (jnp.array(1.0), res_norm + 1.0)
            )

        x_new = x_k + alpha * dx
        converged_now = res_norm < tol
        return x_new, iteration + 1, converged_now

    def cond_fn(carry):
        _, iteration, converged = carry
        return (~converged) & (iteration < max_iterations)

    x_final, iterations, converged = jax.lax.while_loop(
        cond_fn, body_fn, (x, 0, False)
    )

    final_res = residual_fn(x_final)
    final_norm = jnp.sqrt(jnp.sum(final_res**2))

    return NewtonRaphsonResult(
        x=x_final,
        converged=converged,
        iterations=iterations,
        residual_norm=final_norm,
    )
