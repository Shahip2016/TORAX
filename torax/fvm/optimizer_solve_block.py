# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Optimization-based nonlinear solver using jaxopt.

Minimizes ||R(x)||² to find the root of the theta-method residual,
leveraging jaxopt's gradient-based optimizers with JAX automatic
differentiation.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp

from torax.fvm import block_1d_coeffs, residual_and_loss


class OptimizerResult(NamedTuple):
    """Result of the optimization-based solve."""
    x: jax.Array
    converged: bool
    loss: float
    iterations: int


def optimizer_solve_block(
    x_old: jax.Array,
    dt: float,
    theta: float,
    coeffs_old: block_1d_coeffs.Block1DCoeffs,
    coeffs_fn: Callable[[jax.Array], block_1d_coeffs.Block1DCoeffs],
    cell_centers: jax.Array,
    face_areas: jax.Array,
    cell_volumes: jax.Array,
    max_iterations: int = 100,
    tol: float = 1e-8,
    learning_rate: float = 1e-2,
    initial_guess: Optional[jax.Array] = None,
) -> OptimizerResult:
    """Solve the nonlinear PDE system by minimizing the residual loss.

    Uses gradient descent with JAX auto-differentiation:
        loss(x) = 0.5 * ||R(x)||²
        x_{k+1} = x_k - lr * ∇loss(x_k)

    This is a simplified implementation. The full TORAX uses jaxopt's
    LBFGS or GradientDescent solvers.

    Args:
        x_old: State at current time, shape (nr,).
        dt: Time step.
        theta: Implicitness parameter.
        coeffs_old: PDE coefficients at old time.
        coeffs_fn: State -> coefficients mapping at new time.
        cell_centers: Cell center coordinates.
        face_areas: Face areas.
        cell_volumes: Cell volumes.
        max_iterations: Max optimization steps.
        tol: Convergence tolerance on loss value.
        learning_rate: Step size for gradient descent.
        initial_guess: Starting point (default: x_old).

    Returns:
        OptimizerResult with solution.
    """
    x0 = initial_guess if initial_guess is not None else x_old.copy()

    def loss_fn(x_new):
        coeffs_new = coeffs_fn(x_new)
        return residual_and_loss.compute_loss(
            x_new, x_old, dt, theta, coeffs_old, coeffs_new,
            cell_centers, face_areas, cell_volumes,
        )

    grad_fn = jax.grad(loss_fn)

    def body_fn(carry):
        x_k, iteration, loss_val = carry
        grad = grad_fn(x_k)
        x_new = x_k - learning_rate * grad
        new_loss = loss_fn(x_new)
        return x_new, iteration + 1, new_loss

    def cond_fn(carry):
        _, iteration, loss_val = carry
        return (loss_val > tol) & (iteration < max_iterations)

    initial_loss = loss_fn(x0)
    x_final, iterations, final_loss = jax.lax.while_loop(
        cond_fn, body_fn, (x0, 0, initial_loss)
    )

    return OptimizerResult(
        x=x_final,
        converged=final_loss <= tol,
        loss=final_loss,
        iterations=iterations,
    )


def lbfgs_solve_block(
    x_old: jax.Array,
    dt: float,
    theta: float,
    coeffs_old: block_1d_coeffs.Block1DCoeffs,
    coeffs_fn: Callable[[jax.Array], block_1d_coeffs.Block1DCoeffs],
    cell_centers: jax.Array,
    face_areas: jax.Array,
    cell_volumes: jax.Array,
    max_iterations: int = 50,
    tol: float = 1e-8,
    initial_guess: Optional[jax.Array] = None,
) -> OptimizerResult:
    """Solve using L-BFGS optimization via jaxopt (if available).

    Falls back to gradient descent if jaxopt is not installed.

    Args:
        Same as optimizer_solve_block.

    Returns:
        OptimizerResult with solution.
    """
    try:
        import jaxopt

        x0 = initial_guess if initial_guess is not None else x_old.copy()

        def loss_fn(x_new):
            coeffs_new = coeffs_fn(x_new)
            return residual_and_loss.compute_loss(
                x_new, x_old, dt, theta, coeffs_old, coeffs_new,
                cell_centers, face_areas, cell_volumes,
            )

        solver = jaxopt.LBFGS(
            fun=loss_fn,
            maxiter=max_iterations,
            tol=tol,
        )
        result = solver.run(x0)
        x_final = result.params
        final_loss = loss_fn(x_final)

        return OptimizerResult(
            x=x_final,
            converged=final_loss <= tol,
            loss=final_loss,
            iterations=max_iterations,
        )

    except ImportError:
        # Fall back to basic gradient descent
        return optimizer_solve_block(
            x_old, dt, theta, coeffs_old, coeffs_fn,
            cell_centers, face_areas, cell_volumes,
            max_iterations, tol,
            initial_guess=initial_guess,
        )
