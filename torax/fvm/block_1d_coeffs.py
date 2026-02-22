# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Block1DCoeffs: container for PDE coefficients in the FVM discretization.

These coefficients describe the 1D convection-diffusion equation:
    ∂u/∂t = ∂/∂x(D * ∂u/∂x) - ∂/∂x(V * u) + S_impl * u + S_expl

where D is diffusion, V is convection, S_impl is the implicit source
coefficient, and S_expl is the explicit source.
"""

from __future__ import annotations

from typing import Optional

import chex
import jax
import jax.numpy as jnp


@chex.dataclass
class Block1DCoeffs:
    """Container for coefficient arrays of the 1D transport PDE.

    The FVM library solves a system of coupled convection-diffusion PDEs.
    Block1DCoeffs holds the spatially-resolved coefficients for one such
    equation on the 1D radial grid.

    All diffusion and convection coefficients are defined at cell faces
    (shape nr+1). Source coefficients are defined at cell centers (shape nr).

    Attributes:
        d_face: Diffusion coefficient at faces [m²/s], shape (nr+1,).
        v_face: Convection coefficient at faces [m/s], shape (nr+1,).
        source_mat: Implicit (matrix) source coefficient [1/s], shape (nr,).
            Multiplied by the variable value in the matrix equation.
        source_rhs: Explicit (right-hand-side) source [variable/s], shape (nr,).
            Added directly to the RHS of the equation.
        transient_out: Transient outflow coefficient, shape (nr,).
            Factor multiplying the variable value at the old timestep.
        transient_in: Transient inflow coefficient, shape (nr,).
            Factor multiplying the variable value at the new timestep.
    """
    d_face: jax.Array
    v_face: jax.Array
    source_mat: jax.Array
    source_rhs: jax.Array
    transient_out: Optional[jax.Array] = None
    transient_in: Optional[jax.Array] = None

    @classmethod
    def zeros(cls, nr: int) -> Block1DCoeffs:
        """Create a zero-coefficient Block1DCoeffs."""
        return cls(
            d_face=jnp.zeros(nr + 1),
            v_face=jnp.zeros(nr + 1),
            source_mat=jnp.zeros(nr),
            source_rhs=jnp.zeros(nr),
            transient_out=jnp.ones(nr),
            transient_in=jnp.ones(nr),
        )

    def __add__(self, other: Block1DCoeffs) -> Block1DCoeffs:
        """Add two Block1DCoeffs element-wise."""
        return Block1DCoeffs(
            d_face=self.d_face + other.d_face,
            v_face=self.v_face + other.v_face,
            source_mat=self.source_mat + other.source_mat,
            source_rhs=self.source_rhs + other.source_rhs,
            transient_out=(
                self.transient_out + other.transient_out
                if self.transient_out is not None and other.transient_out is not None
                else self.transient_out or other.transient_out
            ),
            transient_in=(
                self.transient_in + other.transient_in
                if self.transient_in is not None and other.transient_in is not None
                else self.transient_in or other.transient_in
            ),
        )

    def scale(self, factor: float | jax.Array) -> Block1DCoeffs:
        """Scale all coefficients by a constant factor."""
        return Block1DCoeffs(
            d_face=self.d_face * factor,
            v_face=self.v_face * factor,
            source_mat=self.source_mat * factor,
            source_rhs=self.source_rhs * factor,
            transient_out=self.transient_out * factor if self.transient_out is not None else None,
            transient_in=self.transient_in * factor if self.transient_in is not None else None,
        )


@chex.dataclass
class CoupledBlock1DCoeffs:
    """Container for coupled multi-equation PDE coefficients.

    Stores Block1DCoeffs for each evolved variable and cross-coupling terms
    between variables.

    Attributes:
        coeffs: List of Block1DCoeffs, one per evolved equation.
        cross_coupling: Optional matrix of cross-diffusion/convection
            terms between equations.
    """
    coeffs: list[Block1DCoeffs]
    cross_coupling: Optional[jax.Array] = None

    @property
    def num_equations(self) -> int:
        """Number of coupled equations."""
        return len(self.coeffs)
