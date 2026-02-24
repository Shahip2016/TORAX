# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""CellVariable: a 1D field defined on cell centers with boundary conditions.

This is a core data structure of the FVM library. It stores values on
cell centers and supports left/right boundary conditions for the
finite-volume discretization.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import chex
import jax
import jax.numpy as jnp

from torax.fvm import enums


class BoundaryCondition(NamedTuple):
    """A boundary condition specification."""
    bc_type: enums.BoundaryConditionType
    value: jax.Array  # scalar


@chex.dataclass
class CellVariable:
    """A 1D field defined on cell centers.

    Stores the cell-centered values along with left and right boundary
    conditions. This is the primary data structure passed to the FVM solvers
    and represents each plasma profile (Te, Ti, ne, psi) on the radial grid.

    Attributes:
        value: Cell-centered values, shape (nr,).
        dr: Cell widths, shape (nr,).
        left_face_grad_constraint: If not None, flux gradient constraint at
            the left (inner) boundary.
        left_face_constraint: Value constraint at left boundary.
        right_face_constraint: Value constraint at right boundary.
        right_face_grad_constraint: Gradient constraint at right boundary.
    """
    value: jax.Array
    dr: jax.Array
    left_face_constraint: Optional[jax.Array] = None
    left_face_grad_constraint: Optional[jax.Array] = None
    right_face_constraint: Optional[jax.Array] = None
    right_face_grad_constraint: Optional[jax.Array] = None

    @property
    def num_cells(self) -> int:
        """Number of cells."""
        return self.value.shape[0]

    def face_values(self) -> jax.Array:
        """Interpolate to face centers, shape (nr+1,).

        Uses the boundary constraints where available, otherwise
        extrapolates from cell centers.
        """
        # Linear interpolation for interior faces
        interior = 0.5 * (self.value[:-1] + self.value[1:])

        # Handle boundaries with jnp.where instead of conditional concatenation if possible
        # However, for 1D FVM, concatenating 1 element at the ends is usually fine if not in a tight nested loop.
        # But let's try to be as efficient as possible.
        
        left_val = self.value[0] if self.left_face_constraint is None else self.left_face_constraint
        right_val = self.value[-1] if self.right_face_constraint is None else self.right_face_constraint

        return jnp.concatenate([
            jnp.atleast_1d(left_val),
            interior,
            jnp.atleast_1d(right_val),
        ])

    def gradient(self, cell_centers: jax.Array) -> jax.Array:
        """Compute the gradient dφ/dr at face centers.

        Args:
            cell_centers: Cell center coordinates, shape (nr,).

        Returns:
            Gradient at faces, shape (nr+1,).
        """
        # dr is the distance between cell centers
        dr_cells = jnp.diff(cell_centers)
        interior_grad = jnp.diff(self.value) / (dr_cells + 1e-30)

        # Boundary gradients
        left_grad = 0.0 if self.left_face_grad_constraint is None else self.left_face_grad_constraint
        right_grad = 0.0 if self.right_face_grad_constraint is None else self.right_face_grad_constraint

        return jnp.concatenate([
            jnp.atleast_1d(left_grad),
            interior_grad,
            jnp.atleast_1d(right_grad),
        ])

    def volume_integral(self, volumes: jax.Array) -> jax.Array:
        """Compute the volume integral of the field.

        Args:
            volumes: Cell volumes, shape (nr,).

        Returns:
            Scalar volume integral.
        """
        return jnp.sum(self.value * volumes)

    @classmethod
    def zeros(cls, nr: int, dr: jax.Array, **kwargs) -> CellVariable:
        """Create a zero-valued CellVariable."""
        return cls(
            value=jnp.zeros(nr),
            dr=dr,
            **kwargs,
        )

    @classmethod
    def ones(cls, nr: int, dr: jax.Array, **kwargs) -> CellVariable:
        """Create a unit-valued CellVariable."""
        return cls(
            value=jnp.ones(nr),
            dr=dr,
            **kwargs,
        )
