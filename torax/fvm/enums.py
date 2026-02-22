# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Enumerations for the FVM library: boundary conditions, interpolation."""

from __future__ import annotations

import enum


class BoundaryConditionType(enum.Enum):
    """Types of boundary conditions for a CellVariable."""
    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    GHOST = "ghost"


class FaceInterpolationScheme(enum.Enum):
    """Interpolation schemes for cell-to-face interpolation."""
    ARITHMETIC_MEAN = "arithmetic"
    HARMONIC_MEAN = "harmonic"
    UPWIND = "upwind"


class SolverType(enum.Enum):
    """Available PDE solver types."""
    LINEAR = "linear"
    NEWTON_RAPHSON = "newton_raphson"
    OPTIMIZER = "optimizer"


class BoundaryConditionLocation(enum.Enum):
    """Location of boundary conditions in the 1D domain."""
    LEFT = "left"   # Inner boundary (magnetic axis)
    RIGHT = "right"  # Outer boundary (last closed flux surface)
