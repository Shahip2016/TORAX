# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Runtime parameters for the TORAX simulation.

RuntimeParams contains all time-step-level configuration: profile
boundary conditions, plasma parameters, and numerics settings.
These are JAX-compatible and can be changed between time steps.
"""

from __future__ import annotations

from typing import Optional

import chex
import jax
import jax.numpy as jnp


@chex.dataclass
class NumericsParams:
    """Numerical configuration parameters.

    Attributes:
        t_initial: Simulation start time [s].
        t_final: Simulation end time [s].
        fixed_dt: Fixed time step size [s] (used if adaptive_dt=False).
        adaptive_dt: Whether to use adaptive time stepping.
        dt_max: Maximum allowed time step [s].
        dt_min: Minimum allowed time step [s].
        nr: Number of radial cells.
        theta_implicit: Implicitness parameter for the theta-method.
        maxiter: Maximum nonlinear solver iterations.
        tol: Nonlinear solver convergence tolerance.
        pereverzev_diffusion: Pereverzev-Corrigan diffusion coefficient.
        show_progress: Whether to show a progress bar during simulation.
    """
    t_initial: float = 0.0
    t_final: float = 1.0
    fixed_dt: float = 0.01
    adaptive_dt: bool = False
    dt_max: float = 0.1
    dt_min: float = 1e-6
    nr: int = 25
    theta_implicit: float = 1.0
    maxiter: int = 30
    tol: float = 1e-6
    pereverzev_diffusion: float = 0.0
    show_progress: bool = False


@chex.dataclass
class ProfileConditions:
    """Plasma profile boundary conditions and initial conditions.

    Attributes:
        Ti_bound_right: Ion temperature BC at LCFS [keV].
        Te_bound_right: Electron temperature BC at LCFS [keV].
        ne_bound_right: Electron density BC at LCFS [m^-3].
        ne_bound_right_is_fGW: If True, ne_bound_right is in Greenwald fraction.
        Ip_tot: Total plasma current [A].
        Ti_initial_profile: Optional initial Ti profile values.
        Te_initial_profile: Optional initial Te profile values.
        ne_initial_profile: Optional initial ne profile values.
        set_pedestal: Whether to use a pedestal model.
        nbar: Line-averaged density [m^-3].
        Zeff: Effective charge.
        Ai: Main ion mass number (e.g., 2.5 for DT, 2 for D).
        Zi: Main ion charge number.
    """
    Ti_bound_right: float = 1.0
    Te_bound_right: float = 1.0
    ne_bound_right: float = 0.5e20
    ne_bound_right_is_fGW: bool = False
    Ip_tot: float = 15.0e6
    Ti_initial_profile: Optional[jax.Array] = None
    Te_initial_profile: Optional[jax.Array] = None
    ne_initial_profile: Optional[jax.Array] = None
    set_pedestal: bool = False
    nbar: float = 1.0e20
    Zeff: float = 1.5
    Ai: float = 2.5
    Zi: float = 1.0


@chex.dataclass
class RuntimeParams:
    """Complete set of runtime parameters for one simulation step.

    This is the container that gets passed into the JAX-compiled
    step function. It combines numerics, profile conditions, and
    any model-specific runtime parameters.

    Attributes:
        numerics: Numerical settings.
        profile_conditions: Profile boundary/initial conditions.
    """
    numerics: NumericsParams
    profile_conditions: ProfileConditions

    @classmethod
    def default(cls) -> RuntimeParams:
        """Create RuntimeParams with all default values."""
        return cls(
            numerics=NumericsParams(),
            profile_conditions=ProfileConditions(),
        )
