# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""RuntimeParamsProvider: time-dependent parameter interpolation.

Provides RuntimeParams at arbitrary simulation times by interpolating
between user-defined time-dependent values.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import jax.numpy as jnp

from torax.config.runtime_params import (
    NumericsParams,
    ProfileConditions,
    RuntimeParams,
)


class RuntimeParamsProvider:
    """Provider for time-interpolated runtime parameters.

    Stores a set of time-dependent parameter profiles and interpolates
    them to provide RuntimeParams at any requested time. Parameters
    that are not time-dependent use their initial value.

    Attributes:
        times: Time points for the time-dependent parameters.
        params_at_times: RuntimeParams at each time point.
    """

    def __init__(
        self,
        initial_params: RuntimeParams,
        times: Optional[Sequence[float]] = None,
        params_at_times: Optional[Sequence[RuntimeParams]] = None,
    ):
        """Initialize the provider.

        Args:
            initial_params: Default parameters (used at t=0 and for
                non-time-dependent values).
            times: Optional time points for time-dependent parameters.
            params_at_times: Optional RuntimeParams at each time point.
        """
        self.initial_params = initial_params
        if times is not None and params_at_times is not None:
            self.times = list(times)
            self.params_at_times = list(params_at_times)
        else:
            self.times = [0.0]
            self.params_at_times = [initial_params]

    def __call__(self, t: float) -> RuntimeParams:
        """Get runtime parameters at time t.

        For a single set of parameters, returns. For multiple, interpolates
        scalar values linearly.

        Args:
            t: Simulation time [s].

        Returns:
            RuntimeParams at time t.
        """
        if len(self.params_at_times) == 1:
            return self.params_at_times[0]

        # Find bracketing interval
        t_arr = jnp.array(self.times)
        idx = jnp.searchsorted(t_arr, t, side='right') - 1
        idx = int(jnp.clip(idx, 0, len(self.times) - 2))

        t0 = self.times[idx]
        t1 = self.times[idx + 1]
        alpha = float((t - t0) / (t1 - t0 + 1e-30))
        alpha = max(0.0, min(1.0, alpha))

        p0 = self.params_at_times[idx]
        p1 = self.params_at_times[idx + 1]

        def lerp_scalar(a, b):
            return (1.0 - alpha) * a + alpha * b

        return RuntimeParams(
            numerics=p0.numerics,  # Numerics typically don't change with time
            profile_conditions=ProfileConditions(
                Ti_bound_right=lerp_scalar(
                    p0.profile_conditions.Ti_bound_right,
                    p1.profile_conditions.Ti_bound_right,
                ),
                Te_bound_right=lerp_scalar(
                    p0.profile_conditions.Te_bound_right,
                    p1.profile_conditions.Te_bound_right,
                ),
                ne_bound_right=lerp_scalar(
                    p0.profile_conditions.ne_bound_right,
                    p1.profile_conditions.ne_bound_right,
                ),
                Ip_tot=lerp_scalar(
                    p0.profile_conditions.Ip_tot,
                    p1.profile_conditions.Ip_tot,
                ),
                Zeff=lerp_scalar(
                    p0.profile_conditions.Zeff,
                    p1.profile_conditions.Zeff,
                ),
                nbar=lerp_scalar(
                    p0.profile_conditions.nbar,
                    p1.profile_conditions.nbar,
                ),
                set_pedestal=p0.profile_conditions.set_pedestal,
                Ai=p0.profile_conditions.Ai,
                Zi=p0.profile_conditions.Zi,
            ),
        )
