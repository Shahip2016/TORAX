# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Sawtooth crash model: trigger condition and profile redistribution.

The sawtooth instability occurs when q(0) drops below 1, triggering a
(1,1) kink/tearing mode that rapidly redistributes temperature and
density profiles in the core. After the crash, q(0) is reset above 1.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from torax.geometry.geometry import Geometry


class SawtoothResult(NamedTuple):
    """Result of a sawtooth crash check."""
    crashed: bool
    temp_ion: jax.Array
    temp_el: jax.Array
    ne: jax.Array
    psi: jax.Array


class SawtoothModel:
    """Sawtooth crash model with Kadomtsev-like redistribution.

    Trigger: q(ρ=0) < 1 (or more precisely, q_min < 1)

    Redistribution follows the Kadomtsev model where profiles are
    flattened within the mixing radius ρ_mix (where q = 1). The
    flattened value preserves the total content (energy/particles).

    Attributes:
        q_trigger: Safety factor threshold for triggering.
        mixing_fraction: How completely profiles are mixed (0-1).
    """

    def __init__(
        self,
        q_trigger: float = 1.0,
        mixing_fraction: float = 0.8,
    ):
        self.q_trigger = q_trigger
        self.mixing_fraction = mixing_fraction

    def check_and_apply(
        self,
        core_profiles: Any,
        geometry: Geometry,
        q_profile: jax.Array,
    ) -> SawtoothResult:
        """Check if a sawtooth crash should occur and apply if needed.

        Args:
            core_profiles: Current plasma profiles.
            geometry: Tokamak geometry.
            q_profile: Safety factor profile, shape (nr,).

        Returns:
            SawtoothResult with modified profiles if crash occurred.
        """
        Ti = core_profiles.temp_ion.value
        Te = core_profiles.temp_el.value
        ne = core_profiles.ne.value
        psi = core_profiles.psi.value
        rho = geometry.rho_cell

        # Check trigger: q_min < q_trigger
        q_center = q_profile[0]
        crashed = q_center < self.q_trigger

        # Find mixing radius where q = 1
        q_minus_1 = q_profile - self.q_trigger
        # First index where q > q_trigger
        idx_mix = jnp.argmax(q_minus_1 > 0.0)
        rho_mix = rho[idx_mix]

        # Mask for inside mixing radius
        inside_mix = rho <= rho_mix

        # Kadomtsev-like redistribution: flatten to volume-averaged value
        vol = geometry.volume
        vol_mix = jnp.sum(jnp.where(inside_mix, vol, 0.0))

        def flatten(profile):
            content = jnp.sum(jnp.where(inside_mix, profile * vol, 0.0))
            avg = content / (vol_mix + 1e-30)
            mixed = self.mixing_fraction * avg + (1 - self.mixing_fraction) * profile
            return jnp.where(inside_mix, mixed, profile)

        Ti_new = jnp.where(crashed, flatten(Ti), Ti)
        Te_new = jnp.where(crashed, flatten(Te), Te)
        ne_new = jnp.where(crashed, flatten(ne), ne)
        psi_new = jnp.where(crashed, flatten(psi), psi)

        return SawtoothResult(
            crashed=crashed,
            temp_ion=Ti_new,
            temp_el=Te_new,
            ne=ne_new,
            psi=psi_new,
        )
