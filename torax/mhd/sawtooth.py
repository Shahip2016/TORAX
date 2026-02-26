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

import chex
from torax.geometry.geometry import Geometry


class SawtoothResult(NamedTuple):
    """Result of a sawtooth crash check."""
    crashed: bool
    temp_ion: jax.Array
    temp_el: jax.Array
    ne: jax.Array
    psi: jax.Array


@chex.dataclass
class SawtoothParams:
    """Parameters for the sawtooth model."""
    q_trigger: float = 1.0
    mixing_fraction: float = 0.8
    smoothness: float = 0.05  # For differentiable mask


def apply_sawtooth(
    params: SawtoothParams,
    core_profiles: Any,
    geometry: Geometry,
    q_profile: jax.Array,
) -> SawtoothResult:
    """Check if a sawtooth crash should occur and apply if needed.

    Args:
        params: Model parameters.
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
    # Use a smooth trigger for differentiability
    q_center = q_profile[0]
    crashed_prob = jax.nn.sigmoid((params.q_trigger - q_center) / params.smoothness)
    crashed = q_center < params.q_trigger

    # Find mixing radius where q = q_trigger smoothly
    # We use a sigmoid mask: inside_mix = sigmoid((q_trigger - q) / smoothness)
    # This transitions from 1 (inside) to 0 (outside) at q = q_trigger
    inside_mix_mask = jax.nn.sigmoid((params.q_trigger - q_profile) / params.smoothness)

    # Kadomtsev-like redistribution: flatten to volume-averaged value
    vol = geometry.volume
    
    # Volume weighted by the smooth mask
    vol_mix_smooth = jnp.sum(inside_mix_mask * vol)

    def flatten_smooth(profile):
        # Content weighted by the smooth mask
        content = jnp.sum(inside_mix_mask * profile * vol)
        avg = content / (vol_mix_smooth + 1e-30)
        
        # Mix with the original profile based on mixing_fraction
        mixed = params.mixing_fraction * avg + (1 - params.mixing_fraction) * profile
        
        # Return smooth transition between mixed core and original outer profile
        return inside_mix_mask * mixed + (1.0 - inside_mix_mask) * profile

    Ti_new = jax.lax.select(crashed, flatten_smooth(Ti), Ti)
    Te_new = jax.lax.select(crashed, flatten_smooth(Te), Te)
    ne_new = jax.lax.select(crashed, flatten_smooth(ne), ne)
    psi_new = jax.lax.select(crashed, flatten_smooth(psi), psi)

    return SawtoothResult(
        crashed=crashed,
        temp_ion=Ti_new,
        temp_el=Te_new,
        ne=ne_new,
        psi=psi_new,
    )

    return SawtoothResult(
        crashed=crashed,
        temp_ion=Ti_new,
        temp_el=Te_new,
        ne=ne_new,
        psi=psi_new,
    )


class SawtoothModel:
    """Sawtooth crash model with Kadomtsev-like redistribution.

    Trigger: q(ρ=0) < 1 (or more precisely, q_min < 1)

    Redistribution follows the Kadomtsev model where profiles are
    flattened within the mixing radius ρ_mix (where q = 1). The
    flattened value preserves the total content (energy/particles).
    """

    def __init__(
        self,
        params: Optional[SawtoothParams] = None,
    ):
        self.params = params or SawtoothParams()

    def check_and_apply(
        self,
        core_profiles: Any,
        geometry: Geometry,
        q_profile: jax.Array,
    ) -> SawtoothResult:
        """Compatibility wrapper for apply_sawtooth."""
        return apply_sawtooth(self.params, core_profiles, geometry, q_profile)
