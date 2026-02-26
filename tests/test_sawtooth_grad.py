# Copyright 2024 The TORAX Authors.

"""Tests for sawtooth model differentiability and smooth transition."""

import jax
import jax.numpy as jnp
from torax.mhd.sawtooth import SawtoothParams, apply_sawtooth
from torax.geometry.circular_geometry import build_circular_geometry
from torax.state import CoreProfiles
from torax.fvm.cell_variable import CellVariable

def test_sawtooth_differentiability():
    """Verify that we can compute gradients through the sawtooth model."""
    nr = 25
    geometry = build_circular_geometry(nr=nr)
    rho = geometry.rho_cell
    dr = geometry.drho

    # Mock core profiles
    profiles = CoreProfiles(
        temp_ion=CellVariable(value=jnp.ones(nr)*5.0, dr=dr),
        temp_el=CellVariable(value=jnp.ones(nr)*5.0, dr=dr),
        ne=CellVariable(value=jnp.ones(nr)*1e20, dr=dr),
        psi=CellVariable(value=jnp.ones(nr), dr=dr),
        ni=jnp.ones(nr)*1e20,
    )

    params = SawtoothParams(q_trigger=1.0, smoothness=0.1)

    def crash_loss(q_center_val):
        # q-profile that triggers crash if q_center_val < 1.0
        q_profile = jnp.linspace(q_center_val, 3.0, nr)
        result = apply_sawtooth(params, profiles, geometry, q_profile)
        # Loss is mean temperature in center after crash
        return jnp.mean(result.temp_ion[0:5])

    # Compute gradient of central temperature after crash w.r.t q(0)
    grad_fn = jax.grad(crash_loss)
    
    # Check at q(0) = 0.95 (crashed) and 1.05 (not crashed)
    g1 = grad_fn(0.95)
    g2 = grad_fn(1.05)
    
    print(f"Gradient at q(0)=0.95: {g1}")
    print(f"Gradient at q(0)=1.05: {g2}")
    
    # Should not be NaN
    assert not jnp.isnan(g1)
    assert not jnp.isnan(g2)
    print("✓ Sawtooth differentiability test passed")

if __name__ == "__main__":
    test_sawtooth_differentiability()
