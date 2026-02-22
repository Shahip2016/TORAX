# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Tests for TORAX components.

Provides unit tests for physics, math utilities, geometry, FVM types,
transport models, source models, and integration tests for the
orchestrator.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


# ========================
# Physics & Constants Tests
# ========================

def test_constants_import():
    """Test that constants are importable and have reasonable values."""
    from torax import constants
    assert constants.ELECTRON_MASS > 0
    assert constants.PROTON_MASS > constants.ELECTRON_MASS
    assert constants.ELECTRON_CHARGE > 0
    assert constants.BOLTZMANN > 0
    assert constants.MU_0 > 0
    print("✓ Constants import test passed")


def test_coulomb_logarithm():
    """Test Coulomb logarithm for typical tokamak conditions."""
    from torax.physics import coulomb_logarithm
    # Typical ITER conditions: Te=10 keV, ne=1e20 m^-3
    ln_lambda = coulomb_logarithm(Te_keV=10.0, ne=1e20)
    assert 10.0 < float(ln_lambda) < 25.0, f"Coulomb log={ln_lambda} out of range"
    print(f"✓ Coulomb logarithm = {float(ln_lambda):.2f}")


def test_fusion_reactivity():
    """Test DT fusion reactivity at relevant temperatures."""
    from torax.physics import dt_fusion_reactivity
    # Reactivity should peak around 60-70 keV
    sigma_v_10 = dt_fusion_reactivity(jnp.array(10.0))
    sigma_v_20 = dt_fusion_reactivity(jnp.array(20.0))
    assert float(sigma_v_20) > float(sigma_v_10), "Reactivity should increase 10->20 keV"
    assert float(sigma_v_10) > 0, "Reactivity should be positive"
    print(f"✓ DT reactivity at 10 keV = {float(sigma_v_10):.3e} m³/s")
    print(f"✓ DT reactivity at 20 keV = {float(sigma_v_20):.3e} m³/s")


# ========================
# Math Utils Tests
# ========================

def test_tridiagonal_solver():
    """Test Thomas algorithm for tridiagonal systems."""
    from torax.math_utils import solve_tridiagonal
    # Simple 3x3 system: diag=2, off-diag=-1 -> classic discretization
    lower = jnp.array([0.0, -1.0, -1.0])
    diag = jnp.array([2.0, 2.0, 2.0])
    upper = jnp.array([-1.0, -1.0, 0.0])
    rhs = jnp.array([1.0, 0.0, 1.0])
    x = solve_tridiagonal(lower, diag, upper, rhs)
    residual = jnp.max(jnp.abs(jnp.array([
        diag[0]*x[0] + upper[0]*x[1] - rhs[0],
        lower[1]*x[0] + diag[1]*x[1] + upper[1]*x[2] - rhs[1],
        lower[2]*x[1] + diag[2]*x[2] - rhs[2],
    ])))
    assert float(residual) < 1e-10, f"Residual too large: {residual}"
    print(f"✓ Tridiagonal solver residual = {float(residual):.2e}")


def test_interpolation():
    """Test cell-to-face interpolation."""
    from torax.math_utils import cell_to_face
    vals = jnp.array([1.0, 2.0, 3.0, 4.0])
    faces = cell_to_face(vals)
    assert faces.shape == (5,), f"Expected (5,), got {faces.shape}"
    # Internal faces should be averages
    assert abs(float(faces[1]) - 1.5) < 1e-10
    assert abs(float(faces[2]) - 2.5) < 1e-10
    print(f"✓ Cell-to-face interpolation: {faces}")


def test_grid_construction():
    """Test uniform grid generation."""
    from torax.math_utils import build_uniform_grid
    rho_c, rho_f, dr = build_uniform_grid(10)
    assert rho_c.shape == (10,)
    assert rho_f.shape == (11,)
    assert float(rho_f[0]) == 0.0
    assert abs(float(rho_f[-1]) - 1.0) < 1e-10
    print(f"✓ Grid construction: {rho_c.shape} cells, {rho_f.shape} faces")


# ========================
# Geometry Tests
# ========================

def test_circular_geometry():
    """Test circular geometry construction."""
    from torax.geometry.circular_geometry import build_circular_geometry
    geo = build_circular_geometry(nr=25, Rmaj=6.2, Rmin=2.0, B0=5.3)
    assert geo.nr == 25
    assert geo.rho_cell.shape == (25,)
    assert geo.rho_face.shape == (26,)
    assert geo.volume.shape == (25,)
    assert geo.vpr.shape == (25,)
    assert geo.F.shape == (25,)
    assert abs(geo.aspect_ratio - 6.2/2.0) < 1e-10
    print(f"✓ Circular geometry: nr={geo.nr}, R/a={geo.aspect_ratio:.1f}")


def test_geometry_provider():
    """Test time-interpolating geometry provider."""
    from torax.geometry.circular_geometry import build_circular_geometry
    from torax.geometry.geometry_provider import GeometryProvider
    geo1 = build_circular_geometry(nr=10, B0=5.0)
    geo2 = build_circular_geometry(nr=10, B0=6.0)
    provider = GeometryProvider(times=[0.0, 1.0], geometries=[geo1, geo2])
    geo_mid = provider(0.5)
    expected_B0 = 5.5
    assert abs(geo_mid.B0 - expected_B0) < 1e-10
    print(f"✓ GeometryProvider interpolation: B0(0.5) = {geo_mid.B0:.1f}")


# ========================
# FVM Tests
# ========================

def test_cell_variable():
    """Test CellVariable construction and face interpolation."""
    from torax.fvm.cell_variable import CellVariable
    cv = CellVariable(
        value=jnp.array([1.0, 2.0, 3.0]),
        dr=jnp.array([0.33, 0.34, 0.33]),
        right_face_constraint=jnp.array(3.5),
    )
    assert cv.value.shape == (3,)
    faces = cv.face_value()
    assert faces.shape == (4,)
    print(f"✓ CellVariable: value={cv.value}, faces={faces}")


# ========================
# Transport Model Tests
# ========================

def test_constant_transport():
    """Test constant transport model."""
    from torax.transport.constant import ConstantTransportModel
    from torax.geometry.circular_geometry import build_circular_geometry
    model = ConstantTransportModel(chi_i=2.0, chi_e=3.0)
    geo = build_circular_geometry(nr=10)
    coeffs = model.compute_transport(None, geo)
    assert float(coeffs.chi_face_ion[0]) == 2.0
    assert float(coeffs.chi_face_el[0]) == 3.0
    print(f"✓ Constant transport: chi_i={float(coeffs.chi_face_ion[0])}, chi_e={float(coeffs.chi_face_el[0])}")


# ========================
# Source Tests
# ========================

def test_bremsstrahlung_source():
    """Test that Bremsstrahlung is positive (loss)."""
    from torax.physics import bremsstrahlung_power_density
    ne = jnp.ones(5) * 1e20
    Te = jnp.ones(5) * 10.0
    Zeff = jnp.ones(5) * 1.5
    P_brem = bremsstrahlung_power_density(ne, Te, Zeff)
    assert jnp.all(P_brem > 0), "Bremsstrahlung should be positive"
    print(f"✓ Bremsstrahlung: P_brem = {float(P_brem[0]):.3e} W/m³")


# ========================
# Integration Test
# ========================

def test_simulation_runs():
    """Integration test: run a short simulation end-to-end."""
    from torax.config.config_args import ToraxConfig
    from torax.orchestrator import run_simulation

    config = ToraxConfig(
        runtime_params={
            "numerics": {
                "t_initial": 0.0,
                "t_final": 0.05,
                "fixed_dt": 0.01,
                "nr": 10,
            },
            "profile_conditions": {
                "Ti_bound_right": 1.0,
                "Te_bound_right": 1.0,
                "ne_bound_right": 0.5e20,
                "Ip_tot": 10e6,
            },
        },
        transport={"transport_model": "constant", "chi_i": 1.0, "chi_e": 1.0},
        sources={"ohmic": False, "fusion": False, "bremsstrahlung": False,
                 "bootstrap_current": False, "ion_electron_exchange": False},
    )

    history = run_simulation(config=config)
    assert len(history) > 0, "Simulation should produce output"
    assert history[-1].t > 0, "Final time should be positive"
    assert history[-1].core_profiles.temp_ion.value.shape == (10,)
    print(f"✓ Integration test: {len(history)} steps, t_final={history[-1].t:.3f}")
    print(f"  Ti(0) = {float(history[-1].core_profiles.temp_ion.value[0]):.2f} keV")
    print(f"  Te(0) = {float(history[-1].core_profiles.temp_el.value[0]):.2f} keV")


# ========================
# Run All Tests
# ========================

def run_all_tests():
    """Execute all TORAX tests."""
    print("=" * 60)
    print("TORAX Test Suite")
    print("=" * 60)

    tests = [
        test_constants_import,
        test_coulomb_logarithm,
        test_fusion_reactivity,
        test_tridiagonal_solver,
        test_interpolation,
        test_grid_construction,
        test_circular_geometry,
        test_geometry_provider,
        test_cell_variable,
        test_constant_transport,
        test_bremsstrahlung_source,
        test_simulation_runs,
    ]

    passed = 0
    failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"✗ {test_fn.__name__}: {e}")
            failed += 1

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {passed+failed} total")
    print("=" * 60)
    return failed == 0


if __name__ == "__main__":
    run_all_tests()
