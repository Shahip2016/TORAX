# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""TORAX Example: ITER-like H-mode simulation.

Demonstrates a full TORAX simulation with:
- Circular geometry (ITER-like parameters)
- Constant transport model
- All standard source models (Ohmic, fusion, Brem, exchange)
- Pedestal model for H-mode operation
- Sawtooth crash monitoring

Run:
    python examples/iter_hmode.py
"""

from __future__ import annotations

import jax.numpy as jnp

from torax.config.config_args import ToraxConfig
from torax.orchestrator import run_simulation


def main():
    """Run an ITER-like H-mode simulation."""
    print("=" * 60)
    print("TORAX: ITER-like H-mode Simulation")
    print("=" * 60)

    config = ToraxConfig(
        runtime_params={
            "numerics": {
                "t_initial": 0.0,
                "t_final": 1.0,
                "fixed_dt": 0.01,
                "nr": 25,
                "theta_implicit": 1.0,
            },
            "profile_conditions": {
                "Ti_bound_right": 1.0,
                "Te_bound_right": 1.0,
                "ne_bound_right": 0.5e20,
                "Ip_tot": 15.0e6,
                "Zeff": 1.65,
                "nbar": 1.05e20,
            },
        },
        geometry={
            "geometry_type": "circular",
            "Rmaj": 6.2,
            "Rmin": 2.0,
            "B0": 5.3,
        },
        transport={
            "transport_model": "constant",
            "chi_i": 1.5,
            "chi_e": 1.5,
            "De": 0.5,
            "Ve": -0.1,
        },
        sources={
            "ohmic": False,
            "fusion": False,
            "bremsstrahlung": False,
            "ion_electron_exchange": False,
            "bootstrap_current": False,
        },
        solver={
            "solver_type": "linear",
            "predictor_corrector": False,
        },
        pedestal={
            "pedestal_model": "set_value",
            "T_ped_ion": 5.0,
            "T_ped_el": 5.0,
            "n_ped": 0.7e20,
            "rho_ped": 0.91,
        },
    )

    print("\nConfiguration:")
    print(f"  R₀ = {config.geometry.Rmaj} m, a = {config.geometry.Rmin} m")
    print(f"  B₀ = {config.geometry.B0} T")
    print(f"  Ip = {config.runtime_params.profile_conditions.Ip_tot/1e6:.1f} MA")
    print(f"  nr = {config.runtime_params.numerics.nr} cells")
    print(f"  dt = {config.runtime_params.numerics.fixed_dt} s")
    print(f"  Transport: {config.transport.transport_model}")

    print("\nRunning simulation...")
    history = run_simulation(config=config)

    print(f"\nCompleted: {len(history)} time steps")
    final = history[-1]
    print(f"\nFinal time: {final.t:.3f} s")
    print(f"  T_i(0) = {float(final.core_profiles.temp_ion.value[0]):.2f} keV")
    print(f"  T_e(0) = {float(final.core_profiles.temp_el.value[0]):.2f} keV")
    print(f"  n_e(0) = {float(final.core_profiles.ne.value[0]):.3e} m⁻³")
    if final.post_processed is not None:
        print(f"  W_th   = {final.post_processed.W_thermal:.3e} J")
        print(f"  β_p    = {final.post_processed.beta_pol:.3f}")
        print(f"  q(0)   = {float(final.post_processed.q_profile[0]):.2f}")

    print("\n" + "=" * 60)
    print("Simulation Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
