# Copyright 2024 The TORAX Authors.

"""Metric calculations for TORAX simulation results."""

from __future__ import annotations

import jax.numpy as jnp
from torax.state import ToraxSimState
from torax.geometry.geometry import Geometry


def calculate_confinement_time(
    state: ToraxSimState,
    geometry: Geometry,
) -> float:
    """Calculate the global energy confinement time tau_E [s].

    tau_E = W_th / (P_loss_net)
    where P_loss_net = P_heat - dW/dt in a steady state or 
    P_loss_net = P_conduction + P_convection + P_radiation.

    For simplicity, here we use:
    tau_E = W_th / (P_ohmic + P_alpha + P_ext - P_radiation)
    (ignoring dW/dt for non-steady states)
    """
    pp = state.post_processed
    if pp is None:
        return 0.0

    W_th = pp.W_thermal
    
    # Total input power
    P_in = pp.P_ohmic_total + pp.P_alpha_total
    # Add external heating if needed
    
    # Total radiation power
    P_rad = pp.P_brem_total + pp.P_cyc_total + pp.P_imp_total
    
    # Net heat loss power (loss to boundaries)
    # This is a bit tricky, but loosely:
    P_loss = max(1e-6, P_in - P_rad) 
    
    return float(W_th / P_loss)


def total_radiation_power(state: ToraxSimState) -> float:
    """Calculate the total radiated power [W]."""
    pp = state.post_processed
    if pp is None:
        return 0.0
    return float(pp.P_brem_total + pp.P_cyc_total + pp.P_imp_total)


def radiation_fraction(state: ToraxSimState) -> float:
    """Calculate the radiation fraction f_rad = P_rad / P_heat."""
    pp = state.post_processed
    if pp is None:
        return 0.0
    
    P_rad = total_radiation_power(state)
    P_heat = pp.P_ohmic_total + pp.P_alpha_total
    
    return float(P_rad / (P_heat + 1e-30))
