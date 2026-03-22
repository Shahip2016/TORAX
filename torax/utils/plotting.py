# Copyright 2024 The TORAX Authors.

"""Plotting utilities for TORAX simulation results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Optional, Any


def plot_profiles(
    history: Any,
    step: int = -1,
    title: Optional[str] = None,
):
    """Plot radial profiles of Ti, Te, and ne at a specific time step.
    
    Args:
        history: List of ToraxSimState.
        step: Step index to plot (default: -1, the last step).
        title: Optional plot title.
    """
    if not history:
        print("No simulation history to plot.")
        return None

    state = history[step]
    
    # Reconstruct rho from dr
    dr = np.array(state.core_profiles.temp_ion.dr)
    rho = np.cumsum(dr) - dr / 2.0
    
    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(rho, state.core_profiles.temp_ion.value, 'r-', label='$T_i$ [keV]')
    ax1.plot(rho, state.core_profiles.temp_el.value, 'b-', label='$T_e$ [keV]')
    ax1.set_xlabel('Normalized radius $\\rho$')
    ax1.set_ylabel('Temperature [keV]')
    ax1.legend(loc='upper right')
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(rho, state.core_profiles.ne.value / 1e19, 'g--', label='$n_e$ [$10^{19} m^{-3}$]')
    ax2.set_ylabel('Density [$10^{19} m^{-3}$]')
    ax2.legend(loc='lower right')

    if title:
        plt.title(title)
    else:
        plt.title(f"Plasma Profiles at t = {state.t:.3f} s (Step {state.step_number})")
    
    plt.tight_layout()
    return fig


def plot_time_evolution(
    history: Any,
    rho_index: int = 0,
    param: str = "temp_ion",
):
    """Plot the time evolution of a parameter at a specific radial index.
    
    Args:
        history: List of ToraxSimState.
        rho_index: Radial index to track.
        param: Parameter name ('temp_ion', 'temp_el', or 'ne').
    """
    times = [state.t for state in history]
    if param == "temp_ion":
        values = [state.core_profiles.temp_ion.value[rho_index] for state in history]
        label = "$T_i$"
        ylabel = "Temperature [keV]"
    elif param == "temp_el":
        values = [state.core_profiles.temp_el.value[rho_index] for state in history]
        label = "$T_e$"
        ylabel = "Temperature [keV]"
    elif param == "ne":
        values = [state.core_profiles.ne.value[rho_index] for state in history]
        label = "$n_e$"
        ylabel = "Density [$m^{-3}$]"
    else:
        raise ValueError(f"Unknown parameter: {param}")

    fig = plt.figure(figsize=(8, 5))
    plt.plot(times, values, 'k-o', markersize=3)
    plt.xlabel('Time [s]')
    plt.ylabel(ylabel)
    plt.title(f"Evolution of {label} at radial index {rho_index}")
    plt.grid(True)
    plt.tight_layout()
    return fig
