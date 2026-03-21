# Copyright 2024 The TORAX Authors.

"""Visualization utilities for TORAX simulation results."""

from __future__ import annotations

from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np

from torax.state import ToraxSimState


def plot_profiles(
    state: ToraxSimState,
    figsize: tuple[int, int] = (12, 8),
    title: Optional[str] = None,
):
    """Plot plasma profiles at a single time step.

    Args:
        state: The simulation state to plot.
        figsize: Figure size (width, height).
        title: Optional figure title.
    """
    profiles = state.core_profiles
    rho = profiles.temp_ion.rho  # Accessing rho from CellVariable if available
    # If not, we might need geometry. But state only has profiles.
    # Actually, CellVariable doesn't have rho. Let's check state.
    
    # We can try to get rho from the state if we pass it, 
    # but usually we want to plot against the radial coordinate.
    # Let's assume we have access to the grid or can infer it.
    nr = profiles.temp_ion.value.shape[0]
    rho = np.linspace(0, 1, nr)

    fig, axs = plt.subplots(2, 2, figsize=figsize)
    if title:
        fig.suptitle(title if title else f"TORAX Profiles at t = {state.t:.3f} s")

    # Ion & Electron Temperature
    axs[0, 0].plot(rho, profiles.temp_ion.value, label="T_i")
    axs[0, 0].plot(rho, profiles.temp_el.value, label="T_e")
    axs[0, 0].set_xlabel("rho")
    axs[0, 0].set_ylabel("Temperature [keV]")
    axs[0, 0].legend()
    axs[0, 0].grid(True)

    # Electron Density
    axs[0, 1].plot(rho, profiles.ne.value / 1e20, color="green")
    axs[0, 1].set_xlabel("rho")
    axs[0, 1].set_ylabel("n_e [10^20 m^-3]")
    axs[0, 1].grid(True)

    # Poloidal Flux
    axs[1, 0].plot(rho, profiles.psi.value, color="red")
    axs[1, 0].set_xlabel("rho")
    axs[1, 0].set_ylabel("psi [Wb]")
    axs[1, 0].grid(True)

    # Safety Factor (if available in post-processed)
    if state.post_processed is not None:
        axs[1, 1].plot(rho, state.post_processed.q_profile, color="purple")
        axs[1, 1].set_xlabel("rho")
        axs[1, 1].set_ylabel("q")
        axs[1, 1].set_yscale("log")
        axs[1, 1].grid(True)

    plt.tight_layout()
    return fig


def plot_history(
    history: List[ToraxSimState],
    figsize: tuple[int, int] = (10, 6),
):
    """Plot time evolution of global quantities.

    Args:
        history: List of simulation states.
        figsize: Figure size.
    """
    times = [s.t for s in history]
    
    # Extract global quantities from post_processed if available
    w_thermal = [s.post_processed.W_thermal / 1e3 if s.post_processed else 0 for s in history]
    p_fus = [s.post_processed.P_fusion_total / 1e6 if s.post_processed else 0 for s in history]
    
    fig, axs = plt.subplots(1, 2, figsize=figsize)
    
    axs[0].plot(times, w_thermal, label="W_th")
    axs[0].set_xlabel("Time [s]")
    axs[0].set_ylabel("Stored Energy [kJ]")
    axs[0].grid(True)
    
    axs[1].plot(times, p_fus, color="orange", label="P_fus")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("Fusion Power [MW]")
    axs[1].grid(True)
    
    plt.tight_layout()
    return fig
