# Copyright 2024 The TORAX Authors.

"""Advanced TORAX simulation demonstrating new features.

This example shows how to:
1. Enable new radiation models (Cyclotron, Impurity).
2. Use the simulation progress bar.
3. Calculate global metrics (tau_E, f_rad).
4. Visualize profiles and time evolution.
"""

import torax
from torax.orchestration import plotting, metrics
import matplotlib.pyplot as plt

def run_advanced_demo():
    # Define a high-performance simulation configuration
    config = torax.ToraxConfig({
        "runtime_params": {
            "numerics": {
                "t_initial": 0.0,
                "t_final": 0.5,
                "fixed_dt": 0.01,
                "nr": 30,
                "show_progress": True, # Enable progress bar
            },
            "profile_conditions": {
                "Ti_bound_right": 1.0,
                "Te_bound_right": 1.0,
                "ne_bound_right": 0.6e20,
                "Ip_tot": 12.0e6,
            },
        },
        "geometry": {"geometry_type": "circular"},
        "transport": {"transport_model": "bohm-gyrobohm"},
        "sources": {
            "ohmic": True,
            "fusion": True,
            "bremsstrahlung": True,
            "cyclotron": True, # New cyclotron radiation
            "impurity": True,   # New impurity radiation
            "impurity_fraction": 0.02, # Higher impurity fraction
        },
        "solver": {"solver_type": "linear"},
    })

    print("Starting TORAX simulation with advanced features...")
    # Run the simulation
    history = torax.run_simulation(config)
    
    # Get the final state
    final_state = history[-1]
    
    # Calculate some metrics
    tau_e = metrics.calculate_confinement_time(final_state, None)
    f_rad = metrics.radiation_fraction(final_state)
    p_rad_total = metrics.total_radiation_power(final_state)
    
    print("\n--- Simulation Results ---")
    print(f"Final Time: {final_state.t:.2f} s")
    print(f"Stored Energy (W_th): {final_state.post_processed.W_thermal / 1e3:.1f} kJ")
    print(f"Confinement Time (tau_E): {tau_e:.3f} s")
    print(f"Total Radiated Power: {p_rad_total / 1e6:.2f} MW")
    print(f"Radiation Fraction (f_rad): {f_rad:.2f}")
    
    # Plot final profiles
    print("\nGenerating profile plots...")
    plotting.plot_profiles(final_state, title="Advanced TORAX Simulation Profiles")
    plt.savefig("advanced_profiles.png")
    
    # Plot history
    print("Generating history plots...")
    plotting.plot_history(history)
    plt.savefig("advanced_history.png")
    
    print("Plots saved as advanced_profiles.png and advanced_history.png")


if __name__ == "__main__":
    run_advanced_demo()
