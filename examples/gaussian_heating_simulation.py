# Copyright 2024 The TORAX Authors.

"""Example simulation with localized Gaussian heating."""

import matplotlib.pyplot as plt
from torax.config.config_args import ToraxConfig
from torax.orchestrator import run_simulation
from torax.utils.plotting import plot_profiles

def main():
    # 1. Define simulation configuration with Gaussian heating
    config = ToraxConfig.from_dict({
        "runtime_params": {
            "numerics": {
                "t_final": 0.2,
                "fixed_dt": 0.02,
                "nr": 50,
                "show_progress": True,
            },
            "profile_conditions": {
                "Ip_tot": 10e6,
            }
        },
        "transport": {
            "transport_model": "constant",
            "chi_i": 1.0,
            "chi_e": 1.0,
        },
        "sources": {
            "ohmic": True,
            "gaussian": True,
            "gaussian_amplitude": 1.0e7,  # 10 MW/m^3 peak
            "gaussian_center": 0.3,       # Centered at rho = 0.3
            "gaussian_sigma": 0.05,       # Narrow width
        }
    })

    print("Starting TORAX simulation with Gaussian heating...")
    
    # 2. Run simulation
    history = run_simulation(config)
    
    print(f"\nSimulation complete. Ran {len(history)} steps.")
    
    # 3. Plot results
    # Non-blocking plot for automated execution if needed, 
    # but here we use plt.show()
    fig = plot_profiles(history, title="Gaussian Heating Simulation")
    plt.savefig("gaussian_heating_result.png")
    print("Result plot saved to gaussian_heating_result.png")
    # plt.show()

if __name__ == "__main__":
    main()
