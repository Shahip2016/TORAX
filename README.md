# TORAX: A Fast and Differentiable Tokamak Transport Simulator in JAX

<p align="center">
  <strong>Differentiable tokamak core transport simulation for forward modelling, pulse design, trajectory optimization, and controller design.</strong>
</p>

<p align="center">
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue.svg"></a>
  <a href="https://jax.readthedocs.io/"><img alt="JAX" src="https://img.shields.io/badge/JAX-powered-orange.svg"></a>
</p>

---

## Overview

**TORAX** is an open-source, differentiable tokamak core transport simulator written in Python using the [JAX](https://jax.readthedocs.io/) framework. Originally developed by Google DeepMind, TORAX solves the coupled partial differential equations governing tokamak plasma core transport:

- **Ion heat transport** — Evolution of ion temperature profile $T_i(\rho, t)$
- **Electron heat transport** — Evolution of electron temperature profile $T_e(\rho, t)$
- **Particle transport** — Evolution of electron density profile $n_e(\rho, t)$
- **Current diffusion** — Evolution of poloidal flux profile $\psi(\rho, t)$

### Key Features

| Feature | Description |
|---------|-------------|
| **JAX-powered** | JIT compilation for fast runtimes; automatic differentiation for gradient-based solvers |
| **Differentiable** | Enables sensitivity analysis, trajectory optimization, and data-driven parameter identification |
| **ML-ready** | Native support for neural network surrogate coupling (e.g., QLKNN for turbulent transport) |
| **Modular** | Pluggable transport, source, pedestal, and MHD models |
| **Verified** | Cross-verified against the established RAPTOR transport code |

### Physics Models

- **Transport**: QLKNN (QuaLiKiz neural network surrogate), Bohm-GyroBohm semi-empirical model, constant coefficients
- **Sources**: Ohmic heating, fusion power (DT alpha heating), Bremsstrahlung, **Cyclotron**, and **Impurity** radiation, ion-electron heat exchange, impurity line radiation
- **Current**: Bootstrap current (Sauter model), generic external current drive
- **Neoclassical**: Sauter model for neoclassical conductivity and bootstrap current
- **MHD**: Sawtooth crash model with trigger condition and Kadomtsev-like redistribution
- **Pedestal**: Set-value pedestal model for H-mode simulations
- **Geometry**: Circular cross-section, CHEASE/EQDSK standard geometry
- **Analysis**: Global metrics (confinement time, radiation fraction), profile plotting, and simulation progress tracking

### Numerical Methods

- **Finite Volume Method** (FVM) spatial discretization on 1D radial grid
- **Linear theta-method** solver with Pereverzev-Corrigan terms
- **Newton-Raphson** nonlinear solver with line search and timestep backtracking
- **Optimization-based** nonlinear solver via `jaxopt`

## Installation

```bash
pip install -e .
```

For development:
```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import torax

# Define simulation configuration
config = torax.ToraxConfig({
    "runtime_params": {
        "numerics": {
            "t_initial": 0.0,
            "t_final": 2.0,
            "fixed_dt": 0.01,
            "nr": 25,
        },
        "profile_conditions": {
            "Ti_bound_right": 1.0,
            "Te_bound_right": 1.0,
            "ne_bound_right": 0.5e20,
            "Ip_tot": 15.0e6,
        },
    },
    "geometry": {"geometry_type": "circular"},
    "transport": {"transport_model": "bohm-gyrobohm"},
    "sources": {},
    "solver": {"solver_type": "linear"},
})

# Run simulation
output = torax.run_simulation(config)
```

## Project Structure

```
torax/
├── fvm/                  # Finite Volume Method library
│   ├── cell_variable.py  # 1D field on cell centers
│   ├── block_1d_coeffs.py # PDE coefficient container
│   ├── implicit_solve_block.py
│   ├── newton_raphson_solve_block.py
│   └── optimizer_solve_block.py
├── geometry/             # Tokamak geometry
│   ├── geometry.py       # Base geometry class
│   ├── circular_geometry.py
│   └── standard_geometry.py
├── transport/            # Transport models
│   ├── transport_model.py
│   ├── bohm_gyrobohm.py
│   └── qlknn_wrapper.py
├── sources/              # Heat, particle, current sources
│   ├── source.py
│   ├── ohmic_heat.py
│   ├── fusion_heat.py
│   └── ...
├── solver/               # PDE time solvers
├── pedestal/             # Pedestal models
├── mhd/                  # MHD models (sawtooth)
├── neoclassical/         # Neoclassical models (Sauter)
├── orchestration/        # Simulation loop & step function
├── config/               # Configuration & runtime params
├── constants.py          # Physical constants
├── physics.py            # Core physics functions
├── math_utils.py         # JAX math utilities
└── state.py              # Simulation state containers
```

## Citation

```bibtex
@article{torax2024,
  title={TORAX: A Fast and Differentiable Tokamak Transport Simulator in JAX},
  author={Citrin, Jonathan and Goodfellow, Ian and others},
  journal={arXiv preprint arXiv:2406.06718},
  year={2024}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
