# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Physical and plasma physics constants used throughout TORAX."""

import jax.numpy as jnp


# Fundamental physical constants (SI units)
ELECTRON_CHARGE = 1.602176634e-19  # Elementary charge [C]
ELECTRON_MASS = 9.1093837015e-31  # Electron mass [kg]
PROTON_MASS = 1.67262192369e-27  # Proton mass [kg]
BOLTZMANN_CONSTANT = 1.380649e-23  # Boltzmann constant [J/K]
VACUUM_PERMEABILITY = 4.0e-7 * jnp.pi  # mu_0 [H/m]
VACUUM_PERMITTIVITY = 8.854187817e-12  # epsilon_0 [F/m]
SPEED_OF_LIGHT = 2.99792458e8  # Speed of light [m/s]
PLANCK_CONSTANT = 6.62607015e-34  # Planck constant [J·s]

# Derived constants
KEEV_TO_JOULES = 1.0e3 * ELECTRON_CHARGE  # 1 keV to Joules
EV_TO_JOULES = ELECTRON_CHARGE  # 1 eV to Joules

# Plasma physics constants
EPSILON_0 = VACUUM_PERMITTIVITY
MU_0 = VACUUM_PERMEABILITY

# Mass numbers
HYDROGEN_MASS_NUMBER = 1.0
DEUTERIUM_MASS_NUMBER = 2.0
TRITIUM_MASS_NUMBER = 3.0
HELIUM_MASS_NUMBER = 4.0

# Fusion energy constants
DT_FUSION_ENERGY = 17.6e6 * EV_TO_JOULES  # DT fusion energy [J] = 17.6 MeV
ALPHA_ENERGY = 3.5e6 * EV_TO_JOULES  # Alpha particle energy [J] = 3.5 MeV

# Standard reference values
REFERENCE_DENSITY = 1.0e20  # Reference density [m^-3] (10^20 m^-3)
REFERENCE_TEMPERATURE = 1.0  # Reference temperature [keV]
