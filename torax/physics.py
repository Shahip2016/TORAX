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

"""Core plasma physics functions for tokamak transport modeling.

Implements Coulomb logarithm, collision frequencies, fusion reactivity,
Bremsstrahlung power, and ion-electron heat exchange formulas used throughout
the TORAX transport solver.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torax import constants


def coulomb_logarithm(
    Te_keV: jax.Array,
    ne: jax.Array,
) -> jax.Array:
    """Compute the Coulomb logarithm for electron-ion collisions.

    Uses the NRL Plasma Formulary expression:
        ln(Λ) = 15.2 - 0.5 * ln(ne / 1e20) + ln(Te_keV)

    Args:
        Te_keV: Electron temperature in keV.
        ne: Electron density in m^-3.

    Returns:
        Coulomb logarithm (dimensionless).
    """
    ne20 = ne / constants.REFERENCE_DENSITY
    log_lambda = 15.2 - 0.5 * jnp.log(ne20 + 1e-30) + jnp.log(Te_keV + 1e-30)
    return jnp.maximum(log_lambda, 1.0)


def electron_ion_collision_frequency(
    Te_keV: jax.Array,
    ne: jax.Array,
    Zeff: jax.Array,
) -> jax.Array:
    """Electron-ion collision frequency.

    nu_ei = (4/3) * sqrt(2*pi) * ne * Zeff * e^4 * ln(Lambda)
            / (4*pi*eps0)^2 / (me^(1/2) * (kT_e)^(3/2))

    Args:
        Te_keV: Electron temperature [keV].
        ne: Electron density [m^-3].
        Zeff: Effective ion charge.

    Returns:
        Collision frequency [s^-1].
    """
    Te_J = Te_keV * constants.KEEV_TO_JOULES
    log_lambda = coulomb_logarithm(Te_keV, ne)

    numerator = (
        (4.0 / 3.0) * jnp.sqrt(2.0 * jnp.pi)
        * ne * Zeff * constants.ELECTRON_CHARGE ** 4 * log_lambda
    )
    denominator = (
        (4.0 * jnp.pi * constants.EPSILON_0) ** 2
        * jnp.sqrt(constants.ELECTRON_MASS)
        * (Te_J + 1e-30) ** 1.5
    )
    return numerator / (denominator + 1e-30)


def spitzer_resistivity(
    Te_keV: jax.Array,
    ne: jax.Array,
    Zeff: jax.Array,
) -> jax.Array:
    """Parallel Spitzer resistivity.

    eta_parallel = me * nu_ei / (ne * e^2)

    Args:
        Te_keV: Electron temperature [keV].
        ne: Electron density [m^-3].
        Zeff: Effective ion charge.

    Returns:
        Resistivity [Ohm·m].
    """
    nu_ei = electron_ion_collision_frequency(Te_keV, ne, Zeff)
    eta = (
        constants.ELECTRON_MASS * nu_ei
        / (ne * constants.ELECTRON_CHARGE ** 2 + 1e-30)
    )
    return eta


def neoclassical_resistivity(
    Te_keV: jax.Array,
    ne: jax.Array,
    Zeff: jax.Array,
    trapped_fraction: jax.Array,
) -> jax.Array:
    """Neoclassical resistivity with trapped particle correction.

    eta_neo = eta_spitzer * C(Zeff) / (1 - f_t)
    where C(Zeff) is the neoclassical correction factor and f_t is the
    trapped particle fraction.

    Args:
        Te_keV: Electron temperature [keV].
        ne: Electron density [m^-3].
        Zeff: Effective ion charge.
        trapped_fraction: Fraction of trapped particles.

    Returns:
        Neoclassical resistivity [Ohm·m].
    """
    eta_spitzer = spitzer_resistivity(Te_keV, ne, Zeff)
    # Neoclassical correction factor (Sauter fit)
    C_neo = 0.56 * (3.0 - Zeff) / (3.0 * (Zeff + 0.27) + 1e-30)
    correction = 1.0 / (1.0 - 1.46 * jnp.sqrt(trapped_fraction) + 1e-30)
    return eta_spitzer * (1.0 - C_neo) * correction


def dt_fusion_reactivity(Ti_keV: jax.Array) -> jax.Array:
    """DT fusion reactivity <sigma*v> using the Bosch-Hale parametrization.

    Valid for 0.2 < Ti_keV < 100 keV.

    Args:
        Ti_keV: Ion temperature [keV].

    Returns:
        Fusion reactivity [m^3/s].
    """
    # Bosch-Hale coefficients for DT
    BG = 34.3827
    mrc2 = 1124656.0  # keV

    # Parametrization coefficients
    C1 = 1.17302e-9
    C2 = 1.51361e-2
    C3 = 7.51886e-2
    C4 = 4.60643e-3
    C5 = 1.35e-2
    C6 = -1.0675e-4
    C7 = 1.366e-5

    Ti_safe = jnp.maximum(Ti_keV, 0.1)

    theta = Ti_safe / (
        1.0 - Ti_safe * (C2 + Ti_safe * (C4 + Ti_safe * C6))
        / (1.0 + Ti_safe * (C3 + Ti_safe * (C5 + Ti_safe * C7)))
    )
    xi = (BG**2 / (4.0 * theta)) ** (1.0 / 3.0)
    sigma_v = C1 * theta * jnp.sqrt(xi / (mrc2 * Ti_safe**3)) * jnp.exp(-3.0 * xi)

    return sigma_v * 1e-6  # Convert from cm^3/s to m^3/s


def fusion_power_density(
    ni_D: jax.Array,
    ni_T: jax.Array,
    Ti_keV: jax.Array,
) -> jax.Array:
    """DT fusion power density.

    P_fus = n_D * n_T * <sigma*v> * E_fusion

    Args:
        ni_D: Deuterium ion density [m^-3].
        ni_T: Tritium ion density [m^-3].
        Ti_keV: Ion temperature [keV].

    Returns:
        Fusion power density [W/m^3].
    """
    sigma_v = dt_fusion_reactivity(Ti_keV)
    return ni_D * ni_T * sigma_v * constants.DT_FUSION_ENERGY


def alpha_power_density(
    ni_D: jax.Array,
    ni_T: jax.Array,
    Ti_keV: jax.Array,
) -> jax.Array:
    """Alpha particle heating power density (3.5 MeV per reaction).

    Args:
        ni_D: Deuterium density [m^-3].
        ni_T: Tritium density [m^-3].
        Ti_keV: Ion temperature [keV].

    Returns:
        Alpha heating power density [W/m^3].
    """
    sigma_v = dt_fusion_reactivity(Ti_keV)
    return ni_D * ni_T * sigma_v * constants.ALPHA_ENERGY


def bremsstrahlung_power_density(
    ne: jax.Array,
    Te_keV: jax.Array,
    Zeff: jax.Array,
) -> jax.Array:
    """Bremsstrahlung radiation power density.

    P_brem = C_brem * ne^2 * Zeff * sqrt(Te_keV)
    where C_brem ≈ 5.35e-37 W·m^3·keV^(-1/2)

    Args:
        ne: Electron density [m^-3].
        Te_keV: Electron temperature [keV].
        Zeff: Effective ion charge.

    Returns:
        Bremsstrahlung power density [W/m^3], positive = power loss.
    """
    C_brem = 5.355e-37  # W·m^3·keV^(-1/2)
    return C_brem * ne**2 * Zeff * jnp.sqrt(Te_keV + 1e-30)


def ion_electron_heat_exchange(
    Ti_keV: jax.Array,
    Te_keV: jax.Array,
    ne: jax.Array,
    ni: jax.Array,
    Ai: float,
    Zeff: jax.Array,
) -> jax.Array:
    """Collisional heat exchange power density between ions and electrons.

    Q_ie = (3/2) * ne * nu_equil * (Te - Ti)

    where nu_equil is the energy equilibration rate.

    Args:
        Ti_keV: Ion temperature [keV].
        Te_keV: Electron temperature [keV].
        ne: Electron density [m^-3].
        ni: Ion density [m^-3].
        Ai: Ion mass number.
        Zeff: Effective charge.

    Returns:
        Power density [W/m^3] transferred to ions (positive = heating ions).
    """
    log_lambda = coulomb_logarithm(Te_keV, ne)
    Te_eV = Te_keV * 1e3
    Ti_eV = Ti_keV * 1e3

    # Energy equilibration time (NRL formulary)
    # tau_eq = (3 * me * mi * (2*pi*kTe/me)^(3/2) * (4*pi*eps0)^2)
    #          / (8 * sqrt(2*pi) * ni * Zi^2 * e^4 * ln(Lambda))
    mi = Ai * constants.PROTON_MASS

    # Simplified: nu_ie = 3.2e-15 * ne * Zi^2 * ln(Lambda) / (Ai * Te_eV^(3/2))
    nu_equil = (
        3.2e-15 * ni * Zeff**2 * log_lambda
        / (Ai * (Te_eV + 1e-30) ** 1.5 + 1e-30)
    )

    # Q = ne * nu_equil * (Te - Ti) in keV, converted to W/m^3
    Q_ie = ne * nu_equil * (Te_keV - Ti_keV) * constants.KEEV_TO_JOULES
    return Q_ie


def safety_factor(
    psi_prime: jax.Array,
    F: jax.Array,
    volume_prime: jax.Array,
    surface_prime: jax.Array,
    rho: jax.Array,
) -> jax.Array:
    """Compute the magnetic safety factor q from poloidal flux gradient.

    q = dPhi/dPsi where Phi is the toroidal flux. Using the relation:
    q ≈ F / (R * |∇ρ|² * dψ/dρ) averaged over flux surfaces.

    For the simplified cylindrical case:
    q = r * B_phi / (R * B_theta)

    Args:
        psi_prime: dψ/dρ [Wb/m].
        F: R * B_phi, the poloidal current function [T·m].
        volume_prime: dV/dρ [m^3].
        surface_prime: dS/dρ [m^2].
        rho: Normalized toroidal flux coordinate.

    Returns:
        Safety factor profile q(ρ).
    """
    # q = F * V' / (4π² * |ψ'|) — simplified relationship
    q = jnp.abs(F) * volume_prime / (
        4.0 * jnp.pi**2 * jnp.abs(psi_prime) + 1e-30
    )
    return q


def ohmic_power_density(
    j_parallel: jax.Array,
    resistivity: jax.Array,
) -> jax.Array:
    """Ohmic heating power density.

    P_oh = η * j_parallel²

    Args:
        j_parallel: Parallel current density [A/m^2].
        resistivity: Plasma resistivity [Ohm·m].

    Returns:
        Ohmic power density [W/m^3].
    """
    return resistivity * j_parallel**2
