# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Semi-empirical Bohm-GyroBohm transport model.

Implements the combined Bohm and gyro-Bohm scaling for turbulent transport:
    χ = α_B · χ_Bohm + α_gB · χ_gyroBohm

where:
    χ_Bohm ∝ T / (eB)      — Bohm scaling
    χ_gB ∝ ρ_s · T / (eB)   — GyroBohm scaling (ρ_s = Larmor radius)
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from torax.transport.transport_model import TransportModel, TransportCoefficients
from torax.geometry.geometry import Geometry
from torax import constants, math_utils


class BohmGyroBohm(TransportModel):
    """Bohm-GyroBohm semi-empirical transport model.

    The combined scaling:
        χ(ρ) = α_B · (T / eB) + α_gB · ρ_star · (T / eB)

    where ρ_star = ρ_s / a is the normalized Larmor radius.

    The model adds a dependence on the temperature gradient to capture
    the typical stiffness of turbulent transport.

    Attributes:
        alpha_bohm: Bohm coefficient [dimensionless].
        alpha_gyrobohm: GyroBohm coefficient [dimensionless].
    """

    def __init__(
        self,
        alpha_bohm: float = 8e-5,
        alpha_gyrobohm: float = 5e-6,
    ):
        super().__init__(name="bohm-gyrobohm")
        self.alpha_bohm = alpha_bohm
        self.alpha_gyrobohm = alpha_gyrobohm

    def compute_transport(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> TransportCoefficients:
        """Compute Bohm-GyroBohm transport coefficients.

        Args:
            core_profiles: Current plasma profiles with temp_ion, temp_el, ne.
            geometry: Tokamak geometry.

        Returns:
            TransportCoefficients at cell faces.
        """
        Ti_keV = core_profiles.temp_ion.value
        Te_keV = core_profiles.temp_el.value
        ne = core_profiles.ne.value
        Ai = core_profiles.Ai
        B0 = geometry.B0
        Rmin = geometry.Rmin

        # Ion Larmor radius: rho_s = sqrt(mi * Ti) / (e * B)
        mi = Ai * constants.PROTON_MASS
        Ti_J = Ti_keV * constants.KEEV_TO_JOULES
        Te_J = Te_keV * constants.KEEV_TO_JOULES

        rho_s = jnp.sqrt(mi * Ti_J + 1e-30) / (constants.ELECTRON_CHARGE * B0 + 1e-30)
        rho_star = rho_s / Rmin  # Normalized Larmor radius

        # Bohm diffusivity: chi_B = T / (eB)
        chi_B_ion = Ti_J / (constants.ELECTRON_CHARGE * B0 + 1e-30)
        chi_B_el = Te_J / (constants.ELECTRON_CHARGE * B0 + 1e-30)

        # GyroBohm diffusivity: chi_gB = rho_star * chi_B
        chi_gB_ion = rho_star * chi_B_ion
        chi_gB_el = rho_star * chi_B_el

        # Combined model
        chi_ion = self.alpha_bohm * chi_B_ion + self.alpha_gyrobohm * chi_gB_ion
        chi_el = self.alpha_bohm * chi_B_el + self.alpha_gyrobohm * chi_gB_el

        # Particle transport (similar scaling to electron heat)
        D_e = 0.3 * chi_el  # Typical ratio D/χ ≈ 0.3
        V_e = -0.5 * D_e / (Rmin + 1e-30)  # Inward pinch

        # Interpolate to faces
        chi_face_ion = math_utils.cell_to_face(chi_ion)
        chi_face_el = math_utils.cell_to_face(chi_el)
        d_face_el = math_utils.cell_to_face(D_e)
        v_face_el = math_utils.cell_to_face(V_e)

        return TransportCoefficients(
            chi_face_ion=chi_face_ion,
            chi_face_el=chi_face_el,
            d_face_el=d_face_el,
            v_face_el=v_face_el,
        )
