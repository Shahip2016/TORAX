# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""QLKNN transport model: neural network surrogate for QuaLiKiz.

QuaLiKiz is a quasilinear gyrokinetic code that predicts turbulent
transport. QLKNN is a neural network trained to emulate QuaLiKiz
predictions, providing fast inference while retaining physics accuracy.

TORAX supports QLKNN-hyper-10D and QLKNN-7x11 model variants.
"""

from __future__ import annotations

from typing import Any, Optional

import jax
import jax.numpy as jnp

from torax.transport.transport_model import TransportModel, TransportCoefficients
from torax.geometry.geometry import Geometry
from torax import constants, math_utils


class QLKNNTransportModel(TransportModel):
    """QLKNN neural network surrogate for QuaLiKiz turbulent transport.

    Takes normalized input features (temperature/density gradients,
    safety factor, magnetic shear, etc.) and outputs turbulent
    transport fluxes which are then converted to diffusivities.

    The model uses JAX-native neural network inference for seamless
    integration with TORAX's JIT compilation and auto-differentiation.

    Attributes:
        model_path: Path to saved QLKNN model weights.
        include_ITG: Whether to include Ion Temperature Gradient mode.
        include_TEM: Whether to include Trapped Electron Mode.
        include_ETG: Whether to include Electron Temperature Gradient mode.
        DVeff: Whether to output effective D and V components.
        chi_min: Minimum transport coefficient [m²/s].
        chi_max: Maximum transport coefficient [m²/s].
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        include_ITG: bool = True,
        include_TEM: bool = True,
        include_ETG: bool = True,
        DVeff: bool = True,
        chi_min: float = 0.01,
        chi_max: float = 100.0,
    ):
        super().__init__(name="qlknn")
        self.model_path = model_path
        self.include_ITG = include_ITG
        self.include_TEM = include_TEM
        self.include_ETG = include_ETG
        self.DVeff = DVeff
        self.chi_min = chi_min
        self.chi_max = chi_max
        self._weights = None
        self._biases = None

    def _compute_input_features(
        self,
        core_profiles: Any,
        geometry: Geometry,
    ) -> jax.Array:
        """Compute the normalized input features for QLKNN.

        Standard QLKNN-10D inputs:
            1. R/L_{Ti} — Normalized ion temp gradient
            2. R/L_{Te} — Normalized electron temp gradient
            3. R/L_{ne} — Normalized density gradient
            4. q — Safety factor
            5. s_hat — Magnetic shear
            6. α_MHD — Normalized pressure gradient (MHD alpha)
            7. T_i/T_e — Ion-to-electron temperature ratio
            8. Z_eff — Effective charge
            9. β_e — Local electron beta (normalized)
            10. ν* — Collisionality

        Args:
            core_profiles: Current plasma profiles.
            geometry: Current geometry.

        Returns:
            Input features, shape (nr, 10).
        """
        Ti = core_profiles.temp_ion.value
        Te = core_profiles.temp_el.value
        ne = core_profiles.ne.value
        rho = geometry.rho_cell
        R = geometry.Rmaj
        Rmin = geometry.Rmin
        B0_sq = geometry.B0**2

        # Cache reciprocal of Rmin to avoid repeated divisions
        inv_Rmin = 1.0 / (Rmin + 1e-30)

        # Normalized gradients: R/L = -R * (1/X) * dX/dρ * (1/a)
        # Using a unified gradient computation where possible
        dTi_drho = jnp.gradient(Ti, rho)
        dTe_drho = jnp.gradient(Te, rho)
        dne_drho = jnp.gradient(ne, rho)

        RLTi = -R * dTi_drho / (Ti * Rmin + 1e-30)
        RLTe = -R * dTe_drho / (Te * Rmin + 1e-30)
        RLne = -R * dne_drho / (ne * Rmin + 1e-30)

        # Safety factor q from poloidal flux
        psi = core_profiles.psi.value
        dpsi = jnp.gradient(psi, rho)
        q = jnp.abs(geometry.F * geometry.vpr) / (
            4.0 * jnp.pi**2 * jnp.abs(dpsi) + 1e-30
        )
        q = jnp.clip(q, 0.5, 10.0)

        # Magnetic shear: s = (ρ/q) * dq/dρ
        dq_drho = jnp.gradient(q, rho)
        s_hat = rho * dq_drho / (q + 1e-30)

        # MHD alpha: α = -q²R * dp/dr / (B²/2μ₀)
        p = ne * (Ti + Te) * constants.KEEV_TO_JOULES
        dp_drho = jnp.gradient(p, rho)
        alpha_mhd = -q**2 * R * dp_drho / (
            B0_sq / (2.0 * constants.MU_0) * Rmin + 1e-30
        )

        # Temperature ratio
        Ti_Te = Ti / (Te + 1e-30)

        # Zeff
        Zeff = core_profiles.Zeff

        # Electron beta: β_e = 2μ₀ ne Te / B²
        beta_e = 2.0 * constants.MU_0 * ne * Te * constants.KEEV_TO_JOULES / (B0_sq + 1e-30)

        # Collisionality: ν* ∝ ne * R * q / (Te^2 * ε^(3/2))
        eps = geometry.inverse_aspect_ratio
        nu_star = (
            0.012 * ne / 1e19 * R * q * Zeff
            / ((Te + 1e-30)**2 * (eps + 1e-30)**1.5 + 1e-30)
        )

        return jnp.stack([
            RLTi, RLTe, RLne, q, s_hat, alpha_mhd,
            Ti_Te, Zeff, beta_e, nu_star,
        ], axis=-1)

    def _neural_network_inference(
        self, features: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Run neural network inference on input features.

        Uses a simple multi-layer perceptron architecture:
            hidden = relu(W1 @ x + b1)
            hidden = relu(W2 @ hidden + b2)
            output = W3 @ hidden + b3

        If model weights are not loaded, uses a fallback parametric model.

        Args:
            features: Input features, shape (nr, 10).

        Returns:
            Tuple of (qi_flux, qe_flux, Gamma_e, Gamma_e_v) at cell centers.
        """
        if self._weights is not None:
            # Full neural network inference
            h = features
            for W, b in zip(self._weights, self._biases):
                h = jax.nn.relu(h @ W + b)
            output = h
            qi_flux = output[:, 0]
            qe_flux = output[:, 1]
            gamma_e = output[:, 2]
            gamma_v = output[:, 3]
        else:
            # Fallback: simplified parametric model based on typical QLKNN behavior
            RLTi = features[:, 0]
            RLTe = features[:, 1]
            q_val = features[:, 3]

            # ITG-like scaling: chi_i ∝ max(R/L_Ti - R/L_Ti_crit, 0)
            RLTi_crit = 4.0  # Critical gradient threshold
            RLTe_crit = 5.0

            itg_drive = jnp.maximum(RLTi - RLTi_crit, 0.0)
            tem_drive = jnp.maximum(RLTe - RLTe_crit, 0.0)

            qi_flux = 2.0 * itg_drive * (1.0 + 0.5 * q_val)
            qe_flux = 1.5 * tem_drive * (1.0 + 0.3 * q_val) + 0.5 * itg_drive
            gamma_e = 0.3 * qi_flux  # D/chi ~ 0.3
            gamma_v = -0.1 * gamma_e  # Inward pinch

        return qi_flux, qe_flux, gamma_e, gamma_v

    def compute_transport(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> TransportCoefficients:
        """Compute QLKNN transport coefficients.

        Computes normalized input features, runs NN inference,
        and converts fluxes to diffusivities and convection velocities.

        Args:
            core_profiles: Current plasma profiles.
            geometry: Current geometry.

        Returns:
            TransportCoefficients at cell faces.
        """
        features = self._compute_input_features(core_profiles, geometry)
        qi, qe, gamma_d, gamma_v = self._neural_network_inference(features)

        # Convert fluxes to diffusivities
        # chi = Q / (n * dT/dr) approximately
        Ti = core_profiles.temp_ion.value
        Te = core_profiles.temp_el.value
        ne = core_profiles.ne.value

        dTi = jnp.abs(jnp.gradient(Ti, geometry.rho_cell)) + 1e-30
        dTe = jnp.abs(jnp.gradient(Te, geometry.rho_cell)) + 1e-30

        # GyroBohm units for normalization
        rho_s = jnp.sqrt(
            core_profiles.Ai * constants.PROTON_MASS
            * Ti * constants.KEEV_TO_JOULES + 1e-30
        ) / (constants.ELECTRON_CHARGE * geometry.B0 + 1e-30)
        chi_GB = rho_s**2 * constants.KEEV_TO_JOULES * Ti / (
            constants.ELECTRON_CHARGE * geometry.B0 * geometry.Rmin**2 + 1e-30
        )

        chi_i = jnp.maximum(qi * chi_GB, self.chi_min)
        chi_e = jnp.maximum(qe * chi_GB, self.chi_min)
        D_e = jnp.maximum(gamma_d * chi_GB, 0.01)
        V_e = gamma_v * chi_GB / (geometry.Rmin + 1e-30)

        # Clip to physical range
        chi_i = jnp.clip(chi_i, self.chi_min, self.chi_max)
        chi_e = jnp.clip(chi_e, self.chi_min, self.chi_max)

        # Interpolate to faces
        chi_face_ion = math_utils.cell_to_face(chi_i)
        chi_face_el = math_utils.cell_to_face(chi_e)
        d_face_el = math_utils.cell_to_face(D_e)
        v_face_el = math_utils.cell_to_face(V_e)

        return TransportCoefficients(
            chi_face_ion=chi_face_ion,
            chi_face_el=chi_face_el,
            d_face_el=d_face_el,
            v_face_el=v_face_el,
        )
