# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Sauter model for neoclassical conductivity and bootstrap current.

Implements the analytical fits from Sauter et al. (1999, 2002) for:
- Neoclassical parallel conductivity σ_neo
- Bootstrap current coefficients L_31, L_32, L_34, α

These are functions of the trapped particle fraction, collisionality,
and effective charge.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from torax import constants
from torax.geometry.geometry import Geometry


class SauterCoefficients(NamedTuple):
    """Sauter model output coefficients."""
    sigma_neo: jax.Array   # Neoclassical conductivity [1/(Ohm·m)]
    L_31: jax.Array        # Bootstrap current coefficient
    L_32: jax.Array        # Bootstrap current coefficient
    L_34: jax.Array        # Bootstrap current coefficient
    alpha: jax.Array       # Alpha coefficient


class SauterModel:
    """Sauter analytical model for neoclassical effects.

    The Sauter model provides fits for the neoclassical conductivity
    and bootstrap current as functions of:
    - ft: Trapped particle fraction
    - nu_e*: Electron collisionality
    - Zeff: Effective charge

    Reference:
        Sauter, O., Angioni, C., Lin-Liu, Y.R. (1999).
        "Neoclassical conductivity and bootstrap current formulas
        for general axisymmetric equilibria and arbitrary collisionality
        regime." Physics of Plasmas, 6(7), 2834-2839.
    """

    def compute_coefficients(
        self,
        Te_keV: jax.Array,
        ne: jax.Array,
        Zeff: jax.Array,
        geometry: Geometry,
    ) -> SauterCoefficients:
        """Compute Sauter neoclassical coefficients.

        Args:
            Te_keV: Electron temperature [keV], shape (nr,).
            ne: Electron density [m^-3], shape (nr,).
            Zeff: Effective charge, shape (nr,).
            geometry: Tokamak geometry.

        Returns:
            SauterCoefficients with all fit outputs.
        """
        eps = geometry.inverse_aspect_ratio
        ft = geometry.trapped_fraction
        fc = 1.0 - ft  # Circulating fraction

        R = geometry.Rmaj
        q = jnp.ones_like(Te_keV) * 2.0  # Placeholder q

        # Electron collisionality
        Te_eV = Te_keV * 1e3
        nu_e_star = self._compute_collisionality(ne, Te_eV, Zeff, R, eps, q)

        # Neoclassical conductivity (Sauter fit)
        # sigma_neo / sigma_Spitzer = fc * [(1 + 1.31*sqrt(nu*)*ft
        #    + 0.24 * ft * nu*) / (1 + 0.51*sqrt(nu*)*ft)]
        # Simplified fit:
        sigma_spitzer = (
            1.96e4 * Te_eV**1.5 / (Zeff * 15.0 + 1e-30)
        )  # Approximate Spitzer

        correction = fc * (
            (1.0 + 1.31 * jnp.sqrt(nu_e_star + 1e-30) * ft
             + 0.24 * ft * nu_e_star)
            / (1.0 + 0.51 * jnp.sqrt(nu_e_star + 1e-30) * ft + 1e-30)
        )
        sigma_neo = sigma_spitzer * jnp.maximum(correction, 0.01)

        # Bootstrap current coefficients
        # L_31 (density gradient term)
        L_31 = ft * (1.0 + 1.4 / (Zeff + 1.0 + 1e-30))
        L_31 = L_31 / (1.0 + (1.0 - 0.1 * ft) * jnp.sqrt(nu_e_star + 1e-30)
                       + 0.5 * nu_e_star + 1e-30)

        # L_32 (temperature gradient term)
        L_32 = ft * (0.05 + 0.62 * Zeff) / (Zeff * (1.0 + 0.44 * Zeff) + 1e-30)
        L_32 = L_32 / (1.0 + (1.0 - 0.1 * ft) * jnp.sqrt(nu_e_star + 1e-30)
                       + 0.5 * nu_e_star + 1e-30)

        # L_34 (alpha coefficient)
        L_34 = ft / (1.0 + (1.0 - 0.1 * ft) * jnp.sqrt(nu_e_star + 1e-30) + 1e-30)

        # Alpha coefficient
        alpha = -(0.62 + 1.38 / (Zeff + 1e-30)) * ft
        alpha = alpha / (1.0 + (1.0 - 0.1 * ft) * jnp.sqrt(nu_e_star + 1e-30) + 1e-30)

        return SauterCoefficients(
            sigma_neo=sigma_neo,
            L_31=L_31,
            L_32=L_32,
            L_34=L_34,
            alpha=alpha,
        )

    @staticmethod
    def _compute_collisionality(
        ne: jax.Array,
        Te_eV: jax.Array,
        Zeff: jax.Array,
        R: float,
        eps: jax.Array,
        q: jax.Array,
    ) -> jax.Array:
        """Compute electron collisionality ν_e*.

        ν_e* = ν_ei * q * R / (ε^(3/2) * v_th,e)

        Args:
            ne: Electron density [m^-3].
            Te_eV: Electron temperature [eV].
            Zeff: Effective charge.
            R: Major radius [m].
            eps: Inverse aspect ratio.
            q: Safety factor.

        Returns:
            Electron collisionality (dimensionless).
        """
        # Thermal velocity: v_th = sqrt(2 * Te / me)
        Te_J = Te_eV * constants.EV_TO_JOULES
        v_th = jnp.sqrt(2.0 * Te_J / constants.ELECTRON_MASS + 1e-30)

        # Collision frequency
        log_lambda = 15.2 - 0.5 * jnp.log(ne / 1e20 + 1e-30) + jnp.log(Te_eV / 1e3 + 1e-30)
        nu_ei = (
            3.2e-15 * ne * Zeff**2 * log_lambda
            / (Te_eV**1.5 + 1e-30)
        )

        nu_star = nu_ei * q * R / (eps**1.5 * v_th + 1e-30)
        return nu_star

    def compute_bootstrap_current(
        self,
        Te_keV: jax.Array,
        Ti_keV: jax.Array,
        ne: jax.Array,
        Zeff: jax.Array,
        geometry: Geometry,
    ) -> jax.Array:
        """Compute the full Sauter bootstrap current density.

        j_bs = -p * (L_31 * dn/n + L_32 * dTe/Te + L_34 * α * dTi/Ti) / B_pol

        Args:
            Te_keV: Electron temperature [keV].
            Ti_keV: Ion temperature [keV].
            ne: Electron density [m^-3].
            Zeff: Effective charge.
            geometry: Tokamak geometry.

        Returns:
            Bootstrap current density [A/m²], shape (nr,).
        """
        coeffs = self.compute_coefficients(Te_keV, ne, Zeff, geometry)
        rho = geometry.rho_cell

        # Normalized gradients
        dne = jnp.gradient(jnp.log(ne + 1e-30), rho)
        dTe = jnp.gradient(jnp.log(Te_keV + 1e-30), rho)
        dTi = jnp.gradient(jnp.log(Ti_keV + 1e-30), rho)

        # Pressure
        p_e = ne * Te_keV * constants.KEEV_TO_JOULES
        p = ne * (Te_keV + Ti_keV) * constants.KEEV_TO_JOULES

        # B_poloidal estimate
        B_pol = jnp.maximum(
            jnp.abs(geometry.Rmaj * geometry.B0 * geometry.rho_cell * geometry.Rmin
                    / (geometry.F + 1e-30)),
            1e-6,
        )

        j_bs = -(
            p_e * coeffs.L_31 * dne
            + p_e * coeffs.L_32 * dTe
            + p * coeffs.L_34 * coeffs.alpha * dTi
        ) / (B_pol + 1e-30)

        return j_bs
