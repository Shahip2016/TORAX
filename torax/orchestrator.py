# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Simulation orchestrator: assembles all components and runs the time loop.

The `run_simulation()` function is the main entry point that:
1. Builds geometry from configuration.
2. Initializes profiles and state.
3. Loops over time steps, computing transport, sources, solving PDEs.
4. Applies pedestal/sawtooth models.
5. Collects and returns simulation output.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp

from torax.config.config_args import ToraxConfig
from torax.config.runtime_params import RuntimeParams, NumericsParams, ProfileConditions
from torax.geometry.geometry import Geometry
from torax.geometry.circular_geometry import build_circular_geometry
from torax.fvm.cell_variable import CellVariable
from torax.state import (
    CoreProfiles, CoreTransport, CoreSources, PostProcessedOutputs,
    ToraxSimState,
)
from torax.solver.solver import LinearThetaMethodSolver, Solver
from torax.transport.transport_model import TransportModel, TransportCoefficients
from torax.transport.constant import ConstantTransportModel
from torax.sources.source import SourceModels
from torax.sources.ohmic_heat import OhmicHeatSource
from torax.sources.fusion_heat import FusionHeatSource
from torax.sources.bremsstrahlung import BremsstrahlungSource
from torax.sources.cyclotron_radiation import CyclotronRadiationSource
from torax.sources.impurity_radiation import ImpurityRadiationSource
from torax.sources.ion_electron_heat_exchange import IonElectronHeatExchangeSource
from torax.sources.bootstrap_current import BootstrapCurrentSource
from torax.pedestal.pedestal_model import PedestalModel, SetValuePedestal
from torax.mhd.sawtooth import SawtoothModel
from torax.neoclassical.sauter_model import SauterModel
from torax import constants, physics


def build_initial_profiles(
    geometry: Geometry,
    params: RuntimeParams,
) -> CoreProfiles:
    """Build initial plasma profiles from runtime parameters.

    Default profiles use parabolic shapes:
        T(ρ) = T_0 * (1 - ρ²)^α + T_bc

    Args:
        geometry: Tokamak geometry.
        params: Runtime parameters including boundary conditions.

    Returns:
        Initial CoreProfiles.
    """
    nr = geometry.nr
    rho = geometry.rho_cell
    drho = geometry.drho
    pc = params.profile_conditions

    # Default parabolic profiles
    parabolic = (1.0 - rho**2)

    if pc.Ti_initial_profile is not None:
        Ti_vals = pc.Ti_initial_profile
    else:
        Ti_vals = 8.0 * parabolic**1.5 + pc.Ti_bound_right

    if pc.Te_initial_profile is not None:
        Te_vals = pc.Te_initial_profile
    else:
        Te_vals = 8.0 * parabolic**1.5 + pc.Te_bound_right

    if pc.ne_initial_profile is not None:
        ne_vals = pc.ne_initial_profile
    else:
        ne_vals = pc.nbar * (1.0 + 0.5 * parabolic)

    # Initial poloidal flux from total plasma current
    # ψ(ρ) ∝ Ip * (ρ - ρ³/3) for uniform j: simplified
    psi_vals = (
        constants.MU_0 * pc.Ip_tot * geometry.Rmaj
        * (rho**2 / 2.0 - rho**4 / 4.0)
        / (2.0 * jnp.pi + 1e-30)
    )

    # Build CellVariable objects with boundary conditions
    temp_ion = CellVariable(
        value=Ti_vals,
        dr=drho,
        right_face_constraint=jnp.array(pc.Ti_bound_right),
    )
    temp_el = CellVariable(
        value=Te_vals,
        dr=drho,
        right_face_constraint=jnp.array(pc.Te_bound_right),
    )
    ne = CellVariable(
        value=ne_vals,
        dr=drho,
        right_face_constraint=jnp.array(pc.ne_bound_right),
    )
    psi = CellVariable(
        value=psi_vals,
        dr=drho,
        right_face_constraint=jnp.array(0.0),
    )

    ni = ne_vals / pc.Zi
    Zeff_arr = jnp.ones(nr) * pc.Zeff

    return CoreProfiles(
        temp_ion=temp_ion,
        temp_el=temp_el,
        ne=ne,
        psi=psi,
        ni=ni,
        ni_D=ni / 2.0,
        ni_T=ni / 2.0,
        Zeff=Zeff_arr,
        Ai=pc.Ai,
        Zi=pc.Zi,
    )


def compute_sources(
    source_models: SourceModels,
    core_profiles: CoreProfiles,
    geometry: Geometry,
) -> CoreSources:
    """Compute all source profiles.

    Args:
        source_models: Container of registered source models.
        core_profiles: Current profiles.
        geometry: Current geometry.

    Returns:
        CoreSources with all profiles filled.
    """
    nr = geometry.nr
    sources = CoreSources.zeros(nr)

    result_dict = source_models.compute_all(core_profiles, geometry)

    # Map source names to CoreSources fields
    if "ohmic_heat" in result_dict:
        sources = sources.replace(Pohm=result_dict["ohmic_heat"])
    if "fusion_heat" in result_dict:
        P_alpha = result_dict["fusion_heat"]
        sources = sources.replace(
            Pfus_i=P_alpha * 0.5,
            Pfus_e=P_alpha * 0.5,
        )
    if "bremsstrahlung" in result_dict:
        sources = sources.replace(Pbrem=result_dict["bremsstrahlung"])
    if "cyclotron" in result_dict:
        sources = sources.replace(Pcyc=result_dict["cyclotron"])
    if "impurity" in result_dict:
        sources = sources.replace(Pimp=result_dict["impurity"])
    if "ion_electron_exchange" in result_dict:
        sources = sources.replace(qei=result_dict["ion_electron_exchange"])
    if "bootstrap_current" in result_dict:
        sources = sources.replace(j_bootstrap=result_dict["bootstrap_current"])
    if "generic_current" in result_dict:
        sources = sources.replace(j_external=result_dict["generic_current"])
    if "constant_source" in result_dict:
        sources = sources.replace(Pext_e=sources.Pext_e + result_dict["constant_source"])
    if "gaussian_source" in result_dict:
        sources = sources.replace(Pext_e=sources.Pext_e + result_dict["gaussian_source"])

    return sources


def compute_post_processed(
    core_profiles: CoreProfiles,
    core_sources: CoreSources,
    geometry: Geometry,
) -> PostProcessedOutputs:
    """Compute post-processed diagnostic quantities.

    Args:
        core_profiles: Current profiles.
        core_sources: Current sources.
        geometry: Current geometry.

    Returns:
        PostProcessedOutputs with diagnostics.
    """
    nr = geometry.nr
    rho = geometry.rho_cell
    drho = geometry.drho
    vpr = geometry.vpr

    # Safety factor from poloidal flux
    psi = core_profiles.psi.value
    dpsi_drho = jnp.gradient(psi, rho)
    q_profile = jnp.abs(
        geometry.F * geometry.Phi_face[1:]
        / (geometry.Rmaj * jnp.abs(dpsi_drho) + 1e-30)
    )
    q_profile = jnp.clip(q_profile, 0.5, 30.0)

    # Magnetic shear
    dq_drho = jnp.gradient(q_profile, rho)
    s_profile = rho * dq_drho / (q_profile + 1e-30)

    # Total current density
    j_total = core_sources.j_bootstrap + core_sources.j_external

    # Enclosed plasma current (integrate j * area)
    Ip_profile = jnp.cumsum(j_total * vpr * drho)

    # Volume integrals for total powers
    cell_vol = vpr * drho
    P_alpha = float(jnp.sum(core_sources.Pfus_i * cell_vol + core_sources.Pfus_e * cell_vol))
    P_ohmic = float(jnp.sum(core_sources.Pohm * cell_vol))
    P_brem = float(jnp.sum(core_sources.Pbrem * cell_vol))
    P_cyc = float(jnp.sum(core_sources.Pcyc * cell_vol))
    P_imp = float(jnp.sum(core_sources.Pimp * cell_vol))
    P_fusion = P_alpha * 5.0 / 3.5  # Total fusion including neutron power

    # Thermal stored energy: W = 3/2 * integral(p dV)
    p_total = core_profiles.ne.value * (
        core_profiles.temp_ion.value + core_profiles.temp_el.value
    ) * constants.KEEV_TO_JOULES
    W_thermal = float(1.5 * jnp.sum(p_total * cell_vol))

    # Poloidal beta: beta_p = 2μ₀ <p> V / (Ip² * L_p)
    # Simplified: beta_p ≈ 8π²a² <p> / (μ₀ Ip²)
    p_avg = jnp.sum(p_total * cell_vol) / (jnp.sum(cell_vol) + 1e-30)
    Ip_total = Ip_profile[-1]
    beta_pol = float(
        8.0 * jnp.pi**2 * geometry.Rmin**2 * p_avg
        / (constants.MU_0 * Ip_total**2 + 1e-30)
    )

    # Internal inductance: li ≈ <B_p²> V / (μ₀ Ip R)²
    li = float(jnp.clip(beta_pol * 0.5, 0.3, 3.0))  # Approximate

    return PostProcessedOutputs(
        q_profile=q_profile,
        s_profile=s_profile,
        j_total=j_total,
        Ip_profile=Ip_profile,
        P_alpha_total=P_alpha,
        P_ohmic_total=P_ohmic,
        P_brem_total=P_brem,
        P_cyc_total=P_cyc,
        P_imp_total=P_imp,
        P_fusion_total=P_fusion,
        li=li,
        beta_pol=beta_pol,
        W_thermal=W_thermal,
    )


def build_components_from_config(
    config: ToraxConfig,
) -> tuple[Geometry, RuntimeParams, TransportModel, SourceModels, Solver, Optional[PedestalModel]]:
    """Build all simulation components from a ToraxConfig.

    Args:
        config: Top-level configuration.

    Returns:
        Tuple of (geometry, params, transport_model, source_models, solver, pedestal_model).
    """
    # Build geometry
    geo_cfg = config.geometry
    nr = config.runtime_params.numerics.nr
    geometry = build_circular_geometry(
        nr=nr,
        Rmaj=geo_cfg.Rmaj,
        Rmin=geo_cfg.Rmin,
        B0=geo_cfg.B0,
        elongation_at_edge=geo_cfg.elongation_at_edge,
    )

    # Build runtime params
    params = RuntimeParams(
        numerics=NumericsParams(
            t_initial=config.runtime_params.numerics.t_initial,
            t_final=config.runtime_params.numerics.t_final,
            fixed_dt=config.runtime_params.numerics.fixed_dt,
            nr=nr,
            theta_implicit=config.runtime_params.numerics.theta_implicit,
            show_progress=config.runtime_params.numerics.show_progress,
        ),
        profile_conditions=ProfileConditions(
            Ti_bound_right=config.runtime_params.profile_conditions.Ti_bound_right,
            Te_bound_right=config.runtime_params.profile_conditions.Te_bound_right,
            ne_bound_right=config.runtime_params.profile_conditions.ne_bound_right,
            Ip_tot=config.runtime_params.profile_conditions.Ip_tot,
            Zeff=config.runtime_params.profile_conditions.Zeff,
            Ai=config.runtime_params.profile_conditions.Ai,
        ),
    )

    # Build transport model
    from torax.transport.bohm_gyrobohm import BohmGyroBohm
    from torax.transport.qlknn_wrapper import QLKNNTransportModel

    tc = config.transport
    if tc.transport_model == "constant":
        transport_model: TransportModel = ConstantTransportModel(
            chi_i=tc.chi_i, chi_e=tc.chi_e, De=tc.De, Ve=tc.Ve,
        )
    elif tc.transport_model == "bohm-gyrobohm":
        transport_model = BohmGyroBohm(
            alpha_bohm=tc.alpha_bohm, alpha_gyrobohm=tc.alpha_gyrobohm,
        )
    elif tc.transport_model == "qlknn":
        transport_model = QLKNNTransportModel(
            model_path=tc.qlknn_model_path,
            include_ITG=tc.include_ITG,
            include_TEM=tc.include_TEM,
            include_ETG=tc.include_ETG,
        )
    else:
        transport_model = ConstantTransportModel()

    # Build source models
    source_models = SourceModels()
    sc = config.sources
    if sc.ohmic:
        source_models.add_source(OhmicHeatSource())
    if sc.fusion:
        source_models.add_source(FusionHeatSource())
    if sc.bremsstrahlung:
        source_models.add_source(BremsstrahlungSource())
    if sc.cyclotron:
        source_models.add_source(CyclotronRadiationSource())
    if sc.impurity:
        source_models.add_source(
            ImpurityRadiationSource(
                impurity_fraction=sc.impurity_fraction,
                Z_imp=sc.Z_imp,
            )
        )
    if sc.ion_electron_exchange:
        source_models.add_source(IonElectronHeatExchangeSource())
    if sc.bootstrap_current:
        source_models.add_source(BootstrapCurrentSource())
    if sc.constant:
        source_models.add_source(
            torax.sources.constant_source.ConstantSource(
                value=sc.constant_value,
                name="constant_source",
            )
        )
    if sc.gaussian:
        source_models.add_source(
            torax.sources.gaussian_source.GaussianSource(
                amplitude=sc.gaussian_amplitude,
                center=sc.gaussian_center,
                sigma=sc.gaussian_sigma,
                name="gaussian_source",
            )
        )

    # Build solver
    solver_cfg = config.solver
    if solver_cfg.solver_type == "linear":
        solver: Solver = LinearThetaMethodSolver(
            theta=params.numerics.theta_implicit,
            predictor_corrector=solver_cfg.predictor_corrector,
        )
    else:
        from torax.solver.solver import NewtonRaphsonSolver
        solver = NewtonRaphsonSolver(theta=params.numerics.theta_implicit)

    # Build pedestal model
    pedestal_model: Optional[PedestalModel] = None
    if config.pedestal.pedestal_model != "none":
        pedestal_model = SetValuePedestal(
            T_ped_ion=config.pedestal.T_ped_ion,
            T_ped_el=config.pedestal.T_ped_el,
            n_ped=config.pedestal.n_ped,
            rho_ped=config.pedestal.rho_ped,
        )

    return geometry, params, transport_model, source_models, solver, pedestal_model


def run_simulation(
    config: Optional[ToraxConfig] = None,
    geometry: Optional[Geometry] = None,
    params: Optional[RuntimeParams] = None,
    transport_model: Optional[TransportModel] = None,
    source_models: Optional[SourceModels] = None,
    solver: Optional[Solver] = None,
    pedestal_model: Optional[PedestalModel] = None,
) -> List[ToraxSimState]:
    """Run a TORAX simulation.

    Can be invoked with a ToraxConfig or with individual components.

    Args:
        config: Optional ToraxConfig (builds all components).
        geometry: Optional pre-built geometry.
        params: Optional runtime parameters.
        transport_model: Optional transport model.
        source_models: Optional source models.
        solver: Optional PDE solver.
        pedestal_model: Optional pedestal model.

    Returns:
        List of ToraxSimState at each output time step.
    """
    if config is not None:
        geometry, params, transport_model, source_models, solver, pedestal_model = (
            build_components_from_config(config)
        )
    else:
        if geometry is None:
            geometry = build_circular_geometry()
        if params is None:
            params = RuntimeParams.default()
        if transport_model is None:
            transport_model = ConstantTransportModel()
        if source_models is None:
            source_models = SourceModels()
        if solver is None:
            solver = LinearThetaMethodSolver()

    # Initialize profiles
    core_profiles = build_initial_profiles(geometry, params)

    # Time-stepping loop
    t = params.numerics.t_initial
    dt = params.numerics.fixed_dt
    t_final = params.numerics.t_final
    step = 0
    history: List[ToraxSimState] = []

    from torax.orchestration.progress import get_progress_bar
    pbar = get_progress_bar(total=t_final, enabled=params.numerics.show_progress)

    while t < t_final - 1e-12:
        dt_actual = min(dt, t_final - t)
        
        pbar.update(t)

        # Compute transport coefficients
        transport_coeffs = transport_model.compute_transport(core_profiles, geometry)
        core_transport = CoreTransport(
            chi_face_ion=transport_coeffs.chi_face_ion,
            chi_face_el=transport_coeffs.chi_face_el,
            d_face_el=transport_coeffs.d_face_el,
            v_face_el=transport_coeffs.v_face_el,
        )

        # Compute source profiles
        core_sources = compute_sources(source_models, core_profiles, geometry)

        # Solve transport equations
        core_profiles = solver.solve(
            core_profiles, core_transport, core_sources, geometry, dt_actual,
        )

        # Apply pedestal model if active
        if pedestal_model is not None:
            ped = pedestal_model.compute_pedestal(core_profiles, geometry)
            rho = geometry.rho_cell
            core_profiles = core_profiles.replace(
                temp_ion=core_profiles.temp_ion.replace(
                    value=SetValuePedestal.apply_pedestal(
                        core_profiles.temp_ion.value, rho,
                        ped.rho_ped, ped.T_ped_ion,
                        params.profile_conditions.Ti_bound_right,
                    )
                ),
                temp_el=core_profiles.temp_el.replace(
                    value=SetValuePedestal.apply_pedestal(
                        core_profiles.temp_el.value, rho,
                        ped.rho_ped, ped.T_ped_el,
                        params.profile_conditions.Te_bound_right,
                    )
                ),
                ne=core_profiles.ne.replace(
                    value=SetValuePedestal.apply_pedestal(
                        core_profiles.ne.value, rho,
                        ped.rho_ped, ped.n_ped,
                        params.profile_conditions.ne_bound_right,
                    )
                ),
            )

        t += dt_actual
        step += 1

        # Compute diagnostics
        post_processed = compute_post_processed(
            core_profiles, core_sources, geometry,
        )

        state = ToraxSimState(
            t=t,
            dt=dt_actual,
            core_profiles=core_profiles,
            core_transport=core_transport,
            core_sources=core_sources,
            post_processed=post_processed,
            step_number=step,
        )
        history.append(state)
    
    pbar.update(t)
    pbar.close()

    return history
