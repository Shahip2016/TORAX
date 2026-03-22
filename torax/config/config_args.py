# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""ToraxConfig: Pydantic-based top-level simulation configuration.

Converts a user-provided dictionary of Python primitives into a
validated Pydantic model that can construct all simulation components.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class NumericsConfig(BaseModel):
    """Numerics configuration (Pydantic model)."""
    t_initial: float = 0.0
    t_final: float = 1.0
    fixed_dt: float = 0.01
    adaptive_dt: bool = False
    dt_max: float = 0.1
    dt_min: float = 1e-6
    nr: int = 25
    theta_implicit: float = 1.0
    maxiter: int = 30
    tol: float = 1e-6
    pereverzev_diffusion: float = 0.0
    show_progress: bool = False


class ProfileConditionsConfig(BaseModel):
    """Profile conditions configuration."""
    Ti_bound_right: float = 1.0
    Te_bound_right: float = 1.0
    ne_bound_right: float = 0.5e20
    ne_bound_right_is_fGW: bool = False
    Ip_tot: float = 15.0e6
    set_pedestal: bool = False
    nbar: float = 1.0e20
    Zeff: float = 1.5
    Ai: float = 2.5
    Zi: float = 1.0


class RuntimeParamsConfig(BaseModel):
    """Combined runtime parameters configuration."""
    numerics: NumericsConfig = Field(default_factory=NumericsConfig)
    profile_conditions: ProfileConditionsConfig = Field(
        default_factory=ProfileConditionsConfig
    )


class GeometryConfig(BaseModel):
    """Geometry configuration."""
    geometry_type: str = "circular"
    Rmaj: float = 6.2
    Rmin: float = 2.0
    B0: float = 5.3
    elongation_at_edge: float = 1.72
    equilibrium_file: Optional[str] = None


class TransportConfig(BaseModel):
    """Transport model configuration."""
    transport_model: str = "constant"
    chi_i: float = 1.0
    chi_e: float = 1.0
    De: float = 1.0
    Ve: float = 0.0
    # Bohm-GyroBohm parameters
    alpha_bohm: float = 8e-5
    alpha_gyrobohm: float = 5e-6
    # QLKNN parameters
    qlknn_model_path: Optional[str] = None
    include_ITG: bool = True
    include_TEM: bool = True
    include_ETG: bool = True
    DVeff: bool = True


class SourcesConfig(BaseModel):
    """Sources configuration."""
    ohmic: bool = True
    fusion: bool = True
    bremsstrahlung: bool = True
    ion_electron_exchange: bool = True
    bootstrap_current: bool = True
    generic_current: bool = False
    cyclotron: bool = False
    impurity: bool = False
    impurity_fraction: float = 0.01
    Z_imp: float = 6.0
    constant: bool = False
    constant_value: float = 1.0e6
    gaussian: bool = False
    gaussian_amplitude: float = 5.0e6
    gaussian_center: float = 0.5
    gaussian_sigma: float = 0.1
    # External heating
    Pext_i: float = 0.0
    Pext_e: float = 0.0
    # External current
    j_ext_amplitude: float = 0.0
    j_ext_width: float = 0.25
    j_ext_center: float = 0.35


class SolverConfig(BaseModel):
    """Solver configuration."""
    solver_type: str = "linear"
    predictor_corrector: bool = False


class PedestalConfig(BaseModel):
    """Pedestal model configuration."""
    pedestal_model: str = "none"
    T_ped_ion: float = 5.0
    T_ped_el: float = 5.0
    n_ped: float = 0.7e20
    rho_ped: float = 0.91


class ToraxConfig(BaseModel):
    """Top-level TORAX simulation configuration.

    This is the main entry point for configuring a TORAX simulation.
    It can be constructed from a Python dictionary or directly from
    the Pydantic sub-models.

    Example:
        config = ToraxConfig(**config_dict)
        # or
        config = ToraxConfig(
            runtime_params=RuntimeParamsConfig(...),
            geometry=GeometryConfig(...),
        )
    """
    runtime_params: RuntimeParamsConfig = Field(
        default_factory=RuntimeParamsConfig
    )
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    transport: TransportConfig = Field(default_factory=TransportConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    pedestal: PedestalConfig = Field(default_factory=PedestalConfig)

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> ToraxConfig:
        """Construct ToraxConfig from a flat or nested dictionary."""
        return cls(**config_dict)
