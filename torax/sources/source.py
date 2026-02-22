# Copyright 2024 The TORAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Base Source class and SourceModels container.

A Source produces heat, particle, or current deposition profiles used
to compute PDE source/sink coefficients during the simulation step.
"""

from __future__ import annotations

import abc
from typing import Any, Dict, Optional, Sequence

import jax
import jax.numpy as jnp

from torax.geometry.geometry import Geometry


class Source(abc.ABC):
    """Abstract base class for TORAX source models.

    A Source computes radial profiles of energy deposition, particle
    injection, or current drive that enter the transport PDEs as
    source/sink terms.

    Subclasses implement `compute()` to return the source profile
    at a given set of plasma conditions.
    """

    def __init__(self, name: str = "source"):
        self.name = name

    @abc.abstractmethod
    def compute(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> jax.Array:
        """Compute the source profile.

        Args:
            core_profiles: Current plasma profiles (CoreProfiles).
            geometry: Current geometry.
            **kwargs: Additional model-specific parameters.

        Returns:
            Source profile on cell centers, shape (nr,).
        """


class SourceModels:
    """Container for all source models used in a simulation.

    Provides methods to compute all source profiles and package them
    into a CoreSources object.

    Attributes:
        sources: Ordered list of Source instances.
    """

    def __init__(self, sources: Optional[Sequence[Source]] = None):
        self.sources = list(sources) if sources is not None else []

    def add_source(self, source: Source) -> None:
        """Add a source model."""
        self.sources.append(source)

    def get_source(self, name: str) -> Optional[Source]:
        """Get a source by name."""
        for s in self.sources:
            if s.name == name:
                return s
        return None

    def compute_all(
        self,
        core_profiles: Any,
        geometry: Geometry,
        **kwargs,
    ) -> Dict[str, jax.Array]:
        """Compute all source profiles.

        Args:
            core_profiles: Current plasma profiles.
            geometry: Current geometry.

        Returns:
            Dictionary mapping source name -> profile array.
        """
        results = {}
        for source in self.sources:
            results[source.name] = source.compute(
                core_profiles, geometry, **kwargs
            )
        return results
