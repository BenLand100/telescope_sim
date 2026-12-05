"""Telescope instrument assemblies."""

from telescope_sim.instruments.coma_corrector import (
    NOMINAL_PRIMARY_TO_L1_MM,
    QUATTRO_GPU_ELEMENTS,
    ComaCorrectorConfig,
    LensElementSpec,
    add_coma_corrector_to_train,
)
from telescope_sim.instruments.quattro200p import (
    Quattro200PConfig,
    build_quattro200p,
)

__all__ = [
    "LensElementSpec",
    "QUATTRO_GPU_ELEMENTS",
    "NOMINAL_PRIMARY_TO_L1_MM",
    "ComaCorrectorConfig",
    "add_coma_corrector_to_train",
    "Quattro200PConfig",
    "build_quattro200p",
]
