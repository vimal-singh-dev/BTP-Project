"""Physically grounded IVF incubator telemetry simulator (Stream B)."""

from .simulator import (
    CHANNELS,
    HARD_LIMITS,
    IncubatorTelemetrySimulator,
    generate_fault_test_streams,
    generate_nominal_dataset,
)

__all__ = [
    "CHANNELS",
    "HARD_LIMITS",
    "IncubatorTelemetrySimulator",
    "generate_fault_test_streams",
    "generate_nominal_dataset",
]
