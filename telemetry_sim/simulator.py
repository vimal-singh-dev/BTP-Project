"""Physically grounded IVF incubator telemetry simulator and fault-injection engine.

Implements Section 5.5 of the research monograph:
- Nominal baseline: PID-like oscillations around 37.0 C, 6.0% CO2, 5.0% O2, 95% RH.
- Four fault modes:
  1. thermal_drift: Gradual thermal drift (+0.008 C/min).
  2. door_open: Transient door-open excursion (-0.15 C, -0.6% CO2 recovery curve).
  3. co2_drop: CO2 regulator depletion (step drop toward ambient).
  4. sensor_flatline: Stuck-at-value sensor fault (zero variance).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import numpy as np

CHANNELS = ["temperature_c", "co2_percent", "o2_percent", "humidity_percent", "door_open"]
FaultType = Literal["thermal_drift", "door_open", "co2_drop", "sensor_flatline"]

HARD_LIMITS = {
    "temperature_c": (36.75, 37.25),  # |T - 37.0| > 0.25 C
    "co2_percent": (5.5, 6.5),        # |CO2 - 6.0| > 0.5%
    "o2_percent": (4.5, 5.5),
    "humidity_percent": (80.0, 100.0),
}


@dataclass
class TelemetrySample:
    recorded_at: str
    temperature_c: float
    co2_percent: float
    o2_percent: float
    humidity_percent: float
    door_open: int
    fault: str | None = None

    def as_vector(self) -> list[float]:
        return [
            self.temperature_c,
            self.co2_percent,
            self.o2_percent,
            self.humidity_percent,
            float(self.door_open),
        ]


class IncubatorTelemetrySimulator:
    """Stateful 10-second cadence incubator simulator with PID drift and fault injection."""

    def __init__(self, dt_seconds: float = 10.0, seed: int = 42) -> None:
        self.dt_seconds = dt_seconds
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.fault: str | None = None
        self.fault_tick = 0
        self._flatline_temp: float | None = None

    def set_fault(self, fault: str | None) -> None:
        if fault in (None, "", "clear", "none"):
            self.fault = None
            self.fault_tick = 0
            self._flatline_temp = None
        else:
            if fault not in {"thermal_drift", "door_open", "co2_drop", "sensor_flatline"}:
                raise ValueError(f"Unknown fault scenario: {fault}")
            self.fault = fault
            self.fault_tick = 0
            self._flatline_temp = None

    def step(self, timestamp: datetime | None = None) -> TelemetrySample:
        self.step_count += 1
        t_sec = self.step_count * self.dt_seconds

        # Subtle PID control oscillation + Gaussian sensor noise
        pid_temp = 0.015 * math.sin(2.0 * math.pi * t_sec / 600.0)
        pid_co2 = 0.020 * math.sin(2.0 * math.pi * t_sec / 900.0)

        temp = 37.0 + pid_temp + float(self.rng.normal(0.0, 0.025))
        co2 = 6.0 + pid_co2 + float(self.rng.normal(0.0, 0.04))
        o2 = 5.0 + float(self.rng.normal(0.0, 0.05))
        humidity = min(99.5, max(85.0, 95.0 + float(self.rng.normal(0.0, 0.7))))
        door = 0

        if self.fault is not None:
            self.fault_tick += 1
            elapsed_min = (self.fault_tick * self.dt_seconds) / 60.0

            if self.fault == "thermal_drift":
                # +0.008 C/min heater calibration loss (accelerated slightly for live demo if dt<10)
                temp += min(elapsed_min * 0.008, 0.85)
            elif self.fault == "door_open":
                # Transient excursion: -0.15 C and -0.6% CO2 with exponential recovery after initial open
                door = 1
                temp -= 0.15 + 0.08 * math.exp(-elapsed_min / 3.0)
                co2 -= 0.60 + 0.30 * math.exp(-elapsed_min / 4.0)
                o2 += 0.45
                humidity -= 4.0
            elif self.fault == "co2_drop":
                # Step drop toward ambient due to CO2 regulator depletion
                co2 -= min(0.8 + elapsed_min * 0.05, 2.5)
            elif self.fault == "sensor_flatline":
                # Stuck-at-value zero variance over >= 60s
                if self._flatline_temp is None:
                    self._flatline_temp = 36.600
                temp = self._flatline_temp

        ts = (timestamp or datetime.now(timezone.utc)).isoformat()
        return TelemetrySample(
            recorded_at=ts,
            temperature_c=round(temp, 3),
            co2_percent=round(co2, 3),
            o2_percent=round(o2, 3),
            humidity_percent=round(humidity, 2),
            door_open=door,
            fault=self.fault,
        )


def generate_nominal_dataset(
    days: float = 30.0,
    dt_seconds: float = 10.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate nominal baseline telemetry array of shape (N, 5)."""
    n_steps = int((days * 24 * 3600) / dt_seconds)
    sim = IncubatorTelemetrySimulator(dt_seconds=dt_seconds, seed=seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    data = np.empty((n_steps, len(CHANNELS)), dtype=np.float32)
    for i in range(n_steps):
        sample = sim.step(t0 + timedelta(seconds=i * dt_seconds))
        data[i] = sample.as_vector()
    return data


def generate_fault_test_streams(
    dt_seconds: float = 10.0,
    seed: int = 123,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Generate labeled validation/test streams for each of the 4 fault modes.

    Each stream has 30 min (180 steps) of nominal operation followed by
    30 min (180 steps) of injected fault. Returns {fault_name: (X_series, y_labels)}.
    """
    faults: list[FaultType] = ["thermal_drift", "door_open", "co2_drop", "sensor_flatline"]
    streams: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    t0 = datetime(2026, 2, 1, tzinfo=timezone.utc)

    for idx, fault_name in enumerate(faults):
        sim = IncubatorTelemetrySimulator(dt_seconds=dt_seconds, seed=seed + idx)
        n_nom = 180
        n_fault = 180
        total = n_nom + n_fault
        arr = np.empty((total, len(CHANNELS)), dtype=np.float32)
        labels = np.zeros(total, dtype=np.int64)

        for i in range(n_nom):
            arr[i] = sim.step(t0 + timedelta(seconds=i * dt_seconds)).as_vector()

        sim.set_fault(fault_name)
        for i in range(n_nom, total):
            arr[i] = sim.step(t0 + timedelta(seconds=i * dt_seconds)).as_vector()
            labels[i] = 1

        streams[fault_name] = (arr, labels)

    return streams
