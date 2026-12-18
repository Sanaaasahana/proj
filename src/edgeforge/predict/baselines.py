"""The two baselines protocol P2-H1 compares ForgePredict against (ADR 0040).

Both see exactly the training examples the predictor sees, and predict only within the
same backend, device type, precision and threads. Where no training example shares that
setup, a baseline has no prediction (None), which the analysis counts.

* **FLOPs scaling:** rate x FLOPs, the rate being the median of value / FLOPs over the
  training examples of the same device and setup. For a device without training
  examples (zero-shot), the most similar seen device by microbenchmarks is used.
* **Nearest neighbour:** the value of the most similar seen model (log10 FLOPs and
  parameters) on the most similar seen device, in the same setup.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from edgeforge.contracts.benchmark import Metric
from edgeforge.predict.dataset import Example
from edgeforge.predict.devices import DeviceProfile
from edgeforge.predict.features import ModelFeatures


def _device_order(target: str, seen: set[str], devices: Mapping[str, DeviceProfile]) -> list[str]:
    """Seen devices from most to least similar to ``target`` (itself first if seen)."""
    profile = devices.get(target)
    if profile is None:
        msg = f"no profile for device {target!r}"
        raise KeyError(msg)
    point = profile.similarity_point()
    return sorted(
        seen,
        key=lambda name: (
            name != target,
            math.dist(point, devices[name].similarity_point()),
            name,
        ),
    )


@dataclass(frozen=True)
class FlopsScaling:
    """Latency (or another metric) proportional to FLOPs, per device and setup."""

    train: Sequence[Example]
    models: Mapping[str, ModelFeatures]
    devices: Mapping[str, DeviceProfile]
    metric: Metric

    name = "flops_scaling"

    def predict(self, example: Example) -> float | None:
        """The prediction, or None when no training example shares the setup."""
        flops = self.models[example.model].flops
        if flops <= 0:
            return None
        candidates = [
            e
            for e in self.train
            if e.same_setup(example) and self.metric in e.values and self.models[e.model].flops > 0
        ]
        if not candidates:
            return None
        (device, *_) = _device_order(example.device, {e.device for e in candidates}, self.devices)
        rates = [
            e.values[self.metric] / self.models[e.model].flops
            for e in candidates
            if e.device == device
        ]
        return statistics.median(rates) * flops


@dataclass(frozen=True)
class NearestNeighbour:
    """The measured value of the most similar seen model on the most similar seen device."""

    train: Sequence[Example]
    models: Mapping[str, ModelFeatures]
    devices: Mapping[str, DeviceProfile]
    metric: Metric

    name = "nearest_neighbour"

    def _model_point(self, model: str) -> tuple[float, float]:
        features = self.models[model]
        return (math.log10(max(features.flops, 1)), math.log10(max(features.parameters, 1)))

    def predict(self, example: Example) -> float | None:
        """The prediction, or None when no training example shares the setup."""
        candidates = [e for e in self.train if e.same_setup(example) and self.metric in e.values]
        if not candidates:
            return None
        (device, *_) = _device_order(example.device, {e.device for e in candidates}, self.devices)
        point = self._model_point(example.model)
        on_device = [e for e in candidates if e.device == device]
        best = min(on_device, key=lambda e: (math.dist(point, self._model_point(e.model)), e.model))
        return best.values[self.metric]
