"""ForgePredict v0: gradient-boosted trees with split-conformal intervals (ADR 0040).

The predictor learns log(value) from model, device and runtime features with
scikit-learn's ``HistGradientBoostingRegressor``. Working in log space makes errors
relative, which is how they are judged (APE), and lets one model span sub-millisecond
GPU runs and second-long CPU runs.

Intervals are split conformal: absolute log residuals on a calibration set never used
for fitting give the quantile ``q``, and the interval is ``[pred / e^q, pred * e^q]``.
With ``n`` calibration examples, the nominal level 1 - alpha needs
``ceil((n + 1)(1 - alpha)) <= n``; otherwise the interval is unbounded and says so.

Hyperparameters are chosen by grouped cross-validation over models inside the training
set only (protocol P2-H1), from a small fixed grid.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, Self

import numpy as np
import numpy.typing as npt

from edgeforge.contracts.benchmark import Metric
from edgeforge.predict.dataset import Example
from edgeforge.predict.devices import DeviceProfile
from edgeforge.predict.features import ModelFeatures
from edgeforge.research.configurations import H1_SPACE

FloatArray = npt.NDArray[np.float64]
BACKENDS: Final = tuple(sorted({backend for backend, *_ in H1_SPACE}))
DEVICE_TYPES: Final = tuple(sorted({device for _, device, *_ in H1_SPACE}))
PRECISIONS: Final = ("fp32", "fp16", "int8")
GRID: Final[Mapping[str, tuple[Any, ...]]] = {
    "learning_rate": (0.05, 0.1),
    "max_leaf_nodes": (7, 15),
    "min_samples_leaf": (3, 8),
}
MAX_ITER: Final = 300
DEFAULT_ALPHA: Final = 0.1


class Regressor(Protocol):
    """The part of a scikit-learn regressor ForgePredict uses."""

    def fit(self, x: FloatArray, y: FloatArray) -> Self: ...

    def predict(self, x: FloatArray) -> FloatArray: ...


class PredictError(RuntimeError):
    """The predictor cannot be trained or cannot predict for an input."""


@dataclass(frozen=True)
class Featurizer:
    """Turns examples into numeric rows. The operator list is fixed from the training
    models so every row has the same columns."""

    models: Mapping[str, ModelFeatures]
    devices: Mapping[str, DeviceProfile]
    operators: tuple[str, ...]

    def names(self) -> list[str]:
        """Column names, in order."""
        return [
            "log10_flops",
            "log10_parameters",
            "log10_input_elements",
            *(f"ops_{op}" for op in self.operators),
            "log10_matmul_gflops",
            "log10_copy_gbps",
            "physical_cores",
            "logical_cores",
            "log2_ram_gb",
            "threads",
            "threads_per_core",
            *(f"backend_{b}" for b in BACKENDS),
            *(f"device_{d}" for d in DEVICE_TYPES),
            *(f"precision_{p}" for p in PRECISIONS),
        ]

    def _model(self, example: Example) -> ModelFeatures:
        model = self.models.get(example.model)
        if model is None:
            msg = f"no features for model {example.model!r}"
            raise PredictError(msg)
        return model

    def _device(self, example: Example) -> DeviceProfile:
        device = self.devices.get(example.device)
        if device is None:
            msg = f"no profile for device {example.device!r} (add its discovery files)"
            raise PredictError(msg)
        return device

    def row(self, example: Example) -> list[float]:
        """One example's features."""
        model = self._model(example)
        device = self._device(example)
        configuration = example.configuration
        threads = 0 if configuration.threads is None else configuration.threads
        return [
            math.log10(max(model.flops, 1)),
            math.log10(max(model.parameters, 1)),
            math.log10(max(model.input_elements, 1)),
            *(math.log1p(model.op_counts.get(op, 0)) for op in self.operators),
            math.log10(device.matmul_gflops),
            math.log10(device.copy_gbps),
            float(device.physical_cores),
            float(device.logical_cores),
            math.log2(device.ram_bytes / 1024**3),
            float(threads),
            threads / device.physical_cores,
            *(float(configuration.backend == b) for b in BACKENDS),
            *(float(configuration.device == d) for d in DEVICE_TYPES),
            *(float(configuration.precision == p) for p in PRECISIONS),
        ]

    def prior(self, example: Example, metric: Metric) -> float:
        """The physics prior the trees correct, in log space.

        Latency starts from FLOPs / the device's matrix-multiply speed, so the trees
        learn an efficiency factor; trees cannot extrapolate, and without this a device
        slower or faster than every training device would get the nearest training
        device's latencies. Other metrics have no prior (0).
        """
        if metric is not Metric.LATENCY_MS_P50:
            return 0.0
        model = self._model(example)
        device = self._device(example)
        return math.log(max(model.flops, 1) / (device.matmul_gflops * 1e9) * 1000.0)

    def priors(self, examples: Sequence[Example], metric: Metric) -> FloatArray:
        """:meth:`prior` of each example."""
        return np.array([self.prior(e, metric) for e in examples], dtype=np.float64)

    def matrix(self, examples: Sequence[Example]) -> FloatArray:
        """Rows of ``examples``."""
        return np.array([self.row(e) for e in examples], dtype=np.float64).reshape(
            len(examples), len(self.names())
        )


def log_targets(examples: Sequence[Example], metric: Metric) -> FloatArray:
    """log of each example's measured ``metric``; every example must have it."""
    values = []
    for example in examples:
        value = example.values.get(metric)
        if value is None or value <= 0:
            msg = f"{example.model} on {example.device} has no {metric.value}"
            raise PredictError(msg)
        values.append(math.log(value))
    return np.array(values, dtype=np.float64)


def conformal_quantile(residuals: Sequence[float], alpha: float) -> float | None:
    """The split-conformal quantile of absolute residuals; None when too few for 1 - alpha."""
    if not 0 < alpha < 1:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise ValueError(msg)
    n = len(residuals)
    rank = math.ceil((n + 1) * (1 - alpha))
    if n == 0 or rank > n:
        return None
    return float(sorted(abs(r) for r in residuals)[rank - 1])


@dataclass(frozen=True)
class Prediction:
    """A predicted value with its interval (bounds None when unbounded)."""

    value: float
    low: float | None
    high: float | None

    def covers(self, measured: float) -> bool:
        """Whether ``measured`` lies inside the interval (an unbounded one covers all)."""
        low = 0.0 if self.low is None else self.low
        high = math.inf if self.high is None else self.high
        return low <= measured <= high

    def relative_width(self, measured: float) -> float:
        """(high - low) / measured; infinite when unbounded."""
        if self.low is None or self.high is None:
            return math.inf
        return (self.high - self.low) / measured


def _regressor(seed: int, params: Mapping[str, Any]) -> Regressor:
    from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: PLC0415

    regressor: Regressor = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=MAX_ITER,
        early_stopping=False,
        random_state=seed,
        **params,
    )
    return regressor


def choose_hyperparameters(
    x: FloatArray,
    y: FloatArray,
    groups: Sequence[str],
    seed: int,
    grid: Mapping[str, tuple[Any, ...]] = GRID,
) -> dict[str, Any]:
    """The grid point with the lowest grouped-CV median absolute log error.

    Groups are models, so a fold never trains and tests on the same model. With fewer
    than two models there is nothing to cross-validate, and the first grid point is used.
    """
    from sklearn.model_selection import GroupKFold  # noqa: PLC0415

    distinct = sorted(set(groups))
    candidates = [
        dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())
    ]
    if not candidates:
        msg = "the hyperparameter grid is empty"
        raise PredictError(msg)
    if len(distinct) < 2 or len(candidates) == 1:  # noqa: PLR2004
        return candidates[0]
    folds = GroupKFold(n_splits=min(5, len(distinct)))
    group_array = np.array(groups)
    best: tuple[float, int] | None = None
    for index, params in enumerate(candidates):
        errors: list[float] = []
        for train, test in folds.split(x, y, group_array):
            fitted = _regressor(seed, params).fit(x[train], y[train])
            errors.extend(np.abs(fitted.predict(x[test]) - y[test]).tolist())
        score = float(np.median(errors))
        if best is None or score < best[0]:
            best = (score, index)
    assert best is not None  # noqa: S101 - the grid is never empty
    return candidates[best[1]]


@dataclass
class ForgePredict:
    """A fitted predictor for one metric."""

    metric: Metric
    featurizer: Featurizer
    regressor: Regressor
    quantile: float | None
    alpha: float
    hyperparameters: Mapping[str, Any]
    trained_on: int
    calibrated_on: int

    @classmethod
    def fit(
        cls,
        featurizer: Featurizer,
        train: Sequence[Example],
        calibration: Sequence[Example],
        metric: Metric,
        *,
        seed: int = 0,
        alpha: float = DEFAULT_ALPHA,
        grid: Mapping[str, tuple[Any, ...]] = GRID,
    ) -> ForgePredict:
        """Choose hyperparameters on ``train`` by grouped CV, fit on ``train``, and
        calibrate the interval on ``calibration``."""
        if not train:
            msg = f"no training examples for {metric.value}"
            raise PredictError(msg)
        x = featurizer.matrix(train)
        y = log_targets(train, metric) - featurizer.priors(train, metric)
        params = choose_hyperparameters(x, y, [e.model for e in train], seed, grid)
        regressor = _regressor(seed, params).fit(x, y)
        quantile = None
        if calibration:
            predicted = regressor.predict(featurizer.matrix(calibration)) + featurizer.priors(
                calibration, metric
            )
            residuals = predicted - log_targets(calibration, metric)
            quantile = conformal_quantile(residuals.tolist(), alpha)
        return cls(
            metric=metric,
            featurizer=featurizer,
            regressor=regressor,
            quantile=quantile,
            alpha=alpha,
            hyperparameters=params,
            trained_on=len(train),
            calibrated_on=len(calibration),
        )

    def predict(self, examples: Sequence[Example]) -> list[Prediction]:
        """Predicted value and interval for each example."""
        if not examples:
            return []
        logs = self.regressor.predict(self.featurizer.matrix(examples)) + self.featurizer.priors(
            examples, self.metric
        )
        predictions = []
        for value in logs.tolist():
            centre = math.exp(value)
            if self.quantile is None:
                predictions.append(Prediction(centre, None, None))
            else:
                spread = math.exp(self.quantile)
                predictions.append(Prediction(centre, centre / spread, centre * spread))
        return predictions
