# 0040. ForgePredict v0: boosted trees on a latency prior, with split-conformal intervals

- Status: Accepted
- Date: 2026-12-18
- Deciders: Sahana

## Context

H1 asks whether a learned predictor beats simple baselines at predicting latency and
peak memory for unseen models and devices, with calibrated intervals. Protocol P2-H1
fixes its inputs (ONNX graph features, the device fingerprint and microbenchmarks,
backend, precision, threads), its settings, baselines and analysis. The 18 Dec plan
asked for gradient-boosted trees (scikit-learn's histogram GBT unless the protocol says
otherwise), split-conformal intervals and the two baselines, as code that runs on the
collected data.

## Decision

- **Features** (`edgeforge.predict.features`, `devices`):
  - Model features are computed from the ONNX graph in a runner child: parameters
    (initializer elements), FLOPs (2 x multiply-accumulates of Conv, ConvTranspose,
    Gemm and MatMul, from inferred shapes), operator counts, and input elements.
    Control-flow operators and dynamic inputs are refused. The curated models give
    YOLOX nano / tiny / s 1.05 / 6.41 / 26.7 GFLOPs and NanoDet-Plus-m 320 0.90
    GFLOPs, matching the published figures.
  - Device features come from three `device discover --bench` files per device: cores
    and RAM from the fingerprint, and the median matrix-multiply GFLOP/s and copy GB/s
    over the runs. The files must share one fingerprint. UTF-16 files (what PowerShell's
    `>` writes) are read.
- **Model** (`edgeforge.predict.model`): a `HistGradientBoostingRegressor` on log values,
  with one-hot backend, device type and precision.
  - For latency, the trees fit the residual of a physics prior,
    log(FLOPs / matmul GFLOP/s). Trees cannot extrapolate: without the prior, a device
    slower than every training device (the Pi) gets the nearest training device's
    latencies. On synthetic data from a known law, zero-shot Pi MdAPE dropped from
    86% to 2% with the prior. The prior uses only the protocol's own features.
  - Memory has no prior.
  - Hyperparameters come from a fixed 8-point grid (learning rate, leaf nodes, minimum
    leaf size, 300 iterations). They are chosen by grouped cross-validation over models
    inside the training set, as the protocol requires.
- **Intervals:** split conformal on absolute log residuals of the calibration set.
  - The interval is [prediction / e^q, prediction x e^q].
  - With too few calibration examples for 90% (ceil((n+1)(1-alpha)) > n), the
    interval is unbounded and the report says so.
- **Baselines** (`edgeforge.predict.baselines`), as the protocol defines them:
  - Both work only within the same backend, device type, precision and threads, and
    see the same training set as the predictor.
  - FLOPs scaling uses the rate on the same device, or on the nearest seen device in
    log microbenchmark space. Nearest neighbour takes the most similar seen model on
    the most similar seen device.
  - A variant a baseline cannot predict is counted, and excluded only from its
    pairwise comparison.
- **Analysis** (`edgeforge.predict.analysis`):
  - Settings: held-out family, zero-shot and few-shot per device, plus
    in-distribution only with `--final-test`.
  - Per setting, device and metric it reports:
    - MdAPE with a bootstrap 95% interval (seed 20261217, 10,000 resamples);
    - each baseline's MdAPE, missing count, Wilcoxon test, rank-biserial
      correlation and median paired difference, marked underpowered below 6 pairs;
    - coverage and median relative width;
    - per-model MdAPE, and the correlation between background load and APE.
  - Holm's correction runs over every latency comparison of the three numbered
    settings, and primary outcomes are judged per device (met, not met, or not
    evaluable).
  - Sensitivity options: `--seed` and `--exclude noisy|busy`.
- **Command:** `edgeforge predict evaluate P2-H1 --db <db> --device NAME=FILE,... [--out]`.
- **Dependency:** scikit-learn is an optional extra (`edgeforge[predict]`) and a dev
  dependency. Only the analysis imports it. uv resolves 1.9 for Python 3.11 and 1.10
  for 3.12.

## Consequences

- H1's analysis is committed before any data exists, as the protocol requires. The
  `final_test` evaluation stays behind an explicit flag.
- scikit-learn ships compiled modules that Windows Smart App Control may block, as it
  did SQLAlchemy's. The analysis does not need to run on the laptop: the collected
  database can be analysed anywhere.
- No predictor file is saved. A fitted model lives only for one analysis run, because
  pickling scikit-learn models is unsafe to load from untrusted files. `edgeforge fit`
  (item 4) trains from the database when it needs predictions.
- GPU configurations have only CPU microbenchmarks as device features. Zero-shot
  prediction for a GPU device type seen on no other device has nothing to learn from,
  and the report will show it.

## Alternatives considered

- **Trees on raw log latency.** Rejected after the synthetic check above: no
  extrapolation across device speed.
- **A linear or log-linear model.** It extrapolates, but cannot capture backend and
  precision interactions. Trees on the prior's residual get both.
- **Quantile regression for intervals.** It gives no finite-sample coverage guarantee.
  Split conformal does, under exchangeability, which is what the coverage outcome tests.
- **XGBoost or LightGBM.** These are extra native dependencies for no gain at this data
  size (about 200 variants).

## Revisit when

- Real data shows a systematic error the prior causes (for example memory-bound models
  on the Pi): add a bandwidth term to the prior, in a new protocol.
- GPU microbenchmarks exist: add them as device features.
- Predictions must persist between commands: store training data references and refit,
  or adopt a safe model format.
