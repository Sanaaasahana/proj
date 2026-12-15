# 0023. Thermal sampling, throttling detection and background CPU load

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Manifest version 2 (ADR 0017) can ask for `temperature_c_max` and
`throttled_time_fraction` with a `thermal_sample_interval_s`, and for a deliberate
`background` CPU load. The Phase 1 gate requires that a forced throttling run is
detected. The ONNX Runtime CPU runner (ADR 0022) refused these until now.

## Decision

- **Sampling**: while each repeat runs, a parent thread reads the device every
  `thermal_sample_interval_s` and timestamps each reading with `perf_counter_ns`. The
  child reports its measured loop's start and end on the same clock (system-wide
  monotonic on Linux and Windows); only readings inside the loop count.
- **Temperature**: the hottest CPU sensor. Linux hwmon devices named `coretemp`,
  `k10temp`, `zenpower` or `cpu_thermal`, else thermal zones of a CPU type
  (`x86_pkg_temp`, `cpu-thermal`, `soc_thermal`). Other sensors (Wi-Fi, NVMe, ACPI
  zones) are ignored.
- **Throttling**: on Intel, a reading is throttled when the kernel's per-CPU
  `thermal_throttle` event counters rose since the previous reading (events from
  before sampling do not count). On a Raspberry Pi, `vcgencmd get_throttled` with the
  "now" bits for frequency capped, throttled or soft temperature limit; under-voltage
  alone is not counted. `throttled_time_fraction` is the share of in-loop readings
  that were throttled.
- **Missing data is never zero**: no sensor or indicator (AMD throttling, Windows,
  virtual machines) gives `not_measured: unavailable`; a sampling error, or a loop so
  short that no reading fell inside it, gives `not_measured: failed` with the reason.
- **Background load**: one busy-loop process per requested thread (processes reach
  several cores despite Python's GIL), spinning for `duty_cycle` of every 100 ms. It
  starts before each repeat, is checked after it, and is stopped (terminate, then kill
  after 5 s). If a load process died during the repeat, the benchmark fails: the
  promised condition was not held.

## Consequences

- The throttling gate can be checked with a forced run: heat the Pi (or cap its
  frequency) and the fraction rises above zero; tests cover the logic with fake
  sources, since CI machines expose no sensors.
- Sampling adds one parent thread and, on a Pi, one short `vcgencmd` call per reading;
  intervals below about 0.1 s on a Pi are not useful.
- Background load processes are outside the measured process tree, so they do not
  count towards its memory limit or peak memory.

## Alternatives considered

- **psutil.sensors_temperatures()**: Linux only too, and it cannot be pointed at a test
  tree; reading sysfs directly is a few lines.
- **Frequency drop as the throttling signal**: also drops for power saving, so it would
  report throttling that is not thermal.
- **Python threads for background load**: the GIL limits them to one core.

## Revisit when

- AMD or Windows devices need throttling data (AMD exposes no counter; Windows needs
  vendor tools).
- NPU and GPU backends arrive: their temperatures and clocks come from vendor tools.
