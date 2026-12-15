# Thrust history postprocessing benchmark

[Issue #65](https://github.com/israel-shero/srm_1d_Ivan/issues/65) follows the
[PERF-01 baseline](perf01.md). Postprocessing uses the recorded throat
diameters when it has one value per time sample. Older results fall back to
reconstruction. A compiled loop evaluates the recorded history using the
existing per-sample calculation. A second compiled loop sums the same
impulse trapezoids in time order.

## Reproduce the measurement

From each checkout root, use the same interpreter, companion checkout and
copy of the benchmark script. This example runs the Chunc startup workload.

```sh
PYTHONPATH=. SRM1D_OPENMOTOR_PATH=/path/to/openMotor-compatible \
  python /path/to/candidate/scripts/benchmark_thrust_history.py \
  chunc-startup --output /tmp/chunc-startup-baseline.jsonl
```

Use a new output path for each invocation. Run `chunc-startup`,
`chunc-transient`, `chunc-full`, and `hasegawa-full` in separate processes.
The full-window limits of 3 s and 10 s reproduce the PERF-01 adapter settings.
Each process records one warmup and three timed repeats by default. The report
records total adapter wall time and wall time spent in
`compute_motor_performance`, including result channel conversion and summary
statistics. Peak RSS is the process high-water mark through the sample,
including warmup and output verification. The output digests cover all
performance fields plus solver time, head pressure and mass flow. Hashing
runs outside the timers.

## Local measurements on 2026-12-15

Baseline `d46acf2a3dc878ccb8f0e2e4a78fa77b59afa1c9` and candidate `8b22f34`
ran on macOS 26.7.3 x86_64 with Python 3.10.10, NumPy 1.24.3 and Numba
0.57.1. Both used companion commit `b9f0bd8ad773b3995bd992d7061933074e54b40d`
with the same local compiled perimeter extension. Each revision and workload
ran in its own process with a populated Numba cache. The first call in each
process is the warmup. Timed calls were grouped by revision, with three repeats
for each Chunc workload and two for Hasegawa A. The variability shown is the
sample standard deviation of those repeats.

The full Chunc case reached the 3 s cutoff. Hasegawa A completed burnout at
8.1162 s within its 10 s window. All reported solver and performance digests
matched across revisions and repeats, including warmup.

| Workload | Cells | Adapter wall, s | Adapter time change | Postprocessing wall, s | Postprocessing speedup | Peak RSS, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chunc startup | 56 | 0.3985 ± 0.0016 → 0.3741 ± 0.0067 | −6.1% | 0.0567 ± 0.0002 → 0.0102 ± 0.0002 | 5.56× | 131.7 → 131.5 |
| Chunc transient | 206 | 18.079 ± 0.529 → 17.317 ± 2.403 | −4.2% | 1.268 ± 1.613 → 0.199 ± 0.023 | 6.36× | 334.9 → 335.0 |
| Chunc full | 56 | 17.124 ± 0.859 → 17.154 ± 2.117 | +0.2% | 2.686 ± 0.062 → 0.414 ± 0.022 | 6.48× | 694.2 → 694.1 |
| Hasegawa A full | 106 | 72.913 ± 8.982 → 69.262 ± 4.574 | −5.0% | 7.171 ± 0.023 → 1.387 ± 0.017 | 5.17× | 1347.8 → 1374.4 |

| Workload | Adapter warmup, s | Postprocessing warmup, s |
| --- | ---: | ---: |
| Chunc startup | 0.8042 → 0.8643 | 0.0787 → 0.0204 |
| Chunc transient | 17.157 → 18.743 | 1.067 → 0.299 |
| Chunc full | 20.945 → 19.417 | 2.537 → 0.450 |
| Hasegawa A full | 68.552 → 61.019 | 7.647 → 1.105 |

The arrows show baseline to candidate. Full adapter medians were effectively
tied for Chunc full and 5.0% lower for Hasegawa A. Run-to-run variation exceeds
the measured differences in both full adapter medians. Postprocessing was
consistently faster across all observed samples. The Chunc transient baseline
postprocessing samples were 4.059 s, 1.264 s and 1.268 s. All three are included
in the reported variability.
