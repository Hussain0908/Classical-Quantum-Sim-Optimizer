# Benchmark collection

The benchmark collector feeds the [selector trainer](../ml/README.md#2-train-the-selector). It uses the library OpenQASM 2 parser and shared circuit transport, plus an optional OpenQASM 3 adapter.

## Collect, resume, and report

Run from the repository root using the [project environment and native build](../README.md#build-and-test). Use a small, representative input for the first run; the collector starts a fresh worker for every backend attempt, not just every circuit.

```sh
.venv/bin/python -m scripts.collect_benchmark_data collect --circuits /path/to/small-qasm-suite --task auto
.venv/bin/python -m scripts.collect_benchmark_data resume data/benchmark-runs/RUN_ID
.venv/bin/python -m scripts.collect_benchmark_data report data/benchmark-runs/RUN_ID
```

`--circuits` scans `.qasm` and `.qasm3` recursively. Alternatively supply both `--manifest` and `--imports` to reuse verified normalized artifacts. `--limit N` takes the first N imported paths in sorted order (it does not limit the initial QASM scan). Use an explicit `--task shots` or `--task evolve` for a single workload; `auto` selects shots only for circuits with measurements. Keep shot count, thread settings, working-memory allowance, and accuracy policy fixed within a comparison.

For QASM import without simulation, use `.venv/bin/python -m scripts.collect_benchmark_data import --circuits DIR --output DIR`. It prints the new `imports-*` directory, which contains `manifest.json`. For PennyLane MQT-Bench `.h5`, use the [bounded batch importer](../ml/README.md#prepare-a-pennylane-mqt-bench-batch-import-only) instead. Both write the same manifest contract for `collect --manifest FILE --imports DIR`; import errors or timeouts never enter the benchmark schedule.

New runs go under `data/benchmark-runs/` by default. Keep `run.json`, `manifest.json`, `attempts.jsonl` and the normalized artifacts; `report.json` is derived. The report command reads a complete-line journal snapshot without running workers or modifying the run. Resume checks input hashes, settings, benchmark code, native build, and machine configuration, and backs up an interrupted last line before repair.

Existing paired-attempt runs can be read in place: pass their current directory and leave their optional `schema_version` fields and artifact paths untouched. If the collector fingerprint differs, use the original environment to resume or start a new run. Runs from different benchmark builds are not pooled for training. External report consumers should no longer require a `schema_version` field.

### Supported inputs

- **`.qasm`:** OpenQASM 2 uses the library parser and include handling. A `.qasm` file declaring version 3 uses the OpenQASM 3 adapter instead.
- **`.qasm3`:** Requires an OpenQASM 3 version declaration and the optional `dqsim[qasm3]` extra. For an already built development environment, install the parser packages with `uv pip install --python .venv/bin/python 'qiskit-qasm3-import>=0.6,<0.7' 'openqasm3[parser]>=1,<2'`. A missing parser is recorded as an import error for that input; it does not block OpenQASM 2 imports.
- **OpenQASM 3 subset:** Scalar and array qubits and classical bits, `stdgates.inc`, gates and gate definitions that can be lowered to the shared transport, stored measurements, resets, barriers, and supported bit/register equality conditions. Single-bit `== 0` and `== 1` comparisons are normalized to Boolean comparisons; an empty `else` branch is allowed, but a nonempty one is rejected. A top-level `let` may alias a previously declared, literal-sized qubit array or an in-bounds, ascending, inclusive literal slice with no explicit stride. The alias does not allocate qubits. Classical, scoped, chained, or computed aliases, custom include files, physical qubit addresses, loops, and timing/calibration constructs are not supported. Parser acceptance alone does not imply that a circuit can be lowered or run on every backend.
- **Other types:** `.py` and `.qs` are not discovered. The import defaults remain 8 MiB of source/requested file includes and 250,000 expanded instructions. These are not process memory limits, and the benchmark worker timeout does not include import.

Benchmark integration tests live in `tests/test_benchmark_collection.py`, with HDF5 coverage in `tests/test_training_data.py`. They require the native `dqsim` build and Qiskit. The QASM 3 and HDF5 cases need the `qasm3` and `hdf5` extras, respectively, and explicitly skip if those dependencies are unavailable. The fixtures use tiny circuits and real workers in temporary directories, not the benchmark datasets.

The QASM 3 adapter uses the reference grammar in fast prediction mode, releasing each top-level parse tree and periodically discarding consumed tokens. A syntax prediction failure retries with the full-context reference parser; that fallback can still be expensive. The artifact records the parser mode. For import-only profiling, `load_qasm3(path, on_stage=callback)` notifies the caller before reads, parsing, validation, conversion, lowering, and completion. The callback neither executes circuits nor sets process resource limits.

## Timing, statistics, and labels

- **Steady state:** one warm-up per isolated attempt by default, then one timed public simulation call. The timing includes API serialization, validation, compilation, and result creation. It excludes process startup, artifact loading, simulator construction, correctness checks, and result cleanup.
- **Matched rounds:** every round attempts the same workload across the four backends. Order is randomized reproducibly for each round. Workers run sequentially, never concurrently on the same host. Resource preflight and ineligibility are recorded as statuses, not fabricated timings.
- **Confidence and stopping:** defaults are 12 fixed rounds, 95% simultaneous confidence per circuit for the steady timing comparisons, and a 5% practical ratio margin. Set `--min-rounds` and a higher `--max-rounds` to enable adaptive collection. After the minimum, stop once there is a supported winner or tie, or at the maximum and report the remaining uncertainty. The collector uses exact sign/order-statistic intervals for medians and matched log-runtime ratios, with a Bonferroni adjustment over four backend medians, six possible contrasts, and the prespecified looks. Too few observations produce a null interval. Intervals assume comparable, approximately independent rounds; shared host load and serial drift can undermine this assumption. Use low-contention machines, fixed power settings, and comparable builds. These intervals are not adjusted across circuits.
- **Decision:** a runtime winner must beat every other feasible candidate beyond the margin. A tied leading set must be equivalent within the margin and beat every candidate outside that set. A sole feasible backend is reported as such, not as a demonstrated speed advantage. Missing, mixed, failed or inconclusive outcomes block a decision unless the backend is consistently ruled out by eligibility or memory limits. `tied` and `uncertain` never produce a forced single label.
- **Cold start:** separate unwarmed workers report launch-to-worker entry, worker setup, and first simulation call. They do not flush OS caches. `--cold-runs` controls how many observations to take; these never influence steady-state decisions.

The trainer derives targets from a read-only snapshot of `attempts.jsonl`, not from `report.json`. Only completed steady comparisons with a supported winner become classifier targets. A sole feasible backend can be a target but is not a demonstrated speed advantage. Memory targets use consistent success or explicit memory/resource failure across observed steady and resource attempts; mixed success and failure, generic errors and timeouts do not supply memory targets. Cold measurements and RSS alone do not supply a target. Short smoke runs may be insufficient to train a model.

## Resource measurements

The resource phase runs separate isolated workers and defaults to one observation per backend. Use `--resource-runs` for repeated measurements. Reports show sample counts, medians, and marginal intervals when enough measurements are available. Reports include reliability statuses and a descriptive runtime/peak-RSS Pareto set for backends with both metrics; it is not a claim of statistical dominance or an overall winner.

- `--max-memory-mb` configures the backend's MiB working-memory allowance. It is not process memory. Measured peak RSS comes from the worker's OS process high-water mark (`getrusage` on macOS and Linux). CPU time and estimated mean busy cores include setup and warm-up; CPU usage is not an affinity reservation. The process may be unable to report these metrics if killed or timed out. The current backends are CPU implementations; discovered GPUs are inventory only, not an allocation or a measurement of GPU activity.
- To impose an actual hard memory limit on Linux, use `--hard-memory-mib N --cgroup-parent /path/to/delegated-v2-group`. The directory must already be delegated and permit child groups with the memory controller enabled. The collector applies the verified limit with swap disabled. A worker joins before simulator setup, so early Python bootstrap precedes the cap. Cgroup peak and OOM counters are separate from RSS. The collector rejects unsupported cap requests rather than replacing the cap with an estimate; macOS has no hard cap implementation here.
- Optional Linux `--rapl-zone` reads a powercap zone's `energy_uj` around the separate resource worker. This is host-zone energy (and derived average power), not per-process attribution; background use and undetected counter wraps can bias it. Missing or invalid measurements remain null. Inventory and run settings record CPU, memory, available GPU/power information, native extension identity, thread limits, and available cgroup controls. Run under comparable resource, power, and contention conditions; unobservable conditions are not assumed equal.

## Correctness and accuracy

All backends use the same normalized circuit and task with no intentional MPS truncation, P-block separation approximation, or stabilizer angle snapping. MPS still removes numerical null directions. The basic output checks (shot count form/total or result width) do not establish numerical correctness. For benchmark runs that need accuracy-verified labels, supply `--reference FILE --require-reference`; the reference is frozen into the run and evaluated outside the timed call. Generate references independently of the timed runs.

```json
{
  "bell/bell.qasm": {
    "task": "shots",
    "probabilities": {"00": 0.5, "11": 0.5},
    "max_total_variation": 0.1
  }
}
```

Key references by exact manifest paths (including any `qasm/` directory). For shots, the test accounts for sampling error with a conservative total-variation interval. Too few shots can yield `accuracy_unverified`, not a passing check. For deterministic evolution up to 16 qubits, supply decimal basis indices as string keys; this checks computational-basis probabilities, not quantum phase or full state fidelity. Cases that fail accuracy or cannot verify it do not get a speed label. The accuracy policy and its limitations should accompany any published comparison.
