# Simulator selection

The workflow has separate collection, training, and prediction steps. The model
is a boosted winner classifier with a separate memory-feasibility filter. All
features are static; prediction neither runs competing simulators nor estimates
runtime. See the [model card](../models/README.md) for measured results and limits.

## 1. Collect benchmark data

Place `.qasm` and `.qasm3` files in directories grouped by
algorithm family. OpenQASM 3 needs the optional parser dependencies and is
limited to the [supported subset](../docs/benchmarking.md#supported-inputs).
For example:

```text
circuits/
  qft/
    8.qasm
    16.qasm
  grover/
    4.qasm
    6.qasm
```

```sh
.venv/bin/python -m scripts.collect_benchmark_data collect \
  --circuits /path/to/small-qasm-suite --task auto
```

The collector recursively imports `.qasm` and `.qasm3` files, records hashes
and import errors, then schedules paired rounds across the four backends for
selected imports. Import failures do not enter the schedule.
Shot tasks require explicit measurements; none are inserted automatically.
Use `--task auto` (the default) to choose shots for measured circuits and unitary
evolution for unmeasured circuits.

Defaults include 1,000 shots, 12 fixed steady rounds, one warmup per steady
attempt, four native threads, one parallel-shot worker, 1 GiB backend working
memory, and a one-hour timeout per benchmark worker. `--timeout-seconds 0`
disables that timeout; it does not govern import. The memory setting is not a
process RSS cap. Attempts run sequentially in isolated worker processes.

Circuit files in a family directory use that directory's name as the family;
common size suffixes such as `_n16` and `_16` are stripped. Flat directories use
file stems instead. Organize related sizes and variants under the same family
name, and inspect the generated manifest before relying on grouped validation.

For QASM normalization without simulation, use the `import` subcommand:

```sh
.venv/bin/python -m scripts.collect_benchmark_data import \
  --circuits /path/to/small-qasm-suite --output data/circuit-imports
```

To benchmark a prepared batch, pass its `manifest.json` and artifact root via
`collect --manifest FILE --imports DIR` instead of `--circuits`. A run saves
`run.json`, a frozen `manifest.json`, `attempts.jsonl` and a derived `report.json`.
Keep the normalized artifacts at the path recorded in `run.json` for training
and resume. Import-only bundles are not benchmark runs.

### Prepare a PennyLane MQT-Bench batch (import only)

`scripts/import_mqtbench.py` reads the local PennyLane `mqt-bench.h5` family/width
operator lists and writes a new collector-compatible manifest and normalized
artifacts. Install the optional `hdf5` extra (`uv pip install --python
.venv/bin/python -e '.[hdf5]'`) to use this single-file dataset. The native build
is still required. This example imports at most six
small circuits and **does not execute any simulator**:

```sh
.venv/bin/python scripts/import_mqtbench.py \
  datasets/pennylane_mqtbench/circuit_data/mqt-bench.h5 \
  --output /path/to/new-mqt-batch --family ghz --family qft \
  --min-width 2 --max-width 4 --limit 6 --timeout-seconds 30
```

Repeat with the same filters and a larger `--offset` into a new output directory
for the next batch. Ordering is family name then numeric width. Each family/width
entry is one ordered circuit, not a collection of circuits. `--max-ops` bounds
source and expanded operations. Imports run individually in subprocesses; errors
and import timeouts remain in the manifest. This timeout is not a simulation
timeout. Only the supported operator subset is imported; arbitrary
`QubitUnitary` matrices are rejected, except two-wire controlled-phase matrices
within a `1e-12` unit-modulus tolerance. Measurements are not added. The source
hash is of canonical decoded operator records, not of the whole HDF5 file;
the manifest also records its path, size, and importer toolchain. Keep the original file for full
provenance. Import success means lowering succeeded, not backend eligibility,
correctness certification, or a measured performance result.

After reviewing the manifest, use the benchmark collector for the HDF5 batch:

```sh
.venv/bin/python -m scripts.collect_benchmark_data collect \
  --manifest /path/to/new-mqt-batch/manifest.json \
  --imports /path/to/new-mqt-batch --task evolve
```

This command executes simulators. It uses `evolve` because the HDF5 adapter
does not import or insert measurements.

### Audit dataset imports without benchmarking

The opt-in `.venv/bin/python tests/test_import_circuits.py` checks every `.qasm`
and `.qasm3` file before processing `.h5` circuits individually in batches. It
uses the benchmark OpenQASM 2/3 dispatch and the PennyLane MQT-Bench converter,
not simulator workers. OpenQASM 3 support requires the optional `qasm3` extra and
is limited to the documented subset. The audit log is not a training input.
The default 30-second
per-import timeout, 25-circuit HDF5 batch size, and 250,000-operation limit can
be changed with `--qasm-timeout`, `--h5-timeout`, `--batch-size`, and `--max-ops`.
The timeout includes worker startup and does not impose a process memory cap.

The JSONL log defaults to `logs/import_circuit_log`; choose a new or empty
`--log` for each invocation. It records errors and timeouts, then a summary
with separate counters and discovery completeness for each source type. An
interrupted audit records known untested counts; undiscovered circuits remain
unknown. A successful import does not establish backend eligibility or labels.
Full dataset audits can take many hours: obtain approval and consider resources
before launching one.

### Resume or inspect a run

```sh
.venv/bin/python -m scripts.collect_benchmark_data resume data/benchmark-runs/RUN_ID
.venv/bin/python -m scripts.collect_benchmark_data report data/benchmark-runs/RUN_ID
```

Use the directory printed by `collect`. Resume validates saved settings, build,
and artifacts, then fills in missing attempts. `report` is read-only and does
not run simulators. If the collector fingerprint differs, inspect the run with
`report` or use the original environment to continue collecting.

## 2. Train the selector

```sh
.venv/bin/python -m ml.train_selector \
  --run data/benchmark-runs/RUN_ID \
  --output data/models/my-selector
```

Repeat `--run` to combine compatible collections. The loader checks schema,
workload settings and provenance, deduplicates normalized circuits, and groups
related algorithm families. Source artifacts are hash-checked before extracting
structural features. Repetitions contribute a median timing, not extra examples.

The trainer reads the validated, complete-line prefix of `attempts.jsonl` and derives
targets from paired steady rounds and explicit memory outcomes. Ties and
unresolved comparisons have no single-winner target. Training and grouped
evaluation need enough resolved winner examples across independent families. A short smoke run may
verify wiring without producing sufficient labels. See the
[benchmark guide](../docs/benchmarking.md) for label requirements.

The trainer uses the published architecture and fixed parameters. It evaluates
with family-grouped folds, then fits one final model. `--folds` and `--seed`
control evaluation and reproducibility; there are no model-comparison or tuning
modes. Existing output directories are never overwritten.

Outputs are `selector.json`, `report.json`, `training-data.jsonl` and `run.json`.
Winner training uses only resolved comparisons. Memory training uses successes
and memory/resource failures, excluding timeouts, missing results and generic
errors. Reports retain unresolved cases and measure failures and coverage as
well as exact-winner accuracy and slowdown. Fresh held-out families are still
needed for a final generalization claim.

## 3. Predict a simulator

The bundled model is the default:

```sh
.venv/bin/python -m ml.predict_selector --circuit /path/to/circuit.qasm
```

For a newly trained model:

```sh
.venv/bin/python -m ml.predict_selector \
  --model data/models/my-selector/selector.json \
  --circuit /path/to/circuit.qasm
```

Normalized artifact JSON is also supported. Output includes the chosen backend,
original winner ranking, separate memory scores, exclusions and workload
settings. Scores are uncalibrated. Unsupported tasks or removal of all eligible
candidates cause explicit abstention. Run the selected simulator through the
`dqsim` API; this CLI performs selection only.
