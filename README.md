# Quantum Simulator Optimizer

A Python/Rust project for selecting a classical quantum-circuit simulator from
static circuit features. It includes four simulation backends and a small,
direct-classification ML pipeline.

| Backend | Representation | Useful circuit structure |
| --- | --- | --- |
| Statevector | Dense complex amplitudes | General circuits whose full state fits in memory |
| Matrix product state (MPS) | A chain of tensors | Circuits with limited entanglement across tensor cuts |
| P-block | Independent dense qubit blocks | Circuits that preserve small independent groups |
| Stabilizer | Packed Clifford tableau | Supported Clifford circuits, including large systems |

These are structural advantages, not universal performance rankings. Execution
time depends on circuit order, measurements, entanglement, resource limits and
hardware.

The intended workflow is **circuit → predict a simulator → simulate → display
results**. The current prediction CLI performs the selection step; the simulator
API executes circuits separately. It does not yet provide a combined application.

## Build and test

The documented collection workflow targets macOS and Linux (it uses POSIX file
locking). Use Python 3.10+, a Rust toolchain, and `uv`. From the repository root:

```sh
uv venv --python 3.10
uv pip install --python .venv/bin/python -r requirements.txt
RAYON_NUM_THREADS=4 .venv/bin/python -m pytest
PYO3_PYTHON=.venv/bin/python cargo test --lib --offline
```

The editable install builds the native extension and installs the test, ML, and
OpenQASM parser dependencies. For the single-file PennyLane MQT-Bench dataset,
the optional `hdf5` extra is recommended:

```sh
uv pip install --python .venv/bin/python -e '.[hdf5]'
```

The `ml/` tools and bundled model run from the checkout; they are not installed
by the native `dqsim` wheel.

The first Rust build needs access to download crate dependencies. The offline
Rust test command above works after those dependencies have been cached.

## Simulate a circuit

Save this as `bell.qasm`:

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q -> c;
```

```python
from dqsim import StatevectorSimulator, load_qasm

circuit = load_qasm("bell.qasm")
simulator = StatevectorSimulator(seed=42, max_memory_mb=1024)
counts = simulator.simulate_shots(circuit, shots=1000)
print(counts)  # Outcomes are "00" and "11".
```

`MpsSimulator`, `PBlockSimulator`, and `StabilizerSimulator` expose the same shot
simulation interface. Their result-query APIs and supported operations differ;
see the [simulator API reference](docs/simulators.md).

OpenQASM 2 import preserves supported measurements, resets and classical
conditions. Custom and larger gates are decomposed into the shared transport.
The public loader rejects OpenQASM 3 and unsupported control flow. No measurements are added
automatically.

## Collect, train and predict

The benchmark collector imports local OpenQASM 2 and
supported OpenQASM 3 circuits and collects paired timings across the four
backends. Start with a small input directory and keep related sizes and variants
in the same family directory.

```sh
.venv/bin/python -m scripts.collect_benchmark_data collect \
  --circuits /path/to/small-qasm-suite --task auto

.venv/bin/python -m ml.train_selector \
  --run data/benchmark-runs/RUN_ID \
  --output data/models/my-selector
```

Replace `RUN_ID` with the run printed by the collector. Training needs resolved
winner comparisons across independent circuit families; import success alone
does not produce labels. For HDF5, first [prepare a bounded MQT-Bench batch](ml/README.md#prepare-a-pennylane-mqt-bench-batch-import-only),
then collect from its manifest and artifact directory.

The repository includes one trained selector: a boosted winner classifier with
a memory-feasibility filter. Predict using the bundled model:

```sh
.venv/bin/python -m ml.predict_selector --circuit bell.qasm
```

Use `--model data/models/my-selector/selector.json` for your own trained model.
The predictor selects a simulator; it does not estimate runtime or execute the
circuit. See the [workflow guide](ml/README.md) for collection settings, resume,
training and evaluation.

The selected pipeline achieved **90.8% exact winner accuracy** on 370 resolved
development comparisons, with one failed selection and six choices over 10×
slower than the winner. Its memory filter can incorrectly exclude viable
P-block choices on QFT circuits. These are development results, not a deployment
guarantee; see the [model card](models/README.md) for scope and limitations.

## Repository layout

- `src/`: Rust simulator implementations and Python bindings.
- `python/dqsim/`: Python interface and OpenQASM import.
- `ml/`: the selected model, static features, training, evaluation and prediction.
- `models/`: one trained selector and its model card.
- `scripts/collect_benchmark_data.py`: circuit import and resumable benchmark collection.
- `tests/`: public simulator, parser and ML tests.
- `benchmarks/`: reproducible simulator performance checks.
- `docs/`: public API documentation.

Alternative models, experiment runners, internal reports and local datasets are excluded
from version control. Public code and tests do not require that workspace.

For paired timing, cold-start and resource measurements, and uncertainty-aware labels,
see the [benchmark collection guide](docs/benchmarking.md). The collector imports a subset
of OpenQASM 3 with the optional `qasm3` extra and can consume prepared PennyLane
MQT-Bench batches. The selector trainer reads benchmark journals directly; the public
OpenQASM 2 loader is unchanged.

## License

This project is available under the [MIT license](LICENSE).
