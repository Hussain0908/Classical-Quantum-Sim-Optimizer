#!/usr/bin/env python3
"""Import a bounded batch of PennyLane MQT-Bench circuits without simulating."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_inputs import write_manifest

GATES = {
    'Hadamard': ('h', 1, 0), 'PauliX': ('x', 1, 0),
    'PauliY': ('y', 1, 0), 'PauliZ': ('z', 1, 0),
    'Identity': ('id', 1, 0), 'S': ('s', 1, 0), 'T': ('t', 1, 0),
    'SX': ('sx', 1, 0), 'RX': ('rx', 1, 1), 'RY': ('ry', 1, 1),
    'RZ': ('rz', 1, 1), 'PhaseShift': ('p', 1, 1),
    'U1': ('p', 1, 1), 'U2': ('u2', 1, 2), 'U3': ('u', 1, 3),
    'CNOT': ('cx', 2, 0), 'CY': ('cy', 2, 0), 'CZ': ('cz', 2, 0),
    'CH': ('ch', 2, 0), 'SWAP': ('swap', 2, 0),
    'CRX': ('crx', 2, 1), 'CRY': ('cry', 2, 1), 'CRZ': ('crz', 2, 1),
    'ControlledPhaseShift': ('cp', 2, 1), 'IsingXX': ('rxx', 2, 1),
    'IsingZZ': ('rzz', 2, 1), 'Toffoli': ('ccx', 3, 0),
    'CSWAP': ('cswap', 3, 0),
}


def _h5py():
    try:
        import h5py
        return h5py
    except ImportError as exc:
        raise ValueError('MQT-Bench import requires h5py; install the project hdf5 extra') from exc


def discover(path, families, min_width, max_width):
    """Read only family/width metadata; never enumerate operations here."""
    h5py = _h5py()
    with h5py.File(path, 'r') as source:
        if source.attrs.get('qml.data.data_name') != 'mqt-bench':
            raise ValueError('Not a PennyLane mqt-bench dataset')
        missing = set(families) - set(source.keys())
        if missing:
            raise ValueError(f'Unknown families: {sorted(missing)}')
        selected = []
        for family in sorted(families or source.keys()):
            group = source[family]
            if not isinstance(group, h5py.Group):
                raise ValueError(f'Unexpected family object: {family}')
            for width in sorted(group.keys(), key=lambda key: (not key.isdecimal(), int(key) if key.isdecimal() else key)):
                if not width.isdecimal() or int(width) < 1:
                    raise ValueError(f'Unexpected circuit key: {family}/{width}')
                if min_width <= int(width) <= max_width:
                    selected.append((family, width))
        return selected


def convert(path, family, width, max_ops):
    """Decode the explicitly supported operator subset and use the Qiskit lowering path."""
    from qiskit import QuantumCircuit
    from dqsim.qasm import from_qiskit

    h5py = _h5py()
    with h5py.File(path, 'r') as source:
        ops = source[family][width]
        if not isinstance(ops, h5py.Group) or ops.attrs.get('qml.data.type_id') != 'list':
            raise ValueError('Circuit is not a PennyLane operator list')
        if len(ops) > max_ops:
            raise ValueError(f'Circuit exceeds {max_ops} source operations')
        expected = {str(i) for i in range(len(ops))}
        if set(ops.keys()) != expected:
            raise ValueError('Operator indices are not contiguous')
        circuit = QuantumCircuit(int(width))
        records = []
        for index in range(len(ops)):
            op = ops[str(index)]
            if not isinstance(op, h5py.Group) or op.attrs.get('qml.data.type_id') != 'operator':
                raise ValueError(f'Operation {index}: not an operator')
            if set(op.keys()) != {'op_class_names', 'op_wire_labels', 'op_0'}:
                raise ValueError(f'Operation {index}: unsupported operator fields')
            names = op['op_class_names'].asstr()[()].tolist()
            wire_labels = op['op_wire_labels'].asstr()[()].tolist()
            if len(names) != 1 or len(wire_labels) != 1:
                raise ValueError(f'Operation {index}: composite operator encoding is unsupported')
            name = names[0]
            if name == 'QubitUnitary':
                wires = json.loads(wire_labels[0])
                raw = op['op_0']
                if (not isinstance(wires, list) or len(wires) != 2
                        or any(type(w) is not int or not 0 <= w < int(width) for w in wires)
                        or len(set(wires)) != 2 or raw.shape != (1, 4, 4)):
                    raise ValueError(f'Operation {index}: unsupported QubitUnitary shape or wires')
                matrix = raw[0]
                if any(matrix[i, j] != (1 if i == j else 0)
                       for i in range(4) for j in range(4) if (i, j) != (3, 3)):
                    raise ValueError(f'Operation {index}: QubitUnitary is not a controlled-phase matrix')
                phase = complex(matrix[3, 3])
                if not math.isfinite(phase.real) or not math.isfinite(phase.imag) or abs(abs(phase) - 1) > 1e-12:
                    raise ValueError(f'Operation {index}: invalid controlled-phase matrix')
                records.append([name, wires, [phase.real, phase.imag]])
                circuit.cp(math.atan2(phase.imag, phase.real), *wires)
                continue
            if name not in GATES:
                raise ValueError(f'Operation {index}: unsupported operator {name}')
            method, arity, nparams = GATES[name]
            wires = json.loads(wire_labels[0])
            if (not isinstance(wires, list) or len(wires) != arity
                    or any(type(w) is not int or not 0 <= w < int(width) for w in wires)
                    or len(set(wires)) != arity):
                raise ValueError(f'Operation {index}: invalid wire labels {wires!r}')
            raw = op['op_0']
            if raw.shape is None:
                params = []
            elif raw.ndim == 1 and raw.size == nparams:
                params = [float(value) for value in raw[()]]
            else:
                raise ValueError(f'Operation {index}: unsupported parameter shape')
            if len(params) != nparams or not all(math.isfinite(x) for x in params):
                raise ValueError(f'Operation {index}: invalid parameters')
            records.append([name, wires, params])
            if name == 'U2':
                circuit.u(math.pi / 2, *params, *wires)
            else:
                getattr(circuit, method)(*params, *wires)
    imported = from_qiskit(circuit, max_instructions=max_ops)
    payload = json.dumps(records, separators=(',', ':'), allow_nan=False).encode()
    source_sha = hashlib.sha256(payload).hexdigest()
    imported.metadata.update(source=f'{family}/{width}', source_sha256=source_sha,
                              source_hash_format='mqt-operator-records-json-v1',
                              source_format='pennylane-mqt-bench-hdf5',
                              converter='mqtbench-operator-list-v1')
    return dict(circuit=imported.data, metadata=imported.metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New batch directory')
    parser.add_argument('--family', action='append', default=[])
    parser.add_argument('--min-width', type=int, default=1)
    parser.add_argument('--max-width', type=int, default=130)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--timeout-seconds', type=float, default=30)
    parser.add_argument('--max-ops', type=int, default=250000)
    parser.add_argument('--worker', nargs=2, metavar=('FAMILY', 'WIDTH'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.min_width < 1 or args.max_width < args.min_width or args.offset < 0
            or args.limit < 1 or args.max_ops < 1 or not math.isfinite(args.timeout_seconds)
            or args.timeout_seconds <= 0):
        parser.error('Invalid bounds: widths, limit, max-ops and timeout must be positive; offset must be nonnegative')
    if args.worker:
        try:
            print(json.dumps(convert(args.source, *args.worker, args.max_ops), separators=(',', ':'), allow_nan=False))
        except Exception as exc:
            print(json.dumps(dict(error=f'{type(exc).__name__}: {exc}')))
            return 1
        return 0
    try:
        selected = discover(args.source, args.family, args.min_width, args.max_width)
        batch = selected[args.offset:args.offset + args.limit]
        if not batch:
            raise ValueError('Selection is empty')
        args.output.mkdir(parents=True, exist_ok=False)
        entries = []
        for family, width in batch:
            entry = dict(path=f'{family}/{width}', family=family, status='import_error',
                         format='pennylane-mqt-bench-hdf5')
            command = [sys.executable, str(Path(__file__).resolve()), str(args.source.resolve()),
                       '--output', str(args.output), '--limit', '1', '--max-ops', str(args.max_ops),
                       '--worker', family, width]
            try:
                result = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout_seconds)
                response = json.loads(result.stdout)
                if result.returncode:
                    raise ValueError(response.get('error', 'Import worker failed'))
                data = response['circuit']
                normalized = json.dumps(data, separators=(',', ':'), allow_nan=False)
                artifact = Path('circuits') / family / (width + '.json')
                target = args.output / artifact
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(response, separators=(',', ':'), allow_nan=False) + '\n')
                entry.update(status='imported', artifact=artifact.as_posix(),
                             converter=response['metadata']['converter'],
                             source_sha256=response['metadata']['source_sha256'],
                             normalized_sha256=hashlib.sha256(normalized.encode()).hexdigest(),
                             num_qubits=int(width), num_cbits=0, has_measurements=False)
            except subprocess.TimeoutExpired:
                entry.update(status='import_timeout', error=f'Import exceeded {args.timeout_seconds} seconds')
            except (ValueError, KeyError, OSError) as exc:
                entry['error'] = str(exc)
            entries.append(entry)
            print(f'{entry["path"]}: {entry["status"]}' + (f' ({entry["error"]})' if 'error' in entry else ''), flush=True)
        revision = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
        write_manifest(args.output / 'manifest.json', 'pennylane-mqt-bench', revision, entries,
                       source_file=str(args.source.resolve()), source_size_bytes=args.source.stat().st_size,
                       import_toolchain=dict(h5py=version('h5py'), qiskit=version('qiskit'),
                                             converter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                       selection=dict(families=args.family, min_width=args.min_width, max_width=args.max_width,
                                      offset=args.offset, limit=args.limit, max_ops=args.max_ops,
                                      timeout_seconds=args.timeout_seconds))
        print(f'Manifest: {args.output / "manifest.json"}')
        return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
