"""Deterministic sequential blocks and resumable raw attempts."""

import hashlib
import json
import random

from scripts.benchmark_data import BACKENDS, append_attempt, validate_attempt


def options_for(backend, settings):
    options = dict(seed=settings['seed'], max_memory_mb=settings['max_memory_mb'],
                   max_parallel_shots=settings['parallel_shots'], sample_terminal=True)
    if backend == 'mps':
        options.update(max_bond_dimension=None, truncation_threshold=0.0, max_discarded_weight=0.0)
    elif backend == 'pblock':
        options.update(split_separable=False)
    elif backend == 'stabilizer':
        options.update(clifford_tolerance=0.0)
    return options


def backend_order(seed, circuit, phase, number):
    # Stable across processes and independent of earlier decisions or resume order.
    key = json.dumps([seed, circuit, phase, number], separators=(',', ':')).encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))
    return rng.sample(list(BACKENDS), len(BACKENDS))


def check_schedule(config, rows):
    settings = config['settings']
    for (path, phase, number, backend), row in rows.items():
        circuit = config['circuits'].get(path)
        maximum = settings['repetition']['max_rounds'] if phase == 'steady' else settings[phase + '_runs']
        if (circuit is None or number > maximum or row.get('task') != circuit['task']
                or row.get('normalized_sha256') != circuit['entry']['normalized_sha256']
                or row.get('simulator_options') != options_for(backend, settings)
                or backend_order(settings['seed'], path, phase, number)[row['order']-1] != backend):
            raise ValueError(f'Attempt conflicts with frozen run configuration: {path}, {phase}, {number}, {backend}')


def run_round(config, entry, phase, number, stream, rows, execute):
    circuit = entry['path']
    order = backend_order(config['settings']['seed'], circuit, phase, number)
    block = []
    for position, backend in enumerate(order, 1):
        key = circuit, phase, number, backend
        row = rows.get(key)
        if row is None:
            measurements = execute(entry, phase, backend)
            row = dict(**measurements, run_id=config['run_id'],
                       circuit=circuit, normalized_sha256=entry['normalized_sha256'], phase=phase,
                       backend=backend, round=number, order=position)
            validate_attempt(row, config)
            append_attempt(stream, row)
            rows[key] = row
        elif row['order'] != position or row.get('normalized_sha256') != entry['normalized_sha256']:
            raise ValueError(f'Attempt does not match frozen schedule or artifact: {key}')
        block.append(row)
    return block
