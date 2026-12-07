"""Derive training records from a validated, read-only attempt snapshot."""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from ml.circuit import has_measurements, load_artifact, task_for
from ml.feature_schema import validate_features
from scripts.benchmark_accuracy import validate_references
from scripts.benchmark_data import (BACKENDS, read_attempts, read_frozen_manifest, read_run_config,
                                    require_number, require_object)
from scripts.benchmark_rounds import check_schedule
from scripts.benchmark_stats import compare, stopping_reason


MEMORY_FAILURES = frozenset(('resource_exceeded', 'memory_error', 'memory_cap_exceeded'))
# Stable identifier for the persisted label policy, not a run-format discriminator.
LABEL_POLICY = 'v2-paired-winner-and-consistent-memory-v1'


def derive_record(blocks, policy, resource_rows):
    """Keep paired timing and memory targets separate; never turn errors into seconds."""
    complete = [block for block in blocks if len(block) == len(BACKENDS)]
    comparison = compare(complete, policy)
    stop = None if len(complete) < len(blocks) else stopping_reason(comparison, policy)
    if not blocks:
        comparison['reason'] = 'no_steady_attempts'
    elif len(complete) < len(blocks):
        comparison.update(label='uncertain', winner=None, tied=[], reason='partial_round')
    elif stop is None and comparison['rounds'] >= policy['min_rounds']:
        comparison.update(label='uncertain', winner=None, tied=[], reason='collection_in_progress')

    rows, memory_targets = {}, {}
    for backend in BACKENDS:
        statuses = Counter(row['status'] for block in blocks for row in block if row['backend'] == backend)
        if statuses:
            status = next(iter(statuses)) if len(statuses) == 1 else 'mixed'
            timing = comparison['backend_timings'][backend]
            # No timing target unless this backend succeeded consistently in matched rounds.
            if status == 'ok' and not timing['n']:
                status = 'unpaired'
            rows[backend] = dict(status=status, status_counts=dict(statuses))
            if status == 'ok':
                rows[backend]['median_seconds'] = timing['median']

        memory = set(statuses) | {row['status'] for row in resource_rows if row['backend'] == backend}
        memory_targets[backend] = (0 if memory == {'ok'} else
                                   1 if memory and memory <= MEMORY_FAILURES else None)
    return dict(comparison=comparison, rows=rows, memory_targets=memory_targets,
                steady_complete=stop is not None, steady_attempt_count=sum(map(len, blocks)))


def load_run_dataset(run_dir):
    run_dir = Path(run_dir).resolve()
    config, config_hash = read_run_config(run_dir)
    manifest, entries = read_frozen_manifest(run_dir, config)
    settings, provenance, circuits = config['settings'], config['provenance'], config['circuits']
    imports = Path(config['imports'])
    for path, circuit in circuits.items():
        entry = entries[path]
        features = validate_features(circuit.get('features'))
        data, _ = load_artifact(imports, entry)
        task = task_for(data, settings['task'])
        actual = dict(num_qubits=sum(reg['size'] for reg in data['qregs'].values()),
                      num_cbits=sum(reg['size'] for reg in data['cregs'].values()),
                      has_measurements=has_measurements(data))
        if (task != circuit.get('task') or any(features[key] != value or entry.get(key, value) != value
                                              for key, value in actual.items())):
            raise ValueError(f'{path}: task or dimensions disagree with the normalized artifact')

    references = config.get('references')
    validate_references(references, {path: c['task'] for path, c in circuits.items()}, settings)
    expected_alpha = (1 - settings['accuracy_confidence']) / (len(BACKENDS) * settings['repetition']['max_rounds'])
    if any(ref.get('alpha') != expected_alpha for ref in references.values()):
        raise ValueError('Frozen reference confidence disagrees with run settings')
    hasher = hashlib.sha256()
    attempts, tail = read_attempts(run_dir / 'attempts.jsonl', config, prefix_hasher=hasher)
    check_schedule(config, attempts)
    grouped = defaultdict(lambda: defaultdict(list))
    for (path, phase, number, backend), row in attempts.items():
        if row.get('hard_memory_bytes') != settings.get('hard_memory_bytes'):
            raise ValueError(f'{path}: attempt memory cap disagrees with run settings')
        if row['status'] == 'memory_cap_exceeded':
            events = require_object(row.get('cgroup_memory_events'), 'memory cap events')
            if settings.get('hard_memory_bytes') is None:
                raise ValueError(f'{path}: memory-cap outcome without a configured cap')
            require_number(events.get('oom_kill'), 'cgroup oom_kill', integer=True, positive=True)
        if row['status'] == 'ineligible' and backend != 'stabilizer':
            raise ValueError(f'{path}: only stabilizer may be marked ineligible')
        if row['status'] == 'ok' and phase in ('steady', 'resource'):
            verdict = require_object(row.get('correctness'), 'successful attempt correctness')
            if verdict.get('status') != 'ok' or (
                    phase == 'steady' and path in references
                    and verdict.get('numerical_accuracy_verified') is not True):
                raise ValueError(f'{path}: successful {phase} attempt did not pass its accuracy policy')
        grouped[path][phase, number].append(row)

    records = []
    for path, circuit in sorted(circuits.items()):
        phases = grouped[path]
        steady = []
        for (phase, number), block in sorted(phases.items()):
            if {row['order'] for row in block} != set(range(1, len(block) + 1)):
                raise ValueError(f'{path}: noncontiguous backend order in {phase} round {number}')
            if phase == 'steady':
                if number != len(steady) + 1 or (steady and len(steady[-1]) != len(BACKENDS)):
                    raise ValueError(f'{path}: noncontiguous steady rounds')
                steady.append(block)
        entry = entries[path]
        memory_rows = [row for (phase, _), block in phases.items() if phase == 'resource' for row in block]
        record = derive_record(steady, settings['repetition'], memory_rows)
        records.append(dict(**record, path=path, source_path=path, source_run_id=config['run_id'],
                            family=entry['family'], task=circuit['task'],
                            metadata=entry, normalized_sha256=entry['normalized_sha256'],
                            features=circuit['features']))

    snapshot = dict(run_dir=str(run_dir), run_id=config['run_id'],
                    completed_prefix_sha256=hasher.hexdigest(), ignored_tail_bytes=len(tail),
                     run_config_sha256=config_hash, manifest_sha256=config['manifest_sha256'],
                    completed_rows=len(attempts), expected_circuits=len(circuits),
                    observed_circuits=sum(bool(phases) for phases in grouped.values()),
                    circuits_without_attempts=sum(not phases for phases in grouped.values()),
                    status_counts=dict(Counter(row['status'] for row in attempts.values())),
                    comparison_counts=dict(Counter(r['comparison']['label'] for r in records)),
                    comparison_reasons=dict(Counter(r['comparison']['reason'] for r in records)),
                     extension_sha256=provenance['build']['extension_sha256'], provenance=provenance,
                    warnings=[f'Ignored {len(tail)} bytes in an unfinished final JSONL line.'] if tail else [])
    config = dict(config, normalization=manifest['normalization'], label_policy=LABEL_POLICY)
    return dict(config=config, records=records, snapshot=snapshot), entries
