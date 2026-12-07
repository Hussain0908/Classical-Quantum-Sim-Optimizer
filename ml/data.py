"""Group and deduplicate validated benchmark snapshots for training."""
import json

from ml.circuit import digest
from ml.run_data import load_run_dataset


# Conservative validation groups: variants stay together even when their
# source datasets use different algorithm names. These affect splitting only.
FAMILY_ALIASES = {
    **dict.fromkeys(('ghz', 'ghz_state', 'cat', 'cat_state'), 'ghz'),
    **dict.fromkeys(('deutsch', 'dj'), 'deutsch_jozsa'),
    **dict.fromkeys(('qft', 'inverseqft', 'qftentangled'), 'qft'),
    **dict.fromkeys(('qpe', 'pea', 'ipea', 'qpeexact', 'qpeinexact'), 'phase_estimation'),
    **dict.fromkeys(('grover', 'grover_noancilla', 'grover_v_chain'), 'grover'),
    **dict.fromkeys(('quantumwalks', 'qwalk_noancilla', 'qwalk_v_chain'), 'quantum_walk'),
    **dict.fromkeys(('qaoa', 'portfolioqaoa'), 'qaoa'),
    **dict.fromkeys(('vqe', 'portfoliovqe'), 'vqe'),
    **dict.fromkeys(('realamprandom', 'twolocalrandom', 'su2random'), 'random_ansatz'),
    **dict.fromkeys(('pricingcall', 'pricingput'), 'option_pricing'),
    **dict.fromkeys(('adder', 'bigadder'), 'adder'),
    **dict.fromkeys(('multiply', 'multiplier'), 'multiplier'),
}


def _group_families(records, entries):
    """Include unobserved entries: they can link families across folds."""
    parent, seen, components = {}, {}, {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        left, right = find(a), find(b)
        if left != right:
            parent[max(left, right)] = min(left, right)

    for path, entry in entries.items():
        find(path)
        family = entry['family'].lower().replace('-', '_')
        keys = (('family', FAMILY_ALIASES.get(family, family)),
                ('normalized_sha256', entry.get('normalized_sha256')),
                ('source_sha256', entry.get('source_sha256')))
        for token in keys:
            if token[1]:
                union(path, seen.setdefault(token, path))
        if entry.get('duplicate_of'):
            union(path, entry['duplicate_of'])
    for key in parent:
        components.setdefault(find(key), []).append(key)
    names = {root: 'group-' + digest(json.dumps(sorted(paths)).encode())[:16]
             for root, paths in components.items()}
    for record in records:
        record['group'] = names[find(record['path'])]


def _deduplicate(records):
    def completeness(record):
        return (True, 0) if record['steady_complete'] else (False, record['steady_attempt_count'])

    unique = {}
    for record in records:
        key = record['normalized_sha256'], record['task']
        previous = unique.get(key)
        if previous is not None and previous['features'] != record['features']:
            raise ValueError('Identical normalized circuits have inconsistent features')
        if previous is None or completeness(record) > completeness(previous):
            unique[key] = record
    return sorted(unique.values(), key=lambda r: r['path'])


def load_dataset(run_dir):
    """Read one stable journal prefix and group related circuits."""
    dataset, entries = load_run_dataset(run_dir)
    records = dataset['records']
    _group_families(records, entries)
    dataset['records'] = _deduplicate(records)
    dataset['snapshot'].update(observed_groups=len({r['group'] for r in records}),
                               removed_duplicate_observations=len(records) - len(dataset['records']))
    return dataset


def _reference_mode(config):
    if not config['references']:
        return 'none'
    return 'all' if len(config['references']) == len(config['circuits']) else 'mixed'


def _check_compatibility(config, first, settings):
    if dict(config['settings'], task=settings['task']) != settings:
        raise ValueError('Cannot combine different benchmark settings')
    if config['normalization'] != first['normalization']:
        raise ValueError('Cannot combine different circuit normalization policies')
    actual, expected = config['provenance'], first['provenance']
    for field in ('python', 'machine', 'processor', 'cpu_count', 'platform', 'build', 'delegated_controls'):
        if actual.get(field) != expected.get(field):
            raise ValueError(f'Cannot combine different benchmark provenance: {field}')
    for field in ('node', 'cpu', 'affinity_cpus', 'physical_memory_bytes', 'ambient_cgroup', 'power_source'):
        if actual['host'].get(field) != expected['host'].get(field):
            raise ValueError(f'Cannot combine different host settings: {field}')
    mode = _reference_mode(config)
    if (config['measurement_scopes'] != first['measurement_scopes']
            or mode == 'mixed' or mode != _reference_mode(first)):
        raise ValueError('Cannot combine different measurement or accuracy policies')


def load_datasets(run_dirs):
    """Combine compatible runs; prefer complete observations, never faster ones."""
    run_dirs = list(run_dirs)
    if not run_dirs:
        raise ValueError('At least one collection run is required')
    if len(run_dirs) == 1:
        return load_dataset(run_dirs[0])
    runs = [load_run_dataset(path) for path in run_dirs]
    configs = [dataset['config'] for dataset, _ in runs]
    if len({config['run_id'] for config in configs}) != len(configs):
        raise ValueError('Cannot combine duplicate benchmark run IDs')
    tasks = {record['task'] for dataset, _ in runs for record in dataset['records']}
    if len(tasks) != 1:
        raise ValueError('Multi-run training currently requires a common observed task')
    first = configs[0]
    settings = dict(first['settings'], task=next(iter(tasks)))
    records, entries = [], {}
    for dataset, manifest_entries in runs:
        config = dataset['config']
        _check_compatibility(config, first, settings)
        prefix = config['run_id'] + '/'
        for path, entry in manifest_entries.items():
            namespaced = dict(entry, path=prefix + path)
            if entry.get('duplicate_of'):
                namespaced['duplicate_of'] = prefix + entry['duplicate_of']
            entries[namespaced['path']] = namespaced
        for record in dataset['records']:
            path = prefix + record['path']
            records.append(dict(record, path=path, metadata=entries[path]))
    _group_families(records, entries)
    combined = _deduplicate(records)
    snapshots = [dataset['snapshot'] for dataset, _ in runs]
    snapshot = dict(source_snapshots=snapshots, observed_circuits=len(combined),
                    observed_groups=len({r['group'] for r in combined}),
                    removed_duplicate_observations=len(records) - len(combined),
                    family_aliases=FAMILY_ALIASES,
                    warnings=[w for source in snapshots for w in source['warnings']])
    config = dict(first, settings=settings, source_configs=configs, run_id='combined')
    return dict(config=config, records=combined, snapshot=snapshot)
