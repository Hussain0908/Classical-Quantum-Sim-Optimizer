"""Benchmark run configuration, frozen manifest, and append-only journal."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from scripts.benchmark_inputs import manifest_entries

BACKENDS = ('statevector', 'mps', 'pblock', 'stabilizer')
PHASES = ('steady', 'cold', 'resource')
STATUSES = frozenset(('ok', 'ineligible', 'resource_exceeded', 'memory_error',
                      'memory_cap_exceeded', 'timeout', 'crash', 'error',
                      'incorrect', 'accuracy_unverified'))


def require_object(value, context):
    if not isinstance(value, dict):
        raise ValueError(f'{context} must be a JSON object')
    return value


def require_number(value, context, *, positive=False, integer=False):
    types = (int,) if integer else (int, float)
    try:
        valid = type(value) in types and math.isfinite(value) and (value > 0 if positive else value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        sign = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{context} must be a finite {sign} {"integer" if integer else "number"}')
    return value


def _require_sha(value, context):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in '0123456789abcdef' for c in value)):
        raise ValueError(f'{context} must be a lowercase SHA-256 digest')


def _validate_config(config):
    require_object(config, 'run.json')
    # The paired-attempt contract is identified by required fields, not a
    # version tag. Extra fields in existing files do not need to be rewritten.
    for key in ('run_id', 'imports'):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f'Invalid benchmark run: {key} must be a nonempty string')
    _require_sha(config.get('manifest_sha256'), 'frozen manifest hash')
    circuits = require_object(config.get('circuits'), 'scheduled circuits')
    if not circuits:
        raise ValueError('No scheduled circuits')
    require_object(config.get('references'), 'run references')
    settings = require_object(config.get('settings'), 'run settings')
    if settings.get('task') not in ('auto', 'evolve', 'shots') or type(settings.get('require_reference')) is not bool:
        raise ValueError('Invalid benchmark task or accuracy policy')
    for key in ('shots', 'threads', 'parallel_shots', 'max_memory_mb', 'hard_memory_bytes',
                'seed', 'warmups', 'cold_runs', 'resource_runs', 'timeout_seconds'):
        value = settings.get(key)
        if key in ('hard_memory_bytes', 'timeout_seconds') and value is None:
            continue
        require_number(value, key, integer=key != 'timeout_seconds',
                       positive=key not in ('seed', 'warmups', 'cold_runs', 'resource_runs'))
    if not settings['seed'] < 2**64 or not 0 < require_number(settings.get('accuracy_confidence'), 'accuracy confidence') < 1:
        raise ValueError('Invalid benchmark seed or accuracy confidence')
    policy = require_object(settings.get('repetition'), 'repetition policy')
    low, high = (require_number(policy.get(key), key, integer=True) for key in ('min_rounds', 'max_rounds'))
    if (not 2 <= low <= high <= 1000 or not 0 < require_number(policy.get('confidence'), 'confidence') < 1
            or not require_number(policy.get('tie_margin'), 'tie margin') < 1
            or policy.get('method') != 'paired_log_ratio_sign_interval_bonferroni'):
        raise ValueError('Invalid benchmark repetition policy')
    provenance = require_object(config.get('provenance'), 'run provenance')
    require_object(provenance.get('host'), 'host provenance')
    require_object(config.get('measurement_scopes'), 'measurement scopes')
    build = require_object(provenance.get('build'), 'build provenance')
    if not isinstance(build.get('dqsim_version'), str) or not build['dqsim_version']:
        raise ValueError('Missing dqsim build version')
    _require_sha(build.get('extension_sha256'), 'native extension hash')
    for key in ('installed_python', 'sources'):
        stamps = require_object(build.get(key), f'build {key}')
        if not stamps:
            raise ValueError(f'Missing build {key} fingerprints')
        for name, value in stamps.items():
            _require_sha(value, f'build {key} fingerprint: {name}')


def read_run_config(directory):
    raw = (directory / 'run.json').read_bytes()
    config = json.loads(raw)
    _validate_config(config)
    return config, hashlib.sha256(raw).hexdigest()


def read_frozen_manifest(directory, config):
    raw = (directory / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != config['manifest_sha256']:
        raise ValueError('Frozen manifest.json hash mismatch')
    manifest = json.loads(raw)
    entries = manifest_entries(manifest)
    for path, circuit in config['circuits'].items():
        require_object(circuit, f'{path}: scheduled circuit')
        entry = entries.get(path, {})
        if entry.get('status') != 'imported' or circuit.get('entry') != entry:
            raise ValueError(f'{path}: scheduled circuit differs from the frozen manifest')
    return manifest, entries


def append_attempt(stream, record):
    stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + '\n')
    stream.flush()
    os.fsync(stream.fileno())


def write_json(path, value):
    """Publish report/config files atomically on the destination filesystem."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, allow_nan=False, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def attempt_key(row):
    return row['circuit'], row['phase'], row['round'], row['backend']


@contextmanager
def run_lock(directory):
    """Allow only one writer; the OS releases the lock on process exit."""
    import fcntl

    with (directory / '.collector.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another collector is already writing this run') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def validate_attempt(row, config):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(isinstance(row, dict), 'Attempt must be an object')
    require(row.get('run_id') == config['run_id'], 'Attempt run ID mismatch')
    require(isinstance(row.get('circuit'), str) and bool(row['circuit']), 'Invalid circuit path')
    require(row.get('phase') in PHASES and row.get('backend') in BACKENDS, 'Invalid phase/backend')
    require(type(row.get('round')) is int and row['round'] >= 1, 'Invalid round')
    require(type(row.get('order')) is int and 1 <= row['order'] <= len(BACKENDS), 'Invalid order')
    require(row.get('status') in STATUSES, 'Invalid status')
    if row['phase'] == 'steady' and row['status'] == 'ok':
        require('call_seconds' in row, 'Successful steady attempt has no timing')
    for field in ('call_seconds', 'worker_wall_seconds', 'startup_seconds', 'first_call_seconds',
                  'setup_seconds', 'pre_first_call_seconds', 'cpu_seconds', 'peak_rss_bytes'):
        if field in row and row[field] is not None:
            require_number(row[field], field)
    if row['phase'] == 'steady' and row['status'] == 'ok':
        require(bool(row['call_seconds']), 'Successful steady timing must be positive')


def read_attempts(path, config, *, prefix_hasher=None):
    """Stream a fixed-size snapshot; ignore appends beyond the initial EOF."""
    rows = {}
    with path.open('rb') as stream:
        remaining = os.fstat(stream.fileno()).st_size
        number = 0
        while remaining:
            line = stream.readline(remaining)
            if not line.endswith(b'\n'):
                return rows, line
            if prefix_hasher is not None:
                prefix_hasher.update(line)
            remaining -= len(line)
            number += 1
            try:
                row = json.loads(line)
                validate_attempt(row, config)
                key = attempt_key(row)
                if key in rows:
                    raise ValueError('Duplicate attempt key')
                rows[key] = row
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'{path.name}:{number}: {exc}') from exc
    return rows, b''


def load_benchmark_run(directory):
    """Read raw attempts without deriving summaries or training targets."""
    directory = Path(directory)
    config, _ = read_run_config(directory)
    read_frozen_manifest(directory, config)
    rows, tail = read_attempts(directory / 'attempts.jsonl', config)
    return dict(config=config, attempts=list(rows.values()), ignored_tail_bytes=len(tail))
