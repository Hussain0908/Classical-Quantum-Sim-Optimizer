"""Import circuit inputs, collect paired benchmark attempts, or report a run."""

import argparse
from datetime import datetime, timezone
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid

from scripts import benchmark_resources as resources
from scripts.benchmark_accuracy import validate_references
from scripts.benchmark_data import (BACKENDS, read_attempts, read_frozen_manifest, read_run_config,
                                    run_lock, write_json)
from scripts.benchmark_inputs import manifest_entries, prepare_circuits
from scripts.benchmark_report import build_report
from scripts.benchmark_rounds import check_schedule, options_for, run_round
from scripts.benchmark_stats import compare, stopping_reason
from ml.circuit import (digest, extract_features, gate_traits_classifier, load_artifact,
                        resource_preflight, task_for)


RUNNER = Path(__file__).resolve()
ROOT = RUNNER.parents[1]
WORKER = RUNNER.with_name('benchmark_worker.py')
BLAS_ENV = {name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                  'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}
SCOPES = {
    'steady': 'Public API call after configured warm-up(s). Includes circuit serialization, validation, '
              'compilation and result creation. Excludes imports, simulator setup, and output checks.',
    'cold': 'Fresh Python process. Startup is launch to worker entry; setup is entry to first API '
            'call; first-call seconds measures that call without a warm-up. OS caches are not flushed.',
    'resource': 'Separate fresh worker through the end of the first measured call after warm-up. '
                'RSS is a process high-water mark; CPU time includes startup, setup and warm-up. '
                'Optional RAPL counts host-zone energy for the whole worker, not per-process energy.',
    'accuracy': 'No intentional approximation. Always check output shape; optional external reference '
                'checks computational-basis probabilities outside the timed call.',
}


def fingerprints():
    package = importlib.util.find_spec('dqsim')
    native = (importlib.machinery.PathFinder.find_spec('dqsim._core', package.submodule_search_locations)
              if package and package.submodule_search_locations else None)
    if native is None or native.origin is None:
        raise ValueError('Install the native dqsim wheel in the active environment before collection')
    paths = [*RUNNER.parent.glob('benchmark_*.py'), RUNNER, ROOT / 'ml' / 'circuit.py',
             ROOT / 'python' / 'dqsim' / 'qasm.py']
    python_package = Path(native.origin).parent
    dependencies = {}
    for name in ('numpy', 'qiskit'):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    return dict(dqsim_version=importlib.metadata.version('dqsim'),
                extension_sha256=digest(Path(native.origin).read_bytes()),
                dependencies=dependencies,
                installed_python={p.name: digest(p.read_bytes()) for p in python_package.glob('*.py')},
                sources={str(p.resolve().relative_to(ROOT)): digest(p.read_bytes()) for p in paths})


def provenance(host, build, controls):
    def git(*args):
        try:
            return subprocess.check_output(['git', *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return dict(python=sys.version, platform=host['platform'], machine=host['machine'],
                processor=platform.processor(), cpu_count=host['logical_cpus'],
                git_commit=git('rev-parse', 'HEAD'), git_status=git('status', '--short'),
                runner_sha256=build['sources'][RUNNER.relative_to(ROOT).as_posix()],
                host=host, build=build, delegated_controls=controls)


def settings_from_args(args):
    settings = {key: getattr(args, key) for key in ('task', 'shots', 'threads', 'parallel_shots',
                'max_memory_mb', 'warmups', 'seed', 'cold_runs', 'resource_runs', 'require_reference',
                'accuracy_confidence')}
    maximum = args.min_rounds if args.max_rounds is None else args.max_rounds
    if not 2 <= args.min_rounds <= maximum <= 1000:
        raise ValueError('Require 2 <= min rounds <= max rounds <= 1000')
    if not 0 < args.confidence < 1 or not 0 < args.accuracy_confidence < 1 or not 0 <= args.tie_margin < 1:
        raise ValueError('Confidence levels must be in (0, 1); tie margin must be in [0, 1)')
    if (min(args.shots, args.threads, args.parallel_shots, args.max_memory_mb) < 1
            or min(args.warmups, args.cold_runs, args.resource_runs) < 0 or not 0 <= args.seed < 2**64):
        raise ValueError('Invalid workload settings or seed')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds < 0:
        raise ValueError('Timeout must be finite and nonnegative (0 disables it)')
    if (args.hard_memory_mib is None) != (args.cgroup_parent is None):
        raise ValueError('--hard-memory-mib and --cgroup-parent must be supplied together')
    if args.hard_memory_mib is not None and args.hard_memory_mib < 1:
        raise ValueError('Hard memory limit must be positive')
    if args.rapl_zone and (not sys.platform.startswith('linux') or
                           resources.energy_snapshot(args.rapl_zone) is None):
        raise ValueError('RAPL profiling requires a readable energy_uj counter on Linux')
    settings.update(repetition=dict(min_rounds=args.min_rounds, max_rounds=maximum,
                                    confidence=args.confidence, tie_margin=args.tie_margin,
                                    method='paired_log_ratio_sign_interval_bonferroni'),
                    timeout_seconds=args.timeout_seconds or None,
                    hard_memory_bytes=(args.hard_memory_mib * 1024**2 if args.hard_memory_mib else None),
                    cgroup_parent=str(args.cgroup_parent.resolve()) if args.cgroup_parent else None,
                    rapl_zone=str(args.rapl_zone.resolve()) if args.rapl_zone else None,
                    environment=dict(BLAS_ENV, RAYON_NUM_THREADS=str(args.threads)))
    return settings


def resource_controls(settings):
    parent = settings['cgroup_parent']
    if parent is None:
        return None
    with resources.memory_group(parent, settings['hard_memory_bytes']):
        pass  # Verify delegation and cap support before creating a run or resuming one.
    return {key: resources.read_text(Path(parent) / key) for key in
            ('cpu.max', 'cpuset.cpus.effective', 'memory.max', 'memory.swap.max')}


def new_run(args):
    if bool(args.circuits) == bool(args.manifest or args.imports) or (bool(args.manifest) != bool(args.imports)):
        raise ValueError('Supply --circuits, or both --manifest and --imports')
    settings = settings_from_args(args)
    build = fingerprints()
    controls = resource_controls(settings)
    host = resources.inventory()
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    directory = args.output.resolve() / run_id
    directory.mkdir(parents=True, exist_ok=False)
    manifest_path, imports = (prepare_circuits(args.circuits, directory) if args.circuits else
                              (args.manifest.resolve(), args.imports.resolve()))
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    entries = sorted((entry for entry in manifest_entries(manifest).values() if entry['status'] == 'imported'),
                     key=lambda entry: entry['path'])
    if not entries:
        raise ValueError('Manifest must contain imported circuits')
    traits = gate_traits_classifier()
    circuits = {}
    dynamic = set()
    for entry in entries[:args.limit]:
        data, _ = load_artifact(imports, entry)
        task = task_for(data, settings['task'])
        features = extract_features(data, traits)
        if task == 'evolve' and (features['has_measurements'] or features['reset_count']):
            dynamic.add(entry['path'])
        circuits[entry['path']] = dict(entry=entry, task=task, features=features)
    references = json.loads(args.reference.read_text()) if args.reference else {}
    validate_references(references, {p: c['task'] for p, c in circuits.items()}, settings)
    for path, ref in references.items():
        if path in dynamic:
            raise ValueError(f'Evolution probability references require deterministic evolution: {path}')
        # Control the reference-test error budget over all backends and attempts per circuit.
        ref['alpha'] = (1 - settings['accuracy_confidence']) / (len(BACKENDS) * settings['repetition']['max_rounds'])
    config = dict(run_id=run_id, settings=settings,
                  imports=str(imports.resolve()), manifest_sha256=digest(raw), circuits=circuits,
                  references=references, measurement_scopes=SCOPES,
                  provenance=provenance(host, build, controls))
    (directory / 'manifest.json').write_bytes(raw)
    write_json(directory / 'run.json', config)
    (directory / 'attempts.jsonl').touch(exist_ok=False)
    return directory, config


def execute_attempt(config, entry, phase, backend):
    settings = config['settings']
    circuit = config['circuits'][entry['path']]
    options = options_for(backend, settings)
    request = dict(imports=config['imports'], entry=entry, settings=settings, phase=phase,
                   backend=backend, task=circuit['task'], reference=config['references'].get(entry['path']),
                   simulator_options=options)
    metadata = dict(task=circuit['task'], simulator_options=options,
                    hard_memory_bytes=settings['hard_memory_bytes'])
    preflight = resource_preflight(backend, circuit['features']['num_qubits'], settings)
    if preflight is not None:
        return dict(**metadata, **preflight)
    env = dict(os.environ, **settings['environment'])
    zone = settings['rapl_zone'] if phase == 'resource' else None
    with resources.memory_group(settings['cgroup_parent'], settings['hard_memory_bytes']) as group:
        request['cgroup'] = str(group) if group else None
        before = resources.energy_snapshot(zone)
        launch = time.monotonic_ns()
        request['launch_ns'] = launch
        try:
            completed = subprocess.run([sys.executable, str(WORKER)], input=json.dumps(request),
                                       text=True, capture_output=True, cwd=ROOT, env=env,
                                       timeout=settings['timeout_seconds'])
        except subprocess.TimeoutExpired:
            result = dict(status='timeout', timeout_seconds=settings['timeout_seconds'])
        else:
            if completed.returncode:
                result = dict(status='crash', returncode=completed.returncode, error=completed.stderr[-4000:])
            else:
                try:
                    result = json.loads(completed.stdout)
                    if not isinstance(result, dict) or 'status' not in result:
                        raise ValueError('Expected worker result object')
                except ValueError as exc:
                    result = dict(status='error', error=f'Invalid worker response: {exc}')
        wall = (time.monotonic_ns() - launch) / 1e9
        after = resources.energy_snapshot(zone)
        cgroup = resources.group_usage(group)
    if cgroup.get('cgroup_memory_events', {}).get('oom_kill', 0):
        result.update(original_worker_status=result['status'], status='memory_cap_exceeded')
    if phase == 'resource':
        energy = resources.energy_delta(before, after)
        scope = result.get('scope_seconds')
        result.update(host_energy_joules=energy, host_average_watts=energy / wall if energy is not None and wall else None,
                      mean_cpu_cores=result['cpu_seconds'] / scope if scope and result.get('cpu_seconds') is not None else None)
    return dict(**metadata, **result, **cgroup, worker_wall_seconds=wall)


def collect(directory, config, resume=False):
    policy = config['settings']['repetition']
    with run_lock(directory):
        read_frozen_manifest(directory, config)
        if resume:
            old = config['provenance']
            current = resources.inventory()
            if (fingerprints() != old['build'] or sys.version != old['python']
                    or any(current[k] != old['host'][k] for k in (
                        'platform', 'machine', 'node', 'cpu', 'logical_cpus', 'affinity_cpus',
                        'physical_memory_bytes', 'ambient_cgroup', 'gpus', 'power_source'))
                    or resource_controls(config['settings']) != old['delegated_controls']):
                raise ValueError('Build or resource configuration changed; use the original environment or start a new run')
        journal = directory / 'attempts.jsonl'
        rows, tail = read_attempts(journal, config)
        check_schedule(config, rows)
        for circuit in config['circuits'].values():
            load_artifact(Path(config['imports']), circuit['entry'])
        if tail:
            with (directory / f'interrupted-attempt-{uuid.uuid4().hex[:8]}.raw').open('xb') as backup:
                backup.write(tail)
                backup.flush()
                os.fsync(backup.fileno())
            with journal.open('r+b') as stream:
                stream.truncate(journal.stat().st_size - len(tail))
                os.fsync(stream.fileno())
        with journal.open('a') as stream:
            def execute(entry, phase, backend):
                return execute_attempt(config, entry, phase, backend)

            for path, circuit in sorted(config['circuits'].items()):
                entry = circuit['entry']
                rounds = []
                for number in range(1, policy['max_rounds'] + 1):
                    rounds.append(run_round(config, entry, 'steady', number, stream, rows, execute))
                    if number >= policy['min_rounds'] and stopping_reason(compare(rounds, policy), policy):
                        break
                for phase in ('cold', 'resource'):
                    for number in range(1, config['settings'][phase + '_runs'] + 1):
                        run_round(config, entry, phase, number, stream, rows, execute)
                print(f'{path}: {len(rounds)} steady rounds', flush=True)
        write_json(directory / 'report.json', build_report(config, rows.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    imports = commands.add_parser('import', help='Normalize QASM files without benchmarking')
    imports.add_argument('--circuits', type=Path, required=True)
    imports.add_argument('--output', type=Path, required=True, help='Parent of the new imports-* directory')
    new = commands.add_parser('collect', help='Start a new benchmark run')
    new.add_argument('--circuits', type=Path, help='Import .qasm and .qasm3 files recursively')
    new.add_argument('--manifest', type=Path)
    new.add_argument('--imports', type=Path)
    new.add_argument('--output', type=Path, default=ROOT / 'data' / 'benchmark-runs')
    new.add_argument('--limit', type=int, help='Benchmark the first N imported paths in sorted order')
    new.add_argument('--task', choices=('auto', 'shots', 'evolve'), default='auto')
    for name, default in (('shots', 1000), ('threads', 4), ('parallel-shots', 1), ('max-memory-mb', 1024),
                          ('warmups', 1), ('seed', 71), ('min-rounds', 12), ('cold-runs', 1), ('resource-runs', 1)):
        new.add_argument('--' + name, type=int, default=default)
    new.add_argument('--max-rounds', type=int, help='Enable adaptive stopping when greater than min rounds')
    new.add_argument('--confidence', type=float, default=.95)
    new.add_argument('--tie-margin', type=float, default=.05, help='Practical equivalence ratio (default: 5%%)')
    new.add_argument('--timeout-seconds', type=float, default=3600)
    new.add_argument('--hard-memory-mib', type=int)
    new.add_argument('--cgroup-parent', type=Path)
    new.add_argument('--rapl-zone', type=Path)
    new.add_argument('--reference', type=Path)
    new.add_argument('--require-reference', action='store_true')
    new.add_argument('--accuracy-confidence', type=float, default=.95)
    commands.add_parser('resume', help='Resume an existing benchmark run').add_argument('run', type=Path)
    commands.add_parser('report', help='Print a report without running or writing anything').add_argument('run', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'import':
            _, imports = prepare_circuits(args.circuits, args.output)
            print(f'Artifacts: {imports}', flush=True)
        elif args.command == 'collect':
            directory, config = new_run(args)
            print(f'Run: {directory}', flush=True)
            collect(directory, config)
        else:
            directory = args.run.resolve()
            config, _ = read_run_config(directory)
            if args.command == 'resume':
                collect(directory, config, resume=True)
            else:
                read_frozen_manifest(directory, config)
                rows, tail = read_attempts(directory / 'attempts.jsonl', config)
                check_schedule(config, rows)
                print(json.dumps(build_report(config, rows.values(), len(tail)),
                                 indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
