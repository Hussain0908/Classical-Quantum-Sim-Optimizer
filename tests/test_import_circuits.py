#!/usr/bin/env python3
"""Import dataset circuits in isolated workers; never execute a simulator.

This is an opt-in dataset audit, not an ordinary unit test. Each invocation
requires an empty/new log and records only failures, timeouts, and a summary.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def worker(request):
    """Use the benchmark QASM dispatch and MQT-Bench adapter without running backends."""
    source_format = None
    try:
        if request['kind'] == 'qasm':
            from dqsim import load_qasm
            from scripts.benchmark_inputs import is_qasm3
            from scripts.benchmark_qasm3 import load_qasm3
            path = Path(request['source'])
            source_format = 'openqasm3' if path.suffix.lower() == '.qasm3' or is_qasm3(path) else 'openqasm2'
            if source_format == 'openqasm3':
                load_qasm3(path)
            else:
                load_qasm(path, include_path=tuple(request['include_paths']))
        else:
            from scripts.import_mqtbench import convert
            convert(request['source'], request['family'], request['width'], request['max_ops'])
        return {'status': 'success', 'source_format': source_format}
    except Exception as exc:
        return {'status': 'error', 'error_type': type(exc).__name__, 'message': str(exc),
                'source_format': source_format}


def run_one(request, timeout):
    start = time.monotonic()
    try:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
                                input=json.dumps(request), text=True, capture_output=True,
                                cwd=ROOT, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return dict(status='timeout', error_type='TimeoutExpired',
                    message=f'Import exceeded {timeout:g} seconds',
                    details={'timeout_seconds': timeout, 'elapsed_seconds': time.monotonic() - start,
                             'stderr_tail': _tail(exc.stderr)})
    except OSError as exc:
        return dict(status='error', error_type=type(exc).__name__, message=str(exc),
                    details={'stage': 'start_worker'})
    details = {'elapsed_seconds': time.monotonic() - start, 'returncode': result.returncode}
    if result.returncode:
        return dict(status='error', error_type='WorkerExit',
                    message=f'Import worker exited with status {result.returncode}',
                    details={**details, 'stderr_tail': _tail(result.stderr),
                             'stdout_tail': _tail(result.stdout)})
    try:
        response = json.loads(result.stdout)
        if not isinstance(response, dict) or response.get('status') not in ('success', 'error'):
            raise ValueError('Unexpected worker response')
        if response['status'] == 'error' and not all(isinstance(response.get(k), str)
                                                       for k in ('error_type', 'message')):
            raise ValueError('Incomplete worker error')
    except (ValueError, TypeError) as exc:
        return dict(status='error', error_type='InvalidWorkerResponse', message=str(exc),
                    details={**details, 'stderr_tail': _tail(result.stderr),
                             'stdout_tail': _tail(result.stdout)})
    if response['status'] == 'error':
        response['details'] = {**details, 'stderr_tail': _tail(result.stderr)}
    return response


def _tail(value):
    if isinstance(value, bytes):
        value = value.decode('utf-8', errors='replace')
    return (value or '')[-4000:]


def write_record(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()


def qasm_root(path, datasets):
    """Match collector include paths for a dataset's circuit_data directory."""
    for parent in path.parents:
        if parent.name == 'circuit_data':
            return parent
        if parent == datasets:
            break
    return datasets


def counts():
    return {'discovered': 0, 'tested': 0, 'success': 0, 'errors': 0, 'timeouts': 0,
            'untested': 0, 'discovery_errors': 0, 'discovery_complete': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--log', type=Path, default=ROOT / 'logs' / 'import_circuit_log')
    parser.add_argument('--qasm-timeout', type=float, default=30.0)
    parser.add_argument('--h5-timeout', type=float, default=30.0)
    parser.add_argument('--batch-size', type=int, default=25)
    parser.add_argument('--max-ops', type=int, default=250000)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin)), ensure_ascii=False))
        return 0
    if (args.batch_size < 1 or args.max_ops < 1 or any(
            not math.isfinite(t) or t <= 0 for t in (args.qasm_timeout, args.h5_timeout))):
        parser.error('Batch size, operation limit, and finite timeouts must be positive')
    datasets = args.datasets.resolve()
    log = args.log.resolve()
    if not datasets.is_dir():
        parser.error('Datasets must be an existing directory')
    if log.is_relative_to(datasets):
        parser.error('Log must be outside the datasets directory')
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Never overwrite or append to a previous run. An empty placeholder is OK.
        stream = log.open('x', encoding='utf-8') if not log.exists() else log.open('r+', encoding='utf-8')
        if stream.seek(0, os.SEEK_END):
            stream.close()
            parser.error('Log is not empty; choose a new log path')
    except OSError as exc:
        parser.error(str(exc))

    totals = {'qasm': counts(), 'h5': counts()}
    started = datetime.now(timezone.utc).isoformat()
    interrupted = False
    phase = 'discovery'
    with stream:
        try:
            # A traversal error makes the inventory incomplete rather than silently
            # treating inaccessible circuits as nonexistent.
            files = []
            def walk_error(exc):
                raise exc
            for directory, _, names in os.walk(datasets, onerror=walk_error, followlinks=False):
                files.extend(Path(directory) / name for name in names
                             if Path(name).suffix.lower() in ('.qasm', '.qasm3', '.h5'))
            qasms = sorted(p for p in files if p.suffix.lower() in ('.qasm', '.qasm3'))
            h5s = sorted(p for p in files if p.suffix.lower() == '.h5')
            totals['qasm']['discovered'] = len(qasms)
            totals['qasm']['discovery_complete'] = True
            support = datasets / 'non_circuit_data' / 'circuit_data'
            include_dirs = sorted({str(p.parent) for p in support.rglob('*.inc')})

            def process(kind, source, identifier, batch, request, timeout):
                result = run_one(request, timeout)
                counter = totals[kind]
                counter['tested'] += 1
                field = {'success': 'success', 'error': 'errors', 'timeout': 'timeouts'}[result['status']]
                counter[field] += 1
                if result['status'] != 'success':
                    write_record(stream, dict(record='import_failure', source_type=kind,
                        circuit_id=identifier, source_path=str(source), batch=batch, **result))
                if counter['tested'] % 25 == 0:
                    print(f'{kind}: tested {counter["tested"]}, successes {counter["success"]}, '
                          f'errors {counter["errors"]}, timeouts {counter["timeouts"]}', flush=True)

            phase = 'qasm'
            for path in qasms:
                request = dict(kind='qasm', source=str(path),
                               include_paths=[str(qasm_root(path, datasets)), *include_dirs])
                process('qasm', path, str(path.relative_to(datasets)), None, request, args.qasm_timeout)

            phase = 'h5_discovery'
            from scripts.import_mqtbench import discover
            inventories = []
            for path in h5s:
                try:
                    circuits = discover(path, [], 1, sys.maxsize)
                    inventories.append((path, circuits))
                    totals['h5']['discovered'] += len(circuits)
                except Exception as exc:
                    totals['h5']['discovery_errors'] += 1
                    write_record(stream, dict(record='discovery_failure', source_type='h5',
                        circuit_id=None, source_path=str(path), batch=None, status='error',
                        error_type=type(exc).__name__, message=str(exc),
                        details={'stage': 'h5_discovery', 'circuits_untested': 'unknown'}))
            totals['h5']['discovery_complete'] = totals['h5']['discovery_errors'] == 0
            phase = 'h5'
            for path, circuits in inventories:
                for index, (family, width) in enumerate(circuits):
                    batch = index // args.batch_size + 1
                    request = dict(kind='h5', source=str(path), family=family, width=width,
                                   max_ops=args.max_ops)
                    process('h5', path, f'{family}/{width}', batch, request, args.h5_timeout)
            phase = 'complete'
        except KeyboardInterrupt:
            interrupted = True
        except Exception as exc:
            write_record(stream, dict(record='audit_error', source_type=None, circuit_id=None,
                source_path=str(datasets), batch=None, status='error', error_type=type(exc).__name__,
                message=str(exc), details={'stage': phase, 'circuits_untested': 'unknown'}))
        finally:
            for counter in totals.values():
                counter['untested'] = counter['discovered'] - counter['tested']
            complete = (phase == 'complete' and all(
                counter['discovery_complete'] and counter['untested'] == 0 for counter in totals.values()))
            combined = {name: sum(counter[name] for counter in totals.values())
                        for name in ('discovered', 'tested', 'success', 'errors', 'timeouts', 'untested')}
            summary = dict(record='summary', complete=complete, interrupted=interrupted,
                           phase=phase, started_at=started,
                           finished_at=datetime.now(timezone.utc).isoformat(), datasets=str(datasets),
                           settings=dict(qasm_timeout=args.qasm_timeout, h5_timeout=args.h5_timeout,
                                         batch_size=args.batch_size, max_ops=args.max_ops,
                                         qasm_importer='openqasm2_and_openqasm3'), totals=totals, combined=combined)
            write_record(stream, summary)
            print(json.dumps(summary, indent=2), flush=True)
            print(f'Log: {log}', flush=True)
    return 0 if complete else 2


if __name__ == '__main__':
    raise SystemExit(main())
