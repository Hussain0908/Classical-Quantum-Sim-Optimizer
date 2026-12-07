"""One isolated benchmark attempt, started directly by the collector."""

import time

ENTRY_NS = time.monotonic_ns()

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def seconds(start, end=None):
    return ((time.monotonic_ns() if end is None else end) - start) / 1e9


def attempt(request):
    from ml.circuit import load_artifact
    from scripts.benchmark_accuracy import check_output
    import dqsim

    backend, phase, settings = (request[k] for k in ('backend', 'phase', 'settings'))
    classes = dict(statevector=dqsim.StatevectorSimulator, mps=dqsim.MpsSimulator,
                   pblock=dqsim.PBlockSimulator, stabilizer=dqsim.StabilizerSimulator)
    data, metadata = load_artifact(Path(request['imports']), request['entry'])
    circuit = dqsim.ImportedCircuit(data, metadata)
    simulator = classes[backend](**request['simulator_options'])
    task = request['task']
    if phase != 'cold' and backend == 'stabilizer' and not simulator.supports(circuit):
        return dict(status='ineligible', reason='Unsupported by exact stabilizer compiler')

    def call():
        if task == 'shots':
            return simulator.simulate_shots(circuit, shots=settings['shots'])
        return simulator.simulate(circuit)

    if phase == 'resource':
        from scripts.benchmark_resources import process_usage
    warmup_seconds = []
    for _ in range(settings['warmups'] if phase in ('steady', 'resource') else 0):
        start = time.monotonic_ns()
        try:
            warm = call()
        except Exception as exc:
            warmup_seconds.append(seconds(start))
            return dict(status='memory_error' if isinstance(exc, MemoryError) else 'error',
                        error_type=type(exc).__name__, error=str(exc), failed_during='warmup',
                        warmup_seconds=warmup_seconds)
        warmup_seconds.append(seconds(start))
        verdict = check_output(warm, task, settings['shots'], circuit.num_qubits)
        del warm
        if verdict['status'] != 'ok':
            return dict(status=verdict['status'], correctness=verdict, failed_during='warmup',
                        warmup_seconds=warmup_seconds)

    start = time.monotonic_ns()
    try:
        result = call()
    except Exception as exc:
        elapsed = seconds(start)
        status = 'memory_error' if isinstance(exc, MemoryError) else 'error'
        if (isinstance(exc, ValueError) and phase == 'cold' and backend == 'stabilizer'
                and not simulator.supports(circuit)):
            status = 'ineligible'
        failure = dict(status=status, error_type=type(exc).__name__, error=str(exc), failed_during='call')
    else:
        elapsed = seconds(start)
        failure = None
    if phase == 'resource':
        usage = process_usage()  # Stop the resource window before output validation.
        usage['scope_seconds'] = seconds(request['launch_ns'])
    else:
        usage = {}
    timing = dict(call_seconds=elapsed, warmup_seconds=warmup_seconds)
    if phase == 'cold':
        timing.update(startup_seconds=seconds(request['launch_ns'], ENTRY_NS),
                      setup_seconds=seconds(ENTRY_NS, start), first_call_seconds=elapsed,
                      pre_first_call_seconds=seconds(request['launch_ns'], start))
    if failure is not None:
        return dict(**failure, **timing, **usage)
    verdict = check_output(result, task, settings['shots'], circuit.num_qubits,
                           request.get('reference') if phase == 'steady' else None)
    return dict(status=verdict['status'], correctness=verdict, **timing, **usage)


def main():
    request = json.load(sys.stdin)
    try:
        if request.get('cgroup'):
            (Path(request['cgroup']) / 'cgroup.procs').write_text(str(os.getpid()))
        result = attempt(request)
    except MemoryError as exc:
        result = dict(status='memory_error', error=str(exc))
    except Exception as exc:
        result = dict(status='error', error_type=type(exc).__name__, error=str(exc))
    if request['phase'] == 'resource' and 'peak_rss_bytes' not in result:
        from scripts.benchmark_resources import process_usage
        result.update(process_usage(), scope_seconds=seconds(request['launch_ns']))
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
