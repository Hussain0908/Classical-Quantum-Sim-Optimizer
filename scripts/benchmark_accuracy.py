"""Common output checks and optional independent probability references."""

import math


def validate_references(references, tasks, settings):
    if not isinstance(references, dict) or set(references) - set(tasks):
        raise ValueError('References must be keyed by imported circuit path')
    for path, ref in references.items():
        if not isinstance(ref, dict) or ref.get('task') != tasks[path]:
            raise ValueError(f'Reference task mismatch: {path}')
        probabilities = ref.get('probabilities')
        tolerance = ref.get('max_total_variation')
        if (not isinstance(probabilities, dict) or not probabilities
                or any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
                       for p in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-10)
                or type(tolerance) not in (int, float) or not 0 <= tolerance <= 1):
            raise ValueError(f'Invalid reference probabilities or tolerance: {path}')
        if tasks[path] == 'shots':
            if any(set(key) - {'0', '1'} for key in probabilities):
                raise ValueError(f'Reference shot outcomes must be bitstrings: {path}')
        elif any(not key.isascii() or not key.isdecimal() or key != str(int(key))
                 for key in probabilities):
            raise ValueError(f'Reference evolution outcomes must be canonical decimal integers: {path}')
    if settings['require_reference'] and set(references) != set(tasks):
        raise ValueError('Required accuracy reference is missing for one or more circuits')


def check_output(result, task, shots, num_qubits, reference=None):
    if task == 'shots':
        if (not isinstance(result, dict) or any(not isinstance(k, str) or set(k) - {'0', '1'}
                                               or type(count) is not int or count < 0
                                               for k, count in result.items())
                or sum(result.values()) != shots):
            return dict(status='incorrect', check='shot_counts')
    elif result.num_qubits != num_qubits:
        return dict(status='incorrect', check='quantum_width')
    if reference is None:
        return dict(status='ok', check='shape_only', numerical_accuracy_verified=False)

    expected = reference['probabilities']
    if task == 'shots':
        observed = {key: count / shots for key, count in result.items()}
        # Pool outcomes absent from the reference into one category. A union
        # bound over subsets and Hoeffding bound the shot sampling error in TV.
        categories = len(expected) + 1
        radius = min(1.0, math.sqrt((categories * math.log(2) - math.log(reference['alpha'])) / (2 * shots)))
    else:
        if num_qubits > 16:
            return dict(status='accuracy_unverified', check='evolution_reference',
                        reason='full distribution restricted to at most 16 qubits')
        try:
            observed = {str(key): float(value) for key, value in result.probabilities().items()}
        except MemoryError:
            return dict(status='accuracy_unverified', check='evolution_reference', reason='query_memory_limit')
        radius = 0.0
    if (any(not math.isfinite(p) or p < 0 for p in observed.values())
            or not math.isclose(sum(observed.values()), 1.0, abs_tol=1e-6)):
        return dict(status='incorrect', check='probability_mass')
    tv = min(1.0, sum(abs(observed.get(k, 0) - expected.get(k, 0)) for k in observed.keys() | expected.keys()) / 2)
    limit = reference['max_total_variation']
    interval = [max(0.0, tv - radius), min(1.0, tv + radius)]
    status = ('ok' if interval[1] <= limit else
              'incorrect' if interval[0] > limit else 'accuracy_unverified')
    return dict(status=status, check='reference_total_variation', observed_total_variation=tv,
                total_variation_interval=interval, tolerance=limit,
                numerical_accuracy_verified=status == 'ok')
