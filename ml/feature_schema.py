"""Persisted base-feature contract, independent of benchmark run storage."""
import math

from ml.circuit import FEATURE_VERSION


FEATURE_NAMES = (
    'num_qubits', 'num_cbits', 'circuit_depth', 'total_gate_count',
    'largest_interaction_component', 'interaction_component_count',
    'distinct_interacting_pairs', 'mean_two_qubit_distance',
    'max_two_qubit_distance', 'max_cut_crossings', 'measurement_count',
    'reset_count', 'conditional_count', 'has_measurements',
    'terminal_only_measurements', 'terminal_sampling_candidate',
    'has_mid_circuit_measurements', 'diagonal_gate_count',
    'diagonal_gate_fraction', 'stabilizer_eligible',
    'single_qubit_clifford_count', 'single_qubit_non_clifford_count',
    'two_qubit_clifford_count', 'two_qubit_non_clifford_count',
    'single_qubit_clifford_fraction', 'single_qubit_non_clifford_fraction',
    'two_qubit_clifford_fraction', 'two_qubit_non_clifford_fraction',
)
BOOLEAN_FEATURES = frozenset((
    'has_measurements', 'terminal_only_measurements',
    'terminal_sampling_candidate', 'has_mid_circuit_measurements',
    'stabilizer_eligible',
))
_FIELDS = frozenset(FEATURE_NAMES) | {'feature_version'}


def validate_features(features):
    """Validate the exact base schema and return the original dictionary."""
    if not isinstance(features, dict):
        raise ValueError('features must be a JSON object')
    if type(features.get('feature_version')) is not int or features['feature_version'] != FEATURE_VERSION:
        raise ValueError(f'features.feature_version must be {FEATURE_VERSION}')
    if features.keys() != _FIELDS:
        missing, extra = sorted(_FIELDS - features.keys()), sorted(features.keys() - _FIELDS)
        raise ValueError(f'Feature schema mismatch: missing={missing}, extra={extra}')
    for name in FEATURE_NAMES:
        value = features[name]
        if name in BOOLEAN_FEATURES:
            if type(value) is not bool:
                raise ValueError(f'Feature {name} must be a boolean')
            continue
        fraction = name.endswith('_fraction')
        types = (int, float) if fraction or name == 'mean_two_qubit_distance' else (int,)
        try:
            valid = type(value) in types and math.isfinite(value) and value >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f'Feature {name} must be finite and nonnegative ({"number" if float in types else "integer"})')
        if fraction and value > 1:
            raise ValueError(f'Feature {name} must be at most 1')
    return features
