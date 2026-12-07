"""Label-policy edge cases and HDF5 handoff to the benchmark and trainer readers."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from ml.classification import winner
from ml.circuit import digest, load_artifact
from ml.data import load_dataset, load_datasets
from ml.feature_schema import BOOLEAN_FEATURES, FEATURE_NAMES, validate_features
from ml.run_data import derive_record
from ml.evaluation import _outcome
from ml.memory_feasibility import record_memory_label
from scripts.benchmark_data import BACKENDS, load_benchmark_run
from scripts.collect_benchmark_data import main as collect
from scripts.import_mqtbench import main as import_mqtbench


POLICY = dict(min_rounds=12, max_rounds=12, confidence=.95, tie_margin=.05)


def block(values):
    return [dict(backend=b, status='ok', call_seconds=value) if isinstance(value, (float, int))
            else dict(backend=b, status=value) for b, value in zip(BACKENDS, values)]


class LabelPolicyTests(unittest.TestCase):
    def test_feature_schema_validation(self):
        features = {name: (False if name in BOOLEAN_FEATURES else 0) for name in FEATURE_NAMES}
        features['feature_version'] = 1
        self.assertEqual(validate_features(features), features)
        for name, value in (('num_qubits', True), ('mean_two_qubit_distance', float('nan')),
                            ('has_measurements', 1), ('feature_version', 2)):
            invalid = dict(features, **{name: value})
            with self.assertRaises(ValueError):
                validate_features(invalid)

    def test_clear_winner_and_practical_tie(self):
        clear = derive_record([block((.1, .5, 1., 'ineligible'))] * 12, POLICY, [])
        self.assertEqual(winner(clear), 'statevector')
        tie = derive_record([block((.1, .101, 1., 'ineligible'))] * 12, POLICY, [])
        self.assertEqual(tie['comparison']['tied'], ['statevector', 'mps'])
        self.assertIsNone(winner(tie))
        for record in (clear, tie):
            record.update(path='test', family='test', group='test', task='evolve', normalized_sha256='0' * 64)
        prediction = dict(selected_backend='statevector')
        self.assertTrue(_outcome(clear, prediction, 0, 1)['correct'])
        self.assertIsNone(_outcome(tie, prediction, 0, 1)['correct'])

    def test_unpaired_timeout_and_accuracy_failures_have_no_winner(self):
        steady = block((.1, .5, 1., 'ineligible'))
        partial = derive_record([steady] * 11 + [steady[:1]], POLICY, [])
        self.assertEqual(partial['comparison']['reason'], 'partial_round')
        self.assertIsNone(winner(partial))
        for status in ('timeout', 'error', 'crash', 'incorrect', 'accuracy_unverified'):
            with self.subTest(status=status):
                record = derive_record([block((.1, status, 1., 'ineligible'))] * 12, POLICY, [])
                self.assertEqual(record['comparison']['reason'], 'unresolved_backend_outcomes')
                self.assertIsNone(winner(record))
                self.assertIsNone(record_memory_label(record, 'mps'))
                self.assertNotIn('median_seconds', record['rows']['mps'])

    def test_memory_targets_need_consistent_evidence(self):
        steady = block((.1, 'memory_error', 'resource_exceeded', 'ineligible'))
        evidence = [dict(backend='mps', status='memory_cap_exceeded'), dict(backend='pblock', status='ok')]
        record = derive_record([steady] * 12, POLICY, evidence)
        self.assertEqual(winner(record), 'statevector')
        self.assertEqual(record['comparison']['reason'], 'only_feasible_backend')
        self.assertEqual(record_memory_label(record, 'mps'), 1)
        self.assertIsNone(record_memory_label(record, 'pblock'))
        self.assertIsNone(record_memory_label(record, 'stabilizer'))
        self.assertEqual(record_memory_label(record, 'statevector'), 0)


@unittest.skipUnless(importlib.util.find_spec('h5py'), 'Install dqsim[hdf5] for HDF5 integration')
class HDF5InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import h5py

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        with redirect_stdout(io.StringIO()):
            root = Path(tmp.name)
            h5 = root / 'tiny.h5'
            with h5py.File(h5, 'w') as file:
                file.attrs['qml.data.data_name'] = 'mqt-bench'
                for width, name in ((2, 'Hadamard'), (3, 'UnsupportedOperator')):
                    circuit = file.create_group(f'ghz/{width}')
                    circuit.attrs['qml.data.type_id'] = 'list'
                    op = circuit.create_group('0')
                    op.attrs['qml.data.type_id'] = 'operator'
                    op.create_dataset('op_class_names', data=[name])
                    op.create_dataset('op_wire_labels', data=['[0]'])
                    op.create_dataset('op_0', data=h5py.Empty('f'))
            cls.batch, out = root / 'batch', root / 'runs'
            assert import_mqtbench([str(h5), '--output', str(cls.batch), '--limit', '2']) == 0
            cls.manifest = cls.batch / 'manifest.json'
            cls.args = ['collect', '--manifest', str(cls.manifest), '--imports', str(cls.batch),
                        '--min-rounds', '2', '--cold-runs', '0', '--resource-runs', '0', '--threads', '1',
                        '--timeout-seconds', '15', '--task', 'evolve']
            assert collect([*cls.args, '--output', str(out)]) == 0
            cls.run_dir, = out.iterdir()

    def test_batch_import_and_collection(self):
        manifest = json.loads(self.manifest.read_bytes())
        good, bad = manifest['circuits']
        self.assertEqual((good['status'], bad['status']), ('imported', 'import_error'))
        self.assertIn('unsupported operator UnsupportedOperator', bad['error'])
        self.assertFalse((self.batch / 'attempts.jsonl').exists())
        self.assertEqual(len(manifest['import_toolchain']['converter_sha256']), 64)
        data, metadata = load_artifact(self.batch, good)
        self.assertTrue(data['instructions'])
        self.assertEqual(metadata['converter'], good['converter'])
        raw = load_benchmark_run(self.run_dir)
        self.assertEqual(raw['config']['manifest_sha256'], digest(self.manifest.read_bytes()))
        self.assertEqual(len(raw['attempts']), 2 * len(BACKENDS))
        self.assertEqual({row['circuit'] for row in raw['attempts']}, {good['path']})
        self.assertEqual({row['status'] for row in raw['attempts']}, {'ok'})

    def test_training_reader_and_real_run_deduplication(self):
        record, = load_dataset(self.run_dir)['records']
        self.assertEqual(record['metadata']['format'], 'pennylane-mqt-bench-hdf5')
        self.assertEqual(record['path'], 'ghz/2')
        self.assertEqual(record['memory_targets'], dict.fromkeys(BACKENDS, 0))
        self.assertEqual(record['steady_attempt_count'], 8)
        self.assertIsNone(winner(record))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.assertEqual(collect([*self.args, '--output', tmp]), 0)
            second, = Path(tmp).iterdir()
            combined = load_datasets([self.run_dir, second])
        self.assertEqual(len(combined['records']), 1)
        self.assertEqual(combined['snapshot']['removed_duplicate_observations'], 1)


if __name__ == '__main__':
    unittest.main()
