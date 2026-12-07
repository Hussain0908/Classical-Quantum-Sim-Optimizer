"""Group and deduplicate the current run snapshots without fitting a model."""
import copy
import unittest
from unittest.mock import patch

from ml.data import load_datasets
from scripts.benchmark_inputs import NORMALIZATION


def dataset(name, family, digest, count=4):
    entry = dict(path='c.qasm', family=family, normalized_sha256=digest,
                 source_sha256=name, status='imported')
    config = dict(run_id=name, settings={'task': 'auto', 'shots': 1000},
                  normalization=NORMALIZATION, circuits={entry['path']: {}}, references={},
                  measurement_scopes={'steady': 'public call'},
                  provenance=dict(machine='arm', host={'cpu': 'local'}, build={'extension_sha256': 'native'}))
    record = dict(path=entry['path'], source_path=entry['path'], source_run_id=name, family=family,
                  normalized_sha256=digest, task='shots', features={'num_qubits': 2}, metadata=entry,
                  steady_complete=False, steady_attempt_count=count)
    return dict(config=config, snapshot={'warnings': []}, records=[record]), {entry['path']: entry}


def combine(a, b):
    with patch('ml.data.load_run_dataset', side_effect=[a, b]):
        return load_datasets(['a', 'b'])


class MultiRunTests(unittest.TestCase):
    def test_family_aliases_group_related_runs_and_paths_are_namespaced(self):
        a = dataset('a', 'qft', 'one')
        b = dataset('b', 'qftentangled', 'two')
        combined = combine(a, b)
        self.assertEqual(len({r['group'] for r in combined['records']}), 1)
        self.assertEqual({r['path'] for r in combined['records']}, {'a/c.qasm', 'b/c.qasm'})
        self.assertEqual(a[0]['records'][0]['path'], 'c.qasm')

    def test_duplicate_prefers_completeness_then_input_order_not_speed(self):
        a = dataset('a', 'foo', 'same', 5)
        b = dataset('b', 'bar', 'same', 4)
        a[0]['records'][0]['rows'] = {'mps': {'median_seconds': 0.1}}
        b[0]['records'][0]['rows'] = {'mps': {'median_seconds': 1.0}}
        b[0]['records'][0]['steady_complete'] = True
        result = combine(a, b)
        self.assertEqual([r['source_run_id'] for r in result['records']], ['b'])
        self.assertEqual(result['snapshot']['removed_duplicate_observations'], 1)
        a[0]['records'][0]['steady_complete'] = True
        self.assertEqual([r['source_run_id'] for r in combine(a, b)['records']], ['a'])

    def test_unobserved_entries_can_connect_families(self):
        a = dataset('a', 'foo', 'one')
        b = dataset('b', 'bar', 'two')
        a[1]['bridge.qasm'] = dict(path='bridge.qasm', family='foo', normalized_sha256='two')
        self.assertEqual(len({r['group'] for r in combine(a, b)['records']}), 1)

    def test_incompatible_runs_are_rejected(self):
        a = dataset('a', 'foo', 'one')
        b = dataset('b', 'bar', 'two')
        for change in ('settings', 'build', 'host', 'task', 'normalization', 'reference', 'scope', 'run_id'):
            with self.subTest(change=change):
                bad = copy.deepcopy(b)
                config = bad[0]['config']
                if change == 'settings':
                    config['settings']['shots'] = 10
                elif change == 'build':
                    config['provenance']['build']['extension_sha256'] = 'other'
                elif change == 'host':
                    config['provenance']['host']['cpu'] = 'other'
                elif change == 'task':
                    bad[0]['records'][0]['task'] = 'evolve'
                elif change == 'normalization':
                    config['normalization'] = 'other'
                elif change == 'reference':
                    config['references']['c.qasm'] = {}
                elif change == 'scope':
                    config['measurement_scopes']['steady'] = 'other'
                elif change == 'run_id':
                    config['run_id'] = 'a'
                with self.assertRaises(ValueError):
                    combine(a, bad)
