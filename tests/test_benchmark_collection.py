"""Benchmark integration checks using tiny circuits and real journals."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from scripts import collect_benchmark_data as collector
from scripts.benchmark_data import BACKENDS, attempt_key, load_benchmark_run, read_attempts
from scripts.benchmark_rounds import backend_order
from scripts.benchmark_stats import compare, stopping_reason
from ml.data import load_dataset


BELL = '''OPENQASM 2.0;
include "qelib1.inc";
include "pair.inc";
qreg q[2]; creg c[2];
pair q[0],q[1];
measure q -> c;
'''
EVOLVE = '''OPENQASM 2.0;
include "qelib1.inc";
qreg q[1]; h q[0]; t q[0];
'''
FEEDBACK_QASM2 = '''OPENQASM 2.0;
include "qelib1.inc";
qreg control[1]; qreg targets[2];
creg ready[1]; creg result[2];
rx(pi) control[0];
measure control[0] -> ready[0];
if (ready==1) x targets[1];
measure targets -> result;
'''
FEEDBACK_QASM3 = '''OPENQASM 3.0;
include "stdgates.inc";
gate flip(turn) wire { rx(turn) wire; }
qubit control; qubit[2] dqsim_q_0;
bit ready; bit[2] dqsim_c_0;
let corrections = dqsim_q_0[1:1];
flip(pi) control;
ready = measure control;
if (ready == 1) { x corrections[0]; } else {}
dqsim_c_0 = measure dqsim_q_0;
'''


def run_cli(*args):
    with redirect_stdout(io.StringIO()) as output:
        if collector.main(list(map(str, args))) != 0:
            raise AssertionError(f'Benchmark command failed: {args!r}')
    return output.getvalue()


class BenchmarkCollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = root = Path(tmp.name)
        source = root / 'circuit_data'
        (source / 'bell/qasm').mkdir(parents=True)
        cls.bell = 'bell/qasm/bell.qasm'
        cls.evolve = 'nonclifford.qasm'
        (source / cls.bell).write_text(BELL)
        (source / cls.evolve).write_text(EVOLVE)
        (source / 'broken.qasm').write_text('OPENQASM 2.0; include "missing.inc";')
        support = root / 'non_circuit_data' / 'circuit_data' / 'library'
        support.mkdir(parents=True)
        (support / 'pair.inc').write_text('gate pair a,b { h a; cx a,b; }')
        reference = root / 'reference.json'
        reference.write_text(json.dumps({cls.bell: dict(task='shots', probabilities={'00': .5, '11': .5},
                                                       max_total_variation=.2)}))
        destination = root / 'runs'
        run_cli('collect', '--circuits', source, '--output', destination, '--reference', reference,
                '--min-rounds', '2', '--shots', '512', '--threads', '1', '--timeout-seconds', '30')
        cls.run_dir, = destination.iterdir()
        cls.journal = cls.run_dir / 'attempts.jsonl'
        snapshot = load_benchmark_run(cls.run_dir)
        cls.config = snapshot['config']
        cls.rows = snapshot['attempts']
        cls.report_bytes = (cls.run_dir / 'report.json').read_bytes()

    def test_native_import_artifacts(self):
        manifest = json.loads((self.run_dir / 'manifest.json').read_text())
        entries = {entry['path']: entry for entry in manifest['circuits']}
        bad = entries['broken.qasm']
        self.assertEqual(bad['status'], 'import_error')
        self.assertIn('Include not found: missing.inc', bad['error'])
        self.assertEqual(len(bad['source_sha256']), 64)
        for path, task in ((self.bell, 'shots'), (self.evolve, 'evolve')):
            with self.subTest(path=path):
                entry = entries[path]
                self.assertEqual(entry['status'], 'imported')
                data, metadata = collector.load_artifact(Path(self.config['imports']), entry)
                self.assertEqual(metadata['source'], path)
                self.assertEqual(self.config['circuits'][path]['task'], task)
                self.assertEqual(bool(metadata['includes']), path == self.bell)
                self.assertTrue(data['instructions'])

    def test_markerless_writer_and_compatible_versioned_snapshot(self):
        self.assertNotIn('schema_version', self.config)
        self.assertTrue(all('schema_version' not in row for row in self.rows))
        self.assertNotIn('schema_version', json.loads(self.report_bytes))
        run = self.root / 'versioned-snapshot'
        shutil.copytree(self.run_dir, run)
        config = run / 'run.json'
        journal = run / 'attempts.jsonl'
        config.write_text(json.dumps(dict(self.config, schema_version=2)))
        journal.write_text(''.join(json.dumps(dict(row, schema_version=2)) + '\n' for row in self.rows))
        before = config.read_bytes(), journal.read_bytes()
        snapshot = load_benchmark_run(run)
        self.assertEqual([dict(row, schema_version=2) for row in self.rows], snapshot['attempts'])
        self.assertEqual(json.loads(run_cli('report', run)), json.loads(self.report_bytes))
        self.assertEqual((config.read_bytes(), journal.read_bytes()), before)

    def test_config_without_paired_attempt_contract_is_rejected(self):
        run = self.root / 'not-a-benchmark-run'
        run.mkdir()
        (run / 'run.json').write_text(json.dumps({'run_id': 'other', 'settings': {}}))
        with self.assertRaisesRegex(ValueError, 'Invalid benchmark run'):
            load_benchmark_run(run)

    def test_report_rejects_modified_frozen_manifest(self):
        run = self.root / 'changed-manifest'
        shutil.copytree(self.run_dir, run)
        with (run / 'manifest.json').open('a') as stream:
            stream.write('\n')
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            run_cli('report', run)
        self.assertIn('Frozen manifest.json hash mismatch', error.getvalue())

    def test_trainer_reads_raw_real_attempts_not_report(self):
        from ml.train_selector import prepare_records

        run = self.root / 'training-snapshot'
        shutil.copytree(self.run_dir, run, ignore=shutil.ignore_patterns('report.json', '.collector.lock'))
        raw = self.journal.read_bytes()
        (run / 'attempts.jsonl').write_bytes(raw + b'{"unfinished":')
        dataset = load_dataset(run)
        snapshot = dataset['snapshot']
        self.assertEqual(snapshot['completed_prefix_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(snapshot['ignored_tail_bytes'], len(b'{"unfinished":'))
        self.assertEqual(snapshot['completed_rows'], len(self.rows))
        records = prepare_records(dataset['records'], dataset['config'])
        self.assertEqual({r['path'] for r in records}, {self.bell, self.evolve})
        report = json.loads(self.report_bytes)
        for record in records:
            self.assertEqual(record['comparison'], report['circuits'][record['path']]['comparison'])
            self.assertTrue(record['steady_complete'])
            self.assertEqual(record['memory_targets']['mps'], 0)
        self.assertEqual((run / 'attempts.jsonl').read_bytes(), raw + b'{"unfinished":')

    def test_trainer_rejects_altered_attempt_and_manifest(self):
        run = self.root / 'tampered-snapshot'
        shutil.copytree(self.run_dir, run)
        first, *rest = self.journal.read_text().splitlines(keepends=True)
        row = json.loads(first)
        row['normalized_sha256'] = '0' * 64
        (run / 'attempts.jsonl').write_text(json.dumps(row) + '\n' + ''.join(rest))
        with self.assertRaisesRegex(ValueError, 'Attempt conflicts with frozen'):
            load_dataset(run)
        with (run / 'manifest.json').open('a') as manifest:
            manifest.write('\n')
        with self.assertRaisesRegex(ValueError, 'Frozen manifest.json hash mismatch'):
            load_dataset(run)

    def test_trainer_rejects_altered_artifact(self):
        run = self.root / 'tampered-artifact'
        shutil.copytree(self.run_dir, run)
        config = json.loads((run / 'run.json').read_text())
        config['imports'] = str(run / Path(config['imports']).name)
        (run / 'run.json').write_text(json.dumps(config))
        artifact = Path(config['imports']) / config['circuits'][self.bell]['entry']['artifact']
        payload = json.loads(artifact.read_text())
        payload['circuit']['instructions'].pop()
        artifact.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'Normalized artifact hash does not match'):
            load_dataset(run)

    def test_real_attempts_have_frozen_schedule(self):
        unique = {attempt_key(row) for row in self.rows}
        self.assertEqual(len(self.rows), 2 * len(BACKENDS) * (2 + 1 + 1))
        self.assertEqual(len(unique), len(self.rows))
        self.assertEqual(Counter(row['status'] for row in self.rows), {'ok': 28, 'ineligible': 4})
        for row in self.rows:
            order = backend_order(self.config['settings']['seed'], row['circuit'], row['phase'], row['round'])
            self.assertEqual(order[row['order'] - 1], row['backend'])
            self.assertGreater(row['worker_wall_seconds'], 0)
            if row['status'] == 'ineligible':
                self.assertEqual((row['circuit'], row['backend']), (self.evolve, 'stabilizer'))

    def test_real_worker_measurement_scopes(self):
        for row in self.rows:
            if row['status'] != 'ok':
                continue
            with self.subTest(key=attempt_key(row)):
                self.assertGreater(row['call_seconds'], 0)
                phase = row['phase']
                self.assertEqual(len(row['warmup_seconds']), 0 if phase == 'cold' else 1)
                self.assertEqual('first_call_seconds' in row, phase == 'cold')
                self.assertEqual('peak_rss_bytes' in row, phase == 'resource')
                if phase == 'cold':
                    self.assertEqual(row['first_call_seconds'], row['call_seconds'])
                    self.assertAlmostEqual(row['startup_seconds'] + row['setup_seconds'],
                                           row['pre_first_call_seconds'])
                if phase == 'resource':
                    self.assertGreater(row['cpu_seconds'], 0)
                    if sys.platform == 'darwin' or sys.platform.startswith('linux'):
                        self.assertGreater(row['peak_rss_bytes'], 0)

    def test_real_worker_accuracy_reference(self):
        for row in self.rows:
            if row['status'] != 'ok':
                continue
            with self.subTest(key=attempt_key(row)):
                verified = row['circuit'] == self.bell and row['phase'] == 'steady'
                correctness = row['correctness']
                self.assertEqual(correctness['numerical_accuracy_verified'], verified)
                if verified:
                    self.assertLessEqual(correctness['total_variation_interval'][1], correctness['tolerance'])
                else:
                    self.assertEqual(correctness['check'], 'shape_only')

    def test_report_rebuild_and_conservative_comparison(self):
        raw_journal = self.journal.read_bytes()
        report = json.loads(run_cli('report', self.run_dir))
        self.assertEqual(report, json.loads(self.report_bytes))
        self.assertEqual((self.run_dir / 'report.json').read_bytes(), self.report_bytes)
        self.assertEqual(self.journal.read_bytes(), raw_journal)
        for path, circuit in report['circuits'].items():
            comparison = circuit['comparison']
            self.assertTrue(circuit['collection_complete'])
            self.assertEqual(circuit['stopping_reason'], 'fixed_rounds_complete')
            self.assertEqual(comparison['reason'], 'insufficient_evidence')
            self.assertEqual(comparison['label'], 'uncertain')
            self.assertEqual(comparison['excluded_backends'],
                             {'stabilizer': 'ineligible'} if path == self.evolve else {})
            self.assertIsNone(comparison['pairwise'][0]['log_runtime_ratio']['confidence_interval'])

    def test_adaptive_policy_can_continue_from_real_rounds(self):
        rounds = [[row for row in self.rows if (row['circuit'], row['phase'], row['round']) ==
                   (self.bell, 'steady', number)] for number in (1, 2)]
        policy = dict(self.config['settings']['repetition'], min_rounds=2, max_rounds=3)
        summary = compare(rounds, policy)
        self.assertEqual(summary['rounds'], 2)
        self.assertIsNone(stopping_reason(summary, policy))

    def test_resume_preserves_durable_records_and_repairs_tail(self):
        run = self.root / 'resume-copy'
        shutil.copytree(self.run_dir, run)
        journal = run / self.journal.name
        lines = journal.read_bytes().splitlines(keepends=True)
        index = max(i for i, row in enumerate(self.rows) if row['phase'] == 'steady')
        prefix = b''.join(lines[:index])
        fragment = lines[index][:20]
        journal.write_bytes(prefix + fragment)
        partial = json.loads(run_cli('report', run))
        self.assertEqual(partial['ignored_tail_bytes'], len(fragment))
        self.assertEqual(partial['circuits'][self.evolve]['comparison']['reason'], 'partial_round')
        self.assertEqual(journal.read_bytes(), prefix + fragment)
        run_cli('resume', run)
        repaired = journal.read_bytes()
        self.assertTrue(repaired.startswith(prefix))
        self.assertEqual(next(run.glob('interrupted-attempt-*.raw')).read_bytes(), fragment)
        rows, tail = read_attempts(journal, self.config)
        self.assertFalse(tail)
        self.assertEqual(set(rows), {attempt_key(row) for row in self.rows})
        self.assertEqual(json.loads((run / 'report.json').read_bytes()), json.loads(run_cli('report', run)))
        run_cli('resume', run)
        self.assertEqual(journal.read_bytes(), repaired)

    def test_journal_rejects_duplicate_durable_record(self):
        path = self.root / 'duplicate.jsonl'
        with self.journal.open('rb') as stream:
            line = stream.readline()
        path.write_bytes(line + line)
        with self.assertRaisesRegex(ValueError, r'duplicate\.jsonl:2: Duplicate attempt key'):
            read_attempts(path, self.config)


class BenchmarkFailureIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / 'circuits'
        source.mkdir()
        # This forces the dense-state lower bound above 1 MiB without using a large circuit.
        (source / 'wide.qasm').write_text('OPENQASM 2.0; include "qelib1.inc"; qreg q[17]; h q[0];')
        dest = root / 'runs'
        run_cli('collect', '--circuits', source, '--output', dest, '--task', 'evolve',
                '--min-rounds', '2', '--cold-runs', '0', '--resource-runs', '0',
                '--max-memory-mb', '1', '--threads', '1', '--timeout-seconds', '0.000001')
        cls.run_dir, = dest.iterdir()

    def test_worker_timeout_and_resource_preflight_stay_distinct(self):
        attempts = load_benchmark_run(self.run_dir)['attempts']
        self.assertEqual(Counter(row['status'] for row in attempts), {'resource_exceeded': 2, 'timeout': 6})
        self.assertTrue(all('call_seconds' not in row for row in attempts))

    def test_labels_keep_timeout_and_memory_preflight_distinct(self):
        record, = load_dataset(self.run_dir)['records']
        self.assertIsNone(record['comparison']['winner'])
        self.assertEqual(record['comparison']['reason'], 'unresolved_backend_outcomes')
        self.assertEqual(record['memory_targets'], dict(statevector=1, mps=None, pblock=None, stabilizer=None))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ('qiskit_qasm3_import', 'openqasm3', 'antlr4')),
                     'Install dqsim[qasm3] for OpenQASM 3 tests')
class MixedQASMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / 'circuit_data'
        source.mkdir()
        (source / 'feedback.qasm').write_text(FEEDBACK_QASM2)
        (source / 'feedback.qasm3').write_text(FEEDBACK_QASM3)
        (source / 'z_declared3.qasm').write_text('/*' + ' ' * 4200 + '*/\n' + FEEDBACK_QASM3)
        (source / 'ignored.py').write_text('# Not a supported input.\n')
        (source / 'ignored.qs').write_text('// Not a supported input.\n')
        cls.rejections = {
            'foreign_include.qasm3': ('include "stdgates.qasm"; qubit q;', "include 'stdgates.qasm' is not supported"),
            'loop.qasm3': ('qubit q; for int i in [0:1] { reset q; }', 'ForInLoop is not supported'),
            'else_branch.qasm3': ('qubit q; bit c; if (c) { reset q; } else { barrier q; }',
                                  'else branches are not supported'),
            'physical.qasm3': ('reset $0;', 'physical qubit addresses are not supported'),
            'malformed.qasm3': ('qubit[ q;', 'OpenQASM 3 parse error'),
            'alias_out_of_range.qasm3': ('qubit[2] q; let bad = q[0:2];', 'literal ascending slice'),
            'alias_strided.qasm3': ('qubit[3] q; let bad = q[0:2:2];', 'literal ascending slice'),
            'alias_classical.qasm3': ('bit[2] c; let bad = c;', 'previously declared qubit array'),
            'alias_chained.qasm3': ('qubit[2] q; let first = q; let bad = first;',
                                    'previously declared qubit array'),
            'invalid_bit_condition.qasm3': ('qubit q; bit c; if (c == 2) { reset q; }', 'conversion error'),
        }
        for name, (body, _) in cls.rejections.items():
            (source / name).write_text('OPENQASM 3.0;\n' + body)
        (source / 'unversioned.qasm3').write_text('qubit[1] q;')
        reference = root / 'reference.json'
        reference.write_text(json.dumps({name: dict(task='shots', probabilities={'101': 1.0},
                                                   max_total_variation=.15)
                                         for name in ('feedback.qasm', 'feedback.qasm3')}))
        destination = root / 'runs'
        imported = root / 'prepared'
        run_cli('import', '--circuits', source, '--output', imported)
        bundle, = imported.iterdir()
        assert not (bundle / 'attempts.jsonl').exists()
        run_cli('collect', '--manifest', bundle / 'manifest.json', '--imports', bundle,
                 '--output', destination, '--reference', reference,
                 '--min-rounds', '2', '--cold-runs', '0', '--resource-runs', '0', '--threads', '1',
                 '--timeout-seconds', '30', '--shots', '256', '--limit', '2', '--require-reference')
        run_dir, = destination.iterdir()
        cls.run_dir = run_dir
        manifest = json.loads((run_dir / 'manifest.json').read_text())
        cls.entries = {entry['path']: entry for entry in manifest['circuits']}
        cls.snapshot = load_benchmark_run(run_dir)

    def test_same_stem_imports_keep_distinct_verified_artifacts(self):
        imports = Path(self.snapshot['config']['imports'])
        qasm2, qasm3 = (self.entries[f'feedback.{extension}'] for extension in ('qasm', 'qasm3'))
        declared3 = self.entries['z_declared3.qasm']
        self.assertEqual([entry['status'] for entry in (qasm2, qasm3, declared3)], ['imported'] * 3)
        self.assertEqual((qasm2['format'], qasm3['format'], declared3['format']),
                         ('openqasm2', 'openqasm3', 'openqasm3'))
        self.assertEqual(len({entry['artifact'] for entry in (qasm2, qasm3, declared3)}), 3)
        self.assertNotEqual(qasm3['source_sha256'], declared3['source_sha256'])
        self.assertEqual(qasm3['normalized_sha256'], declared3['normalized_sha256'])
        data2, _ = collector.load_artifact(imports, qasm2)
        data3, metadata = collector.load_artifact(imports, qasm3)
        self.assertEqual(data2['instructions'], data3['instructions'])
        self.assertIn('dqsim_q_0_', data3['qregs'])
        self.assertIn('dqsim_c_0_', data3['cregs'])
        self.assertNotIn('corrections', data3['qregs'])
        self.assertEqual(metadata['qasm_version'], '3.0')
        self.assertTrue(metadata['parser'].startswith('openqasm3/'))
        self.assertEqual(metadata['parser_mode'], 'statement-sll')
        self.assertEqual(metadata['includes'][0], {'name': 'stdgates.inc', 'provider': metadata['converter']})

    def test_mixed_formats_agree_with_reference_in_real_workers(self):
        rows = self.snapshot['attempts']
        self.assertEqual(len(rows), 2 * 2 * len(BACKENDS))
        self.assertEqual({row['circuit'] for row in rows}, {'feedback.qasm', 'feedback.qasm3'})
        for row in rows:
            with self.subTest(key=attempt_key(row)):
                self.assertEqual(row['status'], 'ok', row)
                self.assertTrue(row['correctness']['numerical_accuracy_verified'])
                self.assertEqual(row['correctness']['observed_total_variation'], 0.0)

    def test_mixed_formats_load_for_label_derivation(self):
        dataset = load_dataset(self.run_dir)
        self.assertEqual({r['metadata']['format'] for r in dataset['records']}, {'openqasm2', 'openqasm3'})
        self.assertEqual(dataset['snapshot']['expected_circuits'], 2)

    def test_unsupported_inputs_do_not_enter_the_worker_schedule(self):
        self.assertNotIn('ignored.py', self.entries)
        self.assertNotIn('ignored.qs', self.entries)
        reasons = {path: reason for path, (_, reason) in self.rejections.items()}
        reasons['unversioned.qasm3'] = 'Expected an OPENQASM 3 version declaration'
        for path, reason in reasons.items():
            with self.subTest(path=path):
                self.assertEqual(self.entries[path]['status'], 'import_error')
                self.assertEqual(self.entries[path]['format'], 'openqasm3')
                self.assertIn(reason, self.entries[path]['error'])
                self.assertNotIn(path, self.snapshot['config']['circuits'])

    def test_statement_parser_matches_reference_on_supported_input(self):
        import openqasm3
        from scripts.benchmark_qasm3 import parse_statements

        text = '''// Timing and comment delimiters are not statements: } ;
        OPENQASM 3; include "stdgates.inc";
        qubit[3] wires; bit[2] results;
        let whole = wires;
        let slice = wires[1:2];
        gate custom(a) w { ry((-a + pi) / 2) w; }
        barrier whole;
        custom(pi / 3) slice[1];
        results = measure slice;
        if (results[0] == 0) { reset slice[0]; } else {}
        '''
        self.assertEqual(parse_statements(text), openqasm3.parse(text))

    def test_parser_keeps_line_numbers_after_discarding_consumed_tokens(self):
        from dqsim import QASMImportError
        from scripts.benchmark_qasm3 import TOKEN_WINDOW, load_qasm3

        header = 'OPENQASM 3; include "stdgates.inc"; qubit[1] wire;\n'
        # Cross the token window boundary with inline comments in the input.
        repetitions = TOKEN_WINDOW // 4
        gates = 'x wire[0]; /* ignored ; } */\n' * repetitions
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'window.qasm3'
            path.write_text(header + gates)
            stages = []
            result = load_qasm3(path, on_stage=stages.append)
            self.assertEqual(result.data['instructions'], [dict(kind='x', qubit=0)] * repetitions)
            self.assertEqual(stages, ['dependency_setup', 'read', 'parse', 'validate', 'convert',
                                      'normalize_registers', 'lower', 'provenance', 'complete'])
            path.write_text(header + gates + 'let bad = wire[0:1];\n')
            with self.assertRaisesRegex(QASMImportError, f'at line {repetitions + 2}: only top-level aliases'):
                load_qasm3(path)


if __name__ == '__main__':
    unittest.main()
