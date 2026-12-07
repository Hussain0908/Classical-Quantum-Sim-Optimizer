"""QASM discovery and the shared benchmark import manifest contract."""

import hashlib
import json
from pathlib import Path
import re
import uuid

from ml.circuit import digest, has_measurements
from scripts.benchmark_qasm3 import MAX_SOURCE_BYTES, load_qasm3


_LEADING_COMMENT = re.compile(rb'\s*(?://[^\r\n]*(?:\r\n|\r|\n)|/\*.*?\*/)', re.S)
_VERSION = re.compile(rb'\s*OPENQASM\s+([0-9]+)(?=[.\s;/]|$)')
NORMALIZATION = 'common-one-two-qubit-v1'
_SHA256 = re.compile(r'[0-9a-f]{64}')


def manifest_entries(manifest):
    """Index the common QASM/HDF5 manifest; failures need no artifacts."""
    if not isinstance(manifest, dict) or manifest.get('normalization') != NORMALIZATION:
        raise ValueError('Unsupported circuit manifest normalization')
    for key in ('repository', 'revision'):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError(f'Manifest {key} must be a nonempty string')
    if not isinstance(manifest.get('circuits'), list):
        raise ValueError('Manifest circuits must be a list')
    entries = {}
    for entry in manifest['circuits']:
        path = entry.get('path') if isinstance(entry, dict) else None
        if not isinstance(path, str) or not path or path in entries:
            raise ValueError(f'Manifest has an invalid or duplicate circuit path: {path!r}')
        if entry.get('status') not in ('imported', 'import_error', 'import_timeout'):
            raise ValueError(f'{path}: invalid manifest import status')
        if entry.get('duplicate_of') is not None and (not isinstance(entry['duplicate_of'], str)
                                                       or not entry['duplicate_of']):
            raise ValueError(f'{path}: invalid duplicate_of reference')
        for key in ('family', 'artifact') if entry['status'] == 'imported' else ('family',):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError(f'{path}: missing manifest {key}')
        for key in ('source_sha256', 'normalized_sha256'):
            value = entry.get(key)
            if (value is not None or entry['status'] == 'imported') and (
                    not isinstance(value, str) or not _SHA256.fullmatch(value)):
                raise ValueError(f'{path}: invalid manifest {key}')
        entries[path] = entry
    return entries


def write_manifest(path, repository, revision, entries, **provenance):
    manifest = dict(repository=repository, revision=revision, normalization=NORMALIZATION,
                    circuits=entries, **provenance)
    manifest_entries(manifest)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


def is_qasm3(path):
    """Recognize version 3 in .qasm files without disturbing QASM 2 parsing."""
    def major_version(prefix):
        offset = 3 if prefix.startswith(b'\xef\xbb\xbf') else 0
        while (match := _LEADING_COMMENT.match(prefix, offset)) is not None:
            offset = match.end()
        match = _VERSION.match(prefix, offset)
        return match[1] if match else None

    with path.open('rb') as stream:
        prefix = stream.read(4096)
        version = major_version(prefix)
        if version is None and len(prefix) == 4096:
            # A long leading comment may hide the declaration. Keep the probe bounded.
            version = major_version(prefix + stream.read(MAX_SOURCE_BYTES - len(prefix)))
    return version == b'3'


def source_digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(64 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def prepare_circuits(source, output):
    """Normalize OpenQASM 2 and the supported OpenQASM 3 subset."""
    from dqsim import load_qasm

    source = source.resolve()
    if not source.is_dir():
        raise ValueError('--circuits must be a directory of .qasm or .qasm3 files')
    paths = sorted(path for path in source.rglob('*')
                   if path.suffix in ('.qasm', '.qasm3') and path.is_file())
    if not paths:
        raise ValueError('No .qasm or .qasm3 files found under --circuits')
    support = source.parent / 'non_circuit_data' / 'circuit_data'
    include_paths = (source, *sorted({path.parent for path in support.rglob('*.inc')}))
    imports = output / ('imports-' + uuid.uuid4().hex[:12])
    imports.mkdir(parents=True, exist_ok=False)
    entries = []
    for path in paths:
        relative = path.relative_to(source)
        family_dir = (relative.parent.parent if relative.parent.name.lower() in ('qasm', 'qasm3')
                      else relative.parent)
        name = family_dir.name if family_dir != Path('.') else path.stem
        family = re.sub(r'(?:_n?\d+)$', '', name.removesuffix('_transpiled')) or name
        qasm3 = path.suffix == '.qasm3'
        entry = dict(path=relative.as_posix(), family=family, format='openqasm3' if qasm3 else 'openqasm2')
        try:
            if not qasm3 and is_qasm3(path):
                qasm3 = True
                entry['format'] = 'openqasm3'
            circuit = load_qasm3(path) if qasm3 else load_qasm(path, include_path=include_paths)
        except (ValueError, OSError) as exc:
            entry.update(status='import_error', error=str(exc), source_sha256=None)
            try:
                entry['source_sha256'] = source_digest(path)
            except OSError:
                pass  # Keep the import diagnostic even when the source cannot be read.
        else:
            # Distinct namespaces prevent collisions while preserving existing .qasm paths.
            namespace = 'circuits-qasm3' if relative.suffix == '.qasm3' else 'circuits'
            artifact = Path(namespace) / relative.with_suffix('.json')
            target = imports / artifact
            target.parent.mkdir(parents=True, exist_ok=True)
            circuit.metadata['source'] = entry['path']
            normalized = circuit.model_dump_json()
            metadata = json.dumps(circuit.metadata, separators=(',', ':'), allow_nan=False)
            target.write_text(f'{{"circuit":{normalized},"metadata":{metadata}}}\n', encoding='utf-8')
            entry.update(status='imported', artifact=artifact.as_posix(),
                         source_sha256=circuit.metadata['source_sha256'], parser=circuit.metadata['parser'],
                         normalized_sha256=digest(normalized.encode()), num_qubits=circuit.num_qubits,
                         num_cbits=circuit.num_cbits, has_measurements=has_measurements(circuit.data))
            entry.update({key: circuit.metadata[key] for key in ('parser_mode', 'converter')
                          if key in circuit.metadata})
        entries.append(entry)
    fingerprint = digest(json.dumps([(e['path'], e['source_sha256'], e.get('normalized_sha256'))
                                     for e in entries], sort_keys=True).encode())
    manifest = imports / 'manifest.json'
    write_manifest(manifest, 'local-openqasm', fingerprint, entries)
    count = sum(e['status'] == 'imported' for e in entries)
    print(f'Imported {count}/{len(entries)} circuits; import details: {manifest}', flush=True)
    return manifest, imports
