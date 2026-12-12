"""Pinned historical-probe input access for behavior_diagnostics (no VLM or target oracle).

The returned episode contains physical states, observation boundaries and native
first-contact censoring, but never performance_metrics, target labels or candidate rankings.
Source contexts are accepted only through the frozen source-index SHA binding and
exact original source bytes. Unknown source versions remain None.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path

from .native_replay import adapt_native_replay


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_sha(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(label + ': expected lowercase SHA256')
    return value


class VerifiedReader:
    """Read exact bytes, keep an end-of-stage rehash set and source-context cache."""
    def __init__(self, path_map=None):
        self.path_map = dict(path_map or {})
        self.input_hashes = {}
        self._sources = {}

    def resolve(self, path):
        return Path(self.path_map.get(str(path), str(path)))

    def read(self, path, expected_sha256):
        expected = _check_sha(expected_sha256, 'input pin')
        resolved = self.resolve(path)
        blob = resolved.read_bytes()
        actual = hashlib.sha256(blob).hexdigest()
        if actual != expected:
            raise ValueError('input SHA mismatch: ' + str(resolved))
        prior = self.input_hashes.get(str(resolved))
        if prior is not None and prior != actual:
            raise ValueError('input changed since earlier read: ' + str(resolved))
        self.input_hashes[str(resolved)] = actual
        return blob

    def document(self, path, expected_sha256):
        return json.loads(self.read(path, expected_sha256))

    def reverify(self):
        for path, expected in self.input_hashes.items():
            if sha256_file(path) != expected:
                raise ValueError('input changed after read: ' + path)
        return {'passed': True, 'files_rehashed': len(self.input_hashes)}

    def source(self, source_sha, source_index, scene_id, *, verify_source_bytes=True):
        mapping = source_index.get('sources', source_index)
        ref = mapping.get(source_sha)
        if ref is None:
            return None, {'status': 'unresolved_exact_source', 'source_sha256': source_sha}
        _check_sha(ref.get('sha256'), 'source context pin')
        cache_key = (source_sha, ref['sha256'], bool(verify_source_bytes))
        if cache_key not in self._sources:
            context = self.document(ref['path'], ref['sha256'])
            if (context.get('source_sha256') != source_sha
                    or context.get('source_verification') != 'file_hash_verified'
                    or context.get('coordinate_frame') != 'source_world_meters'):
                raise ValueError('source context declaration/binding mismatch')
            if verify_source_bytes:
                self.read(context['source_path'], source_sha)
            context = dict(context)
            context['behavior_diagnostics_source_binding_verified'] = True
            context['behavior_diagnostics_source_context_sha256'] = ref['sha256']
            context['behavior_diagnostics_raw_source_rehashed'] = bool(verify_source_bytes)
            self._sources[cache_key] = context
        context = self._sources[cache_key]
        if context.get('scene_id') != scene_id:
            raise ValueError('source context scene mismatch')
        return copy.deepcopy(context), {
            'status': 'exact_source_verified', 'source_sha256': source_sha,
            'source_context_sha256': ref['sha256'],
            'original_source_bytes_rehashed': bool(verify_source_bytes),
        }


def load_source_index(path, *, expected_sha256, reader=None):
    reader = reader or VerifiedReader()
    index = reader.document(path, expected_sha256)
    if not isinstance(index.get('sources'), dict):
        raise ValueError('invalid source index')
    for key, ref in index['sources'].items():
        _check_sha(key, 'source key')
        _check_sha(ref.get('sha256'), 'source context SHA')
        if not isinstance(ref.get('path'), str):
            raise ValueError('source path missing')
    return index


def load_inventory(path, *, expected_sha256, reader=None):
    reader = reader or VerifiedReader()
    inventory = reader.document(path, expected_sha256)
    rows = inventory.get('records')
    if not isinstance(rows, list) or len(rows) != inventory.get('record_count', len(rows)):
        raise ValueError('invalid record inventory')
    seen = set()
    for row in rows:
        key = (row.get('case_id'), row.get('scene_id'))
        if not all(isinstance(x, str) and x for x in key) or key in seen:
            raise ValueError('inventory duplicate or missing identity')
        seen.add(key)
        for name in ('record_sha256', 'replay_sha256', 'source_sha256'):
            _check_sha(row.get(name), name)
    return rows


def load_pair(row, source_index=None, *, reader=None, verify_source_bytes=True, include_warmup=False):
    """Return (numeric_episode, exact_source_context_or_None, input_receipt).

    row is the frozen old20 candidate-preparation inventory row. Reusing its
    physical inputs does not reuse its VLM candidates or semantic decisions.
    A caller may use VerifiedReader(path_map=...) for copied development fixtures.
    """
    reader = reader or VerifiedReader()
    case, scene = row['case_id'], row['scene_id']
    record_path, record_sha = row['record_path'], row['record_sha256']
    replay_path, replay_sha = row['replay_path'], row['replay_sha256']
    outer = reader.document(record_path, record_sha)
    if outer.get('status') != 'completed':
        raise ValueError('outer record not completed')
    record = outer.get('record')
    if not isinstance(record, dict):
        raise ValueError('missing embedded outer record')
    declared = record.get('details', {}).get('source_scene_sha256')
    if declared != row['source_sha256']:
        raise ValueError('inventory/record source SHA mismatch')
    blob = reader.read(replay_path, replay_sha)
    # decompress consumes all gzip members, checks footer size and CRC to EOF.
    saved = json.loads(gzip.decompress(blob))
    episode = adapt_native_replay(saved, replay_sha256=replay_sha,
                                  expected_case=case, expected_scene=scene,
                                  outer_record=record, include_warmup=include_warmup)
    if episode['declared_source_sha256'] != declared:
        raise ValueError('episode source mismatch')
    context, source_receipt = (None, {'status': 'source_index_not_supplied'})
    if source_index is not None:
        context, source_receipt = reader.source(declared, source_index, scene,
                                               verify_source_bytes=verify_source_bytes)
    receipt = {
        'schema': 'behavior_diagnostics.pair_input_receipt.v1', 'case_id': case, 'scene_id': scene,
        'record_sha256': record_sha, 'replay_sha256': replay_sha,
        'source_sha256': declared, 'gzip_crc_passed': True,
        'embedded_outer_record_equal': True, 'identity_and_clock_passed': True,
        'source_binding': source_receipt, 'clock': episode['clock'],
        'observation_start_s': episode['observation_start_s'],
        'observation_end_s': episode['observation_end_s'],
        'first_collision_time_s': episode['first_collision_time_s'],
        'scope': 'historical old20 probe only; no target CSV/replay or VLM context accessed',
    }
    # Defensive boundary: feature code cannot access the original outcome vector.
    if 'performance_metrics' in episode or 'record' in episode:
        raise ValueError('physical episode leaked outcome record')
    return episode, context, receipt
