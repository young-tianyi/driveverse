"""Portable paths for the benchmark index and separately distributed data."""

import hashlib
import json
from pathlib import Path
import re

from closed_loop.runtime.config import ROOT


def final90_cases():
    index = json.loads((ROOT / 'assets/benchmark/final90_index.json').read_text(encoding='utf-8'))
    return index['cases']


def case_path(root, case_id, *, reference=False):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', case_id or ''):
        raise ValueError('case ID must contain only letters, digits, dashes and underscores')
    if reference:
        return root / 'references' / case_id / 'reference.json'
    return root / 'cases' / case_id / 'case.json'


def _manifest(path, schema, case_id):
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get('schema_version') != schema or data.get('case_id') != case_id:
        raise ValueError(f'{schema} manifest or case ID does not match: {path}')
    return data


def _checked_artifact(directory, name, expected, role):
    relative = Path(name)
    path = (directory / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(directory.resolve()):
        raise ValueError(f'{role} must be inside its own manifest directory')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f'{role} checksum does not match: {path}')
    return payload


def read_reference(root, case_id):
    path = case_path(root, case_id, reference=True)
    manifest = _manifest(path, 'driveverse.reference.v1', case_id)
    payload = _checked_artifact(path.parent, manifest['episode'], manifest.get('episode_sha256'), 'reference episode')
    return json.loads(payload), manifest


def read_design(root, case_id):
    path = case_path(root, case_id).parent / 'design/design.json'
    manifest = _manifest(path, 'driveverse.case-design.v1', case_id)
    initial = manifest['initial_plan']
    payload = _checked_artifact(path.parent, initial['path'], initial.get('sha256'), 'initial design')
    return json.loads(payload), manifest
