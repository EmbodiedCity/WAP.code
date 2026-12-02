"""Shared IO and explicit upstream binding for the experimental 4B FlashAR lane."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys

WORKFLOW = Path(__file__).resolve().parent
REPO = WORKFLOW.parents[1]
SOURCE = Path(os.environ.get('U0_INFERENCE_SOURCE', REPO / 'upstream_xiaomi_u0/inference'))
sys.path.insert(0, str(SOURCE))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def verify_source():
    binding = json.loads((WORKFLOW / 'source_binding.json').read_text())
    for relative, expected in binding['files'].items():
        if sha256(SOURCE / relative) != expected:
            raise ValueError(f'Inference source changed: {relative}')
    return {'source': str(SOURCE), 'binding_sha256': sha256(WORKFLOW / 'source_binding.json')}


COMPANIONS = ['configuration_unis.py', 'tokenization_unis.py', 'tokenizer_config.json',
              'unis.tiktoken', 'unis_vision_tokens.txt', 'generation_config.json']
