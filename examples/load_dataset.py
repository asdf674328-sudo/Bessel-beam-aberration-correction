"""Read and verify one processed CNN sample from a chosen split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('split', type=Path, help='Path to one datasets/<split> directory')
    args = parser.parse_args()
    folder = args.split
    with (folder / 'manifest.jsonl').open(encoding='utf-8') as handle:
        record = json.loads(next(handle))
    image_path = folder / record['image']
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if digest != record['image_sha256']:
        raise ValueError('image hash mismatch')
    image = np.load(image_path, allow_pickle=False)
    label = np.asarray(record['label_waves_rms'], dtype=np.float64)
    print(record['sample_id'], image.shape, image.dtype, label, record['normalization_scale'])


if __name__ == '__main__':
    main()
