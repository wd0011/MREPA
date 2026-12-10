"""Shared GEOM source identity and GeoLDM-compatible one-conformer splits."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


DEFAULT_GEOM_DATA_FILE = './data/geom/geom_drugs_1.npy'


class GeomSource:
    """Worker-reopenable memory map; pickling carries offsets, never coordinates."""
    def __init__(self, path, offsets):
        self.path = str(Path(path).resolve())
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self._rows = None

    def __len__(self):
        return len(self.offsets) - 1

    @property
    def sizes(self):
        return np.diff(self.offsets)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self._rows is None:
            self._rows = np.load(self.path, mmap_mode='r', allow_pickle=False)
        return self._rows[self.offsets[index]:self.offsets[index + 1], 1:]

    def __getstate__(self):
        return {'path': self.path, 'offsets': self.offsets, '_rows': None}


def resolve_geom_data_file(args):
    return (getattr(args, 'geom_data_file', None)
            or getattr(args, 'repa_geom_data_file', None)
            or DEFAULT_GEOM_DATA_FILE)


def load_geom_source(conformation_file, val_proportion=.1, test_proportion=.1,
                     filter_size=None):
    """Return source-ordered geometries and split IDs (positions in that source).

    GeoLDM assigns the first floor(N*val) permuted IDs to validation, the
    next floor(N*test) to test, and the remainder to train. Validate the full
    permutation before optional filtering; never truncate an unrelated one.
    """
    if not (0 <= val_proportion < 1 and 0 <= test_proportion < 1
            and val_proportion + test_proportion < 1):
        raise ValueError('GEOM split fractions must be nonnegative and sum to less than 1.')
    path = Path(conformation_file)
    rows = np.load(path, mmap_mode='r', allow_pickle=False)
    if rows.ndim != 2 or rows.shape[1] != 5 or not len(rows):
        raise ValueError('Expected nonempty GEOM rows [source_id, Z, x, y, z].')
    ids = rows[:, 0]
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    block_ids = ids[np.r_[0, boundaries]]
    if not np.all(np.isfinite(block_ids)) or len(np.unique(block_ids)) != len(block_ids):
        raise ValueError('GEOM source IDs must identify contiguous, unique conformer blocks.')
    molecules = GeomSource(path, np.r_[0, boundaries, len(rows)])
    n = len(molecules)
    permutation = np.load(path.parent / 'geom_permutation.npy', allow_pickle=False)
    if (permutation.ndim != 1 or not np.issubdtype(permutation.dtype, np.integer)
            or len(permutation) != n
            or not np.array_equal(np.sort(permutation), np.arange(n))):
        raise ValueError(
            f'geom_permutation.npy must be a complete integer permutation of 0..{n - 1}. '
            'Use the permutation paired with this source file; no truncation is allowed.'
        )
    if filter_size is not None:
        sizes = molecules.sizes
        permutation = permutation[sizes[permutation] <= filter_size]
    if not len(permutation):
        raise ValueError('No GEOM molecules remain after filtering.')
    val_end = int(len(permutation) * val_proportion)
    test_end = val_end + int(len(permutation) * test_proportion)
    return molecules, {
        'train': permutation[test_end:].tolist(),
        'val': permutation[:val_end].tolist(),
        'test': permutation[val_end:test_end].tolist(),
    }


@lru_cache(maxsize=16)
def _sha256(path, size, mtime_ns):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _sha256(str(path), stat.st_size, stat.st_mtime_ns)


def geom_data_manifest(args):
    path = Path(resolve_geom_data_file(args))
    return {
        'protocol': 'geoldm-permutation-val-test-train-v1',
        'source_sha256': file_sha256(path),
        'permutation_sha256': file_sha256(path.parent / 'geom_permutation.npy'),
        'val_proportion': getattr(args, 'val_proportion', .1),
        'test_proportion': getattr(args, 'test_proportion', .1),
        'filter_molecule_size': getattr(args, 'filter_molecule_size', None),
    }


def bind_geom_data(args):
    """Record identity in checkpoints and reject changed sources on resume/eval."""
    manifest = geom_data_manifest(args)
    saved = getattr(args, 'geom_data_manifest', None)
    if saved is not None and saved != manifest:
        raise ValueError('GEOM data/split differs from the identity saved in this checkpoint.')
    args.geom_data_file = str(Path(resolve_geom_data_file(args)).resolve())
    args.geom_data_manifest = manifest
    return manifest


def geom_reference_cache_key(args):
    payload = json.dumps(geom_data_manifest(args), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()
