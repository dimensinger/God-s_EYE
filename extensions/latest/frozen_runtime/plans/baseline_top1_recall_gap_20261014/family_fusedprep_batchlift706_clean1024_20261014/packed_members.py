"""Fixed reference geometry with global IDs; no observation-dependent cache."""
import json
from pathlib import Path
import numpy as np

class PackedReferenceAssets:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/'MANIFEST.json').read_text())
        if self.manifest.get('format') != 'fixed_reference_members_v1' or not self.manifest.get('complete'):
            raise ValueError('Packed reference asset is incomplete or incompatible')
        self.global_count = int(self.manifest['global_member_count'])
        self.reference_count = int(self.manifest['reference_count'])
        for name, spec in self.manifest['files'].items():
            value = np.load(self.directory/spec['path'], mmap_mode='r', allow_pickle=False)
            if list(value.shape) != spec['shape'] or str(value.dtype) != spec['dtype']:
                raise ValueError('Packed asset header differs from verified manifest: '+name)
            setattr(self, name, value)

    def local_rows(self, members):
        ids = np.asarray(members, dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= self.global_count):
            raise IndexError('Global member ID is outside the original library')
        rows = self.global_to_local[ids]
        if np.any(rows < 0):
            raise KeyError('Online member is outside verified fixed reference set')
        return rows

    def member_points(self, member):
        row = int(self.local_rows(member))
        counts = self.typed_counts[row]
        n = int(np.asarray(counts, dtype=np.int64).sum())
        # Preserve old member_points ownership/dtype, not a mutable mmap view.
        xy = np.array(self.points[row, :n], copy=True)
        ty = np.repeat(np.arange(2), counts)
        return xy, ty

class GlobalRows:
    """Read-only original-global-ID interface over a compact fixed array."""
    def __init__(self, assets, values):
        self.assets = assets
        self.values = values
        self.shape = (assets.global_count,) + values.shape[1:]
        self.dtype = values.dtype
        self.ndim = values.ndim
    def __len__(self):
        return self.assets.global_count
    def __getitem__(self, index):
        if isinstance(index, slice):
            raise TypeError('Whole-library slices are not part of the verified online member interface')
        return self.values[self.assets.local_rows(index)]

class PackedMemberArrays:
    def __init__(self, base):
        self.assets = base.packed_assets
    def batch(self, members):
        rows = self.assets.local_rows(members)
        points = np.asarray(self.assets.points[rows])
        counts = np.asarray(self.assets.typed_counts[rows])
        slots = np.arange(10)[None, :]
        sizes = counts.astype(np.int64).sum(1)
        valid = slots < sizes[:, None]
        types = np.where(valid, np.where(slots < counts[:, 0, None], 0, 1), -1)
        return points, types


def install_packed_base(retrieval_module, asset_directory):
    """Install before constructing a new pipeline; leaves native hull lookup intact.

    This independent initializer intentionally never opens original support_xy,
    support_source_point or the large raw parameter file, and never builds the
    304MiB inverse_source. Original immutable metadata and full hull search stay.
    """
    klass = retrieval_module.RetrievedCandidates
    original_init = klass.__init__
    original_member_points = klass.member_points
    default_directory = retrieval_module.SUPPORT
    def initialize(self, directory=default_directory, max_candidates=16, fast=False):
        if not 1 <= max_candidates <= 16:
            raise ValueError('At most16 candidate states')
        self.directory = Path(directory)
        self.max_candidates = max_candidates
        self.fast = fast
        if fast:
            retrieval_module.fast_modules()
        self.lookup = retrieval_module.FastDilatedHullLookup(self.directory/'hull_dilated5')
        self.packed_assets = PackedReferenceAssets(asset_directory)
        for name in ('member_family','member_point_offsets','member_typed_counts','slot_reference_members'):
            setattr(self,name,np.load(self.directory/(name+'.npy'),mmap_mode='r',allow_pickle=False))
        self.parameters = GlobalRows(self.packed_assets, self.packed_assets.raw_parameters)
        self.representative_id = GlobalRows(self.packed_assets, self.packed_assets.representative_ids)
        self.cache = {}
    def member_points(self, member):
        if member not in self.cache:
            self.cache[member] = self.packed_assets.member_points(member)
        return self.cache[member]
    klass.__init__ = initialize
    klass.member_points = member_points
    def restore():
        klass.__init__ = original_init
        klass.member_points = original_member_points
    return restore


def verify_asset_content(directory):
    """Explicit startup integrity check; its elapsed time belongs to total startup.

    Header checks in PackedReferenceAssets alone do not prove file contents.
    Call once before installing/constructing a new deployment, or use the host's
    equivalent manifest-based integrity validation. Never call per frame.
    """
    import hashlib
    import time
    directory = Path(directory)
    start = time.perf_counter()
    manifest_path = directory/'MANIFEST.json'
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get('complete') or manifest.get('format') != 'fixed_reference_members_v1':
        raise ValueError('Incomplete fixed-reference manifest')
    total = 0
    for name, spec in manifest['files'].items():
        path = directory/spec['path']
        if path.stat().st_size != spec['bytes']:
            raise ValueError('Packed asset size mismatch: '+name)
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(8*1024*1024), b''):
                h.update(block)
                total += len(block)
        if h.hexdigest() != spec['sha256']:
            raise ValueError('Packed asset content mismatch: '+name)
    return dict(status='PASS',files=len(manifest['files']),bytes=total,
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                integrity_seconds=time.perf_counter()-start)
