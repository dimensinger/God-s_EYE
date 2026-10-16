"""Complete frozen asset identity check. Stdlib only; no model initialization.
Pins transcribed from pre-existing verified_array_receipts and
verified_retained_receipts, not from asset-local MANIFEST files.
"""
from pathlib import Path
import hashlib
import time

PINS = {'packed/family_ids.npy': {'sha256': 'c8d0f6a13efe439f945cb2d4ee6953c6e3471492ba9283c4c03251f45b29044f', 'bytes': 1688400, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 7}, 'packed/global_ids.npy': {'sha256': 'b365ae79418fb3b820efdd8f5f1d74e0fafcabc0aec85ade29688950901874fa', 'bytes': 1688400, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 1}, 'packed/global_to_local.npy': {'sha256': 'e1ac93e02413f947882fa28f34e19effb8470c52223a2794bea8c36340f83f64', 'bytes': 34780140, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 5}, 'packed/points.npy': {'sha256': '961d787d58cc13f2451e6fe54db636b21d7689644186a1cf31d020bb9587d9b7', 'bytes': 67531008, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 3}, 'packed/raw_parameters.npy': {'sha256': '2a275426b69aea566155b798dd444cbcfa9eee5906f951bf2c9052dc9543e281', 'bytes': 27012480, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 9}, 'packed/representative_ids.npy': {'sha256': '3c89c377e5dbb5458f7b117dde15f9393ee67254a2034073fd64ea4fa19ad0d9', 'bytes': 3376672, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 8}, 'packed/typed_counts.npy': {'sha256': 'f859a67ab848142d23dc368cbdacf4c15879b8321f201279494b94b21db3b2ba', 'bytes': 844264, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 0}, 'angular/records.npy': {'sha256': '00c699f2c2d44a085948cc8442a606e5291fc01dfc32c518164524aa684dc7c6', 'bytes': 503789352, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 6}, 'angular/offsets.npy': {'sha256': '4e3ef283fc0f0103fe8d79f2a31c973ea354b37dc689946e013a6deab9eb48d0', 'bytes': 16777352, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json', 'source_entry': 11}, 'legacy/triangle_index.npz': {'sha256': 'b72784b9f7043cadd99a55b622bbba6fff57292cb487cab0d25d76ca9504140b', 'bytes': 150141923, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_retained_receipts.json', 'source_entry': 0}, 'slot_reference_members.npy': {'sha256': 'baee182c00540bf96ff021033d448df6dce7c378560adf633e1c489644b254af', 'bytes': 5078592, 'source': 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_retained_receipts.json', 'source_entry': 9}}
TRUSTED_SOURCES = {'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_array_receipts.json': '4abd1f742fdb028536b8e3930870b261598710862a3894b5c2c9b52a4805b33b', 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\verified_retained_receipts.json': 'ca190d2f8fc88a19f06f7873753a7ea5afb1b9991b71fd4e1e9e248e3d90252e', 'D:\\Projects\\other\\GodsEye\\yyf_frozen_a8ac645_20261014\\received_assets.json': '646eee58bea8467e95dbafcff7ac33868567f0e99555cec11da0335c6283fe4b'}

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def validate(config):
    """Return actual checks; raise before callers initialize any model on mismatch.

    Every call reads current bytes. No prior successful check is cached.
    Generated output paths may differ; complete source bytes must match pins.
    """
    started=time.perf_counter()
    if 'private_assets' in config:
        raise ValueError('Targeted private_assets forbidden for full frozen assets')
    if config.get('asset_scope')!='complete_frozen_original':
        raise ValueError('Explicit complete_frozen_original asset scope required')
    source_checks=[]
    for source,expected in TRUSTED_SOURCES.items():
        actual=_sha(source)
        source_checks.append(dict(path=source,expected_sha256=expected,actual_sha256=actual,match=actual==expected))
        if actual!=expected:raise ValueError('Frozen trusted receipt content differs: '+source)
    root=Path(config['prior_runtime'])
    paths={
        'legacy/triangle_index.npz':root/'project/artifacts/learned_refinement_20261012/alignment_rescue_20261013/triangle_index.npz',
        'slot_reference_members.npy':root/'project/artifacts/pose_family_v1/pointcloud_support_lookup/slot_reference_members.npy',
    }
    for name in PINS:
        if name.startswith('packed/'):
            paths[name]=Path(config['packed'])/name.split('/',1)[1]
        elif name.startswith('angular/'):
            paths[name]=Path(config['angular'])/name.split('/',1)[1]
    checks=[]
    for name,expected in PINS.items():
        path=paths[name];size=path.stat().st_size;actual=_sha(path)
        match=size==expected['bytes'] and actual==expected['sha256']
        checks.append(dict(asset=name,path=str(path.resolve()),actual_bytes=size,actual_sha256=actual,expected=expected,match=match))
        if not match:raise ValueError('Full frozen asset bytes differ: '+name+' at '+str(path))
    return dict(status='PASS',asset_count=len(checks),assets=checks,trusted_sources=source_checks,guard_source=str(Path(__file__).resolve()),guard_sha256=_sha(__file__),elapsed_seconds=time.perf_counter()-started,manifest_self_attestation_used=False,no_models_initialized=True)
