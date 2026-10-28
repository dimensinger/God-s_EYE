"""Bounded family-diverse full-point supplement; frozen sources are unedited.

B2 keeps complete original full+spare seeds before additive full-point search.
The original compact/spare index and complete original backend remain intact.
No GT, baseline outcomes, old winners, or offline reference enter this module.
"""
import ast
import hashlib
import inspect
import textwrap
import time
import types as pytypes
from pathlib import Path

ARMS = ('disabled', 'conservative_B2')


def family_round_robin(rows, family_for, limit=16):
    """Rows already have score/member at [0:2]; stable two-member/family cap."""
    groups = {}
    for row in sorted(rows, key=lambda r: (r[0], r[1])):
        groups.setdefault(int(family_for(int(row[1]))), []).append(row)
    order = sorted(groups, key=lambda f: (groups[f][0][0], f))
    result = []
    for depth in range(2):
        for family in order:
            if depth < len(groups[family]):
                result.append(groups[family][depth])
                if len(result) >= limit:
                    return result
    return result


def install(engine, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == 'disabled':
        return dict(arm=arm, enabled=False, engine_unchanged=True)
    if hasattr(engine, '_joint_supplement_installed'):
        raise RuntimeError('Only one arm per fresh engine/process')
    import numpy as np
    from rescue import AlignmentRescue, observation_arrays
    from shared_proposals import FramePrimitives
    from pipeline_visible import _RotationBatchPipeline

    original_rescue = engine.compact.rescue
    if not np.all(original_rescue.data['orders'] == 0):
        raise AssertionError('Frozen compact index must contain only order0')
    source_root = Path(inspect.getfile(AlignmentRescue)).resolve().parent
    index_path = source_root / 'triangle_index.npz'
    # Read the same full order<2 archive as frozen B; no new index.
    load_start = time.perf_counter()
    supplement_index = AlignmentRescue(base=original_rescue.base, neighbors=4,
        max_triangles=16, prefit=16, per_type=2, scale_bounds=(.4, 1.3),
        shift_bound=50., fit_error=20., prune_counts=True)
    supplement_index.member_arrays = original_rescue.member_arrays
    supplement_index.capture_shared_trace = False
    if not np.all(supplement_index.data['orders'] < 2):
        raise AssertionError('Supplement index order contract changed')
    load_seconds = time.perf_counter() - load_start
    state = {'arm': arm, 'index': supplement_index}
    engine.last_supplement = {}

    def supplement(rescue, query, retrieved):
        start = time.perf_counter()
        obs, kinds, H = observation_arrays(query)
        original = retrieved['candidates']
        empty = dict(attempted=False, arm=arm, original_seed_count_before_supplement=len(original),
                     query_triangles=0, neighbor_entries=0, requested_full_fits=0,
                     fitted_full_members=0, supplementary_seeds=0,
                     original_spare_fit_budget=32, maximum_query_entries=64,
                     maximum_full_fits=16, maximum_total_seeds=16,
                     trace=dict(proposals=[], requests=[], fits=[], lifted=[]))
        engine.last_supplement = empty
        if len(original) >= 16 or len(obs) < 4:
            empty['timing_ms'] = dict(index=0., cheap_rank=0., coherent_fit=0.,
                                     physical_lift=0., total=(time.perf_counter()-start)*1000)
            return retrieved
        empty['attempted'] = True
        frame = FramePrimitives(supplement_index, obs, kinds)
        desc, codes, anchors, lengths, quality = frame.descriptors()
        selected = np.argsort(-quality, kind='stable')[:16]
        selected = selected[lengths[selected] >= 40]
        entries, triangles, distances = frame.query(selected, 4)
        t_index = time.perf_counter()
        if len(entries) > 64:
            raise AssertionError('Supplement query budget exceeded')
        empty.update(query_triangles=len(selected), neighbor_entries=len(entries),
                     selected_observation_triangles=selected.tolist())
        if not len(entries):
            empty['timing_ms'] = dict(index=(t_index-start)*1000, cheap_rank=0.,
                coherent_fit=0., physical_lift=0., total=(t_index-start)*1000)
            return retrieved
        members = supplement_index.data['members'][entries]
        scales, translations, errors, ptypes = frame.anchor_residuals(entries, triangles)
        shifts = translations + (scales[:, None]-1)*160
        bounded = (scales >= .4) & (scales <= 1.3) & (np.abs(shifts).max(1) <= 50)
        cardinal = np.all(np.stack([(ptypes == k).sum(1) >= (kinds == k).sum()
                                   for k in (0, 1)]), axis=0)
        scores = errors.mean(1)
        good = bounded & cardinal & np.isfinite(scores)
        ranked_ids = sorted(np.flatnonzero(good), key=lambda i: (float(scores[i]),
                            int(members[i]), int(triangles[i]), int(entries[i])))
        unique, seen = [], set()
        for i in ranked_ids:
            member = int(members[i])
            if member in seen:
                continue
            seen.add(member)
            unique.append((float(scores[i]), member, float(scales[i]), translations[i].copy(), int(i)))
        family_for = lambda m: int(rescue.base.member_family[m])
        fitlist = family_round_robin(unique, family_for, 16)
        requests = [(r[1], None, r[2], r[3]) for r in fitlist]
        t_rank = time.perf_counter()
        fitter = rescue.fit_frame_for(obs, kinds)
        before_fits = int(fitter.counts['coherent_fits'])
        results = fitter.fit_many(requests, (.4, 1.3), 50., 20.)
        if fitter.counts['coherent_fits'] - before_fits != len(requests):
            raise AssertionError('Full fit counter mismatch')
        fitted = [row[:-1] for row in results if row is not None]
        # Same two-round family schedule after complete joint fitting; scores
        # here are actual one-to-one fitted point MSE, never NN lower bounds.
        ordered = family_round_robin(fitted, family_for, 16)
        t_fit = time.perf_counter()
        new = []
        for row, q in fitter.lift_fitted(ordered, H, 16-len(original)):
            score, member, scale, translation, error, slots = row
            new.append(dict(q=q.tolist(), family_id=family_for(member), member_row=int(member),
                similarity_scale=float(scale), similarity_translation=translation.tolist(),
                similarity_center_shift=(translation+(scale-1)*160).tolist(),
                coherent_fit_mse=float(score), coherent_fit_max=float(error),
                coherent_assignment=slots.tolist(), supplement_arm=arm,
                excluded_observation_index=None, retained_observation_indices=list(range(len(obs)))))
        end = time.perf_counter()
        proposal_trace = []
        for i in range(len(entries)):
            proposal_trace.append(dict(entry=int(entries[i]), member=int(members[i]),
                family=family_for(int(members[i])), order=int(supplement_index.data['orders'][entries[i]]),
                reference_anchors=supplement_index.data['anchors'][entries[i]].tolist(),
                observation_triangle=int(triangles[i]), observation_anchors=anchors[triangles[i]].tolist(),
                descriptor_distance=float(distances[i]), scale=float(scales[i]),
                translation=translations[i].tolist(), bounded=bool(bounded[i]),
                cardinality=bool(cardinal[i]), nearest_point_mse=float(scores[i]) if np.isfinite(scores[i]) else None))
        fit_trace = []
        for request, result in zip(requests, results):
            fit_trace.append(dict(member=int(request[0]), family=family_for(request[0]),
                accepted=result is not None, fitted=None if result is None else dict(
                    mse=float(result[0]), scale=float(result[2]), translation=result[3].tolist(),
                    max_point_error=float(result[4]), slots=result[5].tolist(), retained=result[6].tolist())))
        empty.update(requested_full_fits=len(requests), fitted_full_members=len(fitted),
            supplementary_seeds=len(new), original_spare_fit_budget=32,
            distinct_proposed_members=len(set(map(int,members))), distinct_proposed_families=len(set(map(family_for,members))),
            bounded_count=int(bounded.sum()), cardinality_sufficient_count=int(cardinal.sum()),
            trace=dict(proposals=proposal_trace,
                requests=[dict(member=r[1],family=family_for(r[1]),scale=r[2],translation=r[3].tolist()) for r in fitlist],
                fits=fit_trace, lifted=new),
            timing_ms=dict(index=(t_index-start)*1000, cheap_rank=(t_rank-t_index)*1000,
                coherent_fit=(t_fit-t_rank)*1000, physical_lift=(end-t_fit)*1000,
                total=(end-start)*1000))
        combined = dict(retrieved)
        combined['candidates'] = list(original) + new
        if len(combined['candidates']) > 16:
            raise AssertionError('Combined full seed budget exceeded')
        return combined

    def seed_hook(self, query, seeds):
        original = list(seeds)
        result = supplement(original_rescue, query, {'candidates': original})['candidates']
        if result[:len(original)] != original:
            raise AssertionError('Original full+spare seeds changed')
        self.last_supplement['original_seed_prefix_exact'] = True
        return result
    engine._b2_seed_hook = pytypes.MethodType(seed_hook, engine)

    # Keep all original layers/wrappers. The only original-infer AST addition
    # occurs AFTER original full+spare assembly and BEFORE all NN features.
    original_function = _RotationBatchPipeline.infer
    original_source = textwrap.dedent(inspect.getsource(original_function))
    original_tree = ast.parse(original_source)
    tree = ast.parse(original_source)
    fn = tree.body[0]
    matches = [i for i,node in enumerate(fn.body)
        if isinstance(node,ast.Assign) and len(node.targets)==1
        and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='seeds'
        and isinstance(node.value,ast.BinOp) and isinstance(node.value.op,ast.Add)
        and isinstance(node.value.left,ast.Name) and node.value.left.id=='allseeds'
        and isinstance(node.value.right,ast.Name) and node.value.right.id=='extra']
    if len(matches)!=1: raise AssertionError('Original seed assembly changed')
    position=matches[0]+1
    fn.body.insert(position, ast.parse('seeds = self._b2_seed_hook(query, seeds)').body[0])
    ast.fix_missing_locations(tree)
    # Verify the exact full original AST is recovered after removing our one node.
    verify=ast.parse(ast.unparse(tree))
    del verify.body[0].body[position]
    if ast.dump(verify,include_attributes=False)!=ast.dump(original_tree,include_attributes=False):
        raise AssertionError('Unexpected backend AST change')
    generated=Path(__file__).resolve().parent/'generated'/'pipeline_visible.py'
    generated.parent.mkdir(exist_ok=True)
    generated.write_text('# Isolated B2 generated infer: original AST + one post-spare seed hook.\n'+ast.unparse(tree)+'\n')
    namespace=dict(original_function.__globals__)
    exec(compile(generated.read_text(),str(generated),'exec'),namespace)
    _RotationBatchPipeline.infer=namespace['infer']
    original_infer=engine.infer
    def infer(self,query):
        result=original_infer(query)
        stats=dict(self.last_supplement)
        stats.pop('trace')
        timings=stats.pop('timing_ms')
        result['supplement']=stats
        result['supplement_timing_ms']=timings
        spent_spare=int(result.get('outlier',{}).get('shared_fits',0))
        if stats['requested_full_fits']>16 or spent_spare>32:
            raise AssertionError('B2 additive fit budget exceeded')
        if stats['requested_full_fits']+spent_spare>48:
            raise AssertionError('B2 post-compact fit budget exceeded')
        total_fits=int(getattr(self,'last_fit_counts',{}).get('coherent_fits',0))
        if total_fits>80: raise AssertionError('B2 all-route fit budget exceeded')
        if result['input_candidate_count']>16 or len(result['candidates'])>16:
            raise AssertionError('Original final budget exceeded')
        self.last_supplement['original_spare_fits']=spent_spare
        self.last_supplement['total_followup_fits']=stats['requested_full_fits']+spent_spare
        self.last_supplement['total_all_route_fits']=total_fits
        return result
    engine.infer=pytypes.MethodType(infer,engine)
    engine._joint_supplement_installed=True
    return dict(arm=arm,enabled=True,supplement_per_type=2,compact_spare_per_type=1,
        supplement_neighbors=4,supplement_triangles=16,supplement_query_cap=64,
        supplement_full_fit_cap=16,original_spare_fit_cap=32,post_compact_fit_cap=48,
        all_route_fit_cap=80,nn_seed_cap=16,output_cap=16,no_dedup=True,
        original_full_spare_order_preserved=True,
        original_library_members=len(original_rescue.base.parameters),
        original_index_entries=len(original_rescue.data['members']),
        supplement_index_entries=len(supplement_index.data['members']),
        supplement_index_path=str(index_path),supplement_index_load_seconds=load_seconds,
        original_infer_source_sha256=hashlib.sha256(original_source.encode()).hexdigest(),
        generated_infer_sha256=hashlib.sha256(generated.read_bytes()).hexdigest(),
        original_backend_AST_exact_except_one_post_spare_hook=True,no_gt_inputs=True)
