"""Bounded family-diverse full-point supplement; frozen sources are unedited.

V1 keeps complete original full+spare seeds before additive full-point search. Only the supplement proposal source uses robust_v1.
The original compact/spare index and complete original backend remain intact.
No GT, baseline outcomes, old winners, or offline reference enter this module.
"""
import ast
import hashlib
import inspect
import textwrap
import time
import types as pytypes
from runtime_counters import mark
from pathlib import Path

ARMS = ('legacy_two', 'coverage_v1')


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


def source_index_path():
    return Path(__file__).resolve().parents[3]/'plans/family_seed_recovery_20261014/angular_grid_v2_union_20261014'

def install(engine, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == 'legacy_two':
        from legacy_experiment import install as install_legacy
        return install_legacy(engine, 'conservative_B2')
    if hasattr(engine, '_joint_supplement_installed'):
        raise RuntimeError('Only one arm per fresh engine/process')
    import numpy as np
    from rescue import AlignmentRescue, observation_arrays
    from shared_proposals import FramePrimitives
    from pipeline_visible import _RotationBatchPipeline

    original_rescue = engine.compact.rescue
    if not np.all(original_rescue.data['orders'] == 0):
        raise AssertionError('Frozen compact index must contain only order0')
    from types import SimpleNamespace
    from angular_index import AngularGrid
    index_path = source_index_path()
    load_start = time.perf_counter()
    grid = AngularGrid(index_path)
    from compiled_query import prepare as prepare_compiled_query
    prepare_compiled_query(grid)
    if grid.metadata['entries'] != 20991215 or not grid.metadata.get('validation_passed'):
        raise AssertionError('Full v1 grid identity changed')
    supplement_index = SimpleNamespace(base=original_rescue.base,
        data={'members':grid.records['member'],'anchors':grid.records['anchors']},
        member_arrays=original_rescue.member_arrays,capture_shared_trace=False)
    OriginalFrame = FramePrimitives
    class V1Frame(OriginalFrame):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.query_statuses=[]
        def query(self,selected,neighbors):
            if neighbors != 4: raise AssertionError('Fixed K4 only')
            d,code,anchor,length,quality=self.descriptor_values
            entries=[];triangles=[];distances=[]
            for kind in range(8):
                ii=selected[code[selected]==kind]
                for triangle in ii:
                    key=(kind,int(neighbors),int(triangle))
                    if key not in self.queries:
                        answer=grid.query_one(d[triangle],kind,k=4,node_budget=4096,cell_budget=512,entry_budget=32768)
                        ids=np.asarray(answer['ids'],dtype=np.int64)
                        distance=np.asarray(answer['distances'],dtype=np.float64)
                        if len(ids)>4:raise AssertionError('K budget')
                        self.queries[key]=(ids,distance)
                        self.query_statuses.append(dict(observation_triangle=int(triangle),type_code=kind,**{k:v for k,v in answer.items() if k not in ('ids','distances','distance2','stable_keys')}))
                        self.counts['tree_query_calls']+=1;self.counts['tree_query_rows']+=1
                    else:self.counts['tree_query_rows_reused']+=1
                    entry,distance=self.queries[key]
                    entries.extend(entry);distances.extend(distance);triangles.extend([int(triangle)]*len(entry))
            return np.asarray(entries,dtype=int),np.asarray(triangles,dtype=int),np.asarray(distances)
    FramePrimitives=V1Frame
    load_seconds = time.perf_counter() - load_start
    state = {'arm': arm, 'index': supplement_index}
    engine.last_supplement = {}

    def supplement(rescue, query, retrieved):
        from candidate_layer import select_fixed_pool,capture_grid
        from shared_proposals import ImmutableMemberArrays,FramePrimitives as OriginalFramePrimitives
        mark(20)
        start=time.perf_counter();obs,kinds,H=observation_arrays(query);original=retrieved['candidates']
        empty=dict(attempted=False,arm=arm,original_seed_count_before_supplement=len(original),query_triangles=0,neighbor_entries=0,requested_supplement_fits=0,fitted_supplement_members=0,supplementary_seeds=0,original_spare_fit_budget=32,maximum_query_entries=64,maximum_supplement_fits=16,maximum_total_seeds=16,query_statuses=[],query_source='v2_visited_full_observation',visited_pool_entries=0,pool_budget_truncated=False,assignment_budget_truncated=False,exact_assignment_hypotheses=0,trace={})
        engine.last_supplement=empty
        if len(original)>=16 or len(obs)<4:
            empty['timing_ms']=dict(index=0.,cheap_rank=0.,coherent_fit=0.,physical_lift=0.,total=(time.perf_counter()-start)*1000)
            return retrieved
        empty['attempted']=True;frame=OriginalFramePrimitives(supplement_index,obs,kinds);desc,codes,anchors,lengths,quality=frame.descriptors();selected=np.argsort(-quality,kind='stable')[:16];selected=selected[lengths[selected]>=40]
        capture_grid(grid);streams=[];raw_count=0;search=[]
        for kind in range(8):
            for tri in selected[codes[selected]==kind]:
                answer=grid.query_one(desc[tri],kind,k=4,node_budget=4096,cell_budget=512,entry_budget=32768)
                intervals=list(grid._visited);flat=[rid for a,z in intervals for rid in range(a,z)];assert len(flat)==answer['entries'];streams.append((int(tri),flat))
                search.append(dict(observation_triangle=int(tri),type_code=kind,visited_intervals=intervals,**{k:v for k,v in answer.items() if k not in ('ids','distances','distance2','stable_keys')}))
                raw_count += len(answer['ids'])
        t_index=time.perf_counter();family_for=lambda m:int(rescue.base.member_family[m]);ns=dict(ImmutableMemberArrays=ImmutableMemberArrays,FramePrimitives=OriginalFramePrimitives,family_round_robin=family_round_robin)
        from fused_candidate_layer import select_and_fit
        fitter=rescue.fit_frame_for(obs,kinds)
        before=int(fitter.counts['coherent_fits'])
        mark(21)
        chosen=select_and_fit(grid,streams,obs,kinds,rescue.base,ns,fitter)
        selected_result=chosen['selected']; requests=selected_result['requests']; results=selected_result['fit_results']
        assert int(fitter.counts['coherent_fits'])-before == len(requests)
        fitted=[tuple(a['original_fit'])+(a['request_index'],) for a in selected_result['accepted']]
        # The dummy branch is entered only if first full fits accepted none;
        # fitted scores therefore share one retained-point-count convention.
        assert len({len(r[6]) for r in fitted}) <= 1
        ordered=family_round_robin(fitted,family_for,16);t_fit=time.perf_counter();new=[]
        mark(22)
        for row,q in fitter.lift_fitted(ordered,H,16-len(original)):
            score,member,scale,translation,error,slots,keep,request_index=row
            provenance=requests[request_index];excluded=provenance['excluded_observation_index']
            retained=list(map(int,keep));assert retained==provenance['retained_observation_indices']
            assert retained==[i for i in range(len(obs)) if i!=excluded]
            new.append(dict(q=q.tolist(),family_id=family_for(member),member_row=int(member),similarity_scale=float(scale),similarity_translation=translation.tolist(),similarity_center_shift=(translation+(scale-1)*160).tolist(),coherent_fit_mse=float(score),coherent_fit_max=float(error),coherent_assignment=slots.tolist(),supplement_arm=arm,excluded_observation_index=excluded,retained_observation_indices=retained,dummy_phase=provenance['phase'],supplement_request_index=request_index))
        from collections import Counter
        assert max(Counter(x['family_id'] for x in new).values(),default=0)<=2
        mark(23)
        end=time.perf_counter()
        columns=chosen['pool_columns'];members=columns['member'];pool_n=len(members)
        stages=selected_result['stages'];assignment_truncated=any(x['search']['reason']=='exact_budget' for x in stages)
        # No proof is claimed after staged fitting or evaluated fallback.
        ls=dict(assignment_budget_truncated=assignment_truncated,exact_assignment_hypotheses=selected_result['exact_hypotheses'],selection_certified_within_admitted_fixed_transform_pool=False,reason='bounded_two_stage_quality_trial')
        empty.update(query_triangles=len(selected),neighbor_entries=raw_count,selected_observation_triangles=selected.tolist(),query_statuses=search,requested_supplement_fits=len(requests),fitted_supplement_members=len(fitted),supplementary_seeds=len(new),distinct_proposed_members=len(np.unique(members)),distinct_proposed_families=len(np.unique(columns['family'])),bounded_count=int(np.sum(columns['bounded'])),cardinality_sufficient_count=int(np.sum(columns['cardinality'])),dummy_cardinality_sufficient_count=int(np.sum(columns['dummy_cardinality'])),visited_pool_entries=pool_n,visited_pairs=chosen['visited_count'],pool_budget_truncated=chosen['pool_truncated'],assignment_budget_truncated=assignment_truncated,exact_assignment_hypotheses=selected_result['exact_hypotheses'],exact_hungarian_calls=chosen['exact_hungarians'],fixed_pool_selection_certified=False,first_full_fit_passed=selected_result['first_full_fit_passed'],shared_dummy_triggered=selected_result['shared_dummy_triggered'],dummy_exactly_one=True,dummy_penalty=0.,final_supplement_family_cap=2,trace={},timing_ms=dict(index=(t_index-start)*1000,cheap_rank=chosen['total_ms']-chosen['fit_ms'],coherent_fit=chosen['fit_ms'],physical_lift=(end-t_fit)*1000,total=(end-start)*1000))
        assert pool_n<=4096 and selected_result['exact_hypotheses']<=64 and len(requests)<=16
        combined=dict(retrieved);combined['candidates']=list(original)+new;assert len(combined['candidates'])<=16;return combined

    def seed_hook(self, query, seeds):
        original = list(seeds)
        result = supplement(original_rescue, query, {'candidates': original})['candidates']
        mark(30)
        if result[:len(original)] != original:
            raise AssertionError('Original full+spare seeds changed')
        self.last_supplement['original_seed_prefix_exact'] = True
        return result
    engine._v1_seed_hook = pytypes.MethodType(seed_hook, engine)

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
    fn.body.insert(position, ast.parse('seeds = self._v1_seed_hook(query, seeds)').body[0])
    ast.fix_missing_locations(tree)
    # Verify the exact full original AST is recovered after removing our one node.
    verify=ast.parse(ast.unparse(tree))
    del verify.body[0].body[position]
    if ast.dump(verify,include_attributes=False)!=ast.dump(original_tree,include_attributes=False):
        raise AssertionError('Unexpected backend AST change')
    generated=Path(__file__).resolve().parent/'generated'/'pipeline_visible.py'
    generated.parent.mkdir(exist_ok=True)
    generated.write_text('# Isolated V1 generated infer: original AST + one post-spare seed hook.\n'+ast.unparse(tree)+'\n')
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
        if stats['requested_supplement_fits']>16 or spent_spare>32:
            raise AssertionError('V1 additive fit budget exceeded')
        if stats['requested_supplement_fits']+spent_spare>48:
            raise AssertionError('V1 post-compact fit budget exceeded')
        total_fits=int(getattr(self,'last_fit_counts',{}).get('coherent_fits',0))
        if total_fits>80: raise AssertionError('V1 all-route fit budget exceeded')
        if result['input_candidate_count']>16 or len(result['candidates'])>16:
            raise AssertionError('Original final budget exceeded')
        self.last_supplement['original_spare_fits']=spent_spare
        self.last_supplement['total_followup_fits']=stats['requested_supplement_fits']+spent_spare
        self.last_supplement['total_all_route_fits']=total_fits
        return result
    engine.infer=pytypes.MethodType(infer,engine)
    engine._joint_supplement_installed=True
    return dict(arm=arm,enabled=True,supplement_per_type=None,proposal_source='coverage_v1',compact_spare_per_type=1,
        supplement_neighbors=4,supplement_triangles=16,supplement_query_cap=64,dummy_exactly_one=True,dummy_penalty=0.,first_exact_limit=32,first_fit_limit=8,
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
