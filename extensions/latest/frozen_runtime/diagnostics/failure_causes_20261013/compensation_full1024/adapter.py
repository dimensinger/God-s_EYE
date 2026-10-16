"""One-variable adapter; original modules are never edited.
The original depth/finiteness contract is retained outside the frozen transform.
No result-dependent switches, thresholds, retries or parameter search exist.
"""
import hashlib, json, math, sys
import numpy as np
from scipy.spatial.transform import Rotation
import compensation_geometry as frozen
from batch_fit_primitives import BatchFitFrame
import retrieval_carry
from retrieval_carry import CarriedRetrievedCandidates
from refine_visible_trial import assignments_batch
from refine_exact import physical_guard, _array_key


def safe(value):
    if isinstance(value, np.ndarray): return safe(value.tolist())
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, dict): return {str(k): safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [safe(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        return 'Infinity' if value>0 else '-Infinity' if value<0 else 'NaN'
    return value


def normalized(value):
    if isinstance(value,dict): return {k:normalized(v) for k,v in value.items() if k not in ('timing_ms','timings_ms','phase_ms')}
    if isinstance(value,(list,tuple)): return [normalized(v) for v in value]
    return value


def content_key(value):
    return hashlib.sha256(json.dumps(safe(normalized(value)),sort_keys=True,separators=(',',':')).encode()).hexdigest()


class FrozenAdapter:
    def __init__(self,mode,diagnostics=True):
        if mode not in ('disabled','rescue_only','direct_only','both'):raise ValueError(mode)
        if getattr(BatchFitFrame.lift,'_frozen_compensation_installed',False):raise RuntimeError('One adapter per process; variants require independent processes')
        self.mode=mode
        self.enabled=mode in ('rescue_only','both')
        self.normal_enabled=mode in ('direct_only','both')
        self.diagnostics=diagnostics
        self.original_normal_lift=retrieval_carry.lift_q_fast_batch
        self.original_lift=BatchFitFrame.lift
        self.original_assignment=CarriedRetrievedCandidates.initial_assignment
        self.reset()
        owner=self
        original_project=frozen.project
        def project_with_original_depth_contract(camera,H=np.eye(3)):
            if owner.diagnostics:owner.current_depths.append(float(np.min(camera[:,2])))
            if np.any(camera[:,2]<=1e-6/(56/3)):
                raise ValueError('Nonpositive depth during physical lift')
            return original_project(camera,H)
        frozen.project=project_with_original_depth_contract
        def lift(frame,members,transforms,roi_margin=1.5,rounds=3):
            if roi_margin!=1.5 or rounds!=3: raise RuntimeError('Frozen lift budget changed')
            if not owner.enabled:
                result=owner.original_lift(frame,members,transforms,roi_margin,rounds)
                for member,H,q in zip(members,transforms,result) if owner.diagnostics else []:
                    q0,_=frame.member_cache.lift_geometry(member)
                    owner.lifts.append(dict(member_row=member,route='rescue',H_lift=H,q0=q0,q=q,depth_contract='original_implementation'))
                return result
            result=[]
            for member,H in zip(members,transforms):
                q0_readonly,_=frame.member_cache.lift_geometry(member)
                q0=q0_readonly.copy()
                if owner.diagnostics and (not np.array_equal(q0_readonly,q0) or q0_readonly.tobytes()!=q0.tobytes()):
                    raise AssertionError('Writable input copy changed pose values or bytes')
                if owner.diagnostics:
                    owner.current_depths=[]
                    owner.last_lift_input=dict(route='rescue',member_row=member,q0=q0,H=H)
                try:
                    q,trace=frozen.lift(q0,H,rounds=3,align_ray=True)
                    if not np.isfinite(q).all():raise RuntimeError('Nonfinite compensated rescue result: stop for compatibility review')
                    rejected=None
                except ValueError as exc:
                    if str(exc)!='Nonpositive depth during physical lift':raise
                    q=None;trace=[];rejected='original_depth_contract: '+str(exc)
                depths=list(owner.current_depths) if owner.diagnostics else None
                if rejected: frame.counts['lift_failures']+=1
                else: frame.counts['lifted_rows']+=1
                result.append(None if rejected else q)
                if owner.diagnostics:owner.lifts.append(dict(member_row=member,route='rescue',H_lift=H,q0=q0,q=q,returned=not bool(rejected),rejection=rejected,
                    depth_before_each_projection=depths,depth_limit=1e-6/(56/3),trace=trace,
                    depth_contract='unchanged_original_preprojection_threshold',rounds=3,input_copy_exact_values_and_bytes=True))
            return result
        def initial_assignment(retrieval,q,retained_indices):
            answer=owner.original_assignment(retrieval,q,retained_indices)
            exact_q_key_present=_array_key(q) in retrieval._carried
            full_context_ready=bool(retrieval._carry_ready)
            retained_match=_array_key(retained_indices)==retrieval._carry_retained
            if answer is not None and not (exact_q_key_present and full_context_ready and retained_match):
                raise AssertionError('Stale carry detected')
            owner.carry.append(dict(q=q.copy(),retained_indices=retained_indices.copy(),used=answer is not None,
                exact_q_key_present=exact_q_key_present,full_context_ready=full_context_ready,retained_match=retained_match))
            return answer
        def normal_lift(seeds,H,roi_margin=1.5,rounds=3,q_initial=None):
            if not owner.normal_enabled:
                return owner.original_normal_lift(seeds,H,roi_margin,rounds,q_initial=q_initial)
            if roi_margin!=1.5 or rounds!=3:raise RuntimeError('Normal lift budget changed')
            q0s=np.stack([retrieval_carry.g.raw_to_internal(raw) for raw in seeds]) if q_initial is None else np.asarray(q_initial).copy()
            result=[]
            for rank,q0 in enumerate(q0s):
                if owner.diagnostics:
                    owner.current_depths=[]
                    owner.last_lift_input=dict(route='retrieval',selected_rank=rank+1,q0=q0,H=H)
                q,trace=frozen.lift(q0,H,rounds=3,align_ray=True)
                depths=list(owner.current_depths) if owner.diagnostics else None
                # Original direct retrieval does not silently drop invalid rows.
                # A nonfinite frozen result is an incompatibility and stops run.
                if not np.isfinite(q).all():raise RuntimeError('Nonfinite compensated direct lift; incompatible with original contract')
                result.append(q)
                if owner.diagnostics:owner.lifts.append(dict(member_row=None,route='retrieval',selected_rank=rank+1,H_lift=H,q0=q0,q=q,trace=trace,
                    depth_before_each_projection=depths,depth_limit=1e-6/(56/3),rounds=3,depth_contract='original_whole_batch_exception'))
            return np.stack(result),dict(method='frozen_minimal_view_ray_rotation_three_bbox_steps',rounds=rounds,projection_bbox_calls=rounds,
                assumptions='known centered square ROI with declared bbox margin; common camera axes and K; positive-depth solid rigid layers',seed_lift_validated=False,implementation_equivalence_validated=False)
        lift._frozen_compensation_installed=True
        BatchFitFrame.lift=lift
        retrieval_carry.lift_q_fast_batch=normal_lift
        if diagnostics:CarriedRetrievedCandidates.initial_assignment=initial_assignment

    def reset(self):
        self.lifts=[];self.carry=[];self.fit_calls=[];self.frame_locals=None;self.retrieval_key=None;self.retrieval_selection_key=None;self.current_depths=[];self.last_lift_input=None

    def profile(self,frame,event,arg):
        if event!='return' or arg is None: return
        filename=frame.f_code.co_filename
        name=frame.f_code.co_name
        if filename.endswith('/pipeline_visible.py') and name=='infer': self.frame_locals=dict(frame.f_locals)
        elif filename.endswith('/batch_fit_primitives.py') and name=='fit_many':
            v=frame.f_locals
            self.fit_calls.append(dict(requests=safe(v['requests']),results=safe(arg),scale_bounds=safe(v['scale_bounds']),
                shift_bound=v['shift_bound'],fit_error=v['fit_error']))
        elif filename.endswith('/retrieval_carry.py') and name=='__call__':
            self.retrieval_key=content_key(arg)
            self.retrieval_selection_key=content_key(dict(retrieval=arg['retrieval'],actual_representatives_ranked=arg['actual_representatives_ranked'],
                seeds=[{k:c[k] for k in ('rank','family_id','member_row','representative_id','ownroi_score_mse','ownroi_unmatched_count','raw_seed','original_seed_q')} for c in arg['candidates']]))

    def collect(self,actual):
        v=self.frame_locals
        if v is None: raise AssertionError('Infer return not observed')
        seeds=v['seeds'];before=v['before'];parents=v['parent_states'];retained=v['retained'];contexts=v['contexts']
        if len(seeds)!=len(self.carry): raise AssertionError('Missing carry audit')
        ids=list(range(len(seeds)))
        # This second calculation is diagnostic only; never fed into inference.
        fresh=assignments_batch([parents[i] for i in ids],[contexts[i].xy for i in ids],
             [contexts[i].types for i in ids],v['K']) if ids else []
        checked={}
        for i,a in zip(ids,fresh):
            old=before[i]
            fields={};exact_fields={};max_abs_differences={}
            for key in ('uv','visible','slots','strict','cost','maxerror'):
                left=old.get(key);right=a.get(key)
                exact_fields[key]=safe(left)==safe(right)
                if key in ('uv','cost','maxerror') and left is not None and right is not None:
                    fields[key]=bool(np.allclose(left,right,rtol=1e-12,atol=1e-10,equal_nan=True))
                    max_abs_differences[key]=0. if exact_fields[key] else safe(float(np.max(np.abs(np.asarray(left)-np.asarray(right)))))
                else:fields[key]=safe(left)==safe(right)
            if not all(fields.values()): raise AssertionError('New-q fresh geometry differs: '+str(fields))
            checked[i]=dict(within_fixed_tolerance=fields,exact_equal=exact_fields,max_abs_difference=max_abs_differences,absolute_tolerance=1e-10,relative_tolerance=1e-12)
        states=[]
        for i,seed in enumerate(seeds):
            q=parents[i];a=before[i]
            final,status,history=v['refined'][i]
            final_guard=physical_guard(final)
            parent_guard=physical_guard(q)
            carried=self.carry[i]
            if not np.array_equal(carried['q'],q): raise AssertionError('Carry call order changed')
            if self.enabled and i in checked and carried['used']:
                # A changed rescue q normally has no entry. Exact matches alone
                # are permitted by the original full-dependency contract.
                if not carried['exact_q_key_present']:raise AssertionError('Invalid compensated carry')
            relevant=[x for x in self.lifts if (x['member_row'] is None or int(x['member_row'])==int(seed['member_row'])) and x.get('q') is not None and np.array_equal(x['q'],q)]
            q0=relevant[0]['q0'] if relevant else np.asarray(seed['original_seed_q']) if 'original_seed_q' in seed else None
            angle=None
            if q0 is not None:
                angle=float(np.degrees(np.arccos(np.clip(np.dot(q0[3:6],q[3:6])/(np.linalg.norm(q0[3:6])*np.linalg.norm(q[3:6])),-1,1))))
            states.append(dict(seed_index=i,seed=seed,q0=q0,view_direction_change_deg=angle,
                initial=dict(q=q,physical_pass=parent_guard,assignment=a,online_pass=bool(parent_guard and a['strict'] and np.isfinite(a['cost']))),
                corrected=dict(q=final,physical_pass=final_guard,assignment=status,online_pass=bool(final_guard and status['strict'] and np.isfinite(status['cost']))),
                lm_step_accepted=history,carry=carried,fresh_new_q_verification=checked.get(i),
                cache_dependencies=dict(q=q,Kroi=v['K'],K_full=frozen.K,retained_indices=retained[i],xy=contexts[i].xy,types=contexts[i].types),
                public_ranks=[rank for rank,c in enumerate(actual['candidates'],1) if c['parent_index']==i]))
        return safe(dict(id=actual['id'],mode=self.mode,rescue_enabled=self.enabled,retrieval_enabled=self.normal_enabled,retrieval_content_key=self.retrieval_key,retrieval_selection_key=self.retrieval_selection_key,
            fitting_content_key=content_key(self.fit_calls),fit_calls=self.fit_calls,lifts=self.lifts,seeds=states,
            rescue=actual['rescue'],outlier=actual['outlier'],counts={k:actual[k] for k in ('input_candidate_count','original_seed_count','kept_original_seed_count','outlier_seed_count','model_calls','model_accepted','pretruncation_passing_count')}))
