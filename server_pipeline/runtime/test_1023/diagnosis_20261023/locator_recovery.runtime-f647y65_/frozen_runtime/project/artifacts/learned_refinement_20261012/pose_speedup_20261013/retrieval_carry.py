"""Retrieval with a private, per-call carry of already computed validation.

The inherited original data/index objects are unchanged. Public result fields,
ranking, lifting, and validation remain those of RetrievedCandidates. Only a
private copy of the exact refinement status is retained for the next boundary.
"""
import sys
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parent/'evaluation')]
from retrieval_candidates import (RetrievedCandidates, observation_arrays,
    typed_assignment_score, lift_q_fast_batch, fast_modules, validate_q, S, g, VERSION)
from refine_exact import _array_key


class CarriedRetrievedCandidates(RetrievedCandidates):
    @classmethod
    def from_existing(cls, original):
        """Copy the wrapper, retaining existing immutable library/index data."""
        result=cls.__new__(cls)
        result.__dict__=original.__dict__.copy()
        result._carried={}
        result._carried_strict_slots={}
        result.last_carry_counts={}
        result._carry_ready=False
        return result

    def _begin_carry(self, obs, types, H):
        self._carried={}
        self._carried_strict_slots={}
        self._carry_ready=False
        self.last_carry_counts=dict(validated_states=0,carried_initial_assignments=0,
                                   uncached_initial_assignments=0)
        self._carry_context=(_array_key(obs),_array_key(types),
                             _array_key(H@g.K),_array_key(g.K))
        self._carry_retained=_array_key(np.arange(len(obs)))

    def begin_refinement(self, obs, types, Kroi):
        """Compare the full frame context once, before private local processing."""
        context=(_array_key(obs),_array_key(types),_array_key(Kroi),_array_key(g.K))
        self._carry_ready=context==self._carry_context
        return self._carry_ready

    def initial_assignment(self, q, retained_indices):
        # The only eligible consumer is the full ordered observation set. Extra
        # outlier masks always take the original independent assignment path.
        if self._carry_ready and _array_key(retained_indices)==self._carry_retained:
            result=self._carried.get(_array_key(q))
            if result is not None:
                self.last_carry_counts['carried_initial_assignments']+=1
                return result.copy()
        self.last_carry_counts['uncached_initial_assignments']+=1
        return None

    def _validate_and_carry(self, q, query, fast=False, prepared=None):
        if not fast:
            return validate_q(q,query,fast=False,prepared=prepared)
        obs,types,H=observation_arrays(query) if prepared is None else prepared
        model,_=fast_modules()
        # Preserve the exact retrieval operation order. The refinement boundary
        # separately verifies the already computed H@g.K matrix representation.
        uv=model.q_project(q,g.K,H);vis=model.q_visible(q,g.K)
        slots=S.match(uv,vis,obs,types)
        feasible_slots=S.match(uv,vis,obs,types,eps=5.) if len(obs)>=4 else None
        feasible=len(obs)>=4 and feasible_slots is not None
        if slots is None:
            max_error=None;rmse=None
        else:
            residual=uv[slots]-obs
            distances=np.linalg.norm(residual,axis=1)
            max_error=float(distances.max()) if len(distances) else None
            rmse=float(np.sqrt(np.mean(distances**2))) if len(distances) else None
        public=dict(strict_all_observed_5px=bool(feasible),
                    max_assignment_error_px=max_error,assignment_rmse_px=rmse,
                    matches=None if slots is None else slots.tolist(),
                    uv14=uv.tolist(),visible_mask=vis.tolist())
        # For fewer than four observations the original retrieval skips strict
        # matching; leave refinement independent in that case.
        if len(obs)>=4:
            if slots is None:
                status=dict(cost=float('inf'),uv=uv,visible=vis,slots=None,strict=False)
            else:
                strict_error=(float(np.linalg.norm(uv[feasible_slots]-obs,axis=1).max())
                              if feasible_slots is not None else max_error)
                status=dict(cost=float((residual*residual).mean()),uv=uv,visible=vis,
                            slots=slots,strict=feasible_slots is not None,
                            maxerror=strict_error)
            key=_array_key(q)
            self._carried[key]=status
            self._carried_strict_slots[key]=feasible_slots
            self.last_carry_counts['validated_states']+=1
        return public

    def __call__(self,query):
        start=time.perf_counter();obs,types,H=observation_arrays(query);self._begin_carry(obs,types,H)
        retrieved=self.lookup.query(obs,types+1,robust=False)
        after_lookup=time.perf_counter();ranked=[]
        if not retrieved['skipped']:
            for family in retrieved['family_ids']:
                for member in sorted(set(map(int,self.slot_reference_members[family]))):
                    if not 0<=member<len(self.parameters):continue
                    assert int(self.member_family[member])==family
                    xy,pt=self.member_points(member);score,missing=typed_assignment_score(obs,types,xy,pt)
                    ranked.append((score,missing,int(family),member))
        ranked.sort(key=lambda r:(r[0],r[1],r[2],r[3]));selected=ranked[:self.max_candidates]
        after_rank=time.perf_counter();candidates=[];lift_time=0.;validate_time=0.
        if self.fast and selected:
            t=time.perf_counter();fast_seeds=[self.parameters[row[3]] for row in selected];fast_originals=np.stack([g.raw_to_internal(raw) for raw in fast_seeds]);fast_qs,fast_meta=lift_q_fast_batch(fast_seeds,H,q_initial=fast_originals);lift_time=time.perf_counter()-t
        for rank,(score,missing,family,member) in enumerate(selected,1):
            raw=np.asarray(self.parameters[member]);original_q=fast_originals[rank-1] if self.fast else g.raw_to_internal(raw)
            t=time.perf_counter()
            if self.fast:q,meta=fast_qs[rank-1],fast_meta
            else:
                lifted,meta=S.lift_from_roi(raw,H,roi_margin=1.5,rounds=3);q=S.internal(lifted)
            if not self.fast:lift_time+=time.perf_counter()-t
            t=time.perf_counter();validation=self._validate_and_carry(q,query,fast=self.fast,prepared=(obs,types,H) if self.fast else None);validate_time+=time.perf_counter()-t
            candidates.append(dict(rank=rank,family_id=family,member_row=member,representative_id=int(self.representative_id[member]),
                ownroi_score_mse=score,ownroi_unmatched_count=missing,raw_seed=raw.tolist(),original_seed_q=original_q.tolist(),q=q.tolist(),
                lift=meta,**validation))
        end=time.perf_counter()
        return dict(id=query['id'],method=VERSION,fast_exact_geometry=self.fast,routing_uses_gt=False,skipped=retrieved['skipped'],
            retrieval=retrieved,actual_representatives_ranked=len(ranked),candidates=candidates,
            timings_ms=dict(lookup=(after_lookup-start)*1000,cheap_rank=(after_rank-after_lookup)*1000,lift=lift_time*1000,
                            projection_visibility_validation=validate_time*1000,total=(end-start)*1000),
            counts=dict(network_calls=0,bbox_projection_calls=3*len(candidates),final_14point_projections=len(candidates),
                        visibility_calls=len(candidates),candidate_count=len(candidates),new_proposals=0))

