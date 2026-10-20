"""Combined exact carry, fitted proposals, batched LM and exact strict matching.

See refine_batch_geometry for its arithmetic-parity requirements. Proposal
selection, network batching, candidate counts and the public output are unchanged.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pipeline_carry import SingleOutlierPipeline as ExactPipeline
from refine_exact import physical_guard
from refine_matching import assignment, MatchingContext
from refine_combined_matching import short_lm_batch
from pipeline_fit import FittedProposalMixin
from rescue import observation_arrays
from model import encode, apply_update, geom


class _MatchingRefinementPipeline(ExactPipeline):
    def __init__(self, variant='spare', compact=None):
        super().__init__(variant, compact)

    def infer(self, query):
        start = time.perf_counter()
        if tuple(query.get('image_size', (1920, 1080))) != (1920, 1080):
            raise ValueError('Requires1920x1080')
        if len(query['points']) > 64:
            raise ValueError('At most64 observations')
        if not all(np.isfinite(float(p['confidence'])) for p in query['points']):
            raise ValueError('Finite confidence required')
        base = self.compact.base
        initial = base.retrieval(query)
        t1 = time.perf_counter()
        retrieved = self.compact.rescue(query, initial)
        t2 = time.perf_counter()
        obs, types, H = observation_arrays(query)
        K = H @ geom.K
        confidence = np.array([p['confidence'] for p in query['points']])
        allseeds = [dict(c, excluded_observation_index=None,
                         retained_observation_indices=list(range(len(obs))))
                    for c in retrieved['candidates']]
        original_count = len(allseeds)
        attempted = self.variant != 'control' and len(obs) >= 5
        reserve = {'control': 0, 'spare': 0, 'reserve4': 4, 'reserve8': 8}[self.variant]
        allowed = min(16, 16 - min(original_count, 16 - reserve)) if attempted else 0
        extra, ostats = (self.outlier_seeds(obs, types, H, allowed)
                         if allowed else ([], {}))
        allseeds = allseeds[:16 - len(extra)]
        seeds = allseeds + extra
        t3 = time.perf_counter()
        features = []
        before = []
        contexts = []
        stats = {}
        base.retrieval.begin_refinement(obs, types, K)
        for seed in seeds:
            ii = np.array(seed['retained_observation_indices'])
            q = np.array(seed['q'])
            context = MatchingContext(obs[ii], types[ii])
            contexts.append(context)
            a = base.retrieval.initial_assignment(q, ii)
            if a is None:
                a = assignment(q, context.xy, context.types, K, context=context)
            before.append(a)
            features.append(encode(q, obs[ii], types[ii], confidence[ii],
                                   a['uv'], a['visible'], K))
        t4 = time.perf_counter()
        t5 = t4
        calls = 0
        pool = []
        accepted = 0
        self.last_lm_histories = []
        trace = [] if getattr(self, 'capture_lm_trace', False) else None
        if seeds:
            tensors = [torch.from_numpy(np.stack([f[j] for f in features]))
                       for j in range(5)]
            if base.model.context_features == 19:
                rr = Rotation.from_rotvec(np.array([s['q'][:3] for s in seeds]))
                rr = rr.as_matrix()[:, :, :2].reshape(-1, 6).astype(np.float32)
                tensors[-1] = torch.cat([tensors[-1], torch.from_numpy(rr)], 1)
            with torch.no_grad():
                raw = base.model(*tensors).numpy()
            calls = 1
            t5 = time.perf_counter()

            # Decode all seeds without changing the model's one-batch call.
            parents = []
            chosen_states = []
            chosen_assignments = []
            chosen_guarded = []
            retained = []
            xy_by_candidate = []
            types_by_candidate = []
            for seed, d, a, context in zip(seeds, raw, before, contexts):
                q = np.array(seed['q'])
                ii = np.array(seed['retained_observation_indices'])
                xy, kinds = context.xy, context.types
                candidate = apply_update(q, d, K)
                chosen, new = q, a
                accepted_guard = False
                if physical_guard(candidate):
                    trial = assignment(candidate, xy, kinds, K,
                                       perform_strict=False, context=context)
                    if trial['cost'] < a['cost']:
                        chosen, new = candidate, trial
                        accepted += 1
                        accepted_guard = True
                parents.append(q)
                chosen_states.append(chosen)
                chosen_assignments.append(new)
                chosen_guarded.append(accepted_guard)
                retained.append(ii)
                xy_by_candidate.append(xy)
                types_by_candidate.append(kinds)

            refined = short_lm_batch(
                chosen_states, xy_by_candidate, types_by_candidate, K, steps=3,
                initial=chosen_assignments, contexts=contexts,
                retained_indices=retained, stats=stats, trace=trace)
            self.last_lm_histories = [history for _, _, history in refined]
            for idx, (seed, q, a, result) in enumerate(zip(seeds, parents, before,
                                                        refined)):
                chosen, new, history = result
                parent_guarded = physical_guard(q)
                final_guarded = True if chosen_guarded[idx] or any(history) else parent_guarded
                for state, status, source, guarded in [(q, a, 'parent', parent_guarded),
                                               (chosen, new, 'corrected', final_guarded)]:
                    if (not guarded or
                            not np.isfinite(status['cost']) or not status['strict']):
                        continue
                    pool.append(dict(
                        q=state.tolist(), observation_cost=status['cost'],
                        max_point_error_px=status['maxerror'], strict_inliers_5px=True,
                        strict_all_observed_5px=seed['excluded_observation_index'] is None,
                        excluded_observation_index=seed['excluded_observation_index'],
                        retained_observation_indices=seed['retained_observation_indices'],
                        source=source, parent_index=idx, family_id=seed['family_id'],
                        member_row=seed['member_row']))
        t6 = time.perf_counter()
        pool.sort(key=lambda p: (p['excluded_observation_index'] is not None,
                                 p['observation_cost'], p['parent_index'], p['source']))
        if self.variant in ('reserve4', 'reserve8'):
            original = [p for p in pool if p['excluded_observation_index'] is None]
            addition = [p for p in pool if p['excluded_observation_index'] is not None]
            quota = min(4, len(addition))
            pool = (original[:16 - quota] + addition[:quota] +
                    original[16 - quota:] + addition[quota:])
        output = []
        seen = set()
        for c in pool:
            key = tuple(np.round(c['q'], 9))
            if key not in seen:
                output.append(c)
                seen.add(key)
            if len(output) == 16:
                break
        out = dict(
            id=query['id'], variant=self.variant, candidates=output,
            input_candidate_count=len(seeds), original_seed_count=original_count,
            kept_original_seed_count=len(allseeds), outlier_seed_count=len(extra),
            model_calls=calls, model_accepted=accepted,
            original_returned_family_count=len(initial['retrieval']['family_ids']),
            rescue=retrieved['rescue'], outlier_attempted=attempted, outlier=ostats,
            seed_provenance=seeds, pretruncation_passing_count=len(pool))
        self.last_reuse_counts = dict(stats, **base.retrieval.last_carry_counts, corrected_guard_reuses=len(seeds))
        self.last_lm_trace = trace
        out['timing_ms'] = dict(
            original_retrieval=(t1 - start) * 1000,
            compact_rescue=(t2 - t1) * 1000,
            outlier_proposal=(t3 - t2) * 1000,
            refinement_output=(time.perf_counter() - t3) * 1000,
            feature_and_initial_geometry=(t4 - t3) * 1000,
            nn_pack_and_forward=(t5 - t4) * 1000,
            decoding_refinement_checks=(t6 - t5) * 1000,
            sort_dedup_output=(time.perf_counter() - t6) * 1000)
        out['timing_ms']['total'] = (time.perf_counter() - start) * 1000
        return out


class SingleOutlierPipeline(FittedProposalMixin, _MatchingRefinementPipeline):
    """All independently testable stages, composed without editing prior files."""
    pass
