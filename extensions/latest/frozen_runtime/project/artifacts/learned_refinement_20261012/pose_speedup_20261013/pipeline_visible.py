"""Separate trial-projection variant with batched independent SO(3) updates.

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
from refine_matching import MatchingContext
from refine_visible_trial import assignments_batch
from refine_visible_rotation import short_lm_batch, apply_update_batch
from pipeline_fit import FittedProposalMixin
from rescue import observation_arrays
from model import encode, geom


class _RotationBatchPipeline(ExactPipeline):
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
        parent_states = []
        retained = []
        missing = []
        for i, seed in enumerate(seeds):
            ii = np.array(seed['retained_observation_indices'])
            q = np.array(seed['q'])
            context = MatchingContext(obs[ii], types[ii])
            contexts.append(context)
            parent_states.append(q)
            retained.append(ii)
            a = base.retrieval.initial_assignment(q, ii)
            before.append(a)
            if a is None:
                missing.append(i)
        if missing:
            prepared = assignments_batch(
                [parent_states[i] for i in missing],
                [contexts[i].xy for i in missing],
                [contexts[i].types for i in missing], K,
                contexts=[contexts[i] for i in missing], stats=stats)
            for i, status in zip(missing, prepared):
                before[i] = status
        for q, ii, a, context in zip(parent_states, retained, before, contexts):
            features.append(encode(q, context.xy, context.types, confidence[ii],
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

            # Scalar updates and guards retain seed order; every valid network
            # suggestion receives its own projection and matching in one group.
            parents = parent_states
            chosen_states = list(parents)
            chosen_assignments = list(before)
            chosen_guarded = [False] * len(seeds)
            xy_by_candidate = [context.xy for context in contexts]
            types_by_candidate = [context.types for context in contexts]
            suggestions = apply_update_batch(np.stack(parents), raw, K)
            stats['batched_suggestion_rotation_calls'] = 1
            valid_ids = []
            for i, candidate in enumerate(suggestions):
                if physical_guard(candidate):
                    valid_ids.append(i)
            if valid_ids:
                prepared = assignments_batch(
                    [suggestions[i] for i in valid_ids],
                    [xy_by_candidate[i] for i in valid_ids],
                    [types_by_candidate[i] for i in valid_ids], K,
                    perform_strict=False,
                    contexts=[contexts[i] for i in valid_ids], stats=stats)
                for i, trial in zip(valid_ids, prepared):
                    if trial['cost'] < before[i]['cost']:
                        chosen_states[i] = suggestions[i]
                        chosen_assignments[i] = trial
                        chosen_guarded[i] = True
                        accepted += 1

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


class VisibilityBase(FittedProposalMixin, _RotationBatchPipeline):
    """All independently testable stages, composed without editing prior files."""
    pass

from pipeline_proposal_arrays import ProposalArraysMixin
class SingleOutlierPipeline(ProposalArraysMixin, VisibilityBase):
    """Final composition, all prior validated modules untouched."""
    pass
