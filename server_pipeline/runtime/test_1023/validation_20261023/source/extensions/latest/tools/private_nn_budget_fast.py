"""88 localized observation of the installed original short_lm_batch call.

Same NN hook/result/failure contracts as private_nn_budget. This class never
sets a process profile hook. All accounting remains inside measured inference.
"""
import contextlib,functools,inspect
from private_nn_budget import NNBatchAudit as OriginalNNBatchAudit


class NNBatchAudit(OriginalNNBatchAudit):
    def __init__(self,engine):
        super().__init__(engine)
        from pipeline_visible import _RotationBatchPipeline
        self.lm_namespace=_RotationBatchPipeline.infer.__globals__
        assert self.lm_namespace['short_lm_batch'] is self.lm_function
        parameters=list(inspect.signature(self.lm_function).parameters.values())
        assert [p.name for p in parameters[:6]]==['qarray','xy_by_candidate','types_by_candidate','Kroi','steps','initial']
        self.lm_default_steps=parameters[4].default
        self.lm_default_initial=parameters[5].default
        self._fast_active=False

    @contextlib.contextmanager
    def observe(self):
        if self._fast_active:self.fail('Nested fast audit contexts are unsupported')
        namespace=self.lm_namespace
        original=namespace['short_lm_batch']
        if original is not self.lm_function:self.fail('Installed original short_lm_batch changed before observation')
        self.batches=[];self.lm_calls=[];self._fast_active=True
        handle=None
        @functools.wraps(original)
        def observed(*args,**kwargs):
            qarray=args[0] if args else kwargs['qarray']
            steps=args[4] if len(args)>4 else kwargs.get('steps',self.lm_default_steps)
            initial=args[5] if len(args)>5 else kwargs.get('initial',self.lm_default_initial)
            row=dict(source_file=original.__code__.co_filename,configured_steps=int(steps),candidate_count=len(qarray),
                     initial_slots_available=None if initial is None else [None if a is None else a['slots'] is not None for a in initial],
                     observation_method='one direct wrapper around installed original global function; no sys.setprofile')
            row['frame_identity']=id(row)
            self.lm_calls.append(row)
            # Forward the identical argument objects exactly once. Never copy,
            # replace, reorder or inspect numeric contents of solver inputs.
            answer=original(*args,**kwargs)
            row.update(returned=True,history_lengths=[len(item[2]) for item in answer],
                       final_slots_available=[item[1]['slots'] is not None for item in answer],
                       histories=[[bool(value) for value in item[2]] for item in answer],
                       last_iteration_variable=None,
                       local_iteration_observation='not captured without Python profiling; never inferred from history')
            return answer
        try:
            handle=self.model.register_forward_pre_hook(self.before)
            namespace['short_lm_batch']=observed
            yield self
        finally:
            namespace['short_lm_batch']=original
            try:
                if handle is not None:handle.remove()
            finally:self._fast_active=False
