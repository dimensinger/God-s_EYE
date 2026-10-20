"""Observe the original main model forward; never change inputs or outputs."""
import contextlib,json,sys
from pathlib import Path

class NNBatchAudit:
    def __init__(self,engine):
        self.engine=engine
        self.model=engine.compact.base.model
        self.batches=[]
        self.lm_calls=[];self.previous_profile=None;self.failure_dir=None
        from pipeline_visible import _RotationBatchPipeline
        self.lm_function=_RotationBatchPipeline.infer.__globals__['short_lm_batch']
        self.lm_code=self.lm_function.__code__

    def fail(self,message,details=None):
        if self.failure_dir is not None:
            self.failure_dir.mkdir(parents=True,exist_ok=True)
            name='audit_failure_'+str(len(list(self.failure_dir.glob('audit_failure_*.json')))).zfill(4)+'.json'
            with (self.failure_dir/name).open('x',encoding='utf-8') as stream:
                json.dump(dict(error=message,batches=self.batches,lm_calls=self.lm_calls,details=details),stream,indent=2)
        raise AssertionError(message)

    def hook(self,frame,event,arg):
        local=frame.f_locals
        if frame.f_code is self.lm_code:
            if event=='call':
                initial=local.get('initial')
                self.lm_calls.append(dict(frame_identity=id(frame),source_file=frame.f_code.co_filename,
                    configured_steps=int(local['steps']),candidate_count=len(local['qarray']),
                    initial_slots_available=None if initial is None else [None if a is None else a['slots'] is not None for a in initial]))
            elif event=='return':
                row=next((r for r in reversed(self.lm_calls) if r['frame_identity']==id(frame)),None)
                if row is not None and arg is not None:
                    row.update(returned=True,history_lengths=[len(item[2]) for item in arg],
                        final_slots_available=[item[1]['slots'] is not None for item in arg],
                        last_iteration_variable=local.get('iteration'),
                        histories=[[bool(value) for value in item[2]] for item in arg])
        if self.previous_profile is not None:self.previous_profile(frame,event,arg)

    def before(self,module,inputs):
        if module is not self.model:self.fail('Unexpected model hook')
        shapes=[list(value.shape) for value in inputs]
        if not shapes or any(not shape for shape in shapes):self.fail('Expected batched main model inputs')
        rows=shapes[0][0]
        if not 1<=rows<=16 or any(shape[0]!=rows for shape in shapes):self.fail('Main NN input budget changed',dict(shapes=shapes))
        self.batches.append(dict(rows=rows,input_shapes=shapes))
        if len(self.batches)>1:self.fail('More than one main NN forward in a frame')
        # Returning None preserves the exact original tensor arguments.

    @contextlib.contextmanager
    def observe(self):
        self.batches=[]
        self.lm_calls=[]
        handle=self.model.register_forward_pre_hook(self.before)
        self.previous_profile=sys.getprofile();sys.setprofile(self.hook)
        try:yield self
        finally:
            sys.setprofile(self.previous_profile);handle.remove()

    def result(self,prediction):
        seeds=int(prediction['input_candidate_count'])
        expected=int(seeds>0)
        histories=self.engine.last_lm_histories
        lengths=[len(row) for row in histories]
        details=dict(prediction_id=prediction.get('id'),input_candidate_count=seeds,history_lengths=lengths)
        if len(self.batches)!=expected or int(prediction['model_calls'])!=expected:self.fail('Main NN forward count differs from original output',details)
        if seeds and self.batches[0]['rows']!=seeds:self.fail('NN rows differ from actual seeds',details)
        if not 0<=seeds<=16 or len(lengths)!=seeds or any(not 0<=length<=3 for length in lengths):self.fail('LM histories exceed original maximum of three updates',details)
        if len(self.lm_calls)!=expected or any(call['configured_steps']!=3 or call['candidate_count']!=seeds or not call.get('returned') for call in self.lm_calls):
            self.fail('Original LM call count, steps argument or candidate count differs',details)
        if expected and self.lm_calls[0]['history_lengths']!=lengths:self.fail('Observed LM histories differ from original output',details)
        return dict(actual_model_batches=len(self.batches),actual_model_rows=sum(row['rows'] for row in self.batches),
            batches=self.batches,input_candidate_count=seeds,original_reported_model_calls=prediction['model_calls'],
            lm_history_lengths=lengths,original_configured_maximum_steps=3,actual_candidate_update_attempts=sum(lengths),
            actual_lm_calls=self.lm_calls,
            history_contract='Only candidates whose current assignment slots exist append history; original active-empty early stop preserved. Length0..3 is valid.',
            observation_only=True,additional_model_calls=0,additional_LM_calls=0)
