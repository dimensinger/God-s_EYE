"""Propagate fitted model constraints into color-stage uncertainty."""
def install():
 from core.module_c_pose.top16_solver import Top16GeometrySolver
 original=Top16GeometrySolver.process
 def process(self,obs):
  original(self,obs)
  candidates=self.last_result['prediction']['candidates']
  if not candidates or 'model_selection' not in candidates[0]:return
  model=candidates[0]['model_selection'];active=model['active_layers']
  obs.unreliable_layers={name for i,name in enumerate(['U','D']) if name in (obs.unreliable_layers or set()) and i+6 in active}
  obs.pose_reliability=dict(obs.pose_reliability,model_parameters=model['parameters'],active_layers=active,fixed_layer_uncertainty_propagated=True)
 Top16GeometrySolver.process=process
