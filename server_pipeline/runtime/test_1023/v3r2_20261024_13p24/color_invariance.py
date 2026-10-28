"""D4 probability average, preserving RGB/mask pixels and model weights."""
import numpy as np
def install(predictor):
 original=predictor.predict
 def predict(patches):
  x=np.asarray(patches);n=len(x)
  variants=[np.rot90(x,k,axes=(2,3)) for k in range(4)]
  variants += [v[:,:,:,::-1] for v in variants]
  p=original(np.ascontiguousarray(np.concatenate(variants))).reshape(8,n,7)
  averaged=p.mean(axis=0,dtype=np.float64).astype(np.float32)
  predictor.last_augmentation_audit=dict(patches=n,orientation_sensitive=int(np.sum(np.any(p.argmax(2)!=p[0].argmax(1)[None],axis=0))),changed_top1=int(np.sum(averaged.argmax(1)!=p[0].argmax(1))))
  predictor.last_patches=x.copy();predictor.last_probabilities=averaged.copy()
  return averaged
 predictor.predict=predict
 predictor.info['augmentation']='D4 mean probabilities; exact pixel permutations; same weights; no threshold change'
