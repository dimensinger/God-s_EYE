"""Experimental frame-outlier tolerance, with the existing noise-budget scale."""
import numpy as np
from experiment_1024_support import run_fresh_search as original_search
def install_loss(ns):
 original=ns.observation_loss
 tables={}
 def robust(mismatches,config):
  key=(config.outlier_budget,config.outlier_cost,config.mismatch_cost)
  if key not in tables:
   linear=original(np.arange(55),config);scale=config.mismatch_cost*max(1,config.outlier_budget)
   tables[key]=np.zeros_like(linear) if scale==0 else scale*np.log1p(linear/scale)
  return tables[key][np.asarray(mismatches,dtype=np.int64)]
 ns.observation_loss=robust
def run_fresh_search(*args,**kwargs):
 from core.temporal.beam_core import noise_tolerant_search as ns
 install_loss(ns)
 result=original_search(*args,**kwargs)
 result['observation_loss_version']='log compression scaled by existing outlier budget and mismatch cost'
 return result
