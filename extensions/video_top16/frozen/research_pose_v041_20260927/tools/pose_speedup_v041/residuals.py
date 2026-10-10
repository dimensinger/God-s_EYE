"""Same radial Huber objective with two residual components per observation."""
import numpy as np
def vector_huber(displacement,weight):
    z=np.asarray(displacement,float)/3.;r=np.linalg.norm(z,axis=-1)
    factor=np.ones_like(r);large=r>1
    factor[large]=np.sqrt(2*r[large]-1)/r[large]
    return z*factor[:,None]*np.sqrt(weight)[:,None]
def vector_unmatched(weight):
    result=np.zeros((len(weight),2));result[:,0]=np.sqrt(2*(20/3-.5)*weight);return result
