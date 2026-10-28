"""Anonymous white-cube quarter-turn representation, never a color-ID transform.

Only canonicalize BETWEEN fixed-correspondence optimizations. Wrapping during a
least-squares step permutes corner indices and makes its residual discontinuous.
"""
import numpy as np

def canonicalize_q_angles(q):
    result=np.asarray(q,dtype=float).copy()
    outside=(result[6:] < -np.pi/4)|(result[6:] > np.pi/4)
    angles=result[6:]
    angles[outside]=(angles[outside]+np.pi/4)%(np.pi/2)-np.pi/4
    return result
