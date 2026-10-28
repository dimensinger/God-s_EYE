"""Read-only source adapter for A development; no server or production writes.

Preserves the Python/NumPy scalar reference, including owner exclusion and exact
tolerance branches. Optional H backends compile identical scalar source loops.
Source provenance is retained in source_manifest.json. ROI modes are explicit.
"""
from pathlib import Path
import ast, itertools, math, os, importlib.util
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT/'cube_direct4/source/remote/artifacts/research_candidate_range_F_20261010/server_8190w_v1/source'
RAW_ORDER=('Rx','Ry','Rz','r_mm','alpha','beta','theta1','theta2')
INTERFACE_ORDER=('Rx','Ry','Rz','theta1','theta2','alpha','beta','r_mm')
RAW_TO_INTERFACE=(0,1,2,6,7,4,5,3)

def load_geometry(source=SOURCE):
    ns={'np':np,'math':math,'itertools':itertools}
    exec(compile((source/'geometry_roi.py').read_text(),str(source/'geometry_roi.py'),'exec'),ns)
    return ns

def load_core(source=SOURCE):
    model=ast.parse((source/'core/utils/cube_model.py').read_text())
    nodes=[]
    for n in model.body:
        names=[n.target.id] if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) else []
        if names and names[0] in ('HALF','CORNERS_3D_BASE','CENTERS_3D'):nodes.append(n)
    ns={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),'reviewed_cube_constants','exec'),ns)
    core=ast.parse((source/'compiled_core.py').read_text())
    defs=[]
    for n in core.body:
        if isinstance(n,ast.FunctionDef):
            n.decorator_list=[];defs.append(n)
    exec(compile(ast.fix_missing_locations(ast.Module(body=defs,type_ignores=[])),'reviewed_scalar_core','exec'),ns)
    vals=ns['_constants']()
    ns.update(zip(('COORDS','LOCAL','TRI','CORNERS','CENTERS','OWNERS'),vals))
    ns['LOCAL']=np.array(list(itertools.product([-.5,.5],repeat=3)))
    return ns
D=load_geometry()
C_REFERENCE=load_core()
C=C_REFERENCE
_BACKEND_MODULE=None
_BACKEND_INFO=None

def _backend_module():
    global _BACKEND_MODULE
    if _BACKEND_MODULE is None:
        path=ROOT/'artifacts/joint_partition_v1/continuation/H/compiled_backend.py'
        spec=importlib.util.spec_from_file_location('_joint_geometry_backend',path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        _BACKEND_MODULE=mod
    return _BACKEND_MODULE

def set_backend(mode='auto'):
    """Select an exact backend; auto keeps ray-only and may fall back on load error."""
    global C,_BACKEND_INFO
    if mode not in ('reference','compiled','compiled_helpers','auto'):raise ValueError('Unknown geometry backend')
    backend=_backend_module();error=None
    if mode=='reference':selected='reference';candidate=C_REFERENCE
    else:
        try:
            selected='compiled_helpers' if mode=='compiled_helpers' else 'compiled'
            candidate=backend.build(C_REFERENCE,SOURCE,helpers=selected=='compiled_helpers')
        except (ImportError,RuntimeError) as exc:
            if mode!='auto':raise RuntimeError('Compiled geometry backend unavailable') from exc
            candidate=C_REFERENCE;selected='reference';error=f'{type(exc).__name__}: {exc}'
    info=backend.fingerprint(C_REFERENCE,SOURCE,selected)
    info.update(requested_backend=mode,load_error=error)
    C=candidate;_BACKEND_INFO=info
    return backend_info()

def backend_info():
    return dict(_BACKEND_INFO) if _BACKEND_INFO is not None else {'backend':'reference','cache_token':'uninitialized_reference'}

def warmup_backend():
    """Dispatch a separate ray fixture so first compilation is timed explicitly."""
    import time
    start=time.perf_counter()
    C['_ray_hit'](np.array([0.,0.,1.]),np.zeros((27,8,3)),C['TRI'],np.int64(0))
    signatures={name:[str(s) for s in getattr(C[name],'nopython_signatures',[])] for name in backend_info()['compiled_functions']}
    if backend_info()['backend']=='compiled_helpers':
        model=np.array([1.,2.,3.]);R=np.eye(3);q=np.array([0.,0.,0.,0.,0.,30.,0.,0.])
        C['_camera'](model,R,q);C['_turn_z'](model,1.,0.);C['_dot'](model,model)
        signatures={name:[str(s) for s in getattr(C[name],'nopython_signatures',[])] for name in backend_info()['compiled_functions']}
    return dict(seconds=time.perf_counter()-start,backend=backend_info()['backend'],
                compiled_signatures=[str(s) for s in getattr(C['_ray_hit'],'nopython_signatures',[])],
                per_function_signatures=signatures)

set_backend(os.environ.get('JOINT_GEOMETRY_BACKEND','auto'))
K=D['REFERENCE_K']

def to_interface(raw):return np.asarray(raw)[...,RAW_TO_INTERFACE]
def to_raw(interface):return np.asarray(interface)[...,np.argsort(RAW_TO_INTERFACE)]
def raw_to_internal(raw):
    p=np.asarray(raw,float)
    return np.r_[Rotation.from_matrix(D['rotation'](p[:3])).as_rotvec(),D['translation_mm'](p[3],p[4:6])/(56/3),np.radians(p[6:])]
def apply_H(points,H):
    z=np.c_[points,np.ones(len(points))]@np.asarray(H).T
    return z[:,:2]/z[:,2:]
def roi_transforms(box):
    box=np.asarray(box);center=(box[:2]+box[2:])/2;side=np.max(box[2:]-box[:2]);gain=320/(1.5*side)
    H=np.array([[gain,0,-gain*(center[0]-.75*side)],[0,gain,-gain*(center[1]-.75*side)],[0,0,1.]])
    integer=D['square_roi'](box,center,1.5*side,max_length=math.ceil(1.5*side)+2)
    return H,np.asarray(integer['A_original_to_roi320']),integer

def project_raw(raw,Kframe=K,image_wh=(1920,1080),with_visibility=True):
    p=np.asarray(raw,float);q=raw_to_internal(p)
    geom=D['project'](dict(R_deg=p[:3],r_mm=p[3],ray_deg=p[4:6],theta_deg=p[6:]),Kframe,image_wh)
    if geom['bbox_xyxy'] is None:return {'geometry':geom}
    if with_visibility:
        uv,mask,near=C['_state'](q,np.asarray(Kframe,float),np.asarray(image_wh,float),*[C[k] for k in ('COORDS','LOCAL','TRI','CORNERS','CENTERS','OWNERS')])
    else:
        uv,_=C['_project_jacobian'](q,np.asarray(Kframe,float),C['CORNERS'],C['CENTERS']);mask=None;near=None
    Hc,Hi,roi=roi_transforms(geom['bbox_xyxy'])
    return dict(raw=p,q=q,uv_frame=uv,visible_mask=mask,near=near,geometry=geom,H_continuous=Hc,H_integer=Hi,roi_integer=roi,uv_continuous=apply_H(uv,Hc),uv_integer=apply_H(uv,Hi))

def project_fixed_roi_q(q,H,Kframe=K):
    """Projection and Jacobian for FIXED observed ROI; q=rotvec, t in cubies, layers radians."""
    return C['_project_jacobian'](np.asarray(q,float),np.asarray(H)@Kframe,C['CORNERS'],C['CENTERS'])

def library_to_observation_H(Hlib,Hobs,Kobs,Kref=K):
    """Same camera frame and same physical R,t; recovers exact pixel prediction.

    Requires each library seed's own Hlib and calibrated K. Does not estimate
    an unknown new pose or undo camera extrinsic changes.
    """
    return np.asarray(Hobs)@np.asarray(Kobs)@np.linalg.inv(Kref)@np.linalg.inv(Hlib)

def normalized_candidate_projection(raw):
    """Moving own-bbox normalization objective H(q); finite-difference only.

    This differs from physical fixed-observation ROI projection. Its Jacobian
    includes variation of bbox center/length and is piecewise nonsmooth.
    """
    return project_raw(raw,with_visibility=False)['uv_continuous']

def normalized_candidate_numerical_jacobian(raw,steps=None):
    p=np.asarray(raw,float)
    if steps is None:steps=np.array([1e-4]*3+[1e-3]+[1e-4]*4)
    J=np.empty((14,2,8))
    for j,h in enumerate(steps):
        d=np.zeros(8);d[j]=h
        J[:,:,j]=(normalized_candidate_projection(p+d)-normalized_candidate_projection(p-d))/(2*h)
    return J
