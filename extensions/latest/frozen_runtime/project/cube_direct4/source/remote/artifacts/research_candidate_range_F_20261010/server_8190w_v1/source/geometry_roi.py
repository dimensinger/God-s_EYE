"""D research geometry and square ROI. No recognition threshold defaults."""
import itertools
import math
import numpy as np

EPS = 1e-6
REFERENCE_K = np.array([[1400., 0., 960.], [0., 1400., 540.], [0., 0., 1.]])

class ConditionalDomain:
    """Exact ideal-polyhedron ray domain using four cached support values.

    Reference pinhole only. Angular intervals describe inclusive mathematical
    boundaries; projection's epsilon policy still reports boundary separately.
    """
    def __init__(self, R_deg, theta_deg):
        self.points = vertices_mm(theta_deg) @ rotation(R_deg).T
        self.a=768/1400.;self.b=432/1400.
        self.planes=np.array([[1,0,-self.a],[-1,0,-self.a],[0,1,-self.b],[0,-1,-self.b]])
        self.support=(self.points@self.planes.T).max(0)
        self.point_planes=self.points@self.planes.T
        self.depth_required=max(0.,float(-self.points[:,2].min()))

    def contains_ray(self,r_mm,alpha_deg,beta_deg):
        t=translation_mm(r_mm,[alpha_deg,beta_deg])
        margin=-t@self.planes.T-self.support
        return bool(t[2] > self.depth_required and np.all(margin >= -1e-10))

    def beta_interval_deg(self,r_mm,alpha_deg):
        """Closed beta interval at supplied alpha; None means no legal beta.

        For u=tan(alpha), v=tan(beta), s=sqrt(1+u²+v²),
        require r(a-u)/s>=Hright, r(a+u)/s>=Hleft,
        r(b-v)/s>=Hbottom, r(b+v)/s>=Htop and r/s>depth.
        With gamma=atan(v/sqrt(1+u²)), y conditions become sine bounds.
        """
        if not math.isfinite(r_mm) or r_mm<=0 or not math.isfinite(alpha_deg) or abs(alpha_deg)>=90:
            raise ValueError('positive r and finite forward alpha required')
        u=math.tan(math.radians(alpha_deg));c=1+u*u
        if abs(u)>self.a+1e-14:return None
        limits=[]
        for available,H in [(self.a-u,self.support[0]),(self.a+u,self.support[1])]:
            if available<0:return None
            limits.append((r_mm*available/H)**2-c)
        if self.depth_required>0:
            limits.append((r_mm/self.depth_required)**2-c)
        square_limit=min(limits)
        if square_limit < -1e-12:return None
        vmax=min(self.b,math.sqrt(max(0.,square_limit)))
        bscaled=self.b/math.sqrt(c);phi=math.atan(bscaled);m=math.sqrt(1+bscaled*bscaled)
        right=self.support[2]/(r_mm*m);left=self.support[3]/(r_mm*m)
        if max(right,left)>1:return None
        gamma_low=max(-math.atan(vmax/math.sqrt(c)),math.asin(left)-phi)
        gamma_high=min(math.atan(vmax/math.sqrt(c)),phi-math.asin(right))
        if gamma_low>gamma_high+1e-14:return None
        return [math.degrees(math.atan(math.sqrt(c)*math.tan(g))) for g in [gamma_low,gamma_high]]

    def classify_ray(self,r_mm,alpha_deg,beta_deg):
        """Apply A's pixel/depth boundary policy using cached geometry; no bbox."""
        t=translation_mm(r_mm,[alpha_deg,beta_deg])
        depths=self.points[:,2]+t[2]
        if depths.min()<=EPS:
            return 'OUTSIDE' if depths.min() < -EPS else 'NEAR_BOUNDARY'
        margins=(-self.point_planes-t@self.planes.T)*1400/depths[:,None]
        if margins.min() < -EPS:return 'OUTSIDE'
        if margins.min() <= EPS:return 'NEAR_BOUNDARY'
        return 'INSIDE'

    def legal_grid_rows(self,r_mm,alpha_grid_deg,beta_grid_deg):
        """Select indices on the caller's unchanged common angular grid.

        No new spacing, pose enumeration or stored51M-domain table.
        A final cached-support check treats floating endpoint rounding explicitly.
        """
        rows=[]
        for ia,alpha in enumerate(alpha_grid_deg):
            interval=self.beta_interval_deg(r_mm,float(alpha))
            indices=[];boundary=[]
            if interval is not None:
                for ib,beta in enumerate(beta_grid_deg):
                    if interval[0]-1e-12<=beta<=interval[1]+1e-12:
                        state=self.classify_ray(r_mm,float(alpha),float(beta))
                        if state=='INSIDE':indices.append(ib)
                        elif state=='NEAR_BOUNDARY':boundary.append(ib)
            rows.append(dict(alpha_index=ia,alpha_deg=float(alpha),beta_interval_deg=interval,beta_indices=indices,boundary_beta_indices=boundary))
        return rows

def rotation(euler_deg):
    x, y, z = np.radians(euler_deg)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return np.array([[cz,-sz,0],[sz,cz,0],[0,0,1.]]) @ np.array([[cy,0,sy],[0,1.,0],[-sy,0,cy]]) @ np.array([[1.,0,0],[0,cx,-sx],[0,sx,cx]])

def vertices_mm(theta_deg):
    # All 27 ideal full cubies, including hidden corners; each layer rotates rigidly.
    offsets = np.array(list(itertools.product([-.5,.5], repeat=3)))
    out = []
    for center in itertools.product([-1.,0.,1.], repeat=3):
        p = offsets + center
        angle = -theta_deg[0] if center[2] == 1 else theta_deg[1] if center[2] == -1 else 0
        out.append(p @ rotation([0,0,angle]).T)
    return np.concatenate(out) * (56./3.)

def translation_mm(r_mm, ray_deg):
    if not math.isfinite(r_mm) or r_mm <= 0 or any(not math.isfinite(a) or abs(a) >= 90 for a in ray_deg):
        raise ValueError('r must be positive mm and forward ray angles strictly within +/-90deg')
    direction = np.array([math.tan(math.radians(ray_deg[0])), math.tan(math.radians(ray_deg[1])), 1.])
    return r_mm * direction / np.linalg.norm(direction)

def project(case, K=REFERENCE_K, image_wh=(1920,1080)):
    K = np.asarray(K, float)
    if K.shape != (3,3) or not np.isfinite(K).all() or not np.allclose(K[2], [0,0,1]) or K[0,0] <= 0 or K[1,1] <= 0:
        raise ValueError('explicit finite pinhole K required; distorted camera must be rectified first')
    t = np.asarray(case['override_translation_mm'],float) if 'override_translation_mm' in case else translation_mm(case['r_mm'],case['ray_deg'])
    cam = vertices_mm(case['theta_deg']) @ rotation(case['R_deg']).T + t
    depth = float(cam[:,2].min())
    if depth <= EPS:
        return dict(classification='OUTSIDE' if depth < -EPS else 'NEAR_BOUNDARY', bbox_xyxy=None, min_depth_mm=depth, t_mm=t.tolist())
    h = cam @ K.T
    xy = h[:,:2] / h[:,2,None]
    box = np.r_[xy.min(0),xy.max(0)]
    w, hgt = image_wh
    margin = np.array([box[0]-.1*w,box[1]-.1*hgt,.9*w-box[2],.9*hgt-box[3]])
    state = 'OUTSIDE' if margin.min() < -EPS else 'NEAR_BOUNDARY' if margin.min() <= EPS else 'INSIDE'
    area = float(np.prod(box[2:]-box[:2]))
    gain = min(1920/w,1080/hgt)
    return dict(classification=state,bbox_xyxy=box.tolist(),min_depth_mm=depth,t_mm=t.tolist(),
                full_entity_bbox_area_native_px2=area,full_entity_bbox_area_reference1080p_px2=area*gain**2,
                full_entity_bbox_area_reference1080p_fraction=area*gain**2/(1920*1080),
                complete_surface_xy=xy)

def lmin(box, center):
    xmin,ymin,xmax,ymax = box
    cx,cy = center
    return 2*max(cx-xmin,xmax-cx,cy-ymin,ymax-cy)

def square_roi(box, center, requested_length, max_length=None):
    if not np.isfinite([*box,*center,requested_length]).all() or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('finite positive bbox and length required')
    minimum = lmin(box,center)
    if requested_length < minimum:
        return dict(state='REJECT',reason='REQUEST_BELOW_LMIN',Lmin=minimum)
    length = math.ceil(requested_length)
    # ceil(Lmin) alone can lose a fraction of a pixel after floor(origin).
    for _ in range(4):
        origin = np.floor(np.asarray(center)-length/2).astype(int)
        high = origin+length
        if np.all(origin <= np.asarray(box[:2])) and np.all(high >= np.asarray(box[2:])):
            break
        length += 1
    else:
        raise RuntimeError('integer containment failed')
    if max_length is not None and length > max_length:
        return dict(state='REJECT',reason='UPPER_BELOW_INTEGER_CONTAINMENT',Lmin=minimum,required_integer_length=length)
    gain=320./length
    affine=np.array([[gain,0,-gain*origin[0]],[0,gain,-gain*origin[1]],[0,0,1.]])
    return dict(state='ACCEPT',Lmin=minimum,length=length,xyxy=[*origin.tolist(),*high.tolist()],A_original_to_roi320=affine.tolist())

def fixed_reference320(box):
    length=float(max(np.asarray(box[2:])-box[:2]))
    center=(np.asarray(box[:2])+box[2:])/2
    gain=320./length
    return np.array([[gain,0,-gain*(center[0]-length/2)],[0,gain,-gain*(center[1]-length/2)],[0,0,1.]])

def research_quality_decision(projection, quality, center):
    """Only a supplied, scoped B interval can produce a research decision."""
    if projection['classification'] != 'INSIDE':
        return dict(state='REJECT' if projection['classification']=='OUTSIDE' else 'BOUNDARY_REVIEW',reason='GEOMETRY')
    if quality is None:
        return dict(state='PENDING_B',area_interval=None,ROI_upper_px=None)
    if quality.get('status') != 'PARENT_REVIEWED_RESEARCH_INTERVAL':
        return dict(state='PENDING_QUALITY_STANDARD_AND_MAPPING',area_interval=None,ROI_upper_px=None,observations_available=True)
    if quality.get('area_axis') != 'annotation_bbox_mapped_area_over_1080p' or quality.get('camera_mapping') != 'REFERENCE_PINHOLE_COMPATIBLE':
        return dict(state='INCOMPARABLE',reason='AREA_OR_CAMERA_MAPPING')
    # Geometric full bbox vs manual box remains a proxy, never physical pose GT.
    interval = quality['minimum_area_fraction_interval']
    if not 0 < interval[0] <= interval[1] <= 1:
        raise ValueError('area interval must be in (0,1]')
    area = projection['full_entity_bbox_area_reference1080p_fraction']
    state = 'RESEARCH_ABOVE_INTERVAL' if area >= interval[1] else 'RESEARCH_BELOW_INTERVAL' if area < interval[0] else 'RESEARCH_TRANSITION'
    occupancy = quality.get('minimum_occupancy_interval')
    bounds = None
    if occupancy is not None:
        if not 0 < occupancy[0] <= occupancy[1] <= 1:
            raise ValueError('occupancy interval must be in (0,1]')
        # Higher occupancy floor gives the stricter edge bound.
        a = projection['full_entity_bbox_area_native_px2']
        bounds = [math.sqrt(a/occupancy[1]), math.sqrt(a/occupancy[0])]
    return dict(state=state,ROI_upper_px_interval=bounds,Lmin=lmin(projection['bbox_xyxy'],center),final_usable=False)

def sample_roi(box, center, upper_length, rng, distribution='uniform_edge', max_attempts=32):
    """Explicit finite sampler; center offsets are supplied, never silently clipped."""
    if not math.isfinite(upper_length) or upper_length <= 0 or max_attempts <= 0:
        raise ValueError('explicit finite positive ROI upper bound and attempt budget required')
    minimum=lmin(box,center)
    lower=square_roi(box,center,minimum)
    if lower['length'] > upper_length:
        return dict(state='REJECT',reason='UPPER_BELOW_INTEGER_CONTAINMENT',attempts=0,Lmin=minimum,required_integer_length=lower['length'])
    # Sample only an explicitly declared conditional distribution above integer-feasible lower bound.
    lo=float(lower['length']);hi=float(math.floor(upper_length))
    for attempt in range(1,max_attempts+1):
        u=float(rng.uniform())
        if distribution=='uniform_edge':
            length=lo+u*(hi-lo)
        elif distribution=='log_uniform_edge':
            length=math.exp(math.log(lo)+u*(math.log(hi)-math.log(lo)))
        elif distribution=='uniform_occupancy':
            area=(box[2]-box[0])*(box[3]-box[1])
            occupancy=area/hi**2+u*(area/lo**2-area/hi**2)
            length=math.sqrt(area/occupancy)
        else:
            raise ValueError('unknown sampling distribution')
        result=square_roi(box,center,length,upper_length)
        if result['state']=='ACCEPT':
            result.update(attempts=attempt,distribution=distribution,continuous_requested_length=length,conditioning='integer feasible interval; center offset unchanged')
            return result
    return dict(state='REJECT',reason='FINITE_SAMPLING_BUDGET',attempts=max_attempts)

def paired_study_cell_state(projection, cell, declared_path, declared_detail_multiplier):
    """Executable observational mask, with caller-declared study conditions.

    Does not infer recognition from geometry; full entity bbox is explicitly
    a proxy for B's manual rectangle. Unknown cells are retained as unknown.
    """
    if projection['classification']!='INSIDE':
        return dict(state='GEOMETRY_'+projection['classification'])
    if cell['path']!=declared_path or cell['detail_multiplier']!=declared_detail_multiplier:
        return dict(state='STUDY_CONDITION_MISMATCH')
    lo,hi=cell['area_fraction_interval'];area=projection['full_entity_bbox_area_reference1080p_fraction']
    if lo is None or area<lo or (hi is not None and area>=hi):
        return dict(state='OUTSIDE_THIS_STUDY_CELL_NOT_GEOMETRY_REJECTED')
    return dict(state='AREA_PROXY_'+cell['research_state'],recognition_proven=False,
        conditions='B single-instance same-frame paired condition only; physical camera/background mapping remains a declared research approximation',
        research_geometry_retained=True)
