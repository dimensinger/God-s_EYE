"""Observation-only LA_SELECT_T: change only the three correspondences."""
import itertools
import numpy as np
from tools.pose_speedup_v031.c0_proposal import ProposalIndex

def choose_triple(matches,xyz,xy):
    choices=sorted(matches,key=lambda item:item[2],reverse=True)[:8]
    valid=[]
    for group in itertools.combinations(choices,3):
        image=np.asarray([xy[i] for i,_,_ in group]);obj=np.asarray([xyz[j] for _,j,_ in group])
        a,b=image[1]-image[0],image[2]-image[0]
        image_area=abs(a[0]*b[1]-a[1]*b[0])/2
        object_area=np.linalg.norm(np.cross(obj[1]-obj[0],obj[2]-obj[0]))/2
        if image_area<4. or object_area<1e-4:continue
        score=np.prod([max(p,1e-9) for _,_,p in group])**(1/3)*np.sqrt(image_area)*np.sqrt(object_area)
        side=any(j>=8 and abs(xyz[j,2])<1e-8 for _,j,_ in group)
        layers={int(np.sign(xyz[j,2])) for _,j,_ in group if j<8}
        priority=0 if side else 1 if {-1,1}.issubset(layers) else 2
        valid.append((score,group,priority))
    if not valid:return None,dict(valid_triples=0,trigger='NO_VALID_TRIPLE',changed=False)
    original=max(valid,key=lambda item:item[0])
    eligible=[item for item in valid if item[0]>=.8*original[0]]
    priority=min(item[2] for item in eligible)
    if priority==2:selected=original
    else:selected=min((v for v in eligible if v[2]==priority),key=lambda v:(-v[0],tuple((i,j) for i,j,_ in v[1])))
    return selected[1],dict(valid_triples=len(valid),enumerated_triples=len(list(itertools.combinations(choices,3))),
         trigger=('SIDE_CENTER','BOTH_LAYERS','ORIGINAL')[priority],changed=selected[1]!=original[1],
         original=[list(t) for t in original[1]],chosen=[list(t) for t in selected[1]],
         original_score=float(original[0]),selected_score=float(selected[0]))

class SelectTripleProposal(ProposalIndex):
    def triple(self,matches,xyz,xy):
        chosen,details=choose_triple(matches,xyz,xy);self.triple_records.append(details);return chosen
    def propose(self,record,top=4):
        self.triple_records=[]
        result=super().propose(record,top)
        self.last_details['triple_selection']=self.triple_records
        return result
