"""Train-only probability distillation, gated by agreement with manual targets."""
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8DetectionLoss

def bernoulli_distillation(student,teacher,mask,temperature=2.):
    """KL for two Bernoulli classes, averaged over eligible anchor locations."""
    if student.shape!=teacher.shape or student.shape[:2]!=mask.shape:
        raise ValueError('aligned B,A,C logits and B,A gate required')
    if not mask.any():return student.sum()*0
    target=(teacher.detach()/temperature).sigmoid().clamp(1e-6,1-1e-6)
    entropy=-(target*target.log()+(1-target)*(1-target).log())
    divergence=F.binary_cross_entropy_with_logits(student/temperature,target,reduction='none')-entropy
    return divergence[mask].mean()*temperature**2

class TeacherGuidedLoss(v8DetectionLoss):
    def __init__(self,model,teacher,weight=.5):
        super().__init__(model);self.teacher=teacher;self.weight=weight
        self.calls=0;self.eligible=0;self.foreground=0;self.kd_sum=0.
    def __call__(self,preds,batch):
        parsed=self.parse_output(preds)
        if not torch.is_grad_enabled():return super().__call__(preds,batch)
        assigned,loss,detached=self.get_assigned_targets_and_loss(parsed,batch)
        foreground,indices,boxes,_,_=assigned
        self.calls+=1;self.foreground+=int(foreground.sum())
        if foreground.any():
            s=parsed['scores'].permute(0,2,1)
            with torch.no_grad():
                decoded,raw=self.teacher(batch['img'])
                t=raw['scores'].permute(0,2,1)
                if t.shape[:2]!=s.shape[:2] or t.shape[2]!=3 or s.shape[2]!=2:
                    raise ValueError('teacher/student anchor or class mismatch')
                shape=batch['img'].shape
                targets=torch.cat((batch['batch_idx'].view(-1,1),batch['cls'].view(-1,1),batch['bboxes']),1)
                padded=self.preprocess(targets.to(self.device),shape[0],scale_tensor=torch.tensor([shape[3],shape[2],shape[3],shape[2]],device=self.device))
                labels=padded[:,:,0].long().gather(1,indices)
                teacher_class=t.argmax(-1)
                confidence=t.sigmoid().gather(2,(labels+1).unsqueeze(-1)).squeeze(-1)
                teacher_centers=decoded[:,:2,:].permute(0,2,1)
                target_centers=(boxes[:,:,:2]+boxes[:,:,2:])/2
                tolerance=((boxes[:,:,2:]-boxes[:,:,:2]).norm(dim=-1)*.5).clamp(min=2.)
                mask=foreground & (teacher_class==labels+1) & (confidence>=.25) & ((teacher_centers-target_centers).norm(dim=-1)<=tolerance)
            kd=bernoulli_distillation(s,t[:,:,1:3],mask)
            loss=loss.clone();loss[1]=loss[1]+self.weight*kd
            self.eligible+=int(mask.sum());self.kd_sum+=float(kd.detach())
        return loss*parsed['boxes'].shape[0],loss.detach()
    def audit(self):
        return {'calls':self.calls,'foreground_anchors':self.foreground,'eligible_anchors':self.eligible,
                'mean_bernoulli_kl':self.kd_sum/max(self.calls,1),'weight':self.weight,
                'teacher_gradient_enabled':any(p.requires_grad for p in self.teacher.parameters()),
                'gate':'manual foreground, matching class, teacher confidence>=.25, decoded center inside manual-target radius',
                'inference_teacher_required':False}
