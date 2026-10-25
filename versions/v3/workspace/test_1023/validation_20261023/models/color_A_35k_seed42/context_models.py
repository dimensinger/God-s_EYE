"""Experimental seven-class models. forward groups facelets by same-frame index."""
import torch
from torch import nn
CLASSES=['white','yellow','green','blue','red','orange','uncertain']
def encoder(channels, widths):
    layers=[nn.Conv2d(channels,widths[0],3,2,1,bias=False),nn.BatchNorm2d(widths[0]),nn.SiLU()]
    for a,b in zip(widths,widths[1:]):
        layers += [nn.Conv2d(a,a,3,2,1,groups=a,bias=False),nn.BatchNorm2d(a),nn.SiLU(),nn.Conv2d(a,b,1,bias=False),nn.BatchNorm2d(b),nn.SiLU()]
    return nn.Sequential(*layers)
class ContextColorNet(nn.Module):
    def __init__(self,variant='A'):
        super().__init__(); assert variant in 'ABC'; self.variant=variant
        # This local feature stack and initial seven-class head match SmallColorNet.
        self.features=encoder(4,[16,32,48,64]); self.pool=nn.AdaptiveAvgPool2d(1)
        self.classifier=nn.Linear(64,7)
        if variant!='A':
            self.global_features=encoder(3,[8,16,24,32])
            self.classifier=nn.Linear(96+(4 if variant=='C' else 0),7)
    def encode_global(self,global_rgb):
        return self.pool(self.global_features(global_rgb)).flatten(1)
    def fuse(self,local_features,global_features,frame_index,position):
        parts=[local_features,global_features[frame_index]]
        if self.variant=='C':parts.append(position)
        return self.classifier(torch.cat(parts,1))
    def forward(self,local,global_rgb=None,frame_index=None,position=None):
        local_features=self.pool(self.features(local)).flatten(1)
        if self.variant=='A':return self.classifier(local_features)
        # global_rgb has F frames, never N duplicated facelet views.
        return self.fuse(local_features,self.encode_global(global_rgb),frame_index,position)
