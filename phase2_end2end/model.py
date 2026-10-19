"""完整RGB输入的轻量CNN；保留空间网格，输出54格颜色及可观测性。"""
import torch
from torch import nn

class CubeNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        channels=3
        for width in [24,48,96,128]:
            layers += [nn.Conv2d(channels,width,3,stride=2,padding=1),nn.BatchNorm2d(width),nn.SiLU()]
            channels=width
        self.encoder=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((6,6)))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*6*6,384),nn.SiLU(),nn.Dropout(.25),nn.Linear(384,54*7))
    def forward(self,image):
        x=self.head(self.encoder(image)).reshape(-1,54,7)
        return x[:,:,:6],x[:,:,6]

def loss_function(color,visible,labels,confidence):
    """未知格不参与六色损失；单独学习教师接受度，避免未知类吞噬颜色。"""
    known=labels!=7
    ce=nn.functional.cross_entropy(color.transpose(1,2),labels.masked_fill(~known,0),reduction='none')
    weight=known*confidence
    color_loss=(ce*weight).sum()/weight.sum().clamp_min(1)
    acceptance_loss=nn.functional.binary_cross_entropy_with_logits(visible,known.float())
    return color_loss+.5*acceptance_loss
