"""受控架构比较：原CNN、轻量残差CNN、固定格子查询交叉注意力。"""
import torch
from torch import nn
from .model import CubeNet

class ResidualBlock(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.path=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(),
                                nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout))
        self.skip=nn.Identity() if cin==cout and stride==1 else nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout))
    def forward(self,x):return nn.functional.silu(self.path(x)+self.skip(x))

class ResidualCubeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,24,5,2,2),nn.BatchNorm2d(24),nn.SiLU(),
            ResidualBlock(24,32,2),ResidualBlock(32,64,2),ResidualBlock(64,128,2),nn.AdaptiveAvgPool2d((6,6)))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(128*36,256),nn.SiLU(),nn.Dropout(.25),nn.Linear(256,54*7))
    def forward(self,x):
        z=self.head(self.encoder(x)).reshape(-1,54,7)
        return z[:,:,:6],z[:,:,6]

class QueryCubeNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[];cin=3
        for cout in [24,48,96,96]:
            layers.extend([nn.Conv2d(cin,cout,3,2,1),nn.BatchNorm2d(cout),nn.SiLU()]);cin=cout
        self.encoder=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((12,12)))
        self.position=nn.Parameter(torch.randn(1,144,96)*.02)
        self.queries=nn.Parameter(torch.randn(1,54,96)*.02)
        layer=nn.TransformerDecoderLayer(96,4,dim_feedforward=192,dropout=.1,batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,2,norm=nn.LayerNorm(96))
        self.head=nn.Linear(96,7)
    def forward(self,x):
        memory=self.encoder(x).flatten(2).transpose(1,2)+self.position
        z=self.head(self.decoder(self.queries.expand(len(x),-1,-1),memory))
        return z[:,:,:6],z[:,:,6]

MODELS={'cnn':CubeNet,'residual':ResidualCubeNet,'query':QueryCubeNet}
