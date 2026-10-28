"""One CUDA kernel for the exact RGB8 -> display BGR lookup."""
import torch
import triton
import triton.language as tl

@triton.jit
def _lookup(rgb, table, output, n:tl.constexpr, block:tl.constexpr):
    i=tl.program_id(0)*block+tl.arange(0,block)
    r=tl.load(rgb+i*3,i<n,0).to(tl.int32)
    g=tl.load(rgb+i*3+1,i<n,0).to(tl.int32)
    b=tl.load(rgb+i*3+2,i<n,0).to(tl.int32)
    index=(r<<16)|(g<<8)|b
    for c in range(3):
        value=tl.load(table+index*3+c,i<n,0)
        tl.store(output+i*3+c,value,i<n)

def lookup(rgb, table):
    image=torch.from_numpy(rgb).to(device='cuda')
    output=torch.empty_like(image)
    n=image.numel()//3
    _lookup[(triton.cdiv(n,256),)](image,table,output,n,256)
    return output.cpu().numpy()
