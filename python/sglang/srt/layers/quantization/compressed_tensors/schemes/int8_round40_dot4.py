"""Fuse the existing dynamic quantizer with packed signed INT8 dot products."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def kernel(X,W,WS,Y,N:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    row=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    a=tl.load(X+row*K+k,k<K,other=0).to(tl.float32)
    absmax=tl.maximum(tl.max(tl.abs(a)),1e-10)
    sx=absmax/127
    q=libdevice.nearbyint(a*(127/absmax)).to(tl.int8).to(tl.int32)
    grouped=tl.reshape(q,(BK//4,4)).to(tl.uint32)&255
    shifts=tl.arange(0,4)*8
    packed=tl.sum(grouped<<shifts[None,:],1).to(tl.int32)
    j=tl.arange(0,BK//4)
    wp=W.to(tl.pointer_type(tl.int32))
    w=tl.load(wp+n[:,None]*(K//4)+j[None,:],(n[:,None]<N)&(j[None,:]<K//4),other=0)
    products=tl.inline_asm_elementwise('v_dot4_i32_i8 $0, $1, $2, 0',constraints='=v,v,v',args=(w,packed[None,:]),dtype=tl.int32,is_pure=True,pack=1)
    acc=tl.sum(products,1).to(tl.float32)
    sw=tl.load(WS+n,n<N,other=0)
    tl.store(Y+row*N+n,acc*(sx*sw),n<N)

def run(x,w,ws,bn=16,warps=4):
    k,n=w.shape
    out=torch.empty((x.shape[0],n),device=x.device,dtype=x.dtype)
    kernel[(triton.cdiv(n,bn),x.shape[0])](x,w,ws,out,N=n,K=k,BN=bn,BK=triton.next_power_of_2(k),num_warps=warps,enable_fp_fusion=False)
    return out
