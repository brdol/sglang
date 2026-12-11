"""Small-batch channel W8A8 GEMM with exact int32 accumulation."""
import torch
import triton
import triton.language as tl
from lightop.quant import per_token_quant_int8

@triton.jit
def _gemm(X,W,XS,WS,BIAS,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
          BN:tl.constexpr,BK:tl.constexpr,HAS_BIAS:tl.constexpr):
    m=tl.arange(0,16)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.zeros((16,BN),tl.int32)
    for start in range(0,K,BK):
        k=start+kk
        x=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),other=0)
        w=tl.load(W+n[None,:]*K+k[:,None],(n[None,:]<N)&(k[:,None]<K),other=0)
        acc=tl.dot(x,w,acc,out_dtype=tl.int32)
    sx=tl.load(XS+m,m<M,other=0)
    sw=tl.load(WS+n,n<N,other=0)
    value=acc.to(tl.float32)*(sx[:,None]*sw[None,:])
    if HAS_BIAS:value+=tl.load(BIAS+n,n<N,other=0).to(tl.float32)[None,:]
    tl.store(Y+m[:,None]*N+n[None,:],value,(m[:,None]<M)&(n[None,:]<N))

def run(x,w,ws,bias=None,bn=64,bk=256,warps=4):
    m,k=x.shape;n=w.shape[1]
    assert 1<=m<=16 and w.shape[0]==k and w.stride()==(1,k)
    xq,xs=per_token_quant_int8(x)
    out=torch.empty((m,n),device=x.device,dtype=x.dtype)
    _gemm[(triton.cdiv(n,bn),)](xq,w,xs,ws,bias if bias is not None else xs,out,
        M=m,N=n,K=k,BN=bn,BK=bk,HAS_BIAS=bias is not None,
        num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return out
