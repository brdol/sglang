"""INT8 dot products for M=1, using the runtime's original activation quantizer."""
import os,torch,triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def _gemv(X,W,XS,WS,B,Y,N:tl.constexpr,K:tl.constexpr,BIAS:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    row=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    x=tl.load(X+row*K+k,k<K,other=0).to(tl.int32)
    w=tl.load(W+n[:,None]*K+k[None,:],(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.int32)
    acc=tl.sum(w*x[None,:],1).to(tl.float32)
    sx=tl.load(XS+row);sw=tl.load(WS+n,n<N,other=0)
    y=acc*(sx*sw)
    if BIAS:y+=tl.load(B+n,n<N,other=0).to(tl.float32)
    tl.store(Y+row*N+n,y,n<N)

def run(xq,w,xs,ws,dtype,bias=None,bn=None,warps=4):
    k,n=w.shape
    tuned={(256,2560):2,(320,2560):2,(512,2560):2,(1536,2560):4,
           (2048,2560):4,(3072,2560):4,(3584,2560):2,(4096,2560):8,
           (2560,160):16,(2560,320):16,(2560,640):16,(2560,1536):8,(2560,3072):2}
    if bn is None:bn=tuned.get((n,k),2 if k>=2048 and n<=1024 else (4 if k>=512 else 16))
    out=torch.empty((xq.shape[0],n),dtype=dtype,device=xq.device)
    _gemv[(triton.cdiv(n,bn),xq.shape[0])](xq,w,xs,ws,bias if bias is not None else xs,out,N=n,K=k,BIAS=bias is not None,BN=bn,BK=triton.next_power_of_2(k),num_warps=warps,enable_fp_fusion=False)
    return out

@triton.jit
def _fused_gemv(X,W,WS,B,Y,N:tl.constexpr,K:tl.constexpr,BIAS:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    row=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    a=tl.load(X+row*K+k,k<K,other=0).to(tl.float32)
    absmax=tl.maximum(tl.max(tl.abs(a)),1e-10)
    sx=absmax/127
    q=libdevice.nearbyint(a*(127/absmax)).to(tl.int8).to(tl.int32)
    w=tl.load(W+n[:,None]*K+k[None,:],(n[:,None]<N)&(k[None,:]<K),other=0).to(tl.int32)
    acc=tl.sum(w*q[None,:],1).to(tl.float32)
    sw=tl.load(WS+n,n<N,other=0)
    y=acc*(sx*sw)
    if BIAS:y+=tl.load(B+n,n<N,other=0).to(tl.float32)
    tl.store(Y+row*N+n,y,n<N)

def run_fused(x,w,ws,bias=None,bn=None,warps=4):
    k,n=w.shape
    if bn is None and x.shape[0] == 2 and os.getenv("SGLANG_QWEN4_M2_LINEAR", "0") == "1":
        bn,warps = {(320, 2560): (8, 4), (512, 2560): (8, 4), (1536, 2560): (8, 4), (2048, 2560): (8, 4), (3072, 2560): (8, 4), (3584, 2560): (16, 4), (4096, 2560): (16, 4), (2560, 3072): (16, 4)}.get((n,k),(bn,warps))
    if bn is None and x.shape[0] == 1 and os.getenv("SGLANG_QWEN4_LINEAR70", "0") == "1":
        bn,warps = {(512, 2560): (4, 4), (1536, 2560): (8, 4), (2048, 2560): (8, 4), (3584, 2560): (4, 4), (2560, 160): (32, 4), (2560, 3072): (4, 4)}.get((n,k),(bn,warps))
    tuned={(256,2560):2,(320,2560):2,(512,2560):2,(1536,2560):4,
           (2048,2560):4,(3072,2560):4,(3584,2560):2,(4096,2560):8,
           (2560,160):16,(2560,320):16,(2560,640):16,(2560,1536):8,(2560,3072):2}
    if bn is None:bn=tuned.get((n,k),2 if k>=2048 and n<=1024 else (4 if k>=512 else 16))
    out=torch.empty((x.shape[0],n),device=x.device,dtype=x.dtype)
    _fused_gemv[(triton.cdiv(n,bn),x.shape[0])](x,w,ws,bias if bias is not None else ws,out,N=n,K=k,BIAS=bias is not None,BN=bn,BK=triton.next_power_of_2(k),num_warps=warps,enable_fp_fusion=False)
    return out
